"""Multi-instance single-GPU runner — ISSUE-36 port of `main`'s deleted
``experiments/layer_pipeline/v3.5.2/poc_multi_instance_v352.py``.

What this is: a *coordinator* that runs ``K`` independent ``autodub dub``
subprocesses on **one** GPU, each owning a contiguous, keyframe-snapped section
of the episode, so the single-instance GPU-utilization bottleneck (HANDOFF.md
§3.6, ~24.6% mean utilization on the old line) is split across real parallel
work instead of threads sharing one TTS model.

Semantics kept from the v3.5.x POC / design doc / ``runtime_v353.json``:

- Shared state is prepared **once** and frozen: the voice bank (speaker →
  locked voice reference), the whole-episode shared translation, and the
  section map are written into a read-only ``chmod 0444`` snapshot every
  instance reads and never writes. The coordinator is the single writer.
- Sections are split at silence boundaries (a line is never cut) and balanced
  by **speech workload** (line duration + a fixed per-line synthesis overhead),
  not raw wall-clock duration.
- Startup is **staggered**: instance ``i+1`` is launched only after instance
  ``i`` reports ready (it has finished stages 1-4 and entered synthesis —
  i.e. its model is resident and the VRAM spike has settled) *and* at least
  ``stagger_s`` has elapsed. ``on_timeout=abort`` kills the whole run.
- All instances share ``HF_HOME`` (one model cache) and, when available,
  NVIDIA MPS (``nvidia-cuda-mps-control -d``) so the separate CUDA contexts
  timeshare the GPU.
- A VRAM headroom gate runs before every launch (~2 GiB per job observed;
  abort a launch that would push total use past ~80%).
- A hard budget guard, same shape as ``ISSUES/gpu_batch.sh``: env
  ``HOURLY_USD`` / ``BUDGET_USD`` / ``RESERVE_S`` -> wall-clock cap; hitting it
  kills running instances, writes ``coordinator.json``, and stops.
- ``--resume``: an instance whose slice already produced a dubbed output is
  skipped; the checkpoint seeding also lets a re-run skip finished stages.

Deltas vs the POC (deliberate simplifications — see README.md):

- One contiguous section per instance (``N sections == N instances``), balanced
  by an exact DP partition minimizing the max workload. The POC made M > K
  silence-bounded sections and LPT-packed them non-contiguously onto K workers;
  the shipped pipeline's slice/merge machinery is timeline-contiguous, so
  contiguous keyframe-snapped sections are what fits `autodub dub` + concat.
- Per-line TTS inside each instance is the stock pipeline's job — the POC's
  in-process ``cb.generate`` loop, conditionals cache, sha1/F0/LUFS
  consistency sweep and K-sweep are dropped; what survives is the coordinator
  pattern. Verification here is "instance rc + snapshot integrity + concat",
  not bit-for-bit waveform equality.
- Ready detection is file-based (checkpoint/stage dir/log markers) because
  instances are real subprocesses now, not ``multiprocessing`` children with
  ``Event``s.

Honest-abstain rules (same as the ISSUE-104/105 drafts): nothing here
hardcodes languages, voices, or emotions — every decision comes from the
shared prepare pass or the pipeline itself. When the shared-prepare seeding
cannot be proven valid for an instance slice, the instance simply re-runs the
full pipeline on its own slice (slower, still correct) and the run records
``"seeded": false``. When ``nvidia-smi``/MPS/ffmpeg are unavailable the run
records the gap and continues or stops per ``on_timeout`` — never silently.

Run (on a GPU pod):

    python ISSUES/ISSUE-36/multi_instance_runner.py episode.mp4 -o /workspace/out/mi \
        --instances 3 --stagger-s 20 --ready-timeout-s 480 \
        --source-lang ko --target-lang en --tts chatterbox-turbo

Offline self-test (CPU, no models):

    python ISSUES/ISSUE-36/test_multi_instance.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

# Registry-folder scaffolding: self-locating src/ + this folder (dropped on port).
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autodub.languages import DEFAULT_SOURCE_LANG, DEFAULT_TARGET_LANG

SNAPSHOT_SCHEMA = "autodub_frozen_snapshot"
SNAPSHOT_NAME = "frozen_snapshot.json"
COORDINATOR_NAME = "coordinator.json"
READONLY_MODE = 0o444
WRITABLE_MODE = 0o644

# runtime_v353.json's own values, surfaced as defaults (not version-baked names).
DEFAULT_STAGGER_S = 20.0
DEFAULT_READY_TIMEOUT_S = 480.0
DEFAULT_PER_INSTANCE_VRAM_MB = 2048.0  # ~2 GiB/job, observed on the current pipeline
DEFAULT_VRAM_BUDGET_FRAC = 0.80  # abort a launch that would push total use past ~80%
DEFAULT_MIN_GAP_S = 0.30  # silence needed before a boundary may sit between two lines
DEFAULT_LINE_OVERHEAD_S = 0.35  # per-line synthesis overhead, same as the POC
DEFAULT_MAX_INSTANCES = 8

_LOG_READY_MARKERS = ("Stage 5/6", "synthesize_sync", "TTS")
_SUBPROCESS_TIMEOUT_GRACE_S = 10.0


# ---------------------------------------------------------------------------
# Sections: silence-bounded, workload-balanced, contiguous
# ---------------------------------------------------------------------------


@dataclass
class Section:
    """One contiguous, silence-bounded section of the episode timeline."""

    index: int
    start: float
    end: float
    workload_s: float
    line_ids: list[str] = field(default_factory=list)
    keyframe_cut: bool | None = None  # filled after keyframe snapping; None = not snapped

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "workload_s": round(self.workload_s, 3),
            "line_count": len(self.line_ids),
            "line_ids": list(self.line_ids),
        }
        if self.keyframe_cut is not None:
            out["keyframe_cut"] = bool(self.keyframe_cut)
        return out


def dubbed_spans(segments: Iterable[dict[str, Any]]) -> list[tuple[float, float, str]]:
    """``(start, end, id)`` for every dubbed dialogue row of a segments.json payload.

    Mirrors ``DialogueSegment.is_dubbed`` without importing the dataclass:
    rows whose ``layer``/``role`` is ambient bed are not speech work.
    """
    spans: list[tuple[float, float, str]] = []
    for row in segments:
        layer = str(row.get("layer") or row.get("role") or "foreground")
        if layer == "ambient_bed":
            continue
        try:
            start, end = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            spans.append((start, end, str(row.get("id") or f"line_{len(spans)}")))
    spans.sort(key=lambda item: item[0])
    return spans


def line_workload(start: float, end: float, *, overhead_s: float = DEFAULT_LINE_OVERHEAD_S) -> float:
    """Speech-workload estimate for one line: its window plus fixed synthesis overhead."""
    return max(0.0, float(end) - float(start)) + float(overhead_s)


def plan_sections(
    spans: Sequence[tuple[float, float, str]],
    duration: float,
    n_sections: int,
    *,
    min_gap_s: float = DEFAULT_MIN_GAP_S,
    line_overhead_s: float = DEFAULT_LINE_OVERHEAD_S,
) -> list[Section]:
    """Partition the timeline into ``n_sections`` contiguous, silence-bounded sections.

    Boundaries sit at gap midpoints between consecutive lines whose gap is at
    least ``min_gap_s`` — a line is never cut. Among allowed partitions an
    exact DP minimizes the maximum per-section speech workload (the same
    "balanced by speech workload" goal the POC reached for via atomic
    sections + LPT packing).

    Degenerate inputs degrade honestly: no spans -> one section covering the
    whole duration; fewer valid gaps than needed -> fewer sections (never
    cuts inside a line to satisfy the count).
    """
    duration = max(0.2, float(duration))
    n_sections = max(1, int(n_sections))
    lines = [(float(a), float(b), lid) for a, b, lid in spans if float(b) > float(a)]
    if not lines:
        return [Section(index=0, start=0.0, end=duration, workload_s=0.0)]
    workloads = [line_workload(a, b, overhead_s=line_overhead_s) for a, b, _ in lines]
    n = len(lines)
    k = min(n_sections, n)
    if k == 1:
        return [_section_from_lines(0, lines, workloads, 0, n, duration)]

    # A boundary may sit after line i only when the gap to line i+1 is wide
    # enough; the cut lands at the gap midpoint.
    gap_ok = [False] * (n - 1)
    for i in range(n - 1):
        gap_ok[i] = (lines[i + 1][0] - lines[i][1]) >= float(min_gap_s)

    prefix = [0.0] * (n + 1)
    for i, w in enumerate(workloads):
        prefix[i + 1] = prefix[i] + w

    # dp[s][j] = minimal possible max workload covering lines j..n-1 with s
    # sections; parent[s][j] = index of the first line of the *next* section
    # (n for the last one — it ends at the episode end, not at a gap).
    inf = math.inf
    dp = [[inf] * (n + 1) for _ in range(k + 1)]
    parent: list[list[int | None]] = [[None] * (n + 1) for _ in range(k + 1)]
    for j in range(n):
        dp[1][j] = prefix[n] - prefix[j]
        parent[1][j] = n
    for s in range(2, k + 1):
        for j in range(n - 1, -1, -1):
            if n - j < s:
                continue  # cannot leave a non-empty share for every section
            for cut in range(j + 1, n):
                if not gap_ok[cut - 1]:
                    continue  # would slice inside a line — not allowed
                if n - cut < s - 1:
                    break  # not enough lines left for the remaining sections
                if dp[s - 1][cut] == inf:
                    continue  # that split cannot be completed legally
                cand = max(prefix[cut] - prefix[j], dp[s - 1][cut])
                if cand < dp[s][j] - 1e-9:
                    dp[s][j] = cand
                    parent[s][j] = cut

    cuts: list[int] = []
    s, j = k, 0
    while s > 1 and parent[s][j] is not None:
        nxt = int(parent[s][j])
        cuts.append(nxt)
        s, j = s - 1, nxt
    boundaries = [0] + cuts + [n]
    sections = [
        _section_from_lines(i, lines, workloads, boundaries[i], boundaries[i + 1], duration)
        for i in range(len(boundaries) - 1)
    ]
    return sections


def _section_from_lines(
    index: int,
    lines: list[tuple[float, float, str]],
    workloads: list[float],
    lo: int,
    hi: int,
    duration: float,
) -> Section:
    """Build a Section over ``lines[lo:hi]``; bounds = outer gaps' midpoints."""
    a = 0.0 if lo == 0 else (lines[lo - 1][1] + lines[lo][0]) / 2.0
    b = float(duration) if hi >= len(lines) else (lines[hi - 1][1] + lines[hi][0]) / 2.0
    return Section(
        index=index,
        start=a,
        end=b,
        workload_s=sum(workloads[lo:hi]),
        line_ids=[lid for _, _, lid in lines[lo:hi]],
    )


# ---------------------------------------------------------------------------
# Frozen snapshot (single-writer coordinator, read-only consumers)
# ---------------------------------------------------------------------------


def freeze_snapshot(path: Path, payload: dict[str, Any]) -> str:
    """Write ``payload`` to ``path`` read-only (0444) and return its sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(WRITABLE_MODE)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    path.chmod(READONLY_MODE)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def snapshot_intact(path: Path, sha256: str) -> bool:
    return snapshot_sha256(path) == sha256


# ---------------------------------------------------------------------------
# GPU / MPS / budget guards — every probe abstains honestly when unavailable
# ---------------------------------------------------------------------------


def gpu_probe() -> dict[str, float] | None:
    """nvidia-smi snapshot: ``{total_mb, used_mb, free_mb, util_pct}`` or None."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        total, used, free, util = [float(x.strip()) for x in out.splitlines()[0].split(",")]
    except (ValueError, IndexError):
        return None
    return {"total_mb": total, "used_mb": used, "free_mb": free, "util_pct": util}


def vram_headroom_ok(
    probe: dict[str, float] | None,
    *,
    per_instance_mb: float = DEFAULT_PER_INSTANCE_VRAM_MB,
    budget_frac: float = DEFAULT_VRAM_BUDGET_FRAC,
) -> tuple[bool, str]:
    """Whether one more instance fits under the VRAM budget fraction.

    ``probe=None`` (no nvidia-smi — CPU box) abstains: returns ``(True, "no
    gpu probe")`` so offline runs and tests are not blocked; on a real pod the
    gate is what stands between us and an OOM pile-up.
    """
    if probe is None:
        return True, "no gpu probe"
    projected = float(probe["used_mb"]) + float(per_instance_mb)
    limit = float(budget_frac) * float(probe["total_mb"])
    if projected > limit:
        return False, f"projected {projected:.0f} MB > {budget_frac:.0%} of {probe['total_mb']:.0f} MB"
    return True, f"projected {projected:.0f} MB <= {limit:.0f} MB"


def choose_instance_count(
    requested: str,
    *,
    probe: dict[str, float] | None,
    per_instance_mb: float = DEFAULT_PER_INSTANCE_VRAM_MB,
    max_instances: int = DEFAULT_MAX_INSTANCES,
) -> int:
    """Resolve ``--instances K|auto`` -> a concrete count.

    ``auto`` mirrors the POC's once-at-startup sizing (free VRAM / per-instance
    footprint, clamped) — no runtime resizing. Without a GPU probe it abstains
    to 1: don't fabricate parallel capacity you cannot see.
    """
    text = str(requested).strip().lower()
    if text != "auto":
        return max(1, int(text))
    if probe is None:
        return 1
    return max(1, min(int(max_instances), int(float(probe["free_mb"]) // float(per_instance_mb))))


class Mps:
    """Best-effort NVIDIA MPS daemon wrapper; every step records, never raises."""

    def __init__(self) -> None:
        self.started = False
        self.error: str | None = None

    def start(self) -> bool:
        try:
            proc = subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.started = proc.returncode == 0
            if not self.started:
                self.error = (proc.stderr or proc.stdout or "").strip()[:300] or f"rc={proc.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            self.error = str(exc)[:300]
        return self.started

    def stop(self) -> None:
        if not self.started:
            return
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="quit\n",
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        self.started = False


class GpuSampler:
    """Background nvidia-smi sampler for the coordinator report (0.25 s tick)."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = float(interval_s)
        self.utils: list[float] = []
        self.mems: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                probe = gpu_probe()
                if probe is not None:
                    self.utils.append(float(probe["util_pct"]))
                    self.mems.append(float(probe["used_mb"]))
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return {
            "gpu_util_mean_pct": round(sum(self.utils) / len(self.utils), 1) if self.utils else 0.0,
            "gpu_util_peak_pct": round(max(self.utils), 1) if self.utils else 0.0,
            "vram_peak_mb": round(max(self.mems), 1) if self.mems else 0.0,
            "samples": len(self.mems),
        }


class BudgetGuard:
    """Hard wall-clock cap, same shape as ``ISSUES/gpu_batch.sh``'s watchdog.

    ``cap_seconds = max(1200, BUDGET_USD / HOURLY_USD * 3600)`` minus nothing —
    ``reserve_s`` is kept *inside* the cap: once less than ``reserve_s``
    remains, ``exhausted()`` reports True so packaging/teardown still has its
    slice. ``budget_usd <= 0`` disables the guard (documented escape hatch).
    """

    def __init__(
        self,
        *,
        hourly_usd: float,
        budget_usd: float,
        reserve_s: float = 300.0,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.hourly_usd = float(hourly_usd)
        self.budget_usd = float(budget_usd)
        self.reserve_s = float(reserve_s)
        self._now = now
        self._t0 = now()

    @property
    def enabled(self) -> bool:
        return self.budget_usd > 0.0 and self.hourly_usd > 0.0

    @property
    def cap_seconds(self) -> float:
        if not self.enabled:
            return math.inf
        return max(1200.0, self.budget_usd / self.hourly_usd * 3600.0)

    def elapsed(self) -> float:
        return self._now() - self._t0

    def remaining(self) -> float:
        if not self.enabled:
            return math.inf
        return self.cap_seconds - self.elapsed()

    def exhausted(self) -> bool:
        return self.enabled and self.remaining() <= self.reserve_s

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "BudgetGuard":
        env = os.environ if env is None else env

        def _f(key: str, default: float) -> float:
            try:
                return float(env.get(key, "") or default)
            except (TypeError, ValueError):
                return default

        return cls(
            hourly_usd=_f("HOURLY_USD", 0.22),
            budget_usd=_f("BUDGET_USD", 0.80),
            reserve_s=_f("RESERVE_S", 300.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "hourly_usd": self.hourly_usd,
            "budget_usd": self.budget_usd,
            "cap_s": None if not self.enabled else round(self.cap_seconds, 1),
            "reserve_s": self.reserve_s,
            "elapsed_s": round(self.elapsed(), 1),
            "exhausted": self.exhausted(),
        }


# ---------------------------------------------------------------------------
# Instance plans, spawn, ready probe
# ---------------------------------------------------------------------------


@dataclass
class InstancePlan:
    index: int
    section: Section
    cmd: list[str]
    env: dict[str, str]
    out_dir: Path
    log_path: Path
    slice_path: Path
    seeded: bool = False
    seed_reason: str = ""
    skip: bool = False  # --resume: outputs already exist
    skip_reason: str = ""


def autodub_cmd() -> list[str]:
    """How to invoke ``autodub``: installed entrypoint, else ``python -m autodub``."""
    exe = shutil.which("autodub")
    if exe:
        return [exe]
    return [sys.executable, "-m", "autodub"]


def default_spawn(cmd: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen:
    """Launch one instance subprocess, stdout+stderr -> its log file."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    kwargs: dict[str, Any] = {"stdout": handle, "stderr": subprocess.STDOUT, "env": env}
    if os.name != "nt":  # own process group so abort can kill the whole tree
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    proc._autodub_log_handle = handle  # noqa: SLF001 — kept open for the proc's lifetime
    return proc


def terminate_proc(proc: Any, *, grace_s: float = _SUBPROCESS_TIMEOUT_GRACE_S) -> None:
    """Best-effort terminate, then kill; process-group aware on POSIX."""
    try:
        if os.name != "nt":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (OSError, AttributeError):
                proc.terminate()
        else:
            proc.terminate()
        proc.wait(timeout=grace_s)
    except Exception:  # noqa: BLE001 — already gone, or never started
        pass
    if getattr(proc, "poll", lambda: None)() is None:
        try:
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (OSError, AttributeError):
                    proc.kill()
            else:
                proc.kill()
        except Exception:  # noqa: BLE001
            pass


def default_ready_probe(out_dir: Path, log_path: Path) -> tuple[bool, str]:
    """File-based readiness: has this instance reached synthesis (stage 5)?

    Markers, cheapest first: a ``.work_*/checkpoint.json`` listing stage >= 4
    complete, a ``.work_*/stage5/`` directory, or the run's log mentioning the
    stage-5 progress line. All are observable for a real ``autodub dub``
    subprocess; none requires the coordinator to import torch.
    """
    out_dir = Path(out_dir)
    log_path = Path(log_path)
    try:
        for ckpt in sorted(out_dir.glob(".work_*/checkpoint.json")):
            try:
                state = json.loads(ckpt.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if max(state.get("completed_stages") or [0]) >= 4:
                return True, "checkpoint stage>=4"
    except OSError:
        pass
    try:
        if any(out_dir.glob(".work_*/stage5")):
            return True, "stage5 dir"
    except OSError:
        pass
    try:
        if log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:]
            if any(marker in tail for marker in _LOG_READY_MARKERS):
                return True, "log stage-5 marker"
    except OSError:
        pass
    return False, ""


def find_instance_outputs(out_dir: Path) -> dict[str, str]:
    """Locate a finished instance's artifacts the way ``merge_chunks`` sees them."""
    out_dir = Path(out_dir)
    found: dict[str, str] = {}
    for pattern, key in (
        ("*.dubbed.mp4", "video"),
        ("*.dubbed.wav", "mixed_wav"),
        ("*.dubbed.m4a", "dubbed_audio"),
        ("*.dubbed.srt", "dubbed_srt"),
        ("*.qa_report.json", "qa_report"),
        ("*.sync_report.json", "sync_report"),
    ):
        hits = sorted(out_dir.glob(pattern))
        if hits:
            found[key] = str(hits[0])
    return found


# ---------------------------------------------------------------------------
# The staggered launch loop — injectable so the self-test runs on fake clocks
# ---------------------------------------------------------------------------


def run_instances(
    plans: list[InstancePlan],
    *,
    stagger_s: float = DEFAULT_STAGGER_S,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    wait_for_previous_ready: bool = True,
    on_timeout: str = "abort",
    per_instance_vram_mb: float = DEFAULT_PER_INSTANCE_VRAM_MB,
    vram_budget_frac: float = DEFAULT_VRAM_BUDGET_FRAC,
    spawn: Callable[..., Any] = default_spawn,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    ready_probe: Callable[[Path, Path], tuple[bool, str]] = default_ready_probe,
    probe_gpu: Callable[[], dict[str, float] | None] = gpu_probe,
    budget: BudgetGuard | None = None,
    sampler: GpuSampler | None = None,
    instance_timeout_s: float | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Launch instance subprocesses staggered + ready-gated, then wait them out.

    Returns the per-instance result list plus a run-level status. Every
    collaborator (``spawn``, ``now``, ``sleep``, ``ready_probe``, ``probe_gpu``)
    is injectable — the offline self-test drives this with stub processes and a
    fake clock, no GPU, no subprocesses, no wall time.
    """
    results: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []  # {"plan","proc","launch_t","ready_t","ready_marker"}
    run_status = "ok"
    abort_reason = ""

    def kill_all(reason: str) -> None:
        for entry in live:
            proc = entry["proc"]
            if proc.poll() is None:
                terminate_proc(proc)
                entry["aborted"] = reason

    for plan in plans:
        if plan.skip:
            results.append(
                {
                    "index": plan.index,
                    "rc": 0,
                    "resumed": True,
                    "reason": plan.skip_reason or "outputs already exist",
                    "outputs": find_instance_outputs(plan.out_dir),
                }
            )
            continue

        # Gate on the previously launched instance reaching ready (VRAM spike
        # settled) before letting the next one load its model.
        if live and wait_for_previous_ready:
            prev = live[-1]
            proc = prev["proc"]
            deadline = prev["launch_t"] + ready_timeout_s
            while proc.poll() is None and prev["ready_t"] is None:
                if now() >= deadline:
                    run_status = "aborted_ready_timeout"
                    abort_reason = (
                        f"instance {prev['plan'].index} not ready within {ready_timeout_s:.0f}s"
                    )
                    log_fn(f"[mi] {abort_reason}")
                    if on_timeout == "abort":
                        kill_all("ready_timeout")
                        break
                    prev["ready_t"] = now()
                    prev["ready_marker"] = "timeout_continue"
                    break
                ok, marker = ready_probe(prev["plan"].out_dir, prev["plan"].log_path)
                if ok:
                    prev["ready_t"] = now()
                    prev["ready_marker"] = marker
                    break
                sleep(min(2.0, max(0.05, deadline - now())))
            if run_status != "ok":
                break
            if proc.poll() is not None and prev["ready_t"] is None:
                if proc.returncode == 0:
                    # Finished cleanly before the probe ever saw stage 5 — it
                    # went through synthesis faster than the poll tick.
                    prev["ready_t"] = now()
                    prev["ready_marker"] = "exited_clean"
                else:
                    # Previous instance died before ever becoming ready.
                    run_status = "aborted_instance_died"
                    abort_reason = (
                        f"instance {prev['plan'].index} exited rc={proc.returncode} before ready"
                    )
                    log_fn(f"[mi] {abort_reason}")
                    kill_all("previous_died")
                    break
            # Keep the minimum stagger between launches even when ready came fast.
            lag = now() - prev["launch_t"]
            if lag < stagger_s:
                sleep(stagger_s - lag)

        if budget is not None and budget.exhausted():
            run_status = "aborted_budget"
            abort_reason = "budget cap reached before launch"
            log_fn(f"[mi] {abort_reason}")
            kill_all("budget")
            break

        ok, why = vram_headroom_ok(
            probe_gpu(), per_instance_mb=per_instance_vram_mb, budget_frac=vram_budget_frac
        )
        if not ok:
            run_status = "aborted_vram"
            abort_reason = f"vram headroom gate: {why}"
            log_fn(f"[mi] {abort_reason}")
            kill_all("vram")
            break

        launch_t = now()
        try:
            proc = spawn(plan.cmd, plan.env, plan.log_path)
        except Exception as exc:  # noqa: BLE001 — record and stop the run
            run_status = "aborted_spawn"
            abort_reason = f"instance {plan.index} spawn failed: {exc}"
            log_fn(f"[mi] {abort_reason}")
            kill_all("spawn_failed")
            break
        live.append({"plan": plan, "proc": proc, "launch_t": launch_t, "ready_t": None, "ready_marker": ""})
        log_fn(f"[mi] instance {plan.index} launched pid={getattr(proc, 'pid', '?')} log={plan.log_path}")

    # Wait out everything that is still running (or that ran before an abort).
    deadline_run = now() + instance_timeout_s if instance_timeout_s else None
    for entry in live:
        proc = entry["proc"]
        wait_budget = None if deadline_run is None else max(0.5, deadline_run - now())
        while proc.poll() is None:
            if budget is not None and budget.exhausted() and run_status == "ok":
                run_status = "aborted_budget"
                abort_reason = "budget cap reached while running"
                log_fn(f"[mi] {abort_reason}")
                kill_all("budget")
                break
            if wait_budget is not None and now() >= deadline_run:
                run_status = "aborted_instance_timeout"
                abort_reason = f"instance {entry['plan'].index} exceeded instance_timeout_s"
                kill_all("instance_timeout")
                break
            sleep(1.0)
        rc = proc.poll()
        handle = getattr(proc, "_autodub_log_handle", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass
        results.append(
            {
                "index": entry["plan"].index,
                "rc": rc if rc is not None else -1,
                "resumed": False,
                "launch_t": round(entry["launch_t"], 2),
                "ready_t": None if entry["ready_t"] is None else round(entry["ready_t"], 2),
                "ready_marker": entry["ready_marker"] or None,
                "ready_latency_s": None
                if entry["ready_t"] is None
                else round(entry["ready_t"] - entry["launch_t"], 2),
                "aborted": entry.get("aborted"),
                "outputs": find_instance_outputs(entry["plan"].out_dir),
            }
        )
    results.sort(key=lambda r: int(r["index"]))
    return {
        "status": run_status,
        "abort_reason": abort_reason or None,
        "instances": results,
        "sampler": sampler.stop() if sampler is not None else None,
    }


# ---------------------------------------------------------------------------
# Shared prepare + seeding (read-only imports, lazy — abstain when missing)
# ---------------------------------------------------------------------------


def _import_autodub():
    """Lazy access to the shipped pipeline's read-only helpers (test keeps it optional)."""
    from autodub.chunks import (  # noqa: PLC0415
        make_prepare_seeder,
        prepare_shared_voice_bank,
        slice_media,
        snap_cuts_to_keyframes,
    )
    from autodub.checkpoint import CheckpointStore  # noqa: PLC0415
    from autodub.config import get_settings  # noqa: PLC0415
    from autodub.pipeline import _checkpoint_dirname  # noqa: PLC0415
    from autodub.subtitles.discover import write_sliced_sidecars  # noqa: PLC0415

    return {
        "make_prepare_seeder": make_prepare_seeder,
        "prepare_shared_voice_bank": prepare_shared_voice_bank,
        "slice_media": slice_media,
        "snap_cuts_to_keyframes": snap_cuts_to_keyframes,
        "CheckpointStore": CheckpointStore,
        "get_settings": get_settings,
        "_checkpoint_dirname": _checkpoint_dirname,
        "write_sliced_sidecars": write_sliced_sidecars,
    }


def run_prepare(
    video: Path,
    out_dir: Path,
    *,
    settings_overrides: dict[str, Any],
    segments_json: Path | None = None,
) -> dict[str, Any]:
    """Run the shared prepare pass once (or reuse a dumped segments.json).

    Returns ``{"prepared": payload|None, "spans": [...], "duration": float,
    "prep_dir": str, "voice_bank": str, "degraded": [...]}`` — the ``degraded``
    list records every step that abstained so the coordinator report never
    quietly pretends the shared path ran.
    """
    api = _import_autodub()
    out_dir = Path(out_dir)
    prep_dir = out_dir / "_prepare"
    bank = out_dir / "voice_bank"
    degraded: list[str] = []

    settings_overrides = {k: v for k, v in settings_overrides.items() if k != "verbose"}
    settings = api["get_settings"](**settings_overrides)
    if segments_json is not None:
        rows = json.loads(Path(segments_json).read_text(encoding="utf-8"))
        prepared = {"duration": None, "translated": False, "refs": {}, "speakers": []}
        try:
            prepared["duration"] = float(
                json.loads((prep_dir / "voice_bank.json").read_text(encoding="utf-8"))["duration"]
            )
        except (OSError, ValueError, KeyError):
            prepared["duration"] = None
        degraded.append("prepare skipped: reusing --segments-json (no fresh voice bank)")
    else:
        prepared = api["prepare_shared_voice_bank"](
            video, prep_dir, settings, voice_bank_dir=bank, translate=True
        )
        seg_path = prep_dir / "stage2" / "segments.json"
        rows = json.loads(seg_path.read_text(encoding="utf-8"))
    if not prepared.get("translated"):
        degraded.append("no shared translation: each instance translates its own lines")
    duration = prepared.get("duration")
    if not duration:
        from autodub.audio.ffmpeg import probe_duration  # noqa: PLC0415

        duration = probe_duration(video)
        degraded.append("duration probed (prepare payload had none)")
    spans = dubbed_spans(rows if isinstance(rows, list) else [])
    return {
        "prepared": prepared,
        "settings": settings,
        "spans": spans,
        "duration": float(duration),
        "prep_dir": str(prep_dir),
        "voice_bank": str(bank),
        "degraded": degraded,
    }


def build_snapshot_payload(
    *,
    video: Path,
    duration_s: float,
    prepared: dict[str, Any] | None,
    sections: list[Section],
    prep_dir: Path | None,
) -> dict[str, Any]:
    """The 0444 snapshot: locked voices, frozen text, section map, lineage."""
    speakers: dict[str, str] = {}
    translation: dict[str, Any] = {"present": False}
    if prep_dir is not None:
        try:
            bank_meta = json.loads((Path(prep_dir) / "voice_bank.json").read_text(encoding="utf-8"))
            speakers = dict(bank_meta.get("refs") or {})
        except (OSError, ValueError):
            pass
        shared = Path(prep_dir) / "stage4" / "translated.json"
        try:
            rows = json.loads(shared.read_text(encoding="utf-8"))
            translation = {
                "present": True,
                "path": str(shared),
                "sha1": hashlib.sha1(shared.read_bytes()).hexdigest(),
                "line_count": len(rows) if isinstance(rows, list) else 0,
                "lines": rows if isinstance(rows, list) else [],
            }
        except (OSError, ValueError):
            pass
    return {
        "schema": SNAPSHOT_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "video": str(Path(video).resolve()),
        "duration_s": round(float(duration_s), 3),
        "frozen_steps": ["extract_separate", "transcribe_diarize", "speaker_refs", "translate"],
        "speakers": speakers,
        "shared_translation": translation,
        "sections": [s.to_dict() for s in sections],
        "prepared": prepared or {},
    }


def seed_instance_workdir(
    *,
    video: Path,
    slice_path: Path,
    section: Section,
    inst_out: Path,
    settings: Any,
    prep_dir: Path,
    api: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy the shared prepare's stage 1-3(+4) results into an instance work dir.

    Writes the same artifacts ``chunks.make_prepare_seeder`` writes plus the
    checkpoint stage markers, so the instance's ``autodub dub --resume`` skips
    straight to synthesis. Honest report: ``{"seeded": bool, "reason": str}`` —
    a False just means the instance does the stages itself, nothing is faked.
    """
    api = api or _import_autodub()
    work_dir = Path(inst_out) / api["_checkpoint_dirname"](slice_path, settings)
    ckpt = api["CheckpointStore"](work_dir)
    seeder = api["make_prepare_seeder"](
        Path(prep_dir),
        source_video=Path(video),
        sliced_video=Path(slice_path),
        start=section.start,
        end=section.end,
    )
    ok = bool(seeder(work_dir, ckpt))
    return {
        "seeded": ok,
        "reason": "" if ok else "seeder could not match the slice to the prepared timeline",
        "stages": ckpt.completed_stages(),
        "work_dir": str(work_dir),
    }


def write_concat_listing(paths: Sequence[Path], listing: Path) -> Path:
    listing = Path(listing)
    listing.write_text(
        "".join(f"file '{Path(p).resolve()}'\n" for p in paths), encoding="utf-8"
    )
    return listing


def concat_sections(
    files: Sequence[Path],
    dst: Path,
    *,
    run_ffmpeg: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stack section outputs end-to-end (ffmpeg concat demuxer, exact timestamps).

    Sections are contiguous and cut on silence midpoints/keyframe boundaries,
    so a plain concat is exact — same mechanism ``chunks.merge_chunks`` uses.
    Falls back to a re-encode when stream copy is rejected (codec mismatch).
    """
    if run_ffmpeg is None:
        from autodub.audio.ffmpeg import run_ffmpeg  # noqa: PLC0415
    dst = Path(dst)
    listing = write_concat_listing(files, dst.parent / "concat_listing.txt")
    try:
        run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(dst)])
        method = "concat-copy"
    except Exception:
        run_ffmpeg(
            [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-c:a",
                "aac",
                str(dst),
            ]
        )
        method = "concat-reencode"
    return {"output": str(dst), "method": method, "inputs": [str(p) for p in files]}


def merge_section_audio(
    parts: Sequence[tuple[float, Path]],
    dst: Path,
    *,
    duration_s: float | None = None,
) -> dict[str, Any] | None:
    """Offset-stack section WAVs at their exact episode timestamps.

    Reuses ``chunks._merge_wavs_crossfade`` when importable (the production
    merge path); declines honestly when it is not.
    """
    try:
        from autodub.chunks import _merge_wavs_crossfade  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return {"output": "", "method": "skipped", "reason": f"chunks merge unavailable: {exc}"}
    if not parts:
        return None
    _merge_wavs_crossfade(list(parts), Path(dst), duration=duration_s)
    return {"output": str(dst), "method": "offset-crossfade", "inputs": len(parts)}


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_instance_cmd(
    *,
    slice_path: Path,
    inst_out: Path,
    voice_bank: Path,
    resume: bool,
    dub_flags: dict[str, Any],
    extra_args: Sequence[str],
) -> list[str]:
    """The exact ``autodub dub`` command one instance runs on its slice."""
    cmd = autodub_cmd() + ["dub", str(slice_path), "-o", str(inst_out)]
    if str(voice_bank) not in ("", "."):
        cmd += ["--voice-bank", str(voice_bank)]
    cmd += ["--resume" if resume else "--no-resume"]
    for flag, key in (
        ("--source-lang", "source_lang"),
        ("--target-lang", "target_lang"),
        ("--tts", "tts"),
        ("--translator", "translator"),
        ("--device", "device"),
    ):
        if dub_flags.get(key):
            cmd += [flag, str(dub_flags[key])]
    if dub_flags.get("audio_only"):
        cmd.append("--audio-only")
    for flag, key in (
        ("--subtitle", "subtitle_path"),
        ("--glossary", "glossary_path"),
        ("--speaker-overrides", "speaker_overrides"),
    ):
        if dub_flags.get(key):
            cmd += [flag, str(dub_flags[key])]
    if dub_flags.get("verbose"):
        cmd.append("--verbose")
    # One sequential TTS lane per instance — parallelism lives across instances;
    # explicit extra args appended after this may still override it.
    cmd += ["--tts-workers", "1"]
    cmd += list(extra_args)
    return cmd


def run(
    video: Path,
    out_dir: Path,
    *,
    instances: str = "3",
    stagger_s: float = DEFAULT_STAGGER_S,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    wait_for_previous_ready: bool = True,
    on_timeout: str = "abort",
    min_gap_s: float = DEFAULT_MIN_GAP_S,
    line_overhead_s: float = DEFAULT_LINE_OVERHEAD_S,
    per_instance_vram_mb: float = DEFAULT_PER_INSTANCE_VRAM_MB,
    vram_budget_frac: float = DEFAULT_VRAM_BUDGET_FRAC,
    max_instances: int = DEFAULT_MAX_INSTANCES,
    use_mps: bool = True,
    resume: bool = True,
    segments_json: Path | None = None,
    dub_flags: dict[str, Any] | None = None,
    extra_args: Sequence[str] = (),
    budget: BudgetGuard | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Coordinate one multi-instance run end to end; returns coordinator state."""
    video = Path(video).resolve()
    out_dir = Path(out_dir)
    inst_root = out_dir / "instances"
    inst_root.mkdir(parents=True, exist_ok=True)
    dub_flags = dict(dub_flags or {})
    budget = budget if budget is not None else BudgetGuard.from_env()
    coordinator: dict[str, Any] = {
        "schema": "autodub_multi_instance_coordinator",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "video": str(video),
        "out": str(out_dir),
        "config": {
            "instances": instances,
            "stagger_s": stagger_s,
            "ready_timeout_s": ready_timeout_s,
            "wait_for_previous_ready": wait_for_previous_ready,
            "on_timeout": on_timeout,
            "min_gap_s": min_gap_s,
            "line_overhead_s": line_overhead_s,
            "per_instance_vram_mb": per_instance_vram_mb,
            "vram_budget_frac": vram_budget_frac,
            "max_instances": max_instances,
            "use_mps": use_mps,
            "resume": resume,
        },
        "budget": budget.to_dict(),
        "degraded": [],
        "errors": [],
        "status": "running",
    }
    coord_path = out_dir / COORDINATOR_NAME

    def flush() -> None:
        coordinator["budget"] = budget.to_dict()
        _write_json(coord_path, coordinator)

    # -- prepare + section plan -------------------------------------------------
    probe = gpu_probe()
    coordinator["gpu_probe_start"] = probe
    n_instances = choose_instance_count(
        instances,
        probe=probe,
        per_instance_mb=per_instance_mb,
        max_instances=max_instances,
    )
    coordinator["planned_instances"] = n_instances

    try:
        prep = run_prepare(video, out_dir, settings_overrides=dub_flags, segments_json=segments_json)
    except Exception as exc:  # noqa: BLE001 — fall back to duration-only sections
        coordinator["degraded"].append(f"shared prepare unavailable: {exc}")
        prep = {
            "prepared": None,
            "settings": None,
            "spans": [],
            "duration": 0.0,
            "prep_dir": None,
            "voice_bank": "",
            "degraded": ["no prepare pass"],
        }
        try:
            from autodub.audio.ffmpeg import probe_duration  # noqa: PLC0415

            prep["duration"] = float(probe_duration(video))
        except Exception as exc2:  # noqa: BLE001
            coordinator["errors"].append(f"cannot probe duration: {exc2}")
            coordinator["status"] = "failed"
            flush()
            return coordinator
    coordinator["degraded"].extend(prep["degraded"])

    sections = plan_sections(
        prep["spans"], prep["duration"], n_instances, min_gap_s=min_gap_s,
        line_overhead_s=line_overhead_s,
    )
    if prep["spans"] and len(sections) < n_instances:
        coordinator["degraded"].append(
            f"only {len(sections)} silence-bounded sections for {n_instances} requested instances"
        )
    if not prep["spans"]:
        # No speech data at all: equal-duration fallback, marked honestly.
        width = prep["duration"] / max(1, n_instances)
        sections = [
            Section(index=i, start=i * width, end=min(prep["duration"], (i + 1) * width),
                    workload_s=0.0)
            for i in range(n_instances)
        ]
        coordinator["degraded"].append("sections split by duration (no dubbed spans available)")

    # Snap cuts to keyframes inside their speech gaps (clean -c copy slices).
    try:
        api = _import_autodub()
        chunk_like = [
            {"index": s.index, "start": s.start, "end": s.end, "count": len(sections)}
            for s in sections
        ]
        snapped = api["snap_cuts_to_keyframes"](
            video,
            chunk_like,
            format_start=float((prep["prepared"] or {}).get("format_start") or 0.0),
            speech_spans=[(a, b) for a, b, _ in prep["spans"]],
        )
        for s, c in zip(sections, snapped):
            if c.get("start") is not None and c.get("end") is not None:
                s.start, s.end = float(c["start"]), float(c["end"])
            s.keyframe_cut = c.get("keyframe_cut", s.index == 0)
    except Exception as exc:  # noqa: BLE001
        coordinator["degraded"].append(f"keyframe snapping skipped: {exc}")

    coordinator["sections"] = [s.to_dict() for s in sections]
    _write_json(out_dir / "chunks.json", coordinator["sections"])  # check_joins-compatible
    _write_json(out_dir / "sections.json", coordinator["sections"])

    # -- frozen read-only snapshot ----------------------------------------------
    snap_payload = build_snapshot_payload(
        video=video,
        duration_s=prep["duration"],
        prepared=prep["prepared"],
        sections=sections,
        prep_dir=Path(prep["prep_dir"]) if prep["prep_dir"] else None,
    )
    snap_path = out_dir / SNAPSHOT_NAME
    snap_sha = freeze_snapshot(snap_path, snap_payload)
    coordinator["snapshot"] = {"path": str(snap_path), "sha256": snap_sha, "readonly_intact": True}

    # -- instance plans: slice, seed, command ------------------------------------
    hf_home = os.environ.get("HF_HOME") or str(out_dir / "hf_cache")
    Path(hf_home).mkdir(parents=True, exist_ok=True)
    plans: list[InstancePlan] = []
    api_cache: dict[str, Any] | None = None
    for section in sections:
        inst_out = inst_root / f"i{section.index}"
        inst_out.mkdir(parents=True, exist_ok=True)
        slice_path = inst_out / f"sec_{section.index:03d}{video.suffix or '.mp4'}"
        try:
            api_cache = api_cache or _import_autodub()
            api_cache["slice_media"](video, slice_path, section.start, section.end)
            api_cache["write_sliced_sidecars"](
                video,
                slice_path,
                start=section.start,
                end=section.end,
                source_lang=dub_flags.get("source_lang") or DEFAULT_SOURCE_LANG,
                target_lang=dub_flags.get("target_lang") or DEFAULT_TARGET_LANG,
                explicit=dub_flags.get("subtitle_path"),
            )
        except Exception as exc:  # noqa: BLE001
            coordinator["errors"].append(f"section {section.index} slice failed: {exc}")
            continue

        seeded, seed_reason = False, ""
        if prep["prep_dir"] and prep["settings"] is not None:
            try:
                rep = seed_instance_workdir(
                    video=video,
                    slice_path=slice_path,
                    section=section,
                    inst_out=inst_out,
                    settings=prep["settings"],
                    prep_dir=Path(prep["prep_dir"]),
                    api=api_cache,
                )
                seeded, seed_reason = rep["seeded"], rep["reason"]
            except Exception as exc:  # noqa: BLE001
                seed_reason = f"seed failed: {exc}"

        env = dict(os.environ)
        env["HF_HOME"] = hf_home
        cmd = build_instance_cmd(
            slice_path=slice_path,
            inst_out=inst_out,
            voice_bank=Path(prep["voice_bank"]) if prep["voice_bank"] else Path(""),
            resume=resume,
            dub_flags=dub_flags,
            extra_args=extra_args,
        )
        existing = find_instance_outputs(inst_out)
        skip = bool(resume and (existing.get("video") or existing.get("dubbed_audio") or existing.get("mixed_wav")))
        plans.append(
            InstancePlan(
                index=section.index,
                section=section,
                cmd=cmd,
                env=env,
                out_dir=inst_out,
                log_path=inst_root / f"i{section.index}.log",
                slice_path=slice_path,
                seeded=seeded,
                seed_reason=seed_reason,
                skip=skip,
                skip_reason="dubbed output already present (--resume)" if skip else "",
            )
        )
    coordinator["instances"] = [
        {
            "index": p.index,
            "section": p.section.to_dict(),
            "slice": str(p.slice_path),
            "out_dir": str(p.out_dir),
            "log": str(p.log_path),
            "seeded": p.seeded,
            "seed_reason": p.seed_reason,
            "resume_skip": p.skip,
            "cmd": p.cmd,
        }
        for p in plans
    ]
    flush()

    # -- launch ------------------------------------------------------------------
    mps = Mps() if use_mps else None
    if mps is not None:
        mps.start()
        coordinator["mps"] = {"started": mps.started, "error": mps.error}
    sampler = GpuSampler()
    sampler.start()
    outcome = run_instances(
        plans,
        stagger_s=stagger_s,
        ready_timeout_s=ready_timeout_s,
        wait_for_previous_ready=wait_for_previous_ready,
        on_timeout=on_timeout,
        per_instance_vram_mb=per_instance_mb,
        vram_budget_frac=vram_budget_frac,
        budget=budget,
        sampler=None,  # sampler stopped below once, by the coordinator
        log_fn=log_fn,
    )
    coordinator["gpu_samples"] = sampler.stop()
    coordinator["run"] = {"status": outcome["status"], "abort_reason": outcome["abort_reason"]}
    for inst_rec, res in zip(coordinator["instances"], outcome["instances"]):
        inst_rec.update(res)
    if mps is not None:
        mps.stop()

    # -- stack outputs ------------------------------------------------------------
    merged: dict[str, Any] = {}
    ok_sections = [
        (s, find_instance_outputs(inst_root / f"i{s.index}"))
        for s in sections
    ]
    # Audio/SRT offsets follow the production merge path: position = footage
    # actually concatenated before this section (a non-keyframe cut repeats a
    # little footage), falling back to planned starts when unmeasurable.
    metas = [
        {"index": sec.index, "start": sec.start, "end": sec.end, "video": "", "outputs": outs}
        for sec, outs in ok_sections
    ]
    try:
        from autodub.chunks import chunk_offsets  # noqa: PLC0415

        offsets = chunk_offsets(metas)
    except Exception:  # noqa: BLE001
        offsets = {sec.index: sec.start for sec, _ in ok_sections}
        coordinator["degraded"].append("chunk_offsets unavailable; planned starts used for stacking")
    videos = [o["video"] for _, o in ok_sections if o.get("video")]
    if videos and not dub_flags.get("audio_only"):
        try:
            merged["video"] = concat_sections(
                [Path(v) for v in videos], out_dir / f"{video.stem}.dubbed.mp4"
            )
        except Exception as exc:  # noqa: BLE001
            coordinator["errors"].append(f"video concat failed: {exc}")
            merged["video"] = {"output": "", "method": "failed", "reason": str(exc)[:300]}
    wav_parts = [
        (offsets.get(s.index, s.start), Path(o["mixed_wav"]))
        for s, o in ok_sections if o.get("mixed_wav")
    ]
    if wav_parts:
        merged["mixed_wav"] = merge_section_audio(
            wav_parts, out_dir / f"{video.stem}.dubbed.wav", duration_s=prep["duration"]
        )
    srt_parts = [
        (offsets.get(s.index, s.start), Path(o["dubbed_srt"]))
        for s, o in ok_sections if o.get("dubbed_srt")
    ]
    if srt_parts:
        try:
            from autodub.chunks import _merge_srts  # noqa: PLC0415

            dst = out_dir / f"{video.stem}.dubbed.srt"
            _merge_srts(srt_parts, dst)
            merged["dubbed_srt"] = {"output": str(dst)}
        except Exception as exc:  # noqa: BLE001
            merged["dubbed_srt"] = {"output": "", "method": "skipped", "reason": str(exc)[:200]}
    # Advisory join check — same report the production chunk-merge writes.
    try:
        from autodub.chunks import check_joins  # noqa: PLC0415

        merged_wav = Path(merged["mixed_wav"]["output"]) if merged.get("mixed_wav", {}).get("output") else None
        merged_video = Path(merged["video"]["output"]) if merged.get("video", {}).get("output") else None
        if merged_wav is not None:
            report = check_joins(out_dir, metas, offsets, merged_wav, merged_video)
            merged["joins_report"] = str(report)
    except Exception as exc:  # noqa: BLE001 — advice only, never fails the run
        coordinator["degraded"].append(f"join check skipped: {exc}")
    coordinator["merged"] = merged

    coordinator["snapshot"]["readonly_intact"] = snapshot_intact(snap_path, snap_sha)
    coordinator["budget"] = budget.to_dict()
    if coordinator["status"] == "running":
        produced = len([o for _, o in ok_sections if o.get("video") or o.get("mixed_wav") or o.get("dubbed_audio")])
        if outcome["status"] != "ok":
            coordinator["status"] = outcome["status"]
        elif produced == 0:
            coordinator["status"] = "no_outputs"
        elif produced < len(sections):
            coordinator["status"] = "partial"
        else:
            coordinator["status"] = "ok"
    flush()
    log_fn(f"[mi] done — status={coordinator['status']} coordinator={coord_path}")
    return coordinator


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Multi-instance single-GPU dub runner (ISSUE-36 port). "
        "Anything after `--` is passed verbatim to each `autodub dub` subprocess.",
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("./outputs/multi_instance"))
    parser.add_argument("--instances", default="3", help="count, or 'auto' (free-VRAM sized once)")
    parser.add_argument("--stagger-s", type=float, default=DEFAULT_STAGGER_S)
    parser.add_argument("--ready-timeout-s", type=float, default=DEFAULT_READY_TIMEOUT_S)
    parser.add_argument(
        "--wait-for-previous-ready",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="launch instance i+1 only after instance i reached synthesis",
    )
    parser.add_argument("--on-timeout", choices=["abort", "continue"], default="abort")
    parser.add_argument("--min-gap-s", type=float, default=DEFAULT_MIN_GAP_S)
    parser.add_argument("--line-overhead-s", type=float, default=DEFAULT_LINE_OVERHEAD_S)
    parser.add_argument("--per-instance-vram-mb", type=float, default=DEFAULT_PER_INSTANCE_VRAM_MB)
    parser.add_argument("--vram-budget-frac", type=float, default=DEFAULT_VRAM_BUDGET_FRAC)
    parser.add_argument("--max-instances", type=int, default=DEFAULT_MAX_INSTANCES)
    parser.add_argument("--mps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--audio-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--segments-json",
        type=Path,
        default=None,
        help="reuse an existing stage2/segments.json instead of re-running the shared prepare pass",
    )
    parser.add_argument("--source-lang", default=None)
    parser.add_argument("--target-lang", default=None)
    parser.add_argument("--tts", default=None)
    parser.add_argument("--translator", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--subtitle", type=Path, default=None)
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--speaker-overrides", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return args, extra


def main(argv: Sequence[str] | None = None) -> int:
    args, extra = _parse_args(argv)
    dub_flags = {
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "tts": args.tts,
        "translator": args.translator,
        "device": args.device,
        "audio_only": args.audio_only,
        "subtitle_path": args.subtitle,
        "glossary_path": args.glossary,
        "speaker_overrides": args.speaker_overrides,
        "verbose": args.verbose,
    }
    dub_flags = {k: v for k, v in dub_flags.items() if v not in (None, "")}
    state = run(
        args.video,
        args.output,
        instances=args.instances,
        stagger_s=args.stagger_s,
        ready_timeout_s=args.ready_timeout_s,
        wait_for_previous_ready=args.wait_for_previous_ready,
        on_timeout=args.on_timeout,
        min_gap_s=args.min_gap_s,
        line_overhead_s=args.line_overhead_s,
        per_instance_vram_mb=args.per_instance_vram_mb,
        vram_budget_frac=args.vram_budget_frac,
        max_instances=args.max_instances,
        use_mps=args.mps,
        resume=args.resume,
        segments_json=args.segments_json,
        dub_flags=dub_flags,
        extra_args=extra,
    )
    return 0 if state.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
