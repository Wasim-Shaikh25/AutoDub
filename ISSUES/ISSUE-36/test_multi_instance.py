"""Offline self-test for ISSUE-36's ``multi_instance_runner`` — CPU-only, no GPU,
no models, no real subprocesses (same `_StubAdapter`-style pattern as
``ISSUES/ISSUE-104/tests_104.py``: deterministic stubs injected into the real
code paths).

Run from the repo root:

    python ISSUES/ISSUE-36/test_multi_instance.py

Exits non-zero on any failure. The runner module is imported from this folder;
no ``autodub`` import is needed for anything exercised here (all autodub API
use inside the runner is lazy and these tests never reach it).
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
for _p in (str(_HERE), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from autodub import multi_instance as mi  # ported module
except ImportError:
    import multi_instance_runner as mi  # noqa: E402  staged copy fallback


# ---------------------------------------------------------------------------
# Stubs (same idea as tests_104's _StubAdapter: deterministic, records calls)
# ---------------------------------------------------------------------------


class _FakeClock:
    """Monotonic clock advanced by the injected ``sleep``."""

    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += max(0.0, s)


class _StubProc:
    """Stands in for subprocess.Popen: scripted readiness and exit.

    ``become_ready_after_s``: wall seconds (on the fake clock) after launch at
    which ``ready_probe`` reports ready. ``exit_after_s``: when the process
    exits (None = exits only when terminated). ``rc``: exit code to report.
    """

    _spawned: list["_StubProc"] = []

    def __init__(
        self,
        cmd,
        env,
        log_path,
        *,
        clock: _FakeClock,
        ready_after_s: float = 30.0,
        exit_after_s: float | None = 60.0,
        rc: int = 0,
    ) -> None:
        self.cmd = list(cmd)
        self.env = dict(env)
        self.log_path = Path(log_path)
        self._clock = clock
        self._launch_t = clock.now()
        self._ready_after_s = ready_after_s
        self._exit_after_s = exit_after_s
        self._rc = rc
        self._terminated = False
        self.pid = 10_000 + len(_StubProc._spawned)
        _StubProc._spawned.append(self)

    @property
    def ready(self) -> bool:
        return self._ready_after_s is not None and (self._clock.now() - self._launch_t) >= self._ready_after_s

    def poll(self):
        if self._terminated:
            return self._rc
        if self._exit_after_s is not None and (self._clock.now() - self._launch_t) >= self._exit_after_s:
            return self._rc
        return None

    @property
    def returncode(self):
        return self.poll()

    def wait(self, timeout=None):
        return self.poll()

    def terminate(self):
        self._terminated = True

    def kill(self):
        self._terminated = True


def _stub_ready_probe(out_dir: Path, log_path: Path):
    """Ready iff the owning stub proc says so (found via the log path order)."""
    idx = int(Path(log_path).stem.lstrip("i"))
    for proc in _StubProc._spawned:
        if proc.log_path.stem == f"i{idx}" and proc.ready:
            return True, "stub_ready"
    return False, ""


def _stub_spawn_factory(clock: _FakeClock, script: dict[int, dict]):
    def spawn(cmd, env, log_path):
        idx = int(Path(log_path).stem.lstrip("i"))
        conf = script.get(idx, {})
        return _StubProc(cmd, env, log_path, clock=clock, **conf)

    return spawn


def _plans(n: int, tmp: Path) -> list[mi.InstancePlan]:
    plans = []
    for i in range(n):
        inst = tmp / "instances" / f"i{i}"
        inst.mkdir(parents=True, exist_ok=True)
        plans.append(
            mi.InstancePlan(
                index=i,
                section=mi.Section(index=i, start=i * 10.0, end=(i + 1) * 10.0, workload_s=5.0),
                cmd=["autodub", "dub", f"sec_{i:03d}.mp4"],
                env={"HF_HOME": str(tmp / "hf")},
                out_dir=inst,
                log_path=tmp / "instances" / f"i{i}.log",
                slice_path=inst / f"sec_{i:03d}.mp4",
            )
        )
    return plans


def _no_budget() -> mi.BudgetGuard:
    return mi.BudgetGuard(hourly_usd=0.0, budget_usd=0.0)


# ---------------------------------------------------------------------------
# plan_sections
# ---------------------------------------------------------------------------


def test_sections_balanced_by_workload() -> None:
    # 40 one-second lines, 2s gaps — 4 sections should get ~equal workloads.
    spans = [(i * 3.0, i * 3.0 + 1.0, f"l{i}") for i in range(40)]
    out = mi.plan_sections(spans, 120.0, 4)
    assert len(out) == 4
    loads = [s.workload_s for s in out]
    assert max(loads) - min(loads) < 2.0, loads  # balanced, not skewed
    # contiguous, covers the timeline, never cuts inside a line
    assert out[0].start == 0.0 and out[-1].end == 120.0
    for prev, nxt in zip(out, out[1:]):
        assert prev.end == nxt.start
        lo, hi = prev.line_ids[-1], nxt.line_ids[0]
        li = spans.index(next(s for s in spans if s[2] == lo))
        gap_mid = (spans[li][1] + spans[li + 1][0]) / 2.0
        assert abs(prev.end - gap_mid) < 1e-6, (prev.end, gap_mid)
    assert sum(len(s.line_ids) for s in out) == 40


def test_sections_degenerate_inputs() -> None:
    # no spans at all -> single full-duration section
    out = mi.plan_sections([], 60.0, 4)
    assert len(out) == 1 and out[0].start == 0.0 and out[0].end == 60.0
    # fewer gaps than requested cuts -> fewer sections, never cuts a line
    tight = [(float(i), float(i) + 0.95, f"t{i}") for i in range(30)]  # 0.05s gaps < min_gap
    out = mi.plan_sections(tight, 40.0, 4, min_gap_s=0.30)
    assert len(out) == 1 and out[0].line_ids == [f"t{i}" for i in range(30)]
    # more instances than lines -> one line per section, no empty sections
    out = mi.plan_sections([(1.0, 2.0, "a"), (5.0, 6.0, "b")], 10.0, 5)
    assert len(out) == 2 and [len(s.line_ids) for s in out] == [1, 1]


def test_sections_never_cuts_a_line() -> None:
    spans = [(10.0, 20.0, "a"), (22.0, 25.0, "b"), (40.0, 55.0, "c"), (56.0, 57.0, "d")]
    out = mi.plan_sections(spans, 60.0, 2)
    assert len(out) == 2
    # The single cut sits at a gap midpoint; every line lies strictly inside a section.
    cut = out[0].end
    for a, b, _lid in spans:
        assert not (a < cut < b), f"cut {cut} slices line ({a},{b})"
    # 'c' is heavy (15s); DP must put the cut so the max workload is minimized:
    # sections {a,b} (=1.35+... wait: (10 +3.35 + 15.35) vs (15.35+1.35)) -> {a,b}|{c,d}
    assert out[0].line_ids == ["a", "b"] and out[1].line_ids == ["c", "d"]


def test_sections_workload_model() -> None:
    spans = [(0.0, 4.0, "x")]
    out = mi.plan_sections(spans, 10.0, 1)
    assert out[0].workload_s == 4.0 + mi.DEFAULT_LINE_OVERHEAD_S


# ---------------------------------------------------------------------------
# frozen snapshot
# ---------------------------------------------------------------------------


def test_freeze_snapshot_readonly_and_integrity() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "frozen_snapshot.json"
        sha = mi.freeze_snapshot(path, {"schema": mi.SNAPSHOT_SCHEMA, "speakers": {"s0": "r.wav"}})
        assert path.exists()
        mode = stat.S_IMODE(path.stat().st_mode)
        assert not (mode & stat.S_IWUSR), oct(mode)  # owner-write bit cleared
        assert not (mode & (stat.S_IWGRP | stat.S_IWOTH))
        assert mi.snapshot_intact(path, sha) is True
        # tamper -> integrity fails
        path.chmod(0o644)
        path.write_text(json.dumps({"schema": mi.SNAPSHOT_SCHEMA, "speakers": {}}), encoding="utf-8")
        assert mi.snapshot_intact(path, sha) is False


def test_snapshot_payload_contents() -> None:
    with tempfile.TemporaryDirectory() as td:
        prep = Path(td) / "_prepare"
        (prep / "stage4").mkdir(parents=True)
        (prep / "voice_bank.json").write_text(json.dumps({"refs": {"SPEAKER_00": "ref.wav"}}))
        (prep / "stage4" / "translated.json").write_text(json.dumps([{"id": "l0", "text": "hi"}]))
        secs = [mi.Section(index=0, start=0.0, end=10.0, workload_s=3.0, line_ids=["l0"])]
        snap = mi.build_snapshot_payload(
            video=Path(td) / "v.mp4",
            duration_s=10.0,
            prepared={"translated": True},
            sections=secs,
            prep_dir=prep,
        )
        assert snap["schema"] == mi.SNAPSHOT_SCHEMA
        assert snap["speakers"] == {"SPEAKER_00": "ref.wav"}
        assert snap["shared_translation"]["present"] is True
        assert snap["shared_translation"]["lines"][0]["text"] == "hi"
        assert snap["sections"][0]["workload_s"] == 3.0


# ---------------------------------------------------------------------------
# guards: budget, VRAM, instance count, MPS-free probing
# ---------------------------------------------------------------------------


def test_budget_guard_cap_and_exhaustion() -> None:
    clock = _FakeClock()
    # $0.80 @ $0.22/hr -> cap = 0.80/0.22*3600 = 13090.9s, reserve 300
    g = mi.BudgetGuard(hourly_usd=0.22, budget_usd=0.80, reserve_s=300.0, now=clock.now)
    assert 13000 < g.cap_seconds < 13200
    assert g.enabled and not g.exhausted()
    clock.sleep(g.cap_seconds - 301)
    assert not g.exhausted()
    clock.sleep(5)
    assert g.exhausted()  # inside the packaging reserve
    # disabled mode: budget <= 0 means never exhausted
    off = mi.BudgetGuard(hourly_usd=0.22, budget_usd=0.0, now=clock.now)
    assert not off.enabled and off.cap_seconds == float("inf") and not off.exhausted()
    # env parsing tolerates junk
    g2 = mi.BudgetGuard.from_env({"HOURLY_USD": "bogus", "BUDGET_USD": "0.50"})
    assert g2.budget_usd == 0.50 and g2.hourly_usd == 0.22


def test_vram_headroom_gate() -> None:
    probe = {"total_mb": 24_000.0, "used_mb": 15_000.0, "free_mb": 9_000.0, "util_pct": 40.0}
    ok, _ = mi.vram_headroom_ok(probe, per_instance_mb=2048.0, budget_frac=0.80)
    assert ok  # 17 GB < 19.2 GB cap
    ok, why = mi.vram_headroom_ok(probe, per_instance_mb=6000.0, budget_frac=0.80)
    assert not ok and "projected" in why
    # no nvidia-smi (CPU box) -> abstain, don't block
    ok, why = mi.vram_headroom_ok(None)
    assert ok and "no gpu probe" in why


def test_choose_instance_count() -> None:
    probe = {"total_mb": 48_000.0, "used_mb": 10_000.0, "free_mb": 35_744.0, "util_pct": 5.0}
    assert mi.choose_instance_count("3", probe=probe) == 3
    assert mi.choose_instance_count("auto", probe=probe, per_instance_mb=2048.0) == 8  # capped
    assert mi.choose_instance_count("auto", probe=probe, per_instance_mb=2048.0, max_instances=3) == 3
    assert mi.choose_instance_count("auto", probe=None) == 1  # no GPU visible -> serial


# ---------------------------------------------------------------------------
# ready probe (file markers)
# ---------------------------------------------------------------------------


def test_ready_probe_markers() -> None:
    with tempfile.TemporaryDirectory() as td:
        inst = Path(td) / "i0"
        log = Path(td) / "i0.log"
        inst.mkdir()
        ok, _ = mi.default_ready_probe(inst, log)
        assert not ok
        work = inst / ".work_sec_000__abc"
        work.mkdir()
        (work / "checkpoint.json").write_text(json.dumps({"completed_stages": [1, 2, 3]}))
        ok, _ = mi.default_ready_probe(inst, log)
        assert not ok
        (work / "checkpoint.json").write_text(json.dumps({"completed_stages": [1, 2, 3, 4]}))
        ok, marker = mi.default_ready_probe(inst, log)
        assert ok and "checkpoint" in marker
    with tempfile.TemporaryDirectory() as td:
        inst = Path(td) / "i0"
        log = Path(td) / "i0.log"
        (inst / ".work_x" / "stage5").mkdir(parents=True)
        ok, marker = mi.default_ready_probe(inst, log)
        assert ok and marker == "stage5 dir"
    with tempfile.TemporaryDirectory() as td:
        inst = Path(td) / "i0"
        inst.mkdir()
        log = Path(td) / "i0.log"
        log.write_text("...\nStage 5/6 synthesize_sync\n", encoding="utf-8")
        ok, marker = mi.default_ready_probe(inst, log)
        assert ok and "log" in marker


# ---------------------------------------------------------------------------
# staggered launch loop (stub processes, fake clock)
# ---------------------------------------------------------------------------


def test_staggered_launch_order_and_gating() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    script = {0: {"ready_after_s": 30.0, "exit_after_s": 200.0},
              1: {"ready_after_s": 30.0, "exit_after_s": 200.0},
              2: {"ready_after_s": 30.0, "exit_after_s": 200.0}}
    spawn = _stub_spawn_factory(clock, script)
    with tempfile.TemporaryDirectory() as td:
        plans = _plans(3, Path(td))
        outcome = mi.run_instances(
            plans,
            stagger_s=20.0,
            ready_timeout_s=480.0,
            wait_for_previous_ready=True,
            spawn=spawn,
            now=clock.now,
            sleep=clock.sleep,
            ready_probe=_stub_ready_probe,
            probe_gpu=lambda: None,
            budget=_no_budget(),
            log_fn=lambda *_: None,
        )
    assert outcome["status"] == "ok", outcome
    launches = [p._launch_t for p in _StubProc._spawned]
    # instance 1 launches only after instance 0 was ready at t=30 (>= stagger 20)
    assert launches[1] >= launches[0] + 30.0, launches
    assert launches[2] >= launches[1] + 30.0, launches
    recs = {r["index"]: r for r in outcome["instances"]}
    assert recs[0]["rc"] == 0 and recs[0]["ready_marker"] == "stub_ready"


def test_ready_timeout_aborts_remaining() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    script = {0: {"ready_after_s": None, "exit_after_s": None, "rc": 0}}  # never ready, never exits
    spawn = _stub_spawn_factory(clock, script)
    with tempfile.TemporaryDirectory() as td:
        plans = _plans(3, Path(td))
        outcome = mi.run_instances(
            plans,
            stagger_s=20.0,
            ready_timeout_s=120.0,
            wait_for_previous_ready=True,
            on_timeout="abort",
            spawn=spawn,
            now=clock.now,
            sleep=clock.sleep,
            ready_probe=_stub_ready_probe,
            probe_gpu=lambda: None,
            budget=_no_budget(),
            log_fn=lambda *_: None,
        )
    assert outcome["status"] == "aborted_ready_timeout"
    assert len(_StubProc._spawned) == 1  # instance 1 never launched
    assert _StubProc._spawned[0]._terminated


def test_instance_died_before_ready_aborts() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    script = {0: {"ready_after_s": None, "exit_after_s": 30.0, "rc": 1}}  # crashes
    spawn = _stub_spawn_factory(clock, script)
    with tempfile.TemporaryDirectory() as td:
        outcome = mi.run_instances(
            _plans(2, Path(td)),
            stagger_s=20.0, ready_timeout_s=480.0, spawn=spawn,
            now=clock.now, sleep=clock.sleep, ready_probe=_stub_ready_probe,
            probe_gpu=lambda: None, budget=_no_budget(), log_fn=lambda *_: None,
        )
    assert outcome["status"] == "aborted_instance_died"
    assert len(_StubProc._spawned) == 1


def test_clean_exit_before_probe_is_not_an_abort() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    script = {0: {"ready_after_s": None, "exit_after_s": 10.0, "rc": 0},
              1: {"ready_after_s": 5.0, "exit_after_s": 20.0}}
    spawn = _stub_spawn_factory(clock, script)
    with tempfile.TemporaryDirectory() as td:
        outcome = mi.run_instances(
            _plans(2, Path(td)),
            stagger_s=20.0, ready_timeout_s=480.0, spawn=spawn,
            now=clock.now, sleep=clock.sleep, ready_probe=_stub_ready_probe,
            probe_gpu=lambda: None, budget=_no_budget(), log_fn=lambda *_: None,
        )
    assert outcome["status"] == "ok"
    rec = outcome["instances"][0]
    assert rec["rc"] == 0 and rec["ready_marker"] == "exited_clean"


def test_vram_gate_blocks_launch() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    spawn = _stub_spawn_factory(clock, {})
    probe = {"total_mb": 10_000.0, "used_mb": 8_500.0, "free_mb": 1_500.0, "util_pct": 90.0}
    with tempfile.TemporaryDirectory() as td:
        outcome = mi.run_instances(
            _plans(2, Path(td)),
            stagger_s=1.0, ready_timeout_s=10.0, wait_for_previous_ready=False,
            spawn=spawn, now=clock.now, sleep=clock.sleep,
            ready_probe=lambda *_: (True, "x"), probe_gpu=lambda: probe,
            per_instance_vram_mb=2048.0, vram_budget_frac=0.80,
            budget=_no_budget(), log_fn=lambda *_: None,
        )
    assert outcome["status"] == "aborted_vram"
    assert len(_StubProc._spawned) == 0


def test_budget_cap_aborts_while_running() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    script = {0: {"ready_after_s": 5.0, "exit_after_s": None, "rc": 0}}  # runs forever
    spawn = _stub_spawn_factory(clock, script)
    budget = mi.BudgetGuard(hourly_usd=1.0, budget_usd=1.0, reserve_s=0.0, now=clock.now)
    # cap = 3600s; the wait loop sleeps 1s at a time — we can't advance that far,
    # so pre-age the guard past the cap.
    clock.sleep(3601)
    with tempfile.TemporaryDirectory() as td:
        outcome = mi.run_instances(
            _plans(1, Path(td)),
            stagger_s=0.0, ready_timeout_s=100.0, spawn=spawn,
            now=clock.now, sleep=clock.sleep, ready_probe=_stub_ready_probe,
            probe_gpu=lambda: None, budget=budget, log_fn=lambda *_: None,
        )
    assert outcome["status"] == "aborted_budget"
    assert len(_StubProc._spawned) == 0


def test_resume_skips_finished_instances() -> None:
    clock = _FakeClock()
    _StubProc._spawned.clear()
    spawn = _stub_spawn_factory(clock, {})
    with tempfile.TemporaryDirectory() as td:
        plans = _plans(2, Path(td))
        (plans[0].out_dir / "sec_000.dubbed.mp4").write_bytes(b"x")
        plans[0].skip = True
        plans[0].skip_reason = "dubbed output already present (--resume)"
        outcome = mi.run_instances(
            plans, stagger_s=0.0, ready_timeout_s=10.0,
            wait_for_previous_ready=False, spawn=spawn,
            now=clock.now, sleep=clock.sleep,
            ready_probe=lambda *_: (True, "x"), probe_gpu=lambda: None,
            budget=_no_budget(), log_fn=lambda *_: None,
        )
    assert outcome["status"] == "ok"
    assert outcome["instances"][0]["resumed"] is True
    assert outcome["instances"][0]["outputs"]["video"].endswith("sec_000.dubbed.mp4")
    assert len(_StubProc._spawned) == 1  # only instance 1 launched


# ---------------------------------------------------------------------------
# misc pure pieces: dubbed_spans, concat listing, instance command
# ---------------------------------------------------------------------------


def test_dubbed_spans_filters_ambient() -> None:
    rows = [
        {"id": "a", "start": 0.0, "end": 1.0, "layer": "foreground"},
        {"id": "b", "start": 2.0, "end": 3.0, "layer": "ambient_bed"},
        {"id": "c", "start": 4.0, "end": 5.0, "layer": "background_speech"},
        {"id": "d", "start": 8.0, "end": 6.0},  # invalid: end<start dropped
        {"start": 9.0, "end": 9.5},  # no id -> synthesized
    ]
    spans = mi.dubbed_spans(rows)
    assert [s[2] for s in spans] == ["a", "c", "line_2"]


def test_concat_listing_content() -> None:
    with tempfile.TemporaryDirectory() as td:
        listing = mi.write_concat_listing(
            [Path(td) / "a.mp4", Path(td) / "b.mp4"], Path(td) / "list.txt"
        )
        text = listing.read_text()
        assert text.count("file '") == 2 and "a.mp4" in text and "b.mp4" in text


def test_instance_cmd_shape() -> None:
    cmd = mi.build_instance_cmd(
        slice_path=Path("/out/instances/i0/sec_000.mp4"),
        inst_out=Path("/out/instances/i0"),
        voice_bank=Path("/out/voice_bank"),
        resume=True,
        dub_flags={"source_lang": "ko", "target_lang": "en", "tts": "chatterbox-turbo"},
        extra_args=["--max-stretch-pct", "5"],
    )
    joined = " ".join(cmd)
    assert "dub" in cmd and cmd[cmd.index("dub") + 1].endswith("sec_000.mp4")
    assert cmd[cmd.index("--voice-bank") + 1] == str(Path("/out/voice_bank"))
    assert "--resume" in cmd and "--no-resume" not in cmd
    assert cmd[cmd.index("--tts-workers") + 1] == "1"
    assert cmd[cmd.index("--tts") + 1] == "chatterbox-turbo"
    assert joined.endswith("--max-stretch-pct 5")
    # --voice-bank omitted when empty
    cmd2 = mi.build_instance_cmd(
        slice_path=Path("/s.mp4"), inst_out=Path("/o"), voice_bank=Path(""),
        resume=False, dub_flags={}, extra_args=[],
    )
    assert "--voice-bank" not in cmd2 and "--no-resume" in cmd2


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------


def _all_tests() -> list[tuple[str, object]]:
    return [(name, fn) for name, fn in sorted(globals().items())
            if name.startswith("test_") and callable(fn)]


def main() -> int:
    tests = _all_tests()
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001 — report every failure, keep going
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
