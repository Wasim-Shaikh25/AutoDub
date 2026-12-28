"""GPU/VRAM profiler and RAM/VRAM-aware worker sizing.

Stage 5 (Chatterbox TTS) copies models across a pool of
workers sized from the single active GPU's free VRAM and from the container's
effective RAM limit. CPU-only hosts fall back to one worker. All workers stay
on that one CUDA device so cloned voices stay consistent.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from autodub.vram import (
    CHATTERBOX_24GB_AUTO_CAP,
    CHATTERBOX_TURBO_HEADROOM_GB,
    CHATTERBOX_TURBO_MAX_WORKERS,
    CHATTERBOX_TURBO_VRAM_PER_WORKER_GB,
)

logger = logging.getLogger(__name__)

# Chatterbox workers swap models instead of holding Turbo and a fallback together.
# Budget 6.5 GiB per worker so a 24 GB card does not spawn an OOM cascade.
TTS_VRAM_PER_WORKER_GB = 6.5
TTS_HEADROOM_GB = 3.5
TTS_MAX_WORKERS = 16

# IndexTTS2 is heavier than Chatterbox; keep a larger per-copy budget.
INDEXTTS_VRAM_PER_WORKER_GB = 6.0
INDEXTTS_HEADROOM_GB = 3.5
INDEXTTS_MAX_WORKERS = 12

# Local 4-bit 7B/8B instruct model + KV cache. Cards below this floor skip the LLM.
LOCAL_LLM_MIN_TOTAL_GIB = 10.0
LOCAL_LLM_MIN_FREE_GIB = 7.5
LOCAL_LLM_FOOTPRINT_GIB = 6.5

# Host RSS per spawned Stage 5 worker. The trailer run peaked at 50.5 GiB with 3
# workers on a 57.7 GiB container, so most of that peak is parent + page cache.
TTS_RAM_PER_WORKER_GB = 6.0
INDEXTTS_RAM_PER_WORKER_GB = 6.5
# 3 workers peaked at 50.5 GiB, so the base is about 32.5 GiB. Reserve 34 GB
# so that same 57.7 GiB pod, and a 50 GB cgroup, both plan at most 3 workers.
TTS_RAM_BASE_RESERVE_GB = 34.0
TTS_RAM_AVAILABLE_RESERVE_GB = 6.0
# cgroup v1 reports this (or similar) when no limit is set.
_CGROUP_UNLIMITED_SENTINEL = 1 << 60


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    used_bytes: int = 0

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024**3)

    @property
    def free_gb(self) -> float:
        return self.free_bytes / (1024**3)

    @property
    def used_gb(self) -> float:
        return self.used_bytes / (1024**3)

    def budget_gb(self) -> float:
        """VRAM we can plan against: prefer currently free memory, never above total."""
        if self.free_bytes > 0:
            return min(self.total_gb, max(self.free_gb, 0.0) + 0.25)
        return self.total_gb

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "total_gb": round(self.total_gb, 2),
            "free_gb": round(self.free_gb, 2),
            "used_gb": round(self.used_gb, 2),
        }


@dataclass
class WorkerPlan:
    computed: int
    clamped: int
    cpu_count: int = 1
    pending: int | None = None
    backend: str = "chatterbox"
    gpu: dict = field(default_factory=dict)
    per_worker_gb: float = TTS_VRAM_PER_WORKER_GB
    reserve_gb: float = TTS_HEADROOM_GB
    vram_workers: int = 1
    ram_workers: int = 1
    ram_limit_gb: float = 0.0
    ram_available_gb: float | None = None
    ram_per_worker_gb: float = TTS_RAM_PER_WORKER_GB
    ram_reserve_gb: float = TTS_RAM_BASE_RESERVE_GB

    def to_dict(self) -> dict:
        return {
            "computed": self.computed,
            "clamped": self.clamped,
            "cpu_count": self.cpu_count,
            "pending": self.pending,
            "backend": self.backend,
            "gpu": dict(self.gpu),
            "per_worker_gb": self.per_worker_gb,
            "reserve_gb": self.reserve_gb,
            "vram_workers": self.vram_workers,
            "ram_workers": self.ram_workers,
            "ram_limit_gb": self.ram_limit_gb,
            "ram_available_gb": self.ram_available_gb,
            "ram_per_worker_gb": self.ram_per_worker_gb,
            "ram_reserve_gb": self.ram_reserve_gb,
        }


def probe_gpus() -> list[GpuInfo]:
    """Return every CUDA device, or an empty list on CPU / missing torch."""
    try:
        import torch
    except Exception:
        return []
    try:
        if not torch.cuda.is_available():
            return []
        gpus: list[GpuInfo] = []
        for index in range(int(torch.cuda.device_count())):
            props = torch.cuda.get_device_properties(index)
            total = int(getattr(props, "total_memory", 0) or 0)
            free = total
            used = 0
            try:
                free_b, total_b = torch.cuda.mem_get_info(index)
                free = int(free_b)
                total = int(total_b) or total
                used = max(0, total - free)
            except Exception:
                try:
                    used = int(torch.cuda.memory_allocated(index))
                    free = max(0, total - used)
                except Exception:
                    free = total
                    used = 0
            gpus.append(
                GpuInfo(
                    index=index,
                    name=str(getattr(props, "name", f"cuda:{index}")),
                    total_bytes=total,
                    free_bytes=free,
                    used_bytes=used,
                )
            )
        return gpus
    except Exception as exc:
        logger.info("GPU probe failed (%s); treating host as CPU", exc)
        return []


def primary_gpu(gpus: Sequence[GpuInfo] | None = None) -> GpuInfo | None:
    """The single GPU AutoDub runs on: cuda:0, or the first visible device."""
    devices = list(gpus) if gpus is not None else probe_gpus()
    if not devices:
        return None
    return devices[0]


def fake_gpu(total_gb: float, *, index: int = 0, name: str = "fake", free_gb: float | None = None) -> GpuInfo:
    """Test helper: a GPU with a known VRAM size."""
    total = int(float(total_gb) * (1024**3))
    free = int(float(total_gb if free_gb is None else free_gb) * (1024**3))
    return GpuInfo(index=index, name=name, total_bytes=total, free_bytes=free, used_bytes=max(0, total - free))


def workers_for_vram(
    total_gb: float,
    *,
    per_worker_gb: float,
    headroom_gb: float,
    max_workers: int,
    min_workers: int = 1,
) -> int:
    """How many model copies fit in `total_gb` after reserving headroom."""
    if total_gb <= 0 or per_worker_gb <= 0:
        return max(1, min_workers)
    usable = max(0.0, float(total_gb) - float(headroom_gb))
    fitted = int(usable // float(per_worker_gb))
    if fitted < 1:
        fitted = 1
    return max(min_workers, min(int(max_workers), fitted))


def tts_budget_for_backend(backend: str) -> tuple[float, float, int]:
    name = (backend or "chatterbox").strip().lower().replace("_", "-")
    if name == "indextts2":
        return INDEXTTS_VRAM_PER_WORKER_GB, INDEXTTS_HEADROOM_GB, INDEXTTS_MAX_WORKERS
    if name in {"chatterbox-turbo", "chatterboxturbo", "turbo"}:
        return (
            CHATTERBOX_TURBO_VRAM_PER_WORKER_GB,
            CHATTERBOX_TURBO_HEADROOM_GB,
            CHATTERBOX_TURBO_MAX_WORKERS,
        )
    return TTS_VRAM_PER_WORKER_GB, TTS_HEADROOM_GB, TTS_MAX_WORKERS


def tts_ram_per_worker_gb(backend: str) -> float:
    name = (backend or "chatterbox").strip().lower().replace("_", "-")
    if name == "indextts2":
        return INDEXTTS_RAM_PER_WORKER_GB
    return TTS_RAM_PER_WORKER_GB


def _bytes_to_gb(value: int | float | None) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number / (1024**3)


def _read_int_file(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text or text.lower() == "max":
        return None
    try:
        value = int(text.split()[0])
    except ValueError:
        return None
    return value if value > 0 else None


def host_ram_bytes() -> int | None:
    """Physical host RAM from sysconf, falling back to /proc/meminfo."""
    try:
        page = int(os.sysconf("SC_PAGE_SIZE"))
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page > 0 and pages > 0:
            return page * pages
    except (AttributeError, OSError, ValueError):
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                return int(parts[1]) * 1024
    except (OSError, IndexError, ValueError):
        return None
    return None


def host_available_ram_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        return None
    return None


def _cgroup_search_roots(cgroup_root: Path | None = None, proc_cgroup: Path | None = None) -> list[Path]:
    roots: list[Path] = []
    base = Path(cgroup_root) if cgroup_root is not None else Path("/sys/fs/cgroup")
    roots.append(base)
    proc_path = Path(proc_cgroup) if proc_cgroup is not None else Path("/proc/self/cgroup")
    try:
        lines = proc_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        parts = line.split(":")
        if len(parts) < 3:
            continue
        controllers, rel = parts[1], parts[2]
        rel = rel.lstrip("/")
        if controllers == "":
            roots.append(base / rel if rel else base)
        elif "memory" in controllers.split(","):
            roots.append(base / "memory" / rel if rel else base / "memory")
            roots.append(base / rel if rel else base)
    # Preserve order while dropping duplicates.
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def cgroup_ram_limit_bytes(
    host_bytes: int | None = None,
    *,
    cgroup_root: Path | None = None,
    proc_cgroup: Path | None = None,
) -> int | None:
    """Smallest valid cgroup memory limit, ignoring unlimited sentinels above host RAM."""
    host = host_bytes if host_bytes is not None else host_ram_bytes()
    found: list[int] = []
    for root in _cgroup_search_roots(cgroup_root, proc_cgroup):
        for name in ("memory.max", "memory.limit_in_bytes"):
            value = _read_int_file(root / name)
            if value is None:
                continue
            if value >= _CGROUP_UNLIMITED_SENTINEL:
                continue
            if host is not None and host > 0 and value > host:
                continue
            found.append(value)
    return min(found) if found else None


def cgroup_available_ram_bytes(
    *,
    cgroup_root: Path | None = None,
    proc_cgroup: Path | None = None,
    host_bytes: int | None = None,
) -> int | None:
    host = host_bytes if host_bytes is not None else host_ram_bytes()
    available: list[int] = []
    for root in _cgroup_search_roots(cgroup_root, proc_cgroup):
        limit = None
        current = None
        for limit_name, current_name in (
            ("memory.max", "memory.current"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            limit_val = _read_int_file(root / limit_name)
            current_val = _read_int_file(root / current_name)
            if limit_val is None or current_val is None:
                continue
            if limit_val >= _CGROUP_UNLIMITED_SENTINEL:
                continue
            if host is not None and host > 0 and limit_val > host:
                continue
            limit, current = limit_val, current_val
            break
        if limit is None or current is None:
            continue
        available.append(max(0, limit - current))
    return min(available) if available else None


def effective_ram_limit_bytes(
    *,
    host_bytes: int | None = None,
    cgroup_bytes: int | None = None,
    cgroup_root: Path | None = None,
    proc_cgroup: Path | None = None,
) -> int | None:
    """Minimum of host RAM and any valid cgroup limit."""
    host = host_ram_bytes() if host_bytes is None else host_bytes
    cgroup = (
        cgroup_ram_limit_bytes(host, cgroup_root=cgroup_root, proc_cgroup=proc_cgroup)
        if cgroup_bytes is None
        else cgroup_bytes
    )
    values = [int(v) for v in (host, cgroup) if v is not None and int(v) > 0]
    return min(values) if values else None


def effective_available_ram_bytes(
    *,
    host_available: int | None = None,
    cgroup_available: int | None = None,
    cgroup_root: Path | None = None,
    proc_cgroup: Path | None = None,
) -> int | None:
    host = host_available_ram_bytes() if host_available is None else host_available
    cgroup = (
        cgroup_available_ram_bytes(cgroup_root=cgroup_root, proc_cgroup=proc_cgroup)
        if cgroup_available is None
        else cgroup_available
    )
    values = [int(v) for v in (host, cgroup) if v is not None and int(v) > 0]
    return min(values) if values else None


def workers_for_ram(
    limit_gb: float | None,
    *,
    available_gb: float | None = None,
    per_worker_gb: float = TTS_RAM_PER_WORKER_GB,
    reserve_gb: float = TTS_RAM_BASE_RESERVE_GB,
    available_reserve_gb: float = TTS_RAM_AVAILABLE_RESERVE_GB,
    max_workers: int = TTS_MAX_WORKERS,
    min_workers: int = 1,
) -> int:
    """How many TTS workers fit in RAM after reserving parent/OS headroom."""
    if per_worker_gb <= 0:
        return max(1, min_workers)
    budgets: list[float] = []
    if limit_gb is not None and float(limit_gb) > 0:
        budgets.append(max(0.0, float(limit_gb) - float(reserve_gb)))
    if available_gb is not None and float(available_gb) > 0:
        budgets.append(max(0.0, float(available_gb) - float(available_reserve_gb)))
    if not budgets:
        return max(min_workers, int(max_workers))
    fitted = int(min(budgets) // float(per_worker_gb))
    if fitted < 1:
        fitted = 1
    return max(min_workers, min(int(max_workers), fitted))


def tts_workers_for_gpu(total_gb: float, *, backend: str = "chatterbox") -> int:
    per, headroom, cap = tts_budget_for_backend(backend)
    fitted = workers_for_vram(
        total_gb,
        per_worker_gb=per,
        headroom_gb=headroom,
        max_workers=cap,
    )
    name = (backend or "chatterbox").strip().lower().replace("_", "-")
    if name in {"chatterbox", "chatterbox-turbo", "chatterboxturbo", "turbo"} and float(total_gb) <= 24.5:
        return max(1, min(fitted, CHATTERBOX_24GB_AUTO_CAP))
    return fitted


def can_run_local_llm(total_vram_gib: float, free_vram_gib: float) -> bool:
    """True when a 4-bit 7B/8B model + KV cache can load without starving the card."""
    try:
        total = float(total_vram_gib)
        free = float(free_vram_gib)
    except (TypeError, ValueError):
        return False
    return total >= LOCAL_LLM_MIN_TOTAL_GIB and free >= LOCAL_LLM_MIN_FREE_GIB


def local_llm_vram_reason(
    total_vram_gib: float,
    free_vram_gib: float,
    *,
    device: str = "cuda",
) -> str:
    """Human-readable shortfall used when `--one-shot-llm` / `--llm-verify` is ignored."""
    if (device or "cpu").lower() != "cuda":
        return "CPU hosts cannot load the local 4-bit LLM"
    if not can_run_local_llm(total_vram_gib, free_vram_gib):
        return (
            f"need >= {LOCAL_LLM_MIN_TOTAL_GIB:.1f} GiB total and "
            f">= {LOCAL_LLM_MIN_FREE_GIB:.1f} GiB free VRAM for a 4-bit 7B/8B model "
            f"(~{LOCAL_LLM_FOOTPRINT_GIB:.1f} GiB); have {float(total_vram_gib):.2f} GiB total / "
            f"{float(free_vram_gib):.2f} GiB free"
        )
    return ""


def effective_tts_workers_with_llm(
    total_gb: float,
    *,
    backend: str = "chatterbox",
    llm_loaded: bool = False,
    llm_footprint_gb: float = LOCAL_LLM_FOOTPRINT_GIB,
) -> int:
    """TTS worker count after optionally subtracting the local LLM VRAM footprint."""
    budget = float(total_gb)
    if llm_loaded:
        budget = max(0.0, budget - float(llm_footprint_gb))
    return tts_workers_for_gpu(budget, backend=backend)


def gpu_vram_pair(gpus: Sequence[GpuInfo] | None = None) -> tuple[float, float]:
    gpu = primary_gpu(gpus)
    if gpu is None:
        return 0.0, 0.0
    return float(gpu.total_gb), float(gpu.free_gb)


CPU_PREP_WORKER_CAP = 8
FFMPEG_THREAD_CAP = 8


def host_cpu_count(cpu_count: int | None = None) -> int:
    if cpu_count is not None:
        return max(1, int(cpu_count))
    return max(1, int(os.cpu_count() or 1))


def cpu_prep_workers(
    pending: int | None = None,
    *,
    cpu_count: int | None = None,
    cap: int = CPU_PREP_WORKER_CAP,
) -> int:
    """Bounded CPU threads for DSP, reference prep, mix I/O, and QA.

    Never returns raw ``os.cpu_count()`` on a many-core host.
    """
    workers = max(1, min(int(cap), host_cpu_count(cpu_count)))
    if pending is not None:
        workers = min(workers, max(1, int(pending)))
    return workers


def ffmpeg_threads(cpu_count: int | None = None) -> int:
    """FFmpeg ``-threads`` value: multi-core, but never the full 96-vCPU count."""
    return max(1, min(FFMPEG_THREAD_CAP, host_cpu_count(cpu_count)))


def clamp_worker_count(
    workers: int,
    *,
    cpu_count: int | None = None,
    pending: int | None = None,
    max_workers: int | None = None,
) -> int:
    """Keep GPU workers within CPU cores and the remaining job count.

    GPU inference still needs a host thread per worker, so we never spawn more
    workers than `os.cpu_count()`. We do not use `cpu_count // 2`, which would
    under-fill an 8–12 vCPU A40 pod.
    """
    count = max(1, int(workers))
    count = min(count, host_cpu_count(cpu_count))
    if max_workers is not None:
        count = min(count, max(1, int(max_workers)))
    if pending is not None:
        count = min(count, max(1, int(pending)))
    return max(1, count)


def step_down_workers(current: int) -> int:
    """Drop ~25% of the pool (at least one worker) after CUDA OOM."""
    current = max(1, int(current))
    if current <= 1:
        return 1
    drop = max(1, current // 4)
    return max(1, current - drop)


def plan_tts_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "chatterbox",
    device: str = "cuda",
    chunk_workers: int | str = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
    ram_limit_gb: float | None = None,
    ram_available_gb: float | None = None,
) -> WorkerPlan:
    per, reserve, cap = tts_budget_for_backend(backend)
    ram_per = tts_ram_per_worker_gb(backend)
    empty = WorkerPlan(
        computed=1,
        clamped=1,
        cpu_count=host_cpu_count(cpu_count),
        pending=pending,
        backend=backend,
        per_worker_gb=per,
        reserve_gb=reserve,
        ram_per_worker_gb=ram_per,
        ram_reserve_gb=TTS_RAM_BASE_RESERVE_GB,
    )
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "edge"}:
        return empty
    gpu = primary_gpu(gpus)
    if gpu is None:
        return empty
    if ram_limit_gb is None and ram_available_gb is None:
        ram_limit_gb = _bytes_to_gb(effective_ram_limit_bytes())
        ram_available_gb = _bytes_to_gb(effective_available_ram_bytes())
    vram_workers = tts_workers_for_gpu(gpu.budget_gb(), backend=backend)
    ram_workers = workers_for_ram(
        ram_limit_gb,
        available_gb=ram_available_gb,
        per_worker_gb=ram_per,
        max_workers=cap,
    )
    computed = _share_with_chunks(min(vram_workers, ram_workers), chunk_workers)
    clamped = clamp_worker_count(computed, cpu_count=cpu_count, pending=pending, max_workers=cap)
    return WorkerPlan(
        computed=computed,
        clamped=clamped,
        cpu_count=host_cpu_count(cpu_count),
        pending=pending,
        backend=backend,
        gpu=gpu.to_dict(),
        per_worker_gb=per,
        reserve_gb=reserve,
        vram_workers=vram_workers,
        ram_workers=ram_workers,
        ram_limit_gb=float(ram_limit_gb or 0.0),
        ram_available_gb=ram_available_gb,
        ram_per_worker_gb=ram_per,
        ram_reserve_gb=TTS_RAM_BASE_RESERVE_GB,
    )


def log_worker_plan(plan: WorkerPlan, *, stage: str) -> None:
    gpu = plan.gpu or {}
    if gpu:
        gpu_bit = "cuda:{index} {name} total={total:.2f}GiB free={free:.2f}GiB".format(
            index=gpu.get("index"),
            name=gpu.get("name"),
            total=float(gpu.get("total_gb") or 0.0),
            free=float(gpu.get("free_gb") or 0.0),
        )
    else:
        gpu_bit = "cpu"
    ram_avail = "n/a" if plan.ram_available_gb is None else f"{float(plan.ram_available_gb):.2f}GiB"
    logger.info(
        "%s worker plan: gpu=[%s] vram_workers=%s per_worker_vram=%.2fGiB reserve_vram=%.2fGiB "
        "ram_limit=%.2fGiB ram_available=%s ram_workers=%s per_worker_ram=%.2fGiB ram_reserve=%.2fGiB "
        "computed=%s clamped=%s cpu_count=%s pending=%s",
        stage,
        gpu_bit,
        plan.vram_workers,
        plan.per_worker_gb,
        plan.reserve_gb,
        plan.ram_limit_gb,
        ram_avail,
        plan.ram_workers,
        plan.ram_per_worker_gb,
        plan.ram_reserve_gb,
        plan.computed,
        plan.clamped,
        plan.cpu_count,
        plan.pending if plan.pending is not None else "n/a",
    )


def auto_tts_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "chatterbox",
    device: str = "cuda",
    chunk_workers: int | str = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
    ram_limit_gb: float | None = None,
    ram_available_gb: float | None = None,
) -> int:
    return plan_tts_workers(
        gpus,
        backend=backend,
        device=device,
        chunk_workers=chunk_workers,
        cpu_count=cpu_count,
        pending=pending,
        ram_limit_gb=ram_limit_gb,
        ram_available_gb=ram_available_gb,
    ).clamped


def _share_with_chunks(workers: int, chunk_workers: int | str) -> int:
    try:
        chunks = int(chunk_workers)
    except (TypeError, ValueError):
        chunks = 1
    chunks = max(1, chunks)
    if chunks <= 1:
        return max(1, workers)
    return max(1, workers // chunks)


# Per-chunk process footprints used to decide how many chunks can share one GPU.
CHUNK_VRAM_PER_WORKER_GB = 10.0
CHUNK_VRAM_RESERVE_GB = 3.0
CHUNK_RAM_PER_WORKER_GB = 10.0
CHUNK_RAM_RESERVE_GB = 8.0
CHUNK_MAX_WORKERS = 4
DEMUCS_VRAM_GB = 4.0
WHISPER_VRAM_GB = 3.5
LLM_VRAM_GB = LOCAL_LLM_FOOTPRINT_GIB


@dataclass
class ChunkWorkerPlan:
    computed: int
    clamped: int
    sequential: bool
    vram_workers: int = 1
    ram_workers: int = 1
    reason: str = ""
    gpu: dict = field(default_factory=dict)
    ram_available_gb: float | None = None

    def to_dict(self) -> dict:
        return {
            "computed": self.computed,
            "clamped": self.clamped,
            "sequential": self.sequential,
            "vram_workers": self.vram_workers,
            "ram_workers": self.ram_workers,
            "reason": self.reason,
            "gpu": dict(self.gpu),
            "ram_available_gb": self.ram_available_gb,
        }


def plan_chunk_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    device: str = "cuda",
    backend: str = "chatterbox",
    requested: object = "auto",
    pending: int | None = None,
    cpu_count: int | None = None,
    ram_available_gb: float | None = None,
    include_llm: bool = False,
    single_gpu: bool = True,
) -> ChunkWorkerPlan:
    """Safe chunk concurrency from live RAM and the single active GPU's VRAM."""
    _ = single_gpu  # AutoDub never splits a job across multiple GPUs.
    requested_text = str(requested if requested is not None else "auto").strip().lower()
    if ram_available_gb is None:
        ram_available_gb = _bytes_to_gb(effective_available_ram_bytes())
    gpu = primary_gpu(gpus)
    ram_workers = 1
    if ram_available_gb is not None:
        usable = max(0.0, float(ram_available_gb) - CHUNK_RAM_RESERVE_GB)
        ram_workers = max(1, int(usable // CHUNK_RAM_PER_WORKER_GB) or 1)
    ram_workers = min(CHUNK_MAX_WORKERS, ram_workers)

    vram_workers = 1
    reason = "sequential: not enough free memory for a second chunk process"
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "edge"}:
        vram_workers = ram_workers
        reason = "cpu/stub: RAM-sized chunk workers"
    elif gpu is None:
        vram_workers = 1
        reason = "no CUDA device; one chunk at a time"
    else:
        budget = gpu.budget_gb()
        peak = CHUNK_VRAM_PER_WORKER_GB
        if include_llm:
            peak += LLM_VRAM_GB
        usable = max(0.0, budget - CHUNK_VRAM_RESERVE_GB)
        fitted = int(usable // peak) if peak > 0 else 1
        vram_workers = max(1, fitted)
        vram_workers = min(CHUNK_MAX_WORKERS, vram_workers)
        if vram_workers <= 1:
            reason = (
                f"sequential: {budget:.1f} GiB VRAM cannot hold two "
                f"{peak:.1f} GiB chunk footprints"
            )
        else:
            reason = f"parallel: {vram_workers} chunk processes fit in {budget:.1f} GiB VRAM"

    computed = max(1, min(vram_workers, ram_workers))
    if requested_text not in {"", "auto"}:
        try:
            computed = max(1, int(requested_text))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"chunk workers must be 'auto' or an integer >= 1, got {requested!r}") from exc
        computed = min(computed, max(vram_workers, 1) if (device or "").lower() == "cuda" and backend not in {"stub", "edge"} else computed)
        # Honour an explicit request, but never exceed the live RAM/VRAM plan on GPU.
        computed = min(computed, max(1, min(vram_workers, ram_workers)))
        reason = f"requested {requested_text}; clamped to {computed} by RAM/VRAM"
    clamped = clamp_worker_count(computed, cpu_count=cpu_count, pending=pending, max_workers=CHUNK_MAX_WORKERS)
    if pending is not None:
        clamped = min(clamped, max(1, int(pending)))
    return ChunkWorkerPlan(
        computed=computed,
        clamped=max(1, clamped),
        sequential=clamped <= 1,
        vram_workers=vram_workers,
        ram_workers=ram_workers,
        reason=reason,
        gpu=gpu.to_dict() if gpu is not None else {},
        ram_available_gb=ram_available_gb,
    )


def parse_worker_setting(value: object) -> str:
    if value is None:
        return "auto"
    text = str(value).strip().lower()
    if text in {"", "auto"}:
        return "auto"
    try:
        count = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"worker count must be 'auto' or an integer >= 1, got {value!r}") from exc
    if count < 1:
        raise ValueError(f"worker count must be >= 1, got {count}")
    return str(count)


def resolve_worker_count(requested: object, auto_count: int) -> int:
    parsed = parse_worker_setting(requested)
    if parsed == "auto":
        return max(1, int(auto_count))
    return max(1, int(parsed))


def gpu_assignments(worker_count: int, gpus: Sequence[GpuInfo] | None = None) -> list[int | None]:
    """Pin every worker to the single active GPU. CPU → [None, ...]."""
    count = max(1, int(worker_count))
    gpu = primary_gpu(gpus)
    if gpu is None:
        return [None] * count
    return [gpu.index] * count


def auto_whisper_batch_size(device: str = "cuda", gpus: Sequence[GpuInfo] | None = None) -> int:
    if (device or "cpu").lower() != "cuda":
        return 4
    gpu = primary_gpu(gpus)
    if gpu is None:
        return 4
    vram = gpu.total_gb
    if vram >= 40:
        return 32
    if vram >= 20:
        return 16
    if vram >= 10:
        return 8
    return 4


def describe_profile(gpus: Iterable[GpuInfo] | None = None) -> dict:
    devices = list(gpus) if gpus is not None else probe_gpus()
    gpu = primary_gpu(devices)
    active = [gpu] if gpu is not None else []
    return {
        "gpu_count": len(devices),
        "gpus": [item.to_dict() for item in devices],
        "active_gpu": gpu.to_dict() if gpu is not None else None,
        "tts_workers_auto": auto_tts_workers(active, device="cuda" if active else "cpu"),
    }


def is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in {"OutOfMemoryError", "CudaOutOfMemoryError"}:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text or "cudnn_status_alloc_failed" in text


def clear_cuda_cache() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass
