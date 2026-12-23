"""GPU/VRAM profiler and VRAM-aware worker sizing.

Stage 5 (Chatterbox TTS) and Stage 7 (MuseTalk) copy models across a pool of
workers sized from the single active GPU's free VRAM. CPU-only hosts fall back
to one worker. All workers stay on that one CUDA device so cloned voices stay
consistent.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from autodub.vram import (
    CHATTERBOX_TURBO_HEADROOM_GB,
    CHATTERBOX_TURBO_MAX_WORKERS,
    CHATTERBOX_TURBO_VRAM_PER_WORKER_GB,
)

logger = logging.getLogger(__name__)

# Live A40 telemetry: Chatterbox workers used 3,734–3,854 MiB (~3.8 GiB).
# Budget 4.0 GiB so a short spike still fits, with a 3.25 GiB CUDA/context reserve.
TTS_VRAM_PER_WORKER_GB = 4.0
TTS_HEADROOM_GB = 3.25
TTS_MAX_WORKERS = 16

# IndexTTS2 is heavier than Chatterbox; keep a larger per-copy budget.
INDEXTTS_VRAM_PER_WORKER_GB = 6.0
INDEXTTS_HEADROOM_GB = 3.5
INDEXTTS_MAX_WORKERS = 12

# MuseTalk FP16 / LatentSync / optional Wav2Lip.
LIPSYNC_VRAM_PER_WORKER_GB = 6.0
LIPSYNC_HEADROOM_GB = 3.5
LIPSYNC_MAX_WORKERS = 10
LATENTSYNC_VRAM_PER_WORKER_GB = 8.0
LATENTSYNC_MAX_WORKERS = 8
WAV2LIP_VRAM_PER_WORKER_GB = 3.5
WAV2LIP_MAX_WORKERS = 12

# Local 4-bit 7B/8B instruct model + KV cache. Cards below this floor skip the LLM.
LOCAL_LLM_MIN_TOTAL_GIB = 10.0
LOCAL_LLM_MIN_FREE_GIB = 7.5
LOCAL_LLM_FOOTPRINT_GIB = 6.5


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


def lipsync_budget_for_backend(backend: str) -> tuple[float, float, int]:
    name = (backend or "musetalk").lower()
    if name == "latentsync":
        return LATENTSYNC_VRAM_PER_WORKER_GB, LIPSYNC_HEADROOM_GB, LATENTSYNC_MAX_WORKERS
    if name == "wav2lip":
        return WAV2LIP_VRAM_PER_WORKER_GB, LIPSYNC_HEADROOM_GB, WAV2LIP_MAX_WORKERS
    return LIPSYNC_VRAM_PER_WORKER_GB, LIPSYNC_HEADROOM_GB, LIPSYNC_MAX_WORKERS


def tts_workers_for_gpu(total_gb: float, *, backend: str = "chatterbox") -> int:
    per, headroom, cap = tts_budget_for_backend(backend)
    return workers_for_vram(
        total_gb,
        per_worker_gb=per,
        headroom_gb=headroom,
        max_workers=cap,
    )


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


def lipsync_workers_for_gpu(total_gb: float, *, backend: str = "musetalk") -> int:
    per, headroom, cap = lipsync_budget_for_backend(backend)
    return workers_for_vram(
        total_gb,
        per_worker_gb=per,
        headroom_gb=headroom,
        max_workers=cap,
    )


# Host DSP / I/O pools must stay well below a 96-vCPU box. Raw os.cpu_count()
# threads fight the GIL and OpenBLAS/librosa and stall Stage 5 for tens of minutes.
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
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
) -> WorkerPlan:
    per, reserve, cap = tts_budget_for_backend(backend)
    empty = WorkerPlan(
        computed=1,
        clamped=1,
        cpu_count=host_cpu_count(cpu_count),
        pending=pending,
        backend=backend,
        per_worker_gb=per,
        reserve_gb=reserve,
    )
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "edge"}:
        return empty
    gpu = primary_gpu(gpus)
    if gpu is None:
        return empty
    computed = _share_with_chunks(tts_workers_for_gpu(gpu.budget_gb(), backend=backend), chunk_workers)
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
    )


def plan_lipsync_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "musetalk",
    device: str = "cuda",
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
) -> WorkerPlan:
    per, reserve, cap = lipsync_budget_for_backend(backend)
    empty = WorkerPlan(
        computed=1,
        clamped=1,
        cpu_count=host_cpu_count(cpu_count),
        pending=pending,
        backend=backend,
        per_worker_gb=per,
        reserve_gb=reserve,
    )
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "none"}:
        return empty
    gpu = primary_gpu(gpus)
    if gpu is None:
        return empty
    computed = _share_with_chunks(lipsync_workers_for_gpu(gpu.budget_gb(), backend=backend), chunk_workers)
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
    logger.info(
        "%s worker plan: gpu=[%s] per_worker=%.2fGiB reserve=%.2fGiB computed=%s clamped=%s "
        "cpu_count=%s pending=%s",
        stage,
        gpu_bit,
        plan.per_worker_gb,
        plan.reserve_gb,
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
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
) -> int:
    return plan_tts_workers(
        gpus,
        backend=backend,
        device=device,
        chunk_workers=chunk_workers,
        cpu_count=cpu_count,
        pending=pending,
    ).clamped


def auto_lipsync_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "musetalk",
    device: str = "cuda",
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
) -> int:
    return plan_lipsync_workers(
        gpus,
        backend=backend,
        device=device,
        chunk_workers=chunk_workers,
        cpu_count=cpu_count,
        pending=pending,
    ).clamped


def _share_with_chunks(workers: int, chunk_workers: int) -> int:
    chunks = max(1, int(chunk_workers or 1))
    if chunks <= 1:
        return max(1, workers)
    return max(1, workers // chunks)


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


def auto_lipsync_batch_size(
    requested: int,
    *,
    device: str = "cuda",
    gpus: Sequence[GpuInfo] | None = None,
) -> int:
    """Keep an explicit batch size; 0/negative means scale with VRAM."""
    if int(requested or 0) > 0:
        return int(requested)
    if (device or "cpu").lower() != "cuda":
        return 4
    gpu = primary_gpu(gpus)
    if gpu is None:
        return 8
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
        "lipsync_workers_auto": auto_lipsync_workers(active, device="cuda" if active else "cpu"),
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
