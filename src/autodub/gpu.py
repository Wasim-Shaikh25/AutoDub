"""GPU/VRAM profiler and VRAM-aware worker sizing.

Stage 5 (Chatterbox TTS) and Stage 7 (MuseTalk) used to run a single worker
even on large cards. This module queries every visible GPU, keeps a safety
headroom, and returns a worker count that fills VRAM without inviting OOM.
CPU-only hosts always fall back to one worker.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

# Chatterbox Multilingual typically occupies ~5–6 GB once loaded.
TTS_VRAM_PER_WORKER_GB = 6.0
TTS_HEADROOM_GB = 4.0
TTS_MAX_WORKERS = 6

# MuseTalk FP16 is heavier; keep fewer concurrent inference processes.
LIPSYNC_VRAM_PER_WORKER_GB = 8.0
LIPSYNC_HEADROOM_GB = 4.0
LIPSYNC_MAX_WORKERS = 6

INDEXTTS_VRAM_PER_WORKER_GB = 7.0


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


def tts_workers_for_gpu(total_gb: float, *, backend: str = "chatterbox") -> int:
    per = INDEXTTS_VRAM_PER_WORKER_GB if backend == "indextts2" else TTS_VRAM_PER_WORKER_GB
    return workers_for_vram(
        total_gb,
        per_worker_gb=per,
        headroom_gb=TTS_HEADROOM_GB,
        max_workers=TTS_MAX_WORKERS,
    )


def lipsync_workers_for_gpu(total_gb: float) -> int:
    return workers_for_vram(
        total_gb,
        per_worker_gb=LIPSYNC_VRAM_PER_WORKER_GB,
        headroom_gb=LIPSYNC_HEADROOM_GB,
        max_workers=LIPSYNC_MAX_WORKERS,
    )


def auto_tts_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "chatterbox",
    device: str = "cuda",
    chunk_workers: int = 1,
) -> int:
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "edge"}:
        return 1
    gpus = list(gpus) if gpus is not None else probe_gpus()
    if not gpus:
        return 1
    total = sum(tts_workers_for_gpu(gpu.budget_gb(), backend=backend) for gpu in gpus)
    return _share_with_chunks(total, chunk_workers)


def auto_lipsync_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "musetalk",
    device: str = "cuda",
    chunk_workers: int = 1,
) -> int:
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "none"}:
        return 1
    gpus = list(gpus) if gpus is not None else probe_gpus()
    if not gpus:
        return 1
    total = sum(lipsync_workers_for_gpu(gpu.budget_gb()) for gpu in gpus)
    return _share_with_chunks(total, chunk_workers)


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
    """Round-robin GPU indices for `worker_count` processes. CPU → [None, ...]."""
    count = max(1, int(worker_count))
    devices = list(gpus) if gpus is not None else probe_gpus()
    if not devices:
        return [None] * count
    indices = [gpu.index for gpu in devices]
    return [indices[i % len(indices)] for i in range(count)]


def auto_whisper_batch_size(device: str = "cuda", gpus: Sequence[GpuInfo] | None = None) -> int:
    if (device or "cpu").lower() != "cuda":
        return 4
    devices = list(gpus) if gpus is not None else probe_gpus()
    if not devices:
        return 4
    vram = max(gpu.total_gb for gpu in devices)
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
    devices = list(gpus) if gpus is not None else probe_gpus()
    if not devices:
        return 8
    vram = max(gpu.total_gb for gpu in devices)
    if vram >= 40:
        return 32
    if vram >= 20:
        return 16
    if vram >= 10:
        return 8
    return 4


def describe_profile(gpus: Iterable[GpuInfo] | None = None) -> dict:
    devices = list(gpus) if gpus is not None else probe_gpus()
    return {
        "gpu_count": len(devices),
        "gpus": [gpu.to_dict() for gpu in devices],
        "tts_workers_auto": auto_tts_workers(devices, device="cuda" if devices else "cpu"),
        "lipsync_workers_auto": auto_lipsync_workers(devices, device="cuda" if devices else "cpu"),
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
