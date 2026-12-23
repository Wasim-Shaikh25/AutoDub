"""GPU/VRAM profiler and VRAM-aware worker sizing.

Stage 5 (Chatterbox TTS) and Stage 7 (MuseTalk) copy models across a pool of
workers sized from each selected GPU's free VRAM. CPU-only hosts fall back to
one worker. Multi-GPU hosts pin every worker to a specific CUDA device.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Iterable, Sequence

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

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    used_bytes: int = 0
    utilization_pct: float | None = None

    @property
    def total_gb(self) -> float:
        return self.total_bytes / _GIB

    @property
    def free_gb(self) -> float:
        return self.free_bytes / _GIB

    @property
    def used_gb(self) -> float:
        return self.used_bytes / _GIB

    @property
    def total_mib(self) -> float:
        return self.total_bytes / _MIB

    @property
    def free_mib(self) -> float:
        return self.free_bytes / _MIB

    @property
    def used_mib(self) -> float:
        return self.used_bytes / _MIB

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
            "total_mib": round(self.total_mib, 1),
            "free_mib": round(self.free_mib, 1),
            "used_mib": round(self.used_mib, 1),
            "total_gib": round(self.total_gb, 2),
            "free_gib": round(self.free_gb, 2),
            "used_gib": round(self.used_gb, 2),
            "utilization_pct": None if self.utilization_pct is None else round(float(self.utilization_pct), 1),
        }


@dataclass
class WorkerPlan:
    computed: int
    clamped: int
    per_gpu: dict[int, int] = field(default_factory=dict)
    cpu_count: int = 1
    pending: int | None = None
    backend: str = "chatterbox"
    gpus: list[dict] = field(default_factory=list)
    per_worker_gb: float = TTS_VRAM_PER_WORKER_GB
    reserve_gb: float = TTS_HEADROOM_GB

    def to_dict(self) -> dict:
        return {
            "computed": self.computed,
            "clamped": self.clamped,
            "per_gpu": dict(self.per_gpu),
            "cpu_count": self.cpu_count,
            "pending": self.pending,
            "backend": self.backend,
            "gpus": list(self.gpus),
            "per_worker_gb": self.per_worker_gb,
            "reserve_gb": self.reserve_gb,
        }


def parse_gpu_setting(value: object) -> str:
    if value is None:
        return "auto"
    text = str(value).strip().lower()
    if text in {"", "auto", "all"}:
        return "auto" if text != "all" else "all"
    parts = [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]
    if not parts:
        return "auto"
    indices: list[int] = []
    for part in parts:
        try:
            index = int(part)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"gpus must be 'auto', 'all', or comma-separated indices, got {value!r}") from exc
        if index < 0:
            raise ValueError(f"GPU index must be >= 0, got {index}")
        if index not in indices:
            indices.append(index)
    return ",".join(str(i) for i in indices)


def selected_gpu_indices(spec: object, available: Sequence[int] | None = None) -> list[int] | None:
    """Return explicit GPU indices, or None when every visible GPU should be used."""
    parsed = parse_gpu_setting(spec)
    if parsed in {"auto", "all"}:
        return None
    wanted = [int(part) for part in parsed.split(",") if part]
    if available is None:
        return wanted
    visible = set(int(i) for i in available)
    chosen = [i for i in wanted if i in visible]
    return chosen


def _nvml_stats() -> dict[int, dict]:
    stats: dict[int, dict] = {}
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            count = int(pynvml.nvmlDeviceGetCount())
            for index in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", "replace")
                stats[index] = {
                    "name": str(name),
                    "utilization_pct": float(getattr(util, "gpu", 0.0) or 0.0),
                    "total_bytes": int(mem.total),
                    "used_bytes": int(mem.used),
                    "free_bytes": int(mem.free),
                }
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        return stats
    except Exception:
        pass
    smi = shutil.which("nvidia-smi")
    if not smi:
        return stats
    try:
        raw = subprocess.check_output(
            [
                smi,
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except Exception:
        return stats
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            index = int(parts[0])
            stats[index] = {
                "name": parts[1],
                "total_bytes": int(float(parts[2]) * _MIB),
                "used_bytes": int(float(parts[3]) * _MIB),
                "free_bytes": int(float(parts[4]) * _MIB),
                "utilization_pct": float(parts[5]),
            }
        except (TypeError, ValueError):
            continue
    return stats


def probe_gpus() -> list[GpuInfo]:
    """Return every CUDA device, or an empty list on CPU / missing torch."""
    nvml = _nvml_stats()
    try:
        import torch
    except Exception:
        torch = None  # type: ignore
    gpus: list[GpuInfo] = []
    if torch is not None:
        try:
            if torch.cuda.is_available():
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
                    extra = nvml.get(index) or {}
                    gpus.append(
                        GpuInfo(
                            index=index,
                            name=str(extra.get("name") or getattr(props, "name", f"cuda:{index}")),
                            total_bytes=int(extra.get("total_bytes") or total),
                            free_bytes=int(extra.get("free_bytes") or free),
                            used_bytes=int(extra.get("used_bytes") or used),
                            utilization_pct=extra.get("utilization_pct"),
                        )
                    )
                return gpus
        except Exception as exc:
            logger.info("GPU probe failed (%s); treating host as CPU", exc)
    if nvml:
        for index, extra in sorted(nvml.items()):
            gpus.append(
                GpuInfo(
                    index=index,
                    name=str(extra.get("name") or f"cuda:{index}"),
                    total_bytes=int(extra.get("total_bytes") or 0),
                    free_bytes=int(extra.get("free_bytes") or 0),
                    used_bytes=int(extra.get("used_bytes") or 0),
                    utilization_pct=extra.get("utilization_pct"),
                )
            )
    return gpus


def resolve_selected_gpus(
    spec: object = "auto",
    gpus: Sequence[GpuInfo] | None = None,
) -> list[GpuInfo]:
    devices = list(gpus) if gpus is not None else probe_gpus()
    wanted = selected_gpu_indices(spec, [gpu.index for gpu in devices])
    if wanted is None:
        return devices
    by_index = {gpu.index: gpu for gpu in devices}
    return [by_index[i] for i in wanted if i in by_index]


def bind_selected_gpus(spec: object = "auto") -> list[GpuInfo]:
    """Remember the GPU selection for worker pinning. Does not remap CUDA devices."""
    parsed = parse_gpu_setting(spec)
    os.environ["AUTODUB_GPUS"] = parsed
    selected = resolve_selected_gpus(parsed)
    if selected:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_device(int(selected[0].index))
        except Exception:
            pass
        logger.info(
            "Using GPU(s) %s",
            ", ".join(f"{gpu.index}:{gpu.name} ({gpu.total_gb:.1f} GiB)" for gpu in selected),
        )
    return selected


def current_gpu_spec(settings_gpus: object | None = None) -> str:
    if settings_gpus not in (None, ""):
        return parse_gpu_setting(settings_gpus)
    return parse_gpu_setting(os.environ.get("AUTODUB_GPUS") or "auto")


def visible_gpus(
    gpus: Sequence[GpuInfo] | None = None,
    spec: object | None = None,
) -> list[GpuInfo]:
    devices = list(gpus) if gpus is not None else probe_gpus()
    return resolve_selected_gpus(current_gpu_spec(spec), devices)


def fake_gpu(
    total_gb: float,
    *,
    index: int = 0,
    name: str = "fake",
    free_gb: float | None = None,
    utilization_pct: float | None = None,
) -> GpuInfo:
    """Test helper: a GPU with a known VRAM size."""
    total = int(float(total_gb) * _GIB)
    free = int(float(total_gb if free_gb is None else free_gb) * _GIB)
    return GpuInfo(
        index=index,
        name=name,
        total_bytes=total,
        free_bytes=free,
        used_bytes=max(0, total - free),
        utilization_pct=utilization_pct,
    )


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
    if backend == "indextts2":
        return INDEXTTS_VRAM_PER_WORKER_GB, INDEXTTS_HEADROOM_GB, INDEXTTS_MAX_WORKERS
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


def lipsync_workers_for_gpu(total_gb: float, *, backend: str = "musetalk") -> int:
    per, headroom, cap = lipsync_budget_for_backend(backend)
    return workers_for_vram(
        total_gb,
        per_worker_gb=per,
        headroom_gb=headroom,
        max_workers=cap,
    )


def host_cpu_count(cpu_count: int | None = None) -> int:
    if cpu_count is not None:
        return max(1, int(cpu_count))
    return max(1, int(os.cpu_count() or 1))


def clamp_worker_count(
    workers: int,
    *,
    cpu_count: int | None = None,
    pending: int | None = None,
    max_workers: int | None = None,
) -> int:
    """Keep GPU workers within CPU cores and the remaining job count.

    GPU inference still needs a host thread per worker, so we never spawn more
    workers than `os.cpu_count()`. We do **not** use `cpu_count // 2`, which
    would under-fill an 8–12 vCPU A40 pod.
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


def _per_gpu_counts(
    gpus: Sequence[GpuInfo],
    *,
    kind: str,
    backend: str,
) -> dict[int, int]:
    counts: dict[int, int] = {}
    for gpu in gpus:
        if kind == "lipsync":
            counts[gpu.index] = lipsync_workers_for_gpu(gpu.budget_gb(), backend=backend)
        else:
            counts[gpu.index] = tts_workers_for_gpu(gpu.budget_gb(), backend=backend)
    return counts


def plan_tts_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "chatterbox",
    device: str = "cuda",
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
    gpu_spec: object | None = None,
) -> WorkerPlan:
    per, reserve, cap = tts_budget_for_backend(backend)
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "edge"}:
        return WorkerPlan(computed=1, clamped=1, per_gpu={}, cpu_count=host_cpu_count(cpu_count), pending=pending, backend=backend, per_worker_gb=per, reserve_gb=reserve)
    devices = visible_gpus(gpus, gpu_spec)
    if not devices:
        return WorkerPlan(computed=1, clamped=1, per_gpu={}, cpu_count=host_cpu_count(cpu_count), pending=pending, backend=backend, per_worker_gb=per, reserve_gb=reserve)
    per_gpu = _per_gpu_counts(devices, kind="tts", backend=backend)
    computed = _share_with_chunks(sum(per_gpu.values()), chunk_workers)
    clamped = clamp_worker_count(computed, cpu_count=cpu_count, pending=pending, max_workers=cap * max(1, len(devices)))
    per_gpu = _scale_per_gpu(per_gpu, clamped)
    return WorkerPlan(
        computed=computed,
        clamped=clamped,
        per_gpu=per_gpu,
        cpu_count=host_cpu_count(cpu_count),
        pending=pending,
        backend=backend,
        gpus=[gpu.to_dict() for gpu in devices],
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
    gpu_spec: object | None = None,
) -> WorkerPlan:
    per, reserve, cap = lipsync_budget_for_backend(backend)
    if (device or "cpu").lower() == "cpu" or backend in {"stub", "none"}:
        return WorkerPlan(computed=1, clamped=1, per_gpu={}, cpu_count=host_cpu_count(cpu_count), pending=pending, backend=backend, per_worker_gb=per, reserve_gb=reserve)
    devices = visible_gpus(gpus, gpu_spec)
    if not devices:
        return WorkerPlan(computed=1, clamped=1, per_gpu={}, cpu_count=host_cpu_count(cpu_count), pending=pending, backend=backend, per_worker_gb=per, reserve_gb=reserve)
    per_gpu = _per_gpu_counts(devices, kind="lipsync", backend=backend)
    computed = _share_with_chunks(sum(per_gpu.values()), chunk_workers)
    clamped = clamp_worker_count(computed, cpu_count=cpu_count, pending=pending, max_workers=cap * max(1, len(devices)))
    per_gpu = _scale_per_gpu(per_gpu, clamped)
    return WorkerPlan(
        computed=computed,
        clamped=clamped,
        per_gpu=per_gpu,
        cpu_count=host_cpu_count(cpu_count),
        pending=pending,
        backend=backend,
        gpus=[gpu.to_dict() for gpu in devices],
        per_worker_gb=per,
        reserve_gb=reserve,
    )


def _scale_per_gpu(per_gpu: dict[int, int], target: int) -> dict[int, int]:
    if not per_gpu:
        return {}
    total = sum(max(0, int(v)) for v in per_gpu.values())
    target = max(1, int(target))
    if total <= target:
        return {idx: max(1, int(count)) for idx, count in per_gpu.items()}
    scaled: dict[int, int] = {}
    remaining = target
    items = sorted(per_gpu.items(), key=lambda kv: kv[1], reverse=True)
    for i, (idx, count) in enumerate(items):
        if i == len(items) - 1:
            scaled[idx] = max(1, remaining)
            break
        share = max(1, int(round(target * (count / max(total, 1)))))
        share = min(share, remaining - (len(items) - i - 1))
        scaled[idx] = max(1, share)
        remaining -= scaled[idx]
    # If rounding overshot, trim the largest GPU.
    while sum(scaled.values()) > target:
        richest = max(scaled, key=lambda k: scaled[k])
        if scaled[richest] <= 1:
            break
        scaled[richest] -= 1
    return scaled


def log_worker_plan(plan: WorkerPlan, *, stage: str) -> None:
    gpu_bits = []
    for gpu in plan.gpus:
        gpu_bits.append(
            "cuda:{index} {name} total={total:.2f}GiB free={free:.2f}GiB".format(
                index=gpu.get("index"),
                name=gpu.get("name"),
                total=float(gpu.get("total_gib") or gpu.get("total_gb") or 0.0),
                free=float(gpu.get("free_gib") or gpu.get("free_gb") or 0.0),
            )
        )
    logger.info(
        "%s worker plan: gpus=[%s] per_worker=%.2fGiB reserve=%.2fGiB computed=%s clamped=%s "
        "cpu_count=%s pending=%s per_gpu=%s",
        stage,
        "; ".join(gpu_bits) or "cpu",
        plan.per_worker_gb,
        plan.reserve_gb,
        plan.computed,
        plan.clamped,
        plan.cpu_count,
        plan.pending if plan.pending is not None else "n/a",
        plan.per_gpu or "{}",
    )


def auto_tts_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "chatterbox",
    device: str = "cuda",
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
    gpu_spec: object | None = None,
) -> int:
    return plan_tts_workers(
        gpus,
        backend=backend,
        device=device,
        chunk_workers=chunk_workers,
        cpu_count=cpu_count,
        pending=pending,
        gpu_spec=gpu_spec,
    ).clamped


def auto_lipsync_workers(
    gpus: Sequence[GpuInfo] | None = None,
    *,
    backend: str = "musetalk",
    device: str = "cuda",
    chunk_workers: int = 1,
    cpu_count: int | None = None,
    pending: int | None = None,
    gpu_spec: object | None = None,
) -> int:
    return plan_lipsync_workers(
        gpus,
        backend=backend,
        device=device,
        chunk_workers=chunk_workers,
        cpu_count=cpu_count,
        pending=pending,
        gpu_spec=gpu_spec,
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


def gpu_assignments(
    worker_count: int,
    gpus: Sequence[GpuInfo] | None = None,
    per_gpu: dict[int, int] | None = None,
) -> list[int | None]:
    """Pin workers to selected GPUs. CPU → [None, ...]."""
    count = max(1, int(worker_count))
    devices = list(gpus) if gpus is not None else visible_gpus()
    if not devices:
        return [None] * count
    if per_gpu:
        assigned: list[int | None] = []
        for gpu in devices:
            assigned.extend([gpu.index] * max(0, int(per_gpu.get(gpu.index, 0))))
        if not assigned:
            assigned = [devices[0].index]
        while len(assigned) < count:
            assigned.append(assigned[len(assigned) % len(assigned)])
        return assigned[:count]
    indices = [gpu.index for gpu in devices]
    return [indices[i % len(indices)] for i in range(count)]


def auto_whisper_batch_size(device: str = "cuda", gpus: Sequence[GpuInfo] | None = None) -> int:
    if (device or "cpu").lower() != "cuda":
        return 4
    devices = list(gpus) if gpus is not None else visible_gpus()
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
    devices = list(gpus) if gpus is not None else visible_gpus()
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


def describe_profile(gpus: Iterable[GpuInfo] | None = None, gpu_spec: object | None = None) -> dict:
    devices = list(gpus) if gpus is not None else probe_gpus()
    selected = resolve_selected_gpus(current_gpu_spec(gpu_spec), devices)
    tts_plan = plan_tts_workers(selected, device="cuda" if selected else "cpu")
    lip_plan = plan_lipsync_workers(selected, device="cuda" if selected else "cpu")
    rows = []
    for gpu in devices:
        row = gpu.to_dict()
        row["recommended_tts_workers"] = tts_workers_for_gpu(gpu.budget_gb(), backend="chatterbox")
        row["recommended_lipsync_workers"] = lipsync_workers_for_gpu(gpu.budget_gb(), backend="musetalk")
        row["selected"] = gpu.index in {item.index for item in selected}
        rows.append(row)
    return {
        "gpu_count": len(devices),
        "gpus": rows,
        "selected_gpus": [gpu.index for gpu in selected],
        "tts_workers_auto": tts_plan.clamped,
        "lipsync_workers_auto": lip_plan.clamped,
        "cpu_only": not devices,
    }


def gpu_inventory(gpu_spec: object | None = None) -> dict:
    profile = describe_profile(gpu_spec=gpu_spec)
    return {
        "gpus": profile["gpus"],
        "cpu_only": profile["cpu_only"],
        "gpu_count": profile["gpu_count"],
        "selected_default": current_gpu_spec(gpu_spec),
        "tts_workers_auto": profile["tts_workers_auto"],
        "lipsync_workers_auto": profile["lipsync_workers_auto"],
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
