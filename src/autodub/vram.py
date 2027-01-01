"""Sequential GPU VRAM unloading so 12–24 GB cards can run every stage."""

from __future__ import annotations

import gc
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Live telemetry: RTX 4000 Ada showed ~3.1–3.5 GiB/worker, but the A5000 session
# measured 3.3–6.4 GiB/worker under real load (long contexts spike the KV cache) —
# budgeting 3.5 oversubscribed a 24 GB card at 5 workers (15 failures + 9
# Turbo->standard fallbacks). Budget the observed peak 6.5 GiB plus headroom.
CHATTERBOX_TURBO_VRAM_PER_WORKER_GB = 6.5
CHATTERBOX_TURBO_HEADROOM_GB = 3.5
CHATTERBOX_TURBO_MAX_WORKERS = 16


def cuda_memory_snapshot() -> dict[str, float]:
    """Return allocated/reserved MiB for the current CUDA device, or zeros on CPU."""
    snapshot = {"allocated_mib": 0.0, "reserved_mib": 0.0}
    try:
        import torch

        if torch.cuda.is_available():
            snapshot["allocated_mib"] = float(torch.cuda.memory_allocated()) / (1024**2)
            snapshot["reserved_mib"] = float(torch.cuda.memory_reserved()) / (1024**2)
    except Exception:
        pass
    return snapshot


def release_cuda_memory(reason: str = "") -> dict[str, float]:
    """Drop cached CUDA blocks in this process so later stages can use the full card."""
    before = cuda_memory_snapshot()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
    except Exception:
        pass
    gc.collect()
    after = cuda_memory_snapshot()
    logger.info(
        "CUDA memory release%s: allocated %.1f -> %.1f MiB, reserved %.1f -> %.1f MiB",
        f" ({reason})" if reason else "",
        before["allocated_mib"],
        after["allocated_mib"],
        before["reserved_mib"],
        after["reserved_mib"],
    )
    return after


def _torch_modules(obj: Any) -> list[Any]:
    """The torch modules ``obj`` is, or directly holds (Chatterbox keeps t3/s3gen/ve, many wrappers keep .model)."""
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch is optional on CPU-only installs
        return []
    if isinstance(obj, torch.nn.Module):
        return [obj]
    try:
        held = list(vars(obj).values())
    except TypeError:
        return []
    return [item for item in held if isinstance(item, torch.nn.Module)]


def unload(*objects: Any) -> None:
    """Free CUDA memory held by ``objects`` between pipeline stages.

    ``del`` on a parameter only drops this function's own reference, so it never freed anything while the
    caller still held the model. What can be done from here: move torch modules, and the modules a wrapper
    object holds as plain attributes, to the CPU in place (their GPU weights are released even if the caller
    keeps the object), then collect and empty the CUDA cache. Backends that are not torch modules (for example
    CTranslate2 in faster-whisper) are released only when the caller drops its own references, so callers
    still do that first.
    """
    for obj in objects:
        for module in _torch_modules(obj):
            try:
                module.cpu()
            except Exception:  # noqa: BLE001 - best effort; the cache release below still runs
                pass
    release_cuda_memory("unload")
