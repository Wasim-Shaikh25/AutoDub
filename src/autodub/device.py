"""GPU/CPU device selection with a clean CPU fallback."""

from __future__ import annotations

import logging
from functools import lru_cache

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(requested: str = "auto") -> str:
    requested = (requested or "auto").lower()
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if cuda_available():
            return "cuda"
        logger.warning("CUDA requested but unavailable; falling back to CPU")
        return "cpu"
    return "cuda" if cuda_available() else "cpu"


def compute_type_for(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def describe_device(device: str) -> str:
    if device != "cuda":
        return "cpu"
    try:
        import torch

        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"cuda:{name} ({vram:.1f} GB)"
    except Exception:
        return "cuda"
