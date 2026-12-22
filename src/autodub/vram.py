"""Sequential GPU VRAM unloading so 12–24 GB cards can run every stage."""

from __future__ import annotations

import gc
import logging
from typing import Any

logger = logging.getLogger(__name__)


def unload(*objects: Any) -> None:
    """Drop model references and free CUDA cache between pipeline stages."""
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            allocated = torch.cuda.memory_allocated() / (1024**2)
            logger.info("CUDA cache cleared (allocated %.1f MiB)", allocated)
    except Exception:
        pass
