"""Process-wide keep-alive for heavy models reused across chunks."""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_KEEP_ALIVE = False
_HOLDERS: dict[str, object] = {}


def set_keep_models(enabled: bool) -> None:
    global _KEEP_ALIVE
    with _LOCK:
        _KEEP_ALIVE = bool(enabled)
        if not _KEEP_ALIVE:
            _HOLDERS.clear()
    logger.info("Model keep-alive %s", "on" if enabled else "off")


def keep_models() -> bool:
    with _LOCK:
        return bool(_KEEP_ALIVE)


def remember(name: str, obj: object) -> object:
    with _LOCK:
        _HOLDERS[name] = obj
    return obj


def recall(name: str) -> object | None:
    with _LOCK:
        return _HOLDERS.get(name)


def release_all() -> None:
    global _KEEP_ALIVE
    with _LOCK:
        holders = list(_HOLDERS.items())
        _HOLDERS.clear()
        _KEEP_ALIVE = False
    for name, obj in holders:
        unload = getattr(obj, "unload", None)
        if callable(unload):
            try:
                unload()
            except Exception as exc:  # noqa: BLE001
                logger.info("Could not unload pooled model %s (%s)", name, exc)
    try:
        from autodub.audio.intelligibility import unload_intelligibility_model
        from autodub.stages.synthesize import release_stage5_models
        from autodub.vram import release_cuda_memory

        release_stage5_models()
        unload_intelligibility_model()
        release_cuda_memory("model pool release")
    except Exception:
        pass
