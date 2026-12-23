from __future__ import annotations

import logging

from pathlib import Path

from autodub.config import Settings
from autodub.lipsync.base import LipSyncBackend
from autodub.lipsync.stub import StubLipSync

logger = logging.getLogger(__name__)


def build_lipsync(settings: Settings) -> LipSyncBackend | None:
    name = settings.lipsync
    if name == "none":
        return None
    if settings.backend == "stub" or name == "stub":
        return StubLipSync()
    import os

    model_root = Path(os.environ.get("AUTODUB_MODELS_DIR") or settings.models_dir)
    if name == "latentsync":
        from autodub.lipsync.latentsync import LatentSyncBackend

        model_dir = settings.latentsync_dir
        if not model_dir.is_absolute():
            model_dir = model_root / "latentsync"
        return LatentSyncBackend(model_dir)
    from autodub.lipsync.musetalk import MuseTalkBackend, resolve_musetalk_weights

    model_dir = resolve_musetalk_weights(settings.musetalk_dir)
    if not model_dir.is_absolute():
        model_dir = model_root / "musetalk"
    return MuseTalkBackend(model_dir)
