from __future__ import annotations

import logging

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
    model_root = settings.models_dir
    if name == "latentsync":
        from autodub.lipsync.latentsync import LatentSyncBackend

        model_dir = settings.latentsync_dir
        if not model_dir.is_absolute():
            model_dir = model_root / "latentsync"
        return LatentSyncBackend(model_dir)
    from autodub.lipsync.musetalk import MuseTalkBackend

    model_dir = settings.musetalk_dir
    if not model_dir.is_absolute():
        model_dir = model_root / "musetalk"
    return MuseTalkBackend(model_dir)
