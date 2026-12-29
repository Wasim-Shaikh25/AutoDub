from __future__ import annotations

import logging

from autodub.config import Settings
from autodub.device import resolve_device
from autodub.tts.base import TTSBackend
from autodub.tts.edge import EdgeTTSBackend
from autodub.tts.stub import StubTTS

logger = logging.getLogger(__name__)


def build_tts(settings: Settings) -> TTSBackend:
    if settings.backend == "stub" or settings.tts == "stub":
        return StubTTS(sample_rate=settings.sample_rate)
    if settings.tts == "edge":
        return EdgeTTSBackend(voice=settings.edge_voice, sample_rate=settings.sample_rate)
    if settings.tts == "indextts2":
        from autodub.tts.indextts2 import IndexTTS2Backend

        model_dir = settings.indextts_model_dir
        if not model_dir.is_absolute():
            model_dir = settings.models_dir / "indextts2"
        return IndexTTS2Backend(
            model_dir=model_dir,
            cfg_path=settings.indextts_cfg_path or None,
            device=resolve_device(settings.device),
            sample_rate=settings.sample_rate,
            use_fp16=settings.indextts_fp16,
        )
    from autodub.languages import is_english

    if settings.tts == "chatterbox-turbo" and not is_english(settings.target_lang):
        logger.info("Non-English target %s uses Chatterbox Multilingual instead of Turbo", settings.target_lang)
        settings = settings.model_copy(update={"tts": "chatterbox"})
    if settings.tts == "chatterbox-turbo":
        try:
            from autodub.tts.chatterbox_turbo import ChatterboxTurboTTSBackend

            backend = ChatterboxTurboTTSBackend(
                device=resolve_device(settings.device),
                sample_rate=settings.sample_rate,
                exaggeration=settings.chatterbox_exaggeration,
                cfg_weight=settings.chatterbox_cfg,
                inject_paralinguistics=bool(settings.turbo_paralinguistics),
            )
            if bool(getattr(settings, "hybrid_expressive", True)):
                from autodub.tts.hybrid import HybridExpressiveTTSBackend

                return HybridExpressiveTTSBackend(backend, settings)
            return backend
        except Exception as exc:
            logger.warning(
                "Chatterbox-Turbo unavailable (%s); falling back to standard ChatterboxTTS",
                exc,
            )
    try:
        from autodub.tts.chatterbox import ChatterboxTTSBackend

        return ChatterboxTTSBackend(
            device=resolve_device(settings.device),
            sample_rate=settings.sample_rate,
            exaggeration=settings.chatterbox_exaggeration,
            cfg_weight=settings.chatterbox_cfg,
        )
    except Exception as exc:
        raise RuntimeError(
            "Requested neural TTS backend 'chatterbox' is unavailable "
            f"({exc}). Edge-TTS fallback is disabled; install Chatterbox or "
            "pass --tts stub for CPU tests."
        ) from exc
