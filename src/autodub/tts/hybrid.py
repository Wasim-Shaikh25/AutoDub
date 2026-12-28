"""Hybrid TTS: Chatterbox-Turbo for calm lines, expressive backends for emotion."""

from __future__ import annotations

import logging
from pathlib import Path

from autodub.config import Settings
from autodub.emotion import chatterbox_prosody, is_high_emotion
from autodub.tts.base import TTSBackend

logger = logging.getLogger(__name__)


def indextts_checkpoints_available(settings: Settings) -> bool:
    model_dir = Path(settings.indextts_model_dir)
    if not model_dir.is_absolute():
        model_dir = Path(settings.models_dir) / "indextts2"
    if not model_dir.exists():
        return False
    markers = (
        model_dir / "config.yaml",
        model_dir / "gpt.pth",
        model_dir / "s2mel.pth",
        model_dir / "model.safetensors",
    )
    if any(path.exists() for path in markers):
        return True
    try:
        return any(model_dir.iterdir())
    except OSError:
        return False


class HybridExpressiveTTSBackend(TTSBackend):
    """Keep Turbo for calm reads; route high-emotion lines to IndexTTS or Chatterbox."""

    name = "chatterbox-turbo"

    def __init__(self, turbo: TTSBackend, settings: Settings) -> None:
        self.turbo = turbo
        self.settings = settings
        self.sample_rate = getattr(turbo, "sample_rate", settings.sample_rate)
        self._expressive: TTSBackend | None = None
        self._expressive_name = ""

    def _load_expressive(self) -> TTSBackend:
        if self._expressive is not None:
            return self._expressive
        # Never keep Turbo and a second Chatterbox/IndexTTS copy resident together.
        unload = getattr(self.turbo, "unload", None)
        if callable(unload):
            unload()
        if indextts_checkpoints_available(self.settings):
            try:
                from autodub.device import resolve_device
                from autodub.tts.indextts2 import IndexTTS2Backend

                model_dir = Path(self.settings.indextts_model_dir)
                if not model_dir.is_absolute():
                    model_dir = Path(self.settings.models_dir) / "indextts2"
                backend = IndexTTS2Backend(
                    model_dir=model_dir,
                    cfg_path=self.settings.indextts_cfg_path or None,
                    device=resolve_device(self.settings.device),
                    sample_rate=self.settings.sample_rate,
                    use_fp16=self.settings.indextts_fp16,
                )
                backend._load()
                self._expressive = backend
                self._expressive_name = "indextts2"
                logger.info("Hybrid TTS: loaded IndexTTS for high-emotion lines and QA repairs")
                return backend
            except Exception as exc:  # noqa: BLE001
                logger.warning("Hybrid TTS: IndexTTS unavailable (%s); using standard Chatterbox", exc)
        from autodub.device import resolve_device
        from autodub.tts.chatterbox import ChatterboxTTSBackend

        backend = ChatterboxTTSBackend(
            device=resolve_device(self.settings.device),
            sample_rate=self.settings.sample_rate,
            exaggeration=self.settings.chatterbox_exaggeration,
            cfg_weight=self.settings.chatterbox_cfg,
        )
        backend._load()
        self._expressive = backend
        self._expressive_name = "chatterbox"
        logger.info("Hybrid TTS: loaded standard Chatterbox for high-emotion lines and QA repairs")
        return backend

    def route_name(self, emotion: str, emotion_intensity: float, *, force_expressive: bool = False) -> str:
        if force_expressive or is_high_emotion(emotion, emotion_intensity):
            self._load_expressive()
            return self._expressive_name or "chatterbox"
        return "chatterbox-turbo"

    def synthesize(
        self,
        text: str,
        output_wav: Path,
        *,
        language: str,
        speaker_ref: Path | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float | None = None,
        emotion: str = "neutral",
        emotion_intensity: float = 0.4,
        emotion_ref: Path | None = None,
        target_duration: float | None = None,
        temperature: float | None = None,
        force_expressive: bool = False,
    ) -> Path:
        expressive = force_expressive or is_high_emotion(emotion, emotion_intensity)
        if not expressive:
            self._release_expressive()
            return self.turbo.synthesize(
                text,
                output_wav,
                language=language,
                speaker_ref=speaker_ref,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                emotion=emotion,
                emotion_intensity=emotion_intensity,
                emotion_ref=emotion_ref,
                target_duration=target_duration,
                temperature=temperature,
            )
        backend = self._load_expressive()
        mapped_exag, mapped_cfg = chatterbox_prosody(
            emotion,
            emotion_intensity,
            base_exaggeration=exaggeration,
            base_cfg=cfg_weight if cfg_weight is not None else 0.5,
        )
        mapped_exag = max(0.65, min(0.95, mapped_exag if mapped_exag >= 0.65 else 0.65 + 0.30 * float(emotion_intensity)))
        mapped_cfg = max(0.30, min(0.60, mapped_cfg if mapped_cfg <= 0.60 else 0.45))
        logger.info(
            "Hybrid TTS: routing %s intensity=%.2f line to %s",
            emotion,
            float(emotion_intensity),
            self._expressive_name,
        )
        return backend.synthesize(
            text,
            output_wav,
            language=language,
            speaker_ref=speaker_ref,
            exaggeration=mapped_exag,
            cfg_weight=mapped_cfg,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            emotion_ref=emotion_ref,
            target_duration=target_duration,
            temperature=temperature,
        )

    def _release_expressive(self) -> None:
        expressive = self._expressive
        self._expressive = None
        self._expressive_name = ""
        if expressive is not None:
            try:
                expressive.unload()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Hybrid TTS: failed to unload %s: %s", "expressive", exc)

    def unload(self) -> None:
        expressive = self._expressive
        self._expressive = None
        try:
            self.turbo.unload()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hybrid TTS: failed to unload turbo: %s", exc)
        if expressive is not None:
            try:
                expressive.unload()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Hybrid TTS: failed to unload expressive: %s", exc)


def build_expressive_tts(settings: Settings) -> TTSBackend:
    """TTS backend for QA repairs: never flat Chatterbox-Turbo."""
    if settings.backend == "stub" or settings.tts == "stub":
        from autodub.tts.stub import StubTTS

        return StubTTS(sample_rate=settings.sample_rate)
    if settings.tts == "indextts2" or (
        settings.tts == "chatterbox-turbo" and indextts_checkpoints_available(settings)
    ):
        try:
            from autodub.device import resolve_device
            from autodub.tts.indextts2 import IndexTTS2Backend

            model_dir = Path(settings.indextts_model_dir)
            if not model_dir.is_absolute():
                model_dir = Path(settings.models_dir) / "indextts2"
            return IndexTTS2Backend(
                model_dir=model_dir,
                cfg_path=settings.indextts_cfg_path or None,
                device=resolve_device(settings.device),
                sample_rate=settings.sample_rate,
                use_fp16=settings.indextts_fp16,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Expressive IndexTTS unavailable for QA repair (%s)", exc)
    from autodub.device import resolve_device
    from autodub.tts.chatterbox import ChatterboxTTSBackend

    return ChatterboxTTSBackend(
        device=resolve_device(settings.device),
        sample_rate=settings.sample_rate,
        exaggeration=max(0.65, float(settings.chatterbox_exaggeration)),
        cfg_weight=min(0.60, float(settings.chatterbox_cfg)),
    )
