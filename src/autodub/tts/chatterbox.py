"""Chatterbox Multilingual zero-shot voice cloning."""

from __future__ import annotations

import logging
from pathlib import Path

from autodub.audio.ffmpeg import convert_to_wav
from autodub.audio.io import save_wav
from autodub.emotion import chatterbox_prosody
from autodub.tts.base import TTSBackend
from autodub.vram import unload

logger = logging.getLogger(__name__)


class ChatterboxTTSBackend(TTSBackend):
    name = "chatterbox"

    def __init__(
        self,
        device: str,
        sample_rate: int = 44100,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.exaggeration = exaggeration
        self.cfg_weight = cfg_weight
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading Chatterbox Multilingual on %s", self.device)
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            self._model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
            self._multilingual = True
            return
        except Exception as exc:
            logger.info("Multilingual Chatterbox unavailable (%s); trying base model", exc)
        from chatterbox.tts import ChatterboxTTS

        self._model = ChatterboxTTS.from_pretrained(device=self.device)
        self._multilingual = False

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
    ) -> Path:
        self._load()
        assert self._model is not None
        mapped_exag, mapped_cfg = chatterbox_prosody(
            emotion,
            emotion_intensity,
            base_exaggeration=exaggeration if exaggeration is not None else self.exaggeration,
            base_cfg=cfg_weight if cfg_weight is not None else self.cfg_weight,
        )
        kwargs = {
            "exaggeration": mapped_exag,
            "cfg_weight": mapped_cfg,
        }
        # Identity comes from the speaker bank clip. A per-line original vocal
        # can stand in only when no speaker reference exists.
        prompt = speaker_ref if speaker_ref and Path(speaker_ref).exists() else emotion_ref
        if prompt and Path(prompt).exists():
            kwargs["audio_prompt_path"] = str(prompt)
        if getattr(self, "_multilingual", False):
            wav = self._model.generate(text, language_id=_chatterbox_lang(language), **kwargs)
        else:
            wav = self._model.generate(text, **kwargs)
        output_wav = Path(output_wav)
        raw = output_wav.with_suffix(".raw.wav")
        audio = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav
        sr = int(getattr(self._model, "sr", 24000))
        save_wav(raw, audio.squeeze(), sr)
        convert_to_wav(raw, output_wav, sample_rate=self.sample_rate, channels=1)
        raw.unlink(missing_ok=True)
        return output_wav

    def unload(self) -> None:
        model = self._model
        self._model = None
        unload(model)


def _chatterbox_lang(language: str) -> str:
    mapping = {
        "en": "en",
        "ko": "ko",
        "ja": "ja",
        "zh": "zh",
        "es": "es",
        "fr": "fr",
        "de": "de",
    }
    return mapping.get((language or "en").lower(), "en")
