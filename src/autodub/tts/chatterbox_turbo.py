"""Chatterbox-Turbo zero-shot voice cloning (350M, 1-step distilled)."""

from __future__ import annotations

import inspect
import logging
import re
from pathlib import Path

from autodub.audio.ffmpeg import convert_to_wav
from autodub.audio.io import save_wav
from autodub.gpu import clear_cuda_cache
from autodub.tts.base import TTSBackend
from autodub.tts.chatterbox import (
    CHATTERBOX_RETRY_ATTEMPTS,
    ChatterboxTTSBackend,
    _is_empty_reduction_error,
    _perturb_generation,
    is_short_utterance,
    utterance_candidates,
)
from autodub.vram import unload

logger = logging.getLogger(__name__)

# Official Turbo sound tags. Emotion/delivery tags exist in the tokenizer but
# the PyTorch decoder currently ignores them, so we only inject the audible set.
TURBO_PARALINGUISTIC_TAGS = (
    "[clear throat]",
    "[sigh]",
    "[shush]",
    "[cough]",
    "[groan]",
    "[sniff]",
    "[gasp]",
    "[chuckle]",
    "[laugh]",
)
_TAG_RE = re.compile(
    r"\[(?:clear throat|sigh|shush|cough|groan|sniff|gasp|chuckle|laugh)\]",
    re.I,
)
# Standard Chatterbox kwargs that Turbo either ignores or does not accept.
_TURBO_BLOCKED_KWARGS = {"language_id", "cfg_weight", "exaggeration", "min_p"}


class ChatterboxTurboTTSBackend(TTSBackend):
    name = "chatterbox-turbo"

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
        self._fallback: ChatterboxTTSBackend | None = None
        self._using_fallback = False

    def _load(self) -> None:
        if self._model is not None or self._fallback is not None:
            return
        logger.info("Loading Chatterbox-Turbo on %s", self.device)
        try:
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            self._model = ChatterboxTurboTTS.from_pretrained(device=self.device)
            self._using_fallback = False
            return
        except Exception as exc:
            logger.warning(
                "ChatterboxTurboTTS unavailable (%s); falling back to standard ChatterboxTTS",
                exc,
            )
        self._activate_fallback()

    def _activate_fallback(self) -> None:
        self._model = None
        self._using_fallback = True
        fallback = ChatterboxTTSBackend(
            device=self.device,
            sample_rate=self.sample_rate,
            exaggeration=self.exaggeration,
            cfg_weight=self.cfg_weight,
        )
        fallback._load()
        self._fallback = fallback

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
    ) -> Path:
        self._load()
        if self._fallback is not None:
            return self._fallback.synthesize(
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
        assert self._model is not None
        spoken = inject_turbo_paralinguistics(text, emotion=emotion, intensity=emotion_intensity)
        kwargs: dict = {}
        prompt = speaker_ref if speaker_ref and Path(speaker_ref).exists() else emotion_ref
        if prompt and Path(prompt).exists():
            kwargs["audio_prompt_path"] = str(prompt)
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        wav = self._generate_with_retry(spoken, kwargs=kwargs)
        output_wav = Path(output_wav)
        raw = output_wav.with_suffix(".raw.wav")
        audio = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav
        sr = int(getattr(self._model, "sr", 24000))
        save_wav(raw, audio.squeeze(), sr)
        convert_to_wav(raw, output_wav, sample_rate=self.sample_rate, channels=1)
        raw.unlink(missing_ok=True)
        return output_wav

    def _generate_with_retry(self, text: str, *, kwargs: dict):
        last: BaseException | None = None
        generate = self._model.generate
        supported = filter_turbo_generate_kwargs(generate, kwargs)
        candidates = utterance_candidates(text)
        params = _generate_param_names(generate)
        for candidate in candidates:
            for attempt in range(CHATTERBOX_RETRY_ATTEMPTS):
                call_kwargs = dict(supported)
                if attempt:
                    _perturb_generation(attempt)
                    if "temperature" in params and "temperature" not in supported:
                        call_kwargs["temperature"] = 0.8 + 0.05 * attempt
                        call_kwargs = filter_turbo_generate_kwargs(generate, call_kwargs)
                try:
                    wav = generate(candidate, **call_kwargs)
                    if candidate != (text or "").strip():
                        logger.info("Chatterbox-Turbo short-text fallback succeeded with %r", candidate)
                    return wav
                except (IndexError, RuntimeError, ValueError, AssertionError) as exc:
                    last = exc
                    logger.warning(
                        "Chatterbox-Turbo generate failed for %r (attempt %s/%s): %s",
                        candidate,
                        attempt + 1,
                        CHATTERBOX_RETRY_ATTEMPTS,
                        exc,
                    )
                    clear_cuda_cache()
                    if is_short_utterance(text) and _is_empty_reduction_error(exc):
                        break
            if not is_short_utterance(text):
                break
        assert last is not None
        raise last

    def unload(self) -> None:
        fallback = self._fallback
        model = self._model
        self._fallback = None
        self._model = None
        if fallback is not None:
            fallback.unload()
        unload(model)


def filter_turbo_generate_kwargs(generate, kwargs: dict) -> dict:
    """Keep only kwargs that ChatterboxTurboTTS.generate actually accepts."""
    params = _generate_param_names(generate)
    filtered = {}
    for key, value in (kwargs or {}).items():
        if key in _TURBO_BLOCKED_KWARGS:
            continue
        if params and key not in params:
            continue
        filtered[key] = value
    return filtered


def inject_turbo_paralinguistics(text: str, *, emotion: str = "neutral", intensity: float = 0.4) -> str:
    """Keep existing Turbo tags and add a cue when the line is strongly emotional."""
    spoken = (text or "").strip()
    if not spoken or _TAG_RE.search(spoken):
        return spoken
    tag = turbo_tag_for_emotion(emotion, intensity)
    if not tag:
        return spoken
    return f"{tag} {spoken}"


def turbo_tag_for_emotion(emotion: str, intensity: float) -> str:
    name = (emotion or "neutral").strip().lower()
    level = float(intensity or 0.0)
    if level < 0.62:
        return ""
    mapping = {
        "happy": "[chuckle]",
        "excited": "[laugh]" if level >= 0.85 else "[chuckle]",
        "sad": "[sigh]",
        "fearful": "[gasp]",
        "whisper": "[sigh]",
        "angry": "[groan]" if level >= 0.88 else "",
        "urgent": "[gasp]" if level >= 0.9 else "",
    }
    return mapping.get(name, "")


def _generate_param_names(generate) -> set[str]:
    try:
        return set(inspect.signature(generate).parameters)
    except (TypeError, ValueError):
        return set()
