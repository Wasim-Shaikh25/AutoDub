"""Chatterbox Multilingual zero-shot voice cloning."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

from autodub.audio.ffmpeg import convert_to_wav
from autodub.audio.io import save_wav
from autodub.emotion import chatterbox_prosody
from autodub.gpu import clear_cuda_cache
from autodub.tts.base import TTSBackend
from autodub.vram import unload

logger = logging.getLogger(__name__)

CHATTERBOX_RETRY_ATTEMPTS = 4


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
        temperature: float | None = None,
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
        # Prefer the actor's own emotional clip when the line is charged;
        # otherwise clone identity from the speaker bank.
        prompt = speaker_ref if speaker_ref and Path(speaker_ref).exists() else emotion_ref
        from autodub.emotion import is_high_emotion

        if is_high_emotion(emotion, emotion_intensity) and emotion_ref and Path(emotion_ref).exists():
            prompt = emotion_ref
        if prompt and Path(prompt).exists():
            kwargs["audio_prompt_path"] = str(prompt)
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        wav = self._generate_with_retry(text, language=language, kwargs=kwargs)
        output_wav = Path(output_wav)
        raw = output_wav.with_suffix(".raw.wav")
        audio = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav
        sr = int(getattr(self._model, "sr", 24000))
        save_wav(raw, audio.squeeze(), sr)
        convert_to_wav(raw, output_wav, sample_rate=self.sample_rate, channels=1)
        raw.unlink(missing_ok=True)
        return output_wav

    def _generate_with_retry(self, text: str, *, language: str, kwargs: dict):
        """Retry transient Chatterbox sampling failures without aborting Stage 5."""
        last: BaseException | None = None
        generate = self._model.generate
        params = set()
        try:
            params = set(inspect.signature(generate).parameters)
        except (TypeError, ValueError):
            params = set()
        candidates = utterance_candidates(text)
        supported = {k: v for k, v in kwargs.items() if not params or k in params}
        for candidate in candidates:
            for attempt in range(CHATTERBOX_RETRY_ATTEMPTS):
                call_kwargs = dict(supported)
                if attempt:
                    _perturb_generation(attempt)
                    if "temperature" in params and "temperature" not in supported:
                        call_kwargs["temperature"] = 0.8 + 0.05 * attempt
                try:
                    if getattr(self, "_multilingual", False):
                        wav = generate(candidate, language_id=_chatterbox_lang(language), **call_kwargs)
                    else:
                        wav = generate(candidate, **call_kwargs)
                    if candidate != (text or "").strip():
                        logger.info("Chatterbox short-text fallback succeeded with %r", candidate)
                    return wav
                except (IndexError, RuntimeError, ValueError) as exc:
                    last = exc
                    logger.warning(
                        "Chatterbox generate failed for %r (attempt %s/%s): %s",
                        candidate,
                        attempt + 1,
                        CHATTERBOX_RETRY_ATTEMPTS,
                        exc,
                    )
                    clear_cuda_cache()
                    # One-word lines crash with an empty reduction dim; skip remaining
                    # identical retries and try a safer phrasing immediately.
                    if is_short_utterance(text) and _is_empty_reduction_error(exc):
                        break
            if not is_short_utterance(text):
                break
        assert last is not None
        raise last

    def unload(self) -> None:
        model = self._model
        self._model = None
        unload(model)


def _perturb_generation(attempt: int) -> None:
    seed = 17 + int(attempt) * 13
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        import random

        random.seed(seed)
    except Exception:
        pass


def is_short_utterance(text: str) -> bool:
    tokens = [tok for tok in (text or "").replace("…", " ").split() if tok.strip(".,!?;:\"'")]
    cleaned = (text or "").strip()
    return len(tokens) <= 1 or len(cleaned) <= 8


def utterance_candidates(text: str) -> list[str]:
    """Original text plus safer phrasings for 1-word Chatterbox crashes."""
    original = (text or "").strip() or "..."
    candidates = [original]
    if not is_short_utterance(original):
        return candidates
    stem = original.rstrip(".!?…,;: ")
    if not stem:
        stem = original
    extras = [
        f"{stem}!",
        f"{stem}?!",
        f"{stem}?",
        f"{stem}...",
        f"{stem}.",
        f"{stem}, {stem}.",
        f"Well, {stem}.",
        f"{stem} now.",
    ]
    seen = {original.lower()}
    for item in extras:
        key = item.lower()
        if key not in seen:
            candidates.append(item)
            seen.add(key)
    return candidates


def _is_empty_reduction_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "non-zero size" in text or "reduction dim" in text or "expected reduction" in text


def _chatterbox_lang(language: str) -> str:
    from autodub.languages import chatterbox_language_id, is_supported_target_language, normalize_lang

    code = normalize_lang(language, default="en")
    if is_supported_target_language(code):
        return chatterbox_language_id(code)
    logger.warning("Unsupported Chatterbox language %r; using English language_id", language)
    return "en"
