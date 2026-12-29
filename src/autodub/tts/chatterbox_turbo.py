"""Chatterbox-Turbo zero-shot voice cloning (350M, 1-step distilled)."""

from __future__ import annotations

import hashlib
import inspect
import logging
import re
import warnings
from pathlib import Path

import numpy as np

from autodub.audio.ffmpeg import convert_to_wav
from autodub.audio.io import duration_seconds, load_wav, save_wav, to_mono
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


class _TokenRepetitionWatch(logging.Handler):
    """Catch Chatterbox's forcing-EOS / token_repetition log line."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.hit = False

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage().lower()
        if "token_repetition" in msg or "forcing eos" in msg:
            self.hit = True


def _repetition_warned(text: str) -> bool:
    lowered = (text or "").lower()
    return "token_repetition" in lowered or "forcing eos" in lowered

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
TURBO_MIN_PROMPT_S = 5.2
TURBO_TARGET_PROMPT_S = 6.0
TURBO_FALLBACK_AFTER = 3


class ChatterboxTurboTTSBackend(TTSBackend):
    name = "chatterbox-turbo"

    def __init__(
        self,
        device: str,
        sample_rate: int = 44100,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        inject_paralinguistics: bool = False,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.exaggeration = exaggeration
        self.cfg_weight = cfg_weight
        self.inject_paralinguistics = bool(inject_paralinguistics)
        self._model = None
        self._fallback: ChatterboxTTSBackend | None = None
        self._line_fallback: ChatterboxTTSBackend | None = None
        self._using_fallback = False
        self._turbo_failures = 0

    def _release_line_fallback(self) -> None:
        fallback = self._line_fallback
        self._line_fallback = None
        if fallback is not None:
            try:
                fallback.unload()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Chatterbox-Turbo failed to unload the line fallback: %s", exc)

    def _load(self) -> None:
        if self._model is not None or self._fallback is not None:
            return
        # A previous failed line may have left standard Chatterbox resident.
        self._release_line_fallback()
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

    def _release_turbo(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            from autodub.vram import unload

            unload(model)

    def _activate_fallback(self) -> None:
        self._release_turbo()
        fallback = ChatterboxTTSBackend(
            device=self.device,
            sample_rate=self.sample_rate,
            exaggeration=self.exaggeration,
            cfg_weight=self.cfg_weight,
        )
        try:
            fallback._load()
        except Exception as exc:
            self._fallback = None
            self._using_fallback = False
            self._turbo_failures = 0
            logger.warning(
                "Standard Chatterbox fallback failed to load (%s); the next line will try Turbo again",
                exc,
            )
            raise
        self._fallback = fallback
        self._using_fallback = True

    def _ensure_line_fallback(self) -> ChatterboxTTSBackend:
        if self._line_fallback is None:
            self._release_turbo()
            fallback = ChatterboxTTSBackend(
                device=self.device,
                sample_rate=self.sample_rate,
                exaggeration=self.exaggeration,
                cfg_weight=self.cfg_weight,
            )
            fallback._load()
            self._line_fallback = fallback
        return self._line_fallback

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
        try:
            spoken = self._synthesize_turbo(
                text,
                output_wav,
                language=language,
                speaker_ref=speaker_ref,
                emotion=emotion,
                emotion_intensity=emotion_intensity,
                emotion_ref=emotion_ref,
                temperature=temperature,
            )
            self._turbo_failures = 0
            return spoken
        except Exception as exc:
            self._turbo_failures += 1
            logger.warning(
                "Chatterbox-Turbo failed for this line (%s); falling back to standard ChatterboxTTS",
                exc,
            )
            fallback_kwargs = dict(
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
            if self._turbo_failures >= TURBO_FALLBACK_AFTER:
                logger.warning(
                    "Chatterbox-Turbo failed %s lines in a row; using standard Chatterbox for the rest of this worker",
                    self._turbo_failures,
                )
                self._activate_fallback()
                return self._fallback.synthesize(text, output_wav, **fallback_kwargs)
            try:
                return self._ensure_line_fallback().synthesize(text, output_wav, **fallback_kwargs)
            finally:
                # The fallback covers this line only. The next line tries Turbo again.
                self._release_line_fallback()

    def _synthesize_turbo(
        self,
        text: str,
        output_wav: Path,
        *,
        language: str,
        speaker_ref: Path | None,
        emotion: str,
        emotion_intensity: float,
        emotion_ref: Path | None,
        temperature: float | None,
    ) -> Path:
        assert self._model is not None
        spoken = inject_turbo_paralinguistics(
            text,
            emotion=emotion,
            intensity=emotion_intensity,
            enabled=self.inject_paralinguistics,
        )
        kwargs: dict = {}
        prompt = speaker_ref if speaker_ref and Path(speaker_ref).exists() else emotion_ref
        from autodub.emotion import is_high_emotion

        if is_high_emotion(emotion, emotion_intensity) and emotion_ref and Path(emotion_ref).exists():
            prompt = emotion_ref
        if prompt and Path(prompt).exists():
            kwargs["audio_prompt_path"] = str(ensure_turbo_audio_prompt(Path(prompt)))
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
                    if "temperature" in params:
                        # Lower temperature on retry: high exaggeration/temperature
                        # triggered token_repetition and garbled words.
                        call_kwargs["temperature"] = max(0.45, 0.7 - 0.08 * attempt)
                        call_kwargs = filter_turbo_generate_kwargs(generate, call_kwargs)
                watch = _TokenRepetitionWatch()
                chat_log = logging.getLogger("chatterbox")
                previous_level = chat_log.level
                previous_propagate = chat_log.propagate
                chat_log.addHandler(watch)
                chat_log.setLevel(logging.DEBUG)
                chat_log.propagate = False
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        wav = generate(candidate, **call_kwargs)
                    repeated = watch.hit or any(_repetition_warned(str(item.message)) for item in caught)
                    if repeated and attempt + 1 < CHATTERBOX_RETRY_ATTEMPTS:
                        logger.warning(
                            "Chatterbox-Turbo token_repetition for %r; retrying with safer sampling",
                            candidate,
                        )
                        last = RuntimeError("token_repetition")
                        continue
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
                finally:
                    chat_log.removeHandler(watch)
                    chat_log.setLevel(previous_level)
                    chat_log.propagate = previous_propagate
            if not is_short_utterance(text):
                break
        assert last is not None
        raise last

    def unload(self) -> None:
        fallback = self._fallback
        line_fallback = self._line_fallback
        model = self._model
        self._fallback = None
        self._line_fallback = None
        self._model = None
        if fallback is not None:
            fallback.unload()
        if line_fallback is not None:
            line_fallback.unload()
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


def inject_turbo_paralinguistics(
    text: str,
    *,
    emotion: str = "neutral",
    intensity: float = 0.4,
    enabled: bool = False,
) -> str:
    """Keep existing Turbo tags. Auto-inject audible cues only when opted in."""
    spoken = (text or "").strip()
    if not spoken or _TAG_RE.search(spoken) or not enabled:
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
        "surprised": "[gasp]",
        "playful": "[chuckle]",
        "tender": "[sigh]" if level >= 0.8 else "",
        "anxious": "[gasp]" if level >= 0.85 else "",
    }
    return mapping.get(name, "")


def wav_duration_s(path: Path) -> float:
    audio, sr = load_wav(path)
    return float(duration_seconds(audio, sr))


def ensure_turbo_audio_prompt(path: Path, *, min_s: float = TURBO_MIN_PROMPT_S, target_s: float = TURBO_TARGET_PROMPT_S) -> Path:
    """Return a prompt WAV that Turbo will accept (strictly longer than 5 seconds)."""
    path = Path(path)
    try:
        duration = wav_duration_s(path)
    except Exception:
        duration = 0.0
    if duration > float(min_s):
        return path
    cached = _turbo_prompt_cache_path(path)
    if cached.exists():
        try:
            if wav_duration_s(cached) > float(min_s):
                return cached
        except Exception:
            pass
    audio, sr = load_wav(path)
    looped = loop_prompt_audio(to_mono(audio), sr, target_s=max(float(target_s), float(min_s) + 0.05))
    save_wav(cached, looped, sr)
    logger.info(
        "Chatterbox-Turbo prompt %s was %.2fs; cached a %.2fs looped prompt at %s",
        path.name,
        duration,
        wav_duration_s(cached),
        cached.name,
    )
    return cached


def loop_prompt_audio(audio: np.ndarray, sample_rate: int, *, target_s: float = TURBO_TARGET_PROMPT_S) -> np.ndarray:
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return np.zeros(int(target_s * sample_rate), dtype=np.float32)
    need = int(round(float(target_s) * sample_rate))
    if mono.size >= need:
        return mono
    fade = min(int(0.04 * sample_rate), max(1, mono.size // 8))
    out = mono.copy()
    while out.size < need:
        piece = mono
        if fade > 1 and out.size > fade and piece.size > fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            mixed = out[-fade:] * (1.0 - ramp) + piece[:fade] * ramp
            out = np.concatenate([out[:-fade], mixed, piece[fade:]])
        else:
            out = np.concatenate([out, piece])
    if out.size < need:
        out = np.pad(out, (0, need - out.size))
    return out.astype(np.float32)


def _turbo_prompt_cache_path(path: Path) -> Path:
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
    return path.with_name(f"{path.stem}.turbo_prompt.{digest}.wav")


def _generate_param_names(generate) -> set[str]:
    try:
        return set(inspect.signature(generate).parameters)
    except (TypeError, ValueError):
        return set()
