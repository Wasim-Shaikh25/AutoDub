"""IndexTTS2 zero-shot cloning with emotion and duration conditioning."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

from autodub.audio.ffmpeg import convert_to_wav
from autodub.languages import indextts_label
from autodub.emotion import clamp_intensity, indextts_emotion_vector
from autodub.tts.base import TTSBackend
from autodub.vram import unload

logger = logging.getLogger(__name__)


class IndexTTS2Backend(TTSBackend):
    name = "indextts2"

    def __init__(
        self,
        model_dir: Path | str,
        *,
        cfg_path: str | None = None,
        device: str = "cuda",
        sample_rate: int = 44100,
        use_fp16: bool = True,
        model: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cfg_path = cfg_path or str(self.model_dir / "config.yaml")
        self.device = device
        self.sample_rate = sample_rate
        self.use_fp16 = use_fp16
        self._model = model

    def _load(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading IndexTTS2 from %s", self.model_dir)
        IndexTTS2 = None
        last_error: Exception | None = None
        for module_name, attr in (
            ("indextts.infer_v2_5", "IndexTTS2"),
            ("indextts.infer_v2", "IndexTTS2"),
            ("indextts.infer_indextts2", "IndexTTS2"),
            ("indextts.infer", "IndexTTS"),
        ):
            try:
                module = __import__(module_name, fromlist=[attr])
                IndexTTS2 = getattr(module, attr)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if IndexTTS2 is None:
            raise RuntimeError(f"IndexTTS2/2.5 is not installed ({last_error})")
        self._model = IndexTTS2(
            cfg_path=self.cfg_path,
            model_dir=str(self.model_dir),
            use_fp16=self.use_fp16 and self.device == "cuda",
        )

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
        if not speaker_ref or not Path(speaker_ref).exists():
            raise RuntimeError("IndexTTS2 needs a speaker reference clip for zero-shot cloning")

        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        raw = output_wav.with_suffix(".raw.wav")
        kwargs = build_indextts_infer_kwargs(
            self._model.infer,
            text=text,
            output_path=raw,
            speaker_ref=Path(speaker_ref),
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            emotion_ref=emotion_ref,
            target_duration=target_duration,
            language=language,
        )
        from autodub.retry import retry_call

        retry_call(lambda: self._model.infer(**kwargs), attempts=3, backoff_s=0.35, label="indextts2 infer")
        if not raw.exists():
            raise RuntimeError("IndexTTS2 did not write an output wav")
        convert_to_wav(raw, output_wav, sample_rate=self.sample_rate, channels=1)
        raw.unlink(missing_ok=True)
        return output_wav

    def unload(self) -> None:
        model = self._model
        self._model = None
        unload(model)


def build_indextts_infer_kwargs(
    infer_fn: Any,
    *,
    text: str,
    output_path: Path,
    speaker_ref: Path,
    emotion: str,
    emotion_intensity: float,
    emotion_ref: Path | None,
    target_duration: float | None,
    language: str,
) -> dict[str, Any]:
    """Build infer() kwargs for official IndexTTS2, 2.5, or duration-control forks."""
    intensity = clamp_intensity(emotion_intensity)
    kwargs: dict[str, Any] = {
        "spk_audio_prompt": str(speaker_ref),
        "text": text,
        "output_path": str(output_path),
        "verbose": False,
    }
    params = _param_names(infer_fn)

    if emotion_ref and Path(emotion_ref).exists() and _accepts(params, "emo_audio_prompt"):
        kwargs["emo_audio_prompt"] = str(emotion_ref)
        if _accepts(params, "emo_alpha"):
            kwargs["emo_alpha"] = intensity
    if _accepts(params, "emo_vector"):
        kwargs["emo_vector"] = indextts_emotion_vector(emotion, intensity)
    if _accepts(params, "emo_alpha") and "emo_alpha" not in kwargs:
        kwargs["emo_alpha"] = intensity

    if target_duration and target_duration > 0:
        if _accepts(params, "target_dur"):
            kwargs["target_dur"] = float(target_duration)
            if _accepts(params, "use_speed"):
                kwargs["use_speed"] = True
        elif _accepts(params, "duration_factor"):
            kwargs["duration_factor"] = duration_factor_for(text, target_duration)

    if _accepts(params, "lang"):
        kwargs["lang"] = indextts_label(language)
    return kwargs


def duration_factor_for(text: str, target_duration: float) -> float:
    """Estimate IndexTTS-2.5 duration_factor from a target window (clamped 0.5–2.0)."""
    words = max(1, len([w for w in text.split() if w]))
    estimated = max(0.35, words * 0.36)
    factor = float(target_duration) / estimated
    return round(max(0.5, min(2.0, factor)), 3)


def _param_names(infer_fn: Any) -> set[str] | None:
    try:
        signature = inspect.signature(infer_fn)
    except (TypeError, ValueError):
        return None
    names = set(signature.parameters)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        names.add("**")
    return names


def _accepts(params: set[str] | None, name: str) -> bool:
    if params is None:
        return True
    # Do not treat **generation_kwargs as support for duration/emotion flags.
    # Official IndexTTS2 swallows unknown kwargs into GPT generate().
    return name in params


def _indextts_lang(language: str) -> str:
    # Back-compat alias; the map now lives in autodub.languages.indextts_label.
    return indextts_label(language)
