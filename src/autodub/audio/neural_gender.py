"""Optional neural voice-gender voter (a third opinion beside pitch and formants).

Loads a Hugging Face audio-classification model on first use. If ``transformers``
or the weights are unavailable it abstains, so dubbing never depends on it.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from autodub.audio.diarize import GENDER_FEMALE, GENDER_MALE
from autodub.audio.speaker_evidence import Vote, _speaker_audio

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
TARGET_SR = 16000

# classify(audio_16k_mono) -> {"male": p, "female": p}
Classifier = Callable[[np.ndarray], dict]


def _resample(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR or audio.size == 0:
        return audio.astype(np.float32)
    n = int(round(audio.size * TARGET_SR / float(sr)))
    return np.interp(np.linspace(0, audio.size - 1, n), np.arange(audio.size), audio).astype(np.float32)


def load_hf_classifier(model_id: str = DEFAULT_MODEL, *, device: str = "cpu", cache_dir: str | None = None) -> Classifier | None:
    try:
        from transformers import pipeline
    except Exception as exc:  # noqa: BLE001
        logger.info("Neural gender voter off (transformers unavailable: %s)", exc)
        return None
    try:
        pipe = pipeline(
            "audio-classification",
            model=model_id,
            device=0 if device == "cuda" else -1,
            model_kwargs={"cache_dir": cache_dir} if cache_dir else {},
        )
    except Exception as exc:  # noqa: BLE001 - offline or missing weights
        logger.info("Neural gender voter off (%s)", exc)
        return None

    def classify(audio: np.ndarray) -> dict:
        out: dict[str, float] = {"male": 0.0, "female": 0.0}
        for item in pipe({"array": audio, "sampling_rate": TARGET_SR}, top_k=4):
            label = str(item.get("label", "")).lower()
            if "female" in label or label in {"f", "woman"}:
                out["female"] += float(item["score"])
            elif "male" in label or label in {"m", "man"}:
                out["male"] += float(item["score"])
        return out

    return classify


def make_neural_voter(classify: Classifier, *, max_weight: float = 2.0, min_conf: float = 0.7):
    """Wrap a classifier as a voter; abstains on short or uncertain audio."""

    def voter(speaker, segs, mono, sr):
        audio = _speaker_audio(segs, mono, sr, max_s=10.0)
        if audio.size < sr * 1.5:
            return None
        probs = classify(_resample(audio, sr))
        male, female = float(probs.get("male", 0.0)), float(probs.get("female", 0.0))
        total = male + female
        if total <= 0:
            return None
        conf = max(male, female) / total
        if conf < min_conf:
            return None
        gender = GENDER_MALE if male > female else GENDER_FEMALE
        return Vote("neural", gender, round(max_weight * (conf - 0.5) * 2.0, 3), f"p={conf:.2f}")

    return voter
