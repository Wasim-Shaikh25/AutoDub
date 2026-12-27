"""Whisper's own translate task as an independent second draft.

NLLB translates the transcript text; Whisper's translate task listens to the audio
and writes English directly. When the two disagree the line is the one most worth
a second look, and the context pass sees both drafts. Optional (``whisper_draft``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav_slice
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

TARGET_SR = 16000


def _to_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr == TARGET_SR or mono.size == 0:
        return mono.astype(np.float32)
    n = int(round(mono.size * TARGET_SR / float(sr)))
    return np.interp(np.linspace(0, mono.size - 1, n), np.arange(mono.size), mono).astype(np.float32)


def whisper_translate_segments(
    vocals: Path,
    segments: list[DialogueSegment],
    *,
    source_lang: str,
    model_name: str = "large-v3",
    device: str = "cpu",
    compute_type: str = "int8",
    skip_ids: set[str] | None = None,
    pad_s: float = 0.15,
    model=None,
) -> dict[str, str]:
    """``{segment_id: english}`` for each dubbed, non-skipped segment. Empty on any failure."""
    skip_ids = skip_ids or set()
    todo = [s for s in segments if s.is_dubbed and s.id not in skip_ids and (s.text or "").strip()]
    if not todo:
        return {}
    owned = model is None
    if owned:
        try:
            from faster_whisper import WhisperModel

            # Turbo checkpoints do not support the translate task.
            model = WhisperModel(model_name.replace("large-v3-turbo", "large-v3"), device=device, compute_type=compute_type)
        except Exception as exc:  # noqa: BLE001
            logger.info("Whisper translate draft off (%s)", exc)
            return {}
    out: dict[str, str] = {}
    try:
        for seg in todo:
            try:
                audio, sr = load_wav_slice(vocals, max(0.0, seg.start - pad_s), seg.end + pad_s)
                clip = _to_16k_mono(audio, sr)
                if clip.size < TARGET_SR * 0.3:
                    continue
                parts, _info = model.transcribe(
                    clip, task="translate", language=source_lang, beam_size=3, vad_filter=False,
                    condition_on_previous_text=False,
                )
                text = " ".join(p.text.strip() for p in parts).strip()
                if text:
                    out[seg.id] = text
            except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the rest
                logger.debug("Whisper translate draft failed for %s: %s", seg.id, exc)
    finally:
        if owned:
            del model
    return out
