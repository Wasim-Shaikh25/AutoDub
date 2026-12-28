"""Three-layer vocal classification: foreground, background speech, ambient bed."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autodub.audio.intensity import active_speech_rms, dialogue_target_db, rms_to_db
from autodub.audio.io import load_wav, to_mono
from autodub.models import (
    LAYER_AMBIENT_BED,
    LAYER_BACKGROUND_SPEECH,
    LAYER_FOREGROUND,
    DialogueSegment,
)


def classify_vocal_layers(
    segments: list[DialogueSegment],
    vocals_path: Path,
    *,
    fg_snr_db: float = 8.0,
    bg_speech_snr_db: float = 3.0,
    asr_min_logprob: float = -1.0,
    asr_max_no_speech: float = 0.45,
    min_foreground_s: float = 0.28,
    quieter_than_fg_db: float = 6.0,
) -> list[DialogueSegment]:
    """Assign each ASR segment to Layer 1, 2, or 3 and record original intensity."""
    audio, sr = load_wav(vocals_path)
    mono = to_mono(audio)
    noise = _noise_floor(mono, sr)
    measured: list[tuple[DialogueSegment, float, float, float]] = []
    for seg in segments:
        clip = _slice(mono, sr, seg.start, seg.end)
        # Active-speech RMS ignores silence padding that diluted the live-run
        # original_db values down to -35..-51 dB and buried every dubbed line.
        energy = active_speech_rms(clip, sr)
        snr = 20.0 * math.log10((energy + 1e-8) / (noise + 1e-8))
        measured.append((seg, energy, rms_to_db(energy), snr))

    fg_level_db = _foreground_reference_db(measured, fg_snr_db=fg_snr_db)
    classified: list[DialogueSegment] = []
    for seg, energy, energy_db, snr in measured:
        updated = DialogueSegment.from_dict(seg.to_dict())
        updated.rms = float(energy)
        updated.rms_db = float(energy_db)
        updated.snr_db = float(snr)
        updated.original_db = float(energy_db)
        updated.target_db = float(energy_db)
        if getattr(seg, "origin", "") == "uncovered" and (seg.layer or ""):
            updated.layer = seg.layer
            updated.role = seg.layer
            if seg.original_db:
                updated.original_db = float(seg.original_db)
            if seg.is_dubbed:
                updated.target_db = float(seg.original_db or energy_db)
            classified.append(updated)
            continue
        intelligible = _asr_intelligible(
            updated,
            asr_min_logprob=asr_min_logprob,
            asr_max_no_speech=asr_max_no_speech,
        )
        quieter = (fg_level_db - energy_db) >= quieter_than_fg_db
        if _looks_like_laugh_or_murmur(updated) or not intelligible:
            layer = LAYER_AMBIENT_BED
        elif snr >= fg_snr_db and updated.duration >= min_foreground_s and not quieter:
            layer = LAYER_FOREGROUND
        elif intelligible and (snr >= bg_speech_snr_db or quieter or snr >= fg_snr_db):
            # Quieter but still clearly transcribed speech stays Layer 2.
            if quieter or snr < fg_snr_db:
                layer = LAYER_BACKGROUND_SPEECH
            else:
                layer = LAYER_FOREGROUND
        else:
            layer = LAYER_AMBIENT_BED
        if updated.duration < min_foreground_s and layer == LAYER_FOREGROUND and snr < fg_snr_db + 3.0:
            layer = LAYER_BACKGROUND_SPEECH if intelligible else LAYER_AMBIENT_BED
        updated.layer = layer
        updated.role = layer
        if updated.is_dubbed:
            # Floor quiet/sparse windows so Stage 5 cannot crush TTS to silence.
            updated.target_db = dialogue_target_db(layer, energy_db)
            updated.rms = max(float(energy), 10 ** (updated.target_db / 20.0))
        classified.append(updated)
    return classified


def classify_vocal_roles(*args, **kwargs) -> list[DialogueSegment]:
    """Backward-compatible alias for three-layer classification."""
    return classify_vocal_layers(*args, **kwargs)


def dubbed_segments(segments: list[DialogueSegment]) -> list[DialogueSegment]:
    return [s for s in segments if s.is_dubbed]


def foreground_segments(segments: list[DialogueSegment]) -> list[DialogueSegment]:
    return [s for s in segments if s.is_foreground]


def background_speech_segments(segments: list[DialogueSegment]) -> list[DialogueSegment]:
    return [s for s in segments if s.is_background_speech]


def ambient_segments(segments: list[DialogueSegment]) -> list[DialogueSegment]:
    return [s for s in segments if s.is_ambient_bed]


def _foreground_reference_db(
    measured: list[tuple[DialogueSegment, float, float, float]],
    *,
    fg_snr_db: float,
) -> float:
    dbs = [db for _seg, _rms, db, _snr in measured]
    if not dbs:
        return -20.0
    peak = max(dbs)
    # Use the loud cluster, not every high-SNR segment. Quiet intelligible
    # chatter can still have high SNR against digital silence.
    loud = [db for db in dbs if peak - db <= 6.0]
    if not loud:
        loud = dbs
    return float(np.median(loud))


def _asr_intelligible(
    seg: DialogueSegment,
    *,
    asr_min_logprob: float,
    asr_max_no_speech: float,
) -> bool:
    text = (seg.text or "").strip()
    if not text:
        return False
    if seg.no_speech_prob and seg.no_speech_prob >= asr_max_no_speech:
        return False
    if seg.avg_logprob and seg.avg_logprob < asr_min_logprob:
        return False
    words = [w for w in text.split() if w.strip(".,!?")]
    if words:
        return True
    # CJK and other unspaced scripts still count as intelligible text.
    return len(text) >= 2


def _noise_floor(mono: np.ndarray, sr: int) -> float:
    hop = max(1, int(0.02 * sr))
    values = []
    for i in range(0, len(mono), hop):
        frame = mono[i : i + hop]
        if frame.size:
            values.append(float(np.sqrt(np.mean(np.square(frame)))))
    if not values:
        return 1e-4
    return max(1e-4, float(np.percentile(values, 20)))


def _slice(mono: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    return mono[a:b]


def _looks_like_laugh_or_murmur(seg: DialogueSegment) -> bool:
    text = (seg.text or "").strip().lower()
    if not text:
        return True
    tokens = {
        "ha",
        "hah",
        "haha",
        "hahaha",
        "heh",
        "hmm",
        "uh",
        "um",
        "oh",
        "ah",
        "laugh",
        "laughter",
        "mm",
        "mmm",
    }
    words = [w.strip(".,!?") for w in text.split() if w.strip(".,!?")]
    if words and all(w in tokens for w in words) and seg.duration < 1.6:
        return True
    return False
