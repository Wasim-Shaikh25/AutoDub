"""RMS / dB helpers for intensity-preserving dialogue layers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, rms, save_wav, to_mono
from autodub.models import LAYER_BACKGROUND_SPEECH, LAYER_FOREGROUND

# Dialogue must stay intelligible even when Demucs stems or padded windows
# report a quiet original_db. Cinema beds often sit near -25 dB RMS.
FG_FLOOR_DB = -22.0
BG_FLOOR_DB = -30.0
FG_SMR_DB = 10.5
BG_SMR_DB = 4.0
BG_BELOW_FG_DB = 8.5
MAX_DIALOGUE_DB = -12.0


def rms_to_db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-8))


def db_to_rms(value: float) -> float:
    return float(10 ** (float(value) / 20.0))


def measure_rms_db(path: Path | str) -> tuple[float, float]:
    audio, _sr = load_wav(path)
    energy = rms(audio)
    return energy, rms_to_db(energy)


def active_speech_rms(
    mono: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 20.0,
    active_ratio: float = 0.18,
) -> float:
    """RMS of frames that actually contain speech, ignoring silence padding."""
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    if clip.size == 0:
        return 0.0
    hop = max(1, int(sr * frame_ms / 1000.0))
    n_full = int(clip.size // hop)
    rem = int(clip.size % hop)
    chunks: list[np.ndarray] = []
    if n_full:
        frames = clip[: n_full * hop].reshape(n_full, hop)
        chunks.append(np.sqrt(np.mean(np.square(frames), axis=1)))
    if rem:
        chunks.append(np.array([np.sqrt(np.mean(np.square(clip[n_full * hop :])))], dtype=np.float64))
    if not chunks:
        return 0.0
    energies = np.concatenate(chunks).astype(np.float32)
    if energies.size == 0:
        return 0.0
    peak = float(np.max(energies))
    if peak <= 1e-8:
        return 0.0
    floor = max(peak * active_ratio, float(np.percentile(energies, 35)))
    active = energies[energies >= floor]
    if active.size == 0:
        active = energies
    # Median active-frame RMS is stable when a window is mostly silence.
    return float(np.median(active))


def active_speech_db(mono: np.ndarray, sr: int) -> float:
    return rms_to_db(active_speech_rms(mono, sr))


def dialogue_target_db(
    layer: str,
    original_db: float,
    *,
    bed_db: float | None = None,
    fg_ref_db: float | None = None,
    fg_floor_db: float = FG_FLOOR_DB,
    bg_floor_db: float = BG_FLOOR_DB,
    fg_smr_db: float = FG_SMR_DB,
    bg_smr_db: float = BG_SMR_DB,
    bg_below_fg_db: float = BG_BELOW_FG_DB,
) -> float:
    """Keep original colour when it is already loud enough; otherwise lift to a floor."""
    original = float(original_db)
    if (layer or LAYER_FOREGROUND) == LAYER_BACKGROUND_SPEECH:
        target = max(original, bg_floor_db)
        if bed_db is not None:
            target = max(target, float(bed_db) + bg_smr_db)
        if fg_ref_db is not None:
            target = min(target, float(fg_ref_db) - float(bg_below_fg_db))
        # Depth: background stays below the foreground floor when possible.
        target = min(target, fg_floor_db - 3.0)
        # Never attenuate a line that was already louder than the safety ceiling.
        return float(min(max(MAX_DIALOGUE_DB, original), target))
    target = max(original, fg_floor_db)
    if bed_db is not None:
        target = max(target, float(bed_db) + fg_smr_db)
    return float(min(max(MAX_DIALOGUE_DB, original), target))


def match_intensity(
    src: Path,
    dst: Path,
    *,
    target_rms: float | None = None,
    target_db: float | None = None,
    peak_limit: float = 0.99,
) -> tuple[float, float]:
    """Scale a clip so its RMS matches the original layer intensity."""
    audio, sr = load_wav(src)
    current = rms(audio)
    if target_rms is None:
        if target_db is None:
            save_wav(dst, audio, sr)
            return current, rms_to_db(current)
        target_rms = db_to_rms(target_db)
    target_rms = max(float(target_rms), 1e-6)
    if current <= 1e-8:
        save_wav(dst, audio, sr)
        return current, rms_to_db(current)
    scaled = audio * (target_rms / current)
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    if peak > peak_limit:
        scaled *= peak_limit / peak
    save_wav(dst, scaled, sr)
    out_rms = rms(scaled)
    return out_rms, rms_to_db(out_rms)


def slice_rms(mono: np.ndarray, sr: int, start: float, end: float) -> float:
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    clip = mono[a:b]
    if clip.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(to_mono(clip)))))


def slice_db(mono: np.ndarray, sr: int, start: float, end: float) -> float:
    return rms_to_db(slice_rms(mono, sr, start, end))
