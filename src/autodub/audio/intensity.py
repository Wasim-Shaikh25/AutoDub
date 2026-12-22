"""RMS / dB helpers for intensity-preserving dialogue layers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, rms, save_wav, to_mono


def rms_to_db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-8))


def db_to_rms(value: float) -> float:
    return float(10 ** (float(value) / 20.0))


def measure_rms_db(path: Path | str) -> tuple[float, float]:
    audio, _sr = load_wav(path)
    energy = rms(audio)
    return energy, rms_to_db(energy)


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
