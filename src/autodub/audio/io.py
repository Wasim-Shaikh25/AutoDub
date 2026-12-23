"""WAV I/O helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def load_wav(path: Path | str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return audio, int(sr)


def load_wav_slice(path: Path | str, start_s: float, end_s: float) -> tuple[np.ndarray, int]:
    """Read only ``[start_s, end_s)`` from a WAV without loading the whole file."""
    info = sf.info(str(path))
    sr = int(info.samplerate)
    start = max(0, int(round(float(start_s) * sr)))
    stop = max(start, int(round(float(end_s) * sr)))
    frames = max(0, min(int(info.frames) - start, stop - start))
    if frames <= 0:
        channels = max(1, int(info.channels) or 1)
        return np.zeros((0, channels), dtype=np.float32), sr
    audio, sr = sf.read(str(path), start=start, frames=frames, always_2d=True, dtype="float32")
    return audio, int(sr)


def save_wav(path: Path | str, audio: np.ndarray, sample_rate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1.0:
        data = data / peak
    sf.write(str(path), data, sample_rate, subtype="PCM_16")
    return path


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32)
    return audio.mean(axis=1).astype(np.float32)


def to_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return np.stack([audio, audio], axis=1).astype(np.float32)
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1).astype(np.float32)
    return audio[:, :2].astype(np.float32)


def duration_seconds(audio: np.ndarray, sample_rate: int) -> float:
    frames = audio.shape[0]
    return frames / float(sample_rate)


def rms(audio: np.ndarray) -> float:
    mono = to_mono(audio)
    if mono.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(mono))))
