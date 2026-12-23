"""Broadcast vocal compression, peak limiting, and envelope followers."""

from __future__ import annotations

import numpy as np

from autodub.audio.intensity import db_to_rms, rms_to_db
from autodub.audio.io import to_mono
from autodub.audio.vad import frame_rms_envelope


def compress_vocals(
    audio: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -18.0,
    ratio: float = 2.4,
    attack_ms: float = 12.0,
    release_ms: float = 90.0,
    makeup_db: float = 1.6,
    knee_db: float = 4.0,
) -> np.ndarray:
    """Gentle feed-forward compressor that keeps emotional contour intact."""
    clip = np.asarray(audio, dtype=np.float32)
    if clip.size == 0 or sr <= 0:
        return clip
    mono = to_mono(clip)
    env, hop_s = frame_rms_envelope(mono, sr, frame_ms=5.0)
    if env.size == 0:
        return clip
    smoothed = _hop_envelope(env, hop_s, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(smoothed, 1e-8))
    thresh = float(threshold_db)
    knee = max(0.1, float(knee_db))
    ratio = max(1.0, float(ratio))
    over = env_db - thresh
    gain_db = np.zeros_like(env_db)
    below = over <= -knee / 2.0
    above = over >= knee / 2.0
    mid = ~(below | above)
    gain_db[above] = over[above] * (1.0 / ratio - 1.0)
    if np.any(mid):
        x = over[mid] + knee / 2.0
        gain_db[mid] = ((1.0 / ratio - 1.0) * (x ** 2)) / (2.0 * knee)
    gain_db += float(makeup_db)
    gain = np.power(10.0, gain_db / 20.0).astype(np.float32)
    sample_gain = _upsample_gain(gain, clip.shape[0], sr, hop_s)
    if clip.ndim == 1:
        return (clip * sample_gain).astype(np.float32)
    return (clip * sample_gain[:, None]).astype(np.float32)


def soft_limit(audio: np.ndarray, *, ceiling: float = 0.89, knee: float = 0.08) -> np.ndarray:
    """Soft peak limiter so shouts never clip or blast the listener."""
    clip = np.asarray(audio, dtype=np.float32)
    if clip.size == 0:
        return clip
    ceiling = max(0.1, min(0.99, float(ceiling)))
    knee = max(0.01, float(knee))
    mag = np.abs(clip)
    thresh = ceiling - knee
    limited = clip.copy()
    over = mag > thresh
    if np.any(over):
        excess = mag[over] - thresh
        shaped = thresh + knee * np.tanh(excess / knee)
        limited[over] = np.sign(clip[over]) * shaped
    hard = float(np.max(np.abs(limited))) if limited.size else 0.0
    if hard > ceiling:
        limited *= ceiling / hard
    return limited.astype(np.float32)


def envelope_follower(
    detector: np.ndarray,
    sr: int,
    *,
    attack_ms: float = 100.0,
    release_ms: float = 280.0,
) -> np.ndarray:
    """Hop-based envelope with independent attack and release times."""
    x = np.asarray(detector, dtype=np.float32).reshape(-1)
    if x.size == 0 or sr <= 0:
        return x
    hop = max(1, int(round(0.005 * sr)))
    n_frames = int(np.ceil(x.size / hop))
    frames = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        sl = x[i * hop : min(x.size, (i + 1) * hop)]
        frames[i] = float(np.max(sl)) if sl.size else 0.0
    hop_s = hop / float(sr)
    smoothed = _hop_envelope(frames, hop_s, attack_ms=attack_ms, release_ms=release_ms)
    return _upsample_gain(smoothed, x.size, sr, hop_s)


def speech_activity_envelope(
    speech: np.ndarray,
    sr: int,
    *,
    attack_ms: float = 100.0,
    release_ms: float = 280.0,
    floor: float = 0.012,
) -> np.ndarray:
    """0–1 envelope that rises quickly with speech and falls smoothly after it."""
    mono = np.abs(to_mono(np.asarray(speech, dtype=np.float32)))
    env = envelope_follower(mono, sr, attack_ms=attack_ms, release_ms=release_ms)
    peak = float(np.percentile(env, 95)) if env.size else 0.0
    scale = max(peak, floor)
    activity = np.clip(env / scale, 0.0, 1.0)
    quiet = env < floor
    activity[quiet] *= env[quiet] / floor
    return activity.astype(np.float32)


def normalize_segment_rms(
    audio: np.ndarray,
    *,
    target_db: float,
    peak_limit: float = 0.89,
) -> np.ndarray:
    clip = np.asarray(audio, dtype=np.float32)
    mono = to_mono(clip)
    current = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    if current <= 1e-8:
        return clip
    target = db_to_rms(target_db)
    scaled = clip * (target / current)
    return soft_limit(scaled, ceiling=peak_limit)


def rms_db(audio: np.ndarray) -> float:
    mono = to_mono(np.asarray(audio, dtype=np.float32))
    if mono.size == 0:
        return -120.0
    return rms_to_db(float(np.sqrt(np.mean(np.square(mono)))))


def _hop_envelope(
    frames: np.ndarray,
    hop_s: float,
    *,
    attack_ms: float,
    release_ms: float,
) -> np.ndarray:
    attack = np.exp(-hop_s / max(1e-4, attack_ms / 1000.0))
    release = np.exp(-hop_s / max(1e-4, release_ms / 1000.0))
    out = np.zeros_like(frames, dtype=np.float32)
    prev = 0.0
    for i, sample in enumerate(frames):
        coeff = attack if sample > prev else release
        prev = coeff * prev + (1.0 - coeff) * float(sample)
        out[i] = prev
    return out


def _upsample_gain(gain: np.ndarray, n_samples: int, sr: int, hop_s: float) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    hop = max(1, int(round(hop_s * sr)))
    sample_gain = np.ones(n_samples, dtype=np.float32)
    for i, g in enumerate(gain):
        a = i * hop
        b = min(n_samples, (i + 1) * hop)
        if b > a:
            sample_gain[a:b] = float(g)
    if gain.size:
        sample_gain[min(n_samples, gain.size * hop) :] = float(gain[-1])
    return sample_gain
