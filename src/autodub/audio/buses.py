"""DAW-style bus helpers: SFX/ambience recovery, room tone, and master glue."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.dynamics import compress_vocals, soft_limit
from autodub.audio.io import load_wav, to_mono, to_stereo
from autodub.audio.prosody import f0_contour
from autodub.audio.roomtone import fill_region_with_room_tone, sample_room_tone
from autodub.audio.vad import frame_rms_envelope, speech_threshold


def load_optional_stem(path: Path | None, total_frames: int, sr: int) -> np.ndarray | None:
    if path is None or not Path(path).exists():
        return None
    audio, stem_sr = load_wav(path)
    stereo = to_stereo(audio)
    if int(stem_sr) != int(sr) and stem_sr > 0:
        duration = stereo.shape[0] / float(stem_sr)
        target_n = max(1, int(round(duration * sr)))
        idx = np.linspace(0.0, stereo.shape[0] - 1, target_n)
        left = np.interp(idx, np.arange(stereo.shape[0]), stereo[:, 0])
        right = np.interp(idx, np.arange(stereo.shape[0]), stereo[:, 1])
        stereo = np.stack([left, right], axis=1).astype(np.float32)
    out = np.zeros((total_frames, 2), dtype=np.float32)
    n = min(total_frames, stereo.shape[0])
    out[:n] = stereo[:n]
    return out


def recover_nonspeech_vocals(
    vocals: np.ndarray,
    sr: int,
    speech_windows: list[tuple[float, float]] | None,
    *,
    fade_ms: float = 18.0,
) -> np.ndarray:
    """Keep laughs, breaths, and transients; mute leftover source-language speech."""
    stereo = to_stereo(np.asarray(vocals, dtype=np.float32))
    n = stereo.shape[0]
    keep = np.ones(n, dtype=np.float32)
    speech_mask = _windows_to_mask(n, sr, speech_windows or [], fade_ms=fade_ms)
    keep *= 1.0 - speech_mask
    leak = source_speech_leak_mask(stereo, sr, speech_mask)
    keep *= 1.0 - leak
    recovered = stereo * keep[:, None]
    # Fill fully silent gaps with room tone sampled from quiet vocal-stem regions.
    mono = to_mono(recovered)
    silent = np.abs(mono) < 1e-5
    if np.any(silent):
        room = sample_room_tone(stereo, sr, n, exclude_windows=speech_windows)
        # Only paint room tone into long silent holes, not every breath dip.
        _fill_silent_runs(recovered, silent, room, sr, min_hole_s=0.12)
    return recovered.astype(np.float32)


def source_speech_leak_mask(
    vocals: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
) -> np.ndarray:
    """Detect leftover Korean speech sitting outside dubbed windows."""
    stereo = to_stereo(vocals)
    mono = to_mono(stereo)
    n = mono.size
    env, hop_s = frame_rms_envelope(mono, sr, frame_ms=20.0)
    if env.size == 0:
        return np.zeros(n, dtype=np.float32)
    thresh = max(0.035, speech_threshold(env) * 1.15)
    hop = max(1, int(round(hop_s * sr)))
    leak_frames = np.zeros(env.size, dtype=np.float32)
    contour = f0_contour(mono, sr, hop_s=hop_s)
    for i, rms in enumerate(env):
        a = i * hop
        b = min(n, a + hop)
        if b <= a:
            continue
        if float(np.max(speech_mask[a:b])) > 0.45:
            continue
        f0 = contour[i] if i < len(contour) else 0.0
        harmonic = _harmonicity(mono[a:b], sr)
        crest = _crest(mono[a:b])
        # Loud, voiced, harmonic, low-crest bursts are speech. Quiet laughs,
        # breaths, and sharp SFX stay on the ambience bus.
        if rms >= thresh and f0 >= 80.0 and harmonic >= 0.42 and crest < 6.5:
            leak_frames[i] = 1.0
    leak = np.repeat(leak_frames, hop)[:n]
    if leak.size < n:
        leak = np.pad(leak, (0, n - leak.size))
    return _smooth(leak, max(1, int(0.018 * sr)))


def master_bus(mixed: np.ndarray, sr: int, *, ceiling: float = 0.891) -> np.ndarray:
    """Gentle glue compression plus a true-peak-ish ceiling at about -1 dBTP."""
    glued = compress_vocals(
        mixed,
        sr,
        threshold_db=-12.0,
        ratio=1.6,
        attack_ms=18.0,
        release_ms=140.0,
        makeup_db=0.4,
        knee_db=5.0,
    )
    limited = soft_limit(glued, ceiling=min(0.89, float(ceiling)), knee=0.06)
    peak = float(np.max(np.abs(limited))) if limited.size else 0.0
    if peak > ceiling:
        limited *= ceiling / peak
    return limited.astype(np.float32)


def _fill_silent_runs(
    dest: np.ndarray,
    silent: np.ndarray,
    room: np.ndarray,
    sr: int,
    *,
    min_hole_s: float,
) -> None:
    n = dest.shape[0]
    min_n = max(1, int(round(min_hole_s * sr)))
    i = 0
    fade = max(8, int(0.012 * sr))
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        if j - i >= min_n:
            fill_region_with_room_tone(dest, i, j, room, fade_samples=fade)
        i = j


def _windows_to_mask(
    n: int,
    sr: int,
    windows: list[tuple[float, float]],
    *,
    fade_ms: float,
) -> np.ndarray:
    mask = np.zeros(n, dtype=np.float32)
    for start, end in windows:
        a = max(0, int(round(float(start) * sr)))
        b = min(n, int(round(float(end) * sr)))
        if b > a:
            mask[a:b] = 1.0
    fade = max(1, int(sr * fade_ms / 1000.0))
    return _smooth(mask, fade)


def _smooth(mask: np.ndarray, fade: int) -> np.ndarray:
    if fade <= 1 or mask.size == 0:
        return np.clip(mask, 0.0, 1.0).astype(np.float32)
    kernel = np.ones(fade, dtype=np.float32) / float(fade)
    return np.clip(np.convolve(mask, kernel, mode="same"), 0.0, 1.0).astype(np.float32)


def _harmonicity(frame: np.ndarray, sr: int) -> float:
    clip = np.asarray(frame, dtype=np.float32)
    if clip.size < 32:
        return 0.0
    windowed = clip * np.hanning(clip.size).astype(np.float32)
    corr = np.correlate(windowed, windowed, mode="full")[clip.size - 1 :]
    if corr[0] <= 1e-8:
        return 0.0
    corr = corr / (corr[0] + 1e-8)
    min_lag = max(1, int(sr / 400.0))
    max_lag = min(clip.size - 1, int(sr / 70.0))
    if max_lag <= min_lag:
        return 0.0
    return float(np.max(corr[min_lag : max_lag + 1]))


def _crest(frame: np.ndarray) -> float:
    clip = np.asarray(frame, dtype=np.float32)
    if clip.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(clip))))
    peak = float(np.max(np.abs(clip)))
    if rms <= 1e-8:
        return 0.0
    return peak / rms
