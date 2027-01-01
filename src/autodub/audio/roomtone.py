"""Room-tone sampling and gap fill. Never insert digital zeros into dialogue."""

from __future__ import annotations

import numpy as np

from autodub.audio.io import to_mono, to_stereo
from autodub.audio.vad import frame_rms_envelope


ROOM_TONE_FLOOR = 1.2e-4
ROOM_TONE_CEILING = 0.012


def sample_room_tone(
    audio: np.ndarray,
    sr: int,
    n_samples: int,
    *,
    exclude_windows: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Loop the quietest background grains into ``n_samples`` of room tone."""
    n_samples = max(0, int(n_samples))
    stereo = to_stereo(np.asarray(audio, dtype=np.float32))
    channels = stereo.shape[1] if stereo.ndim == 2 else 1
    if n_samples <= 0:
        return np.zeros((0, channels), dtype=np.float32)
    grain = _quietest_grain(stereo, sr, exclude_windows=exclude_windows)
    if grain.size == 0:
        noise = _synthetic_room_tone(n_samples, channels)
        return noise
    tiled = _loop_grain(grain, n_samples)
    peak = float(np.max(np.abs(tiled))) if tiled.size else 0.0
    if peak < ROOM_TONE_FLOOR:
        tiled = tiled + _synthetic_room_tone(n_samples, tiled.shape[1]) * 0.35
    return tiled.astype(np.float32)


def fill_region_with_room_tone(
    dest: np.ndarray,
    start: int,
    end: int,
    room: np.ndarray,
    *,
    fade_samples: int = 64,
) -> None:
    """Write room tone into ``dest[start:end]`` with short equal-power edges."""
    start = max(0, int(start))
    end = min(dest.shape[0], int(end))
    if end <= start:
        return
    n = end - start
    fill = _match_length(room, n, dest.shape[1] if dest.ndim == 2 else 1)
    if dest.ndim == 1:
        fill = to_mono(fill)
    fade = min(max(1, int(fade_samples)), max(1, n // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    if dest.ndim == 2:
        ramp_col = ramp[:, None]
        dest[start : start + fade] = dest[start : start + fade] * (1.0 - ramp_col) + fill[:fade] * ramp_col
        dest[end - fade : end] = dest[end - fade : end] * ramp_col[::-1] + fill[-fade:] * (1.0 - ramp_col[::-1])
        if end - fade > start + fade:
            dest[start + fade : end - fade] = fill[fade : n - fade]
    else:
        dest[start : start + fade] = dest[start : start + fade] * (1.0 - ramp) + fill[:fade] * ramp
        dest[end - fade : end] = dest[end - fade : end] * ramp[::-1] + fill[-fade:] * (1.0 - ramp[::-1])
        if end - fade > start + fade:
            dest[start + fade : end - fade] = fill[fade : n - fade]


def room_tone_pause(n_samples: int, sr: int, *, seed: int = 0, channels: int = 1) -> np.ndarray:
    """Subtle room-tone bed used in place of digital-zero TTS pauses."""
    rng = np.random.default_rng(int(seed) + int(n_samples) + int(sr))
    noise = rng.normal(0.0, 0.0018, size=(max(1, int(n_samples)), max(1, int(channels)))).astype(np.float32)
    # Gentle fade so pause edges never click.
    fade = min(max(1, int(0.012 * sr)), max(1, noise.shape[0] // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    noise[:fade] *= ramp
    noise[-fade:] *= ramp[::-1]
    return noise if channels > 1 else noise[:, 0]


def has_digital_zero_hole(audio: np.ndarray, sr: int, *, min_hole_s: float = 0.08) -> bool:
    """True when a clip contains a near-zero run long enough to hear as a dropout."""
    mono = np.abs(to_mono(np.asarray(audio, dtype=np.float32)))
    if mono.size == 0 or sr <= 0:
        return False
    silent = mono < 1e-7
    min_n = max(1, int(round(min_hole_s * sr)))
    run = 0
    for flag in silent:
        if flag:
            run += 1
            if run >= min_n:
                return True
        else:
            run = 0
    return False


def _quietest_grain(
    stereo: np.ndarray,
    sr: int,
    *,
    exclude_windows: list[tuple[float, float]] | None = None,
    grain_s: float = 0.35,
) -> np.ndarray:
    mono = to_mono(stereo)
    if mono.size < 16 or sr <= 0:
        return np.zeros((0, stereo.shape[1] if stereo.ndim == 2 else 1), dtype=np.float32)
    env, hop_s = frame_rms_envelope(mono, sr, frame_ms=20.0)
    if env.size == 0:
        return np.zeros((0, stereo.shape[1]), dtype=np.float32)
    mask = np.ones(env.size, dtype=bool)
    for start, end in exclude_windows or []:
        a = max(0, int(round(float(start) / max(hop_s, 1e-4))))
        b = min(env.size, int(round(float(end) / max(hop_s, 1e-4))))
        if b > a:
            mask[a:b] = False
    grain_frames = max(2, int(round(grain_s / max(hop_s, 1e-4))))
    best_i = 0
    best_score = 1e9
    limit = max(1, env.size - grain_frames)
    step = max(1, grain_frames // 2)
    for i in range(0, limit, step):
        if not np.all(mask[i : i + grain_frames]):
            continue
        score = float(np.median(env[i : i + grain_frames]))
        if score < best_score:
            best_score = score
            best_i = i
    a = int(round(best_i * hop_s * sr))
    b = min(stereo.shape[0], a + max(8, int(round(grain_s * sr))))
    grain = stereo[a:b].copy()
    peak = float(np.max(np.abs(grain))) if grain.size else 0.0
    if peak > ROOM_TONE_CEILING:
        grain *= ROOM_TONE_CEILING / peak
    return grain.astype(np.float32)


def _loop_grain(grain: np.ndarray, n_samples: int) -> np.ndarray:
    if grain.shape[0] >= n_samples:
        return grain[:n_samples].copy()
    # Crossfade each repeat so a short grain does not click into a hard loop.
    fade = min(max(1, grain.shape[0] // 8), max(1, int(0.02 * max(grain.shape[0], 1))))
    fade = min(fade, max(1, grain.shape[0] // 2))
    pieces = [grain]
    filled = grain.shape[0]
    while filled < n_samples:
        nxt = grain.copy()
        prev = pieces[-1]
        overlap = min(fade, prev.shape[0], nxt.shape[0])
        if overlap > 1:
            ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]
            prev[-overlap:] = prev[-overlap:] * (1.0 - ramp) + nxt[:overlap] * ramp
            pieces[-1] = prev
            pieces.append(nxt[overlap:])
            filled += nxt.shape[0] - overlap
        else:
            pieces.append(nxt)
            filled += nxt.shape[0]
    tiled = np.concatenate(pieces, axis=0)[:n_samples]
    return tiled.astype(np.float32)


def _match_length(room: np.ndarray, n: int, channels: int) -> np.ndarray:
    stereo = to_stereo(np.asarray(room, dtype=np.float32))
    if stereo.shape[1] != channels:
        stereo = to_stereo(to_mono(stereo))
        if channels == 1:
            stereo = to_mono(stereo)[:, None]
    if stereo.shape[0] >= n:
        return stereo[:n]
    return _loop_grain(stereo, n)


def _synthetic_room_tone(n_samples: int, channels: int) -> np.ndarray:
    rng = np.random.default_rng(17)
    noise = rng.normal(0.0, 0.0015, size=(n_samples, max(1, channels))).astype(np.float32)
    return noise
