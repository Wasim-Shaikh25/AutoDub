"""Leak-free mix: intact no_vocals background + dubbed foreground only."""

from __future__ import annotations

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono, to_stereo
from autodub.layering.dsp import fade_edges, rms_db, selective_soft_limit, slice_time, to_mono as dsp_mono
from autodub.layering.invariants import PITCH_SHIFT_SEMITONES, STRETCH_FACTOR, assert_no_pitch_shift, assert_no_stretch


def mix_background_and_foreground(no_vocals: np.ndarray, dubbed_fg: np.ndarray) -> np.ndarray:
    """Final mix is background plus dubbed speech. Original vocals never return."""
    bg = to_stereo(no_vocals)
    fg = to_stereo(dubbed_fg)
    n = max(len(bg), len(fg))
    if len(bg) < n:
        bg = np.concatenate([bg, np.zeros((n - len(bg), 2), dtype=np.float32)], axis=0)
    if len(fg) < n:
        fg = np.concatenate([fg, np.zeros((n - len(fg), 2), dtype=np.float32)], axis=0)
    mixed = selective_soft_limit(bg[:n] + fg[:n], thresh=0.95)
    return mixed.astype(np.float32)


def residual_leak(mix: np.ndarray, dubbed_fg: np.ndarray, no_vocals: np.ndarray) -> dict:
    """Verify mix − dubbed_fg − no_vocals is near silence (no source-language bed)."""
    m = dsp_mono(mix)
    fg = dsp_mono(dubbed_fg)
    bg = dsp_mono(no_vocals)
    n = min(len(m), len(fg), len(bg))
    residual = m[:n] - fg[:n] - bg[:n]
    level = rms_db(residual)
    return {
        "residual_rms_db": round(level, 2),
        "leak_detected": level > -42.0,
        "samples": n,
    }


def place_clip(
    canvas: np.ndarray,
    clip: np.ndarray,
    sr: int,
    start_s: float,
    *,
    hard_end_s: float | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Place a clip at start_s. Never time-stretch. Truncation is reported, not hidden."""
    assert_no_stretch(STRETCH_FACTOR)
    assert_no_pitch_shift(PITCH_SHIFT_SEMITONES)
    stereo = canvas if canvas.ndim == 2 else to_stereo(canvas)
    mono = dsp_mono(clip)
    i0 = max(0, int(round(start_s * sr)))
    max_i1 = len(stereo)
    if hard_end_s is not None:
        max_i1 = min(max_i1, int(round(hard_end_s * sr)))
    i1 = min(max_i1, i0 + len(mono))
    truncated = 0.0
    if i1 <= i0:
        return stereo, start_s, start_s, 0.0
    piece = mono[: i1 - i0].copy()
    if len(piece) < len(mono):
        truncated = (len(mono) - len(piece)) / float(sr)
        piece = fade_edges(piece, sr, fade_s=0.025)
    else:
        piece = fade_edges(piece, sr, fade_s=0.010)
    if i0 >= len(stereo):
        pad = np.zeros((i0 + len(piece) - len(stereo), stereo.shape[1]), dtype=np.float32)
        stereo = np.concatenate([stereo, pad], axis=0)
    end = min(len(stereo), i0 + len(piece))
    stereo[i0:end, 0] += piece[: end - i0]
    stereo[i0:end, 1] += piece[: end - i0]
    return stereo, i0 / sr, end / sr, truncated


def calibrate_loudness(wav: np.ndarray, target_db: float) -> np.ndarray:
    """Two-pass gain plus soft limiting so active speech lands near target_db."""
    from autodub.layering.dsp import selective_soft_limit

    out = dsp_mono(wav).astype(np.float32, copy=True)
    for _ in range(2):
        cur_db = rms_db(out)
        if cur_db <= -65.0:
            break
        out = out * (10.0 ** ((target_db - cur_db) / 20.0))
        out = selective_soft_limit(out, thresh=0.90)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.94:
        out = out * (0.94 / peak)
    return out.astype(np.float32)


def match_line_level(clip: np.ndarray, orig_rms_db: float, *, lift_quiet_db: float = 1.5, orig_mix_db: float | None = None) -> np.ndarray:
    """Match original intensity; lift quiet words slightly for clarity."""
    target = float(orig_rms_db)
    if target < -40.0:
        target = target + lift_quiet_db
    else:
        if target < -18.0:
            target = target + lift_quiet_db
        target = max(-19.5, min(-12.5, target))
    if orig_mix_db is not None:
        target = min(target, float(orig_mix_db) + 2.8)
    return calibrate_loudness(clip, target)


def write_mix_stems(
    *,
    no_vocals_path,
    dubbed_fg: np.ndarray,
    sample_rate: int,
    mixed_path,
    fg_path,
) -> dict:
    no_vocals, sr = load_wav(no_vocals_path)
    if sr != sample_rate:
        sample_rate = sr
    mixed = mix_background_and_foreground(no_vocals, dubbed_fg)
    save_wav(mixed_path, mixed, sample_rate)
    save_wav(fg_path, to_stereo(dubbed_fg), sample_rate)
    leak = residual_leak(mixed, dubbed_fg, no_vocals)
    return {"mixed": mixed, "leak": leak, "sample_rate": sample_rate}
