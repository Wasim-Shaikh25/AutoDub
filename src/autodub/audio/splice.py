"""Cinema-safe QA repair splicing: clear the old span, then crossfade the new take."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, to_stereo
from autodub.audio.roomtone import fill_region_with_room_tone, sample_room_tone


def splice_repaired_clip(
    fg: np.ndarray,
    mixed: np.ndarray,
    clip: np.ndarray,
    *,
    start: float,
    original_end: float,
    sr: int,
    next_start: float | None = None,
    min_gap_s: float = 0.04,
    fade_ms: float = 18.0,
    room_source: np.ndarray | None = None,
) -> dict:
    """Replace a dubbed line without leaving the previous take's tail or overlapping the next line."""
    clip = to_stereo(np.asarray(clip, dtype=np.float32))
    fg_st = to_stereo(fg)
    mixed_st = to_stereo(mixed)
    offset = max(0, int(round(float(start) * sr)))
    old_end = min(fg_st.shape[0], mixed_st.shape[0], max(offset + 1, int(round(float(original_end) * sr))))
    fade = max(1, int(sr * fade_ms / 1000.0))
    max_end = fg_st.shape[0]
    if next_start is not None:
        max_end = min(max_end, max(offset + 1, int(round((float(next_start) - float(min_gap_s)) * sr))))
    new_end = min(max_end, mixed_st.shape[0], offset + clip.shape[0])
    info = {
        "cleared_start": offset,
        "cleared_end": old_end,
        "wrote_end": new_end,
        "rejected_overlap": False,
        "trimmed": False,
    }
    if new_end <= offset:
        info["rejected_overlap"] = True
        return info
    if offset + clip.shape[0] > max_end + int(0.02 * sr):
        info["trimmed"] = True
        if next_start is not None and (offset + clip.shape[0]) / float(sr) > float(next_start) - min_gap_s:
            info["rejected_overlap"] = True
            return info

    previous_fg = fg_st[offset:old_end].copy()
    previous_mixed = mixed_st[offset:old_end].copy()
    room = sample_room_tone(room_source if room_source is not None else mixed_st, sr, max(8, old_end - offset))
    # Clear the FULL original clip span so a shorter repair cannot leave the old tail.
    fill_region_with_room_tone(fg_st, offset, old_end, np.zeros_like(room), fade_samples=fade)
    # Keep the mix bed: subtract the old dubbed vocal, then fill leftover with room tone.
    span = min(old_end, mixed_st.shape[0]) - offset
    if span > 0:
        mixed_st[offset : offset + span] = previous_mixed[:span] - previous_fg[:span]
        fill_region_with_room_tone(mixed_st, offset, offset + span, room, fade_samples=fade)

    piece = clip[: new_end - offset].copy()
    _crossfade_write(fg_st, offset, piece, fade)
    _crossfade_add(mixed_st, offset, piece, fade)
    if fg.shape == fg_st.shape:
        fg[:] = fg_st
    elif fg.ndim == 1:
        fg[:] = fg_st.mean(axis=1)
    if mixed.shape == mixed_st.shape:
        mixed[:] = mixed_st
    elif mixed.ndim == 1:
        mixed[:] = mixed_st.mean(axis=1)
    return info


def load_clip_stereo(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = load_wav(path)
    return to_stereo(audio), sr


def _crossfade_write(dest: np.ndarray, offset: int, piece: np.ndarray, fade: int) -> None:
    end = min(dest.shape[0], offset + piece.shape[0])
    n = end - offset
    if n <= 0:
        return
    sl = piece[:n].copy()
    fade = min(fade, max(1, n // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    sl[:fade] *= ramp
    sl[-fade:] *= ramp[::-1]
    dest[offset:end] = sl


def _crossfade_add(dest: np.ndarray, offset: int, piece: np.ndarray, fade: int) -> None:
    end = min(dest.shape[0], offset + piece.shape[0])
    n = end - offset
    if n <= 0:
        return
    sl = piece[:n].copy()
    fade = min(fade, max(1, n // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    sl[:fade] *= ramp
    sl[-fade:] *= ramp[::-1]
    dest[offset:end] += sl
