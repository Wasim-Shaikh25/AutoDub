"""Silence trim and internal-pause compression for raw TTS clips."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.vad import frame_rms_envelope, speech_threshold


def trim_tts_wav(
    src: Path,
    dst: Path | None = None,
    *,
    fade_ms: float = 20.0,
    max_internal_silence_s: float = 0.35,
    target_internal_silence_s: float = 0.20,
    original_pause_s: list[float] | None = None,
) -> dict:
    """Trim leading/trailing silence and compress excessive internal gaps.

    A short fade margin is kept so syllable onsets and offsets are never clipped.
    Internal pauses longer than ``max_internal_silence_s`` are shortened toward
    ``target_internal_silence_s`` unless the original actor held a matching pause.
    """
    src = Path(src)
    dst = Path(dst) if dst is not None else src
    audio, sr = load_wav(src)
    trimmed, info = trim_tts_audio(
        audio,
        sr,
        fade_ms=fade_ms,
        max_internal_silence_s=max_internal_silence_s,
        target_internal_silence_s=target_internal_silence_s,
        original_pause_s=original_pause_s,
    )
    save_wav(dst, trimmed, sr)
    info["path"] = str(dst)
    info["sample_rate"] = sr
    return info


def trim_tts_audio(
    audio: np.ndarray,
    sr: int,
    *,
    fade_ms: float = 20.0,
    max_internal_silence_s: float = 0.35,
    target_internal_silence_s: float = 0.20,
    original_pause_s: list[float] | None = None,
) -> tuple[np.ndarray, dict]:
    clip = np.asarray(audio, dtype=np.float32)
    if clip.ndim == 1:
        clip = clip[:, None]
    mono = to_mono(clip)
    duration = mono.size / float(sr) if sr else 0.0
    info = {
        "original_duration": duration,
        "trimmed_duration": duration,
        "leading_trimmed_s": 0.0,
        "trailing_trimmed_s": 0.0,
        "internal_gaps_compressed": 0,
        "kept_intentional_pauses": 0,
    }
    if mono.size < 8 or sr <= 0:
        return clip, info

    env, hop_s = frame_rms_envelope(mono, sr, frame_ms=10.0)
    if env.size == 0:
        return clip, info
    thresh = max(0.008, speech_threshold(env) * 0.85)
    voiced = env >= thresh
    if not np.any(voiced):
        return clip, info

    fade_s = max(0.015, min(0.025, float(fade_ms) / 1000.0))
    fade_frames = max(1, int(round(fade_s / hop_s)))
    first = int(np.argmax(voiced))
    last = int(len(voiced) - 1 - np.argmax(voiced[::-1]))
    start_frame = max(0, first - fade_frames)
    end_frame = min(len(voiced), last + 1 + fade_frames)
    start = int(round(start_frame * hop_s * sr))
    end = min(clip.shape[0], int(round(end_frame * hop_s * sr)))
    if end <= start:
        return clip, info

    leading = start / float(sr)
    trailing = max(0.0, (clip.shape[0] - end) / float(sr))
    sliced = clip[start:end].copy()
    sliced_mono = to_mono(sliced)
    compressed, gap_info = _compress_internal_silences(
        sliced,
        sliced_mono,
        sr,
        thresh=thresh,
        max_internal_silence_s=max_internal_silence_s,
        target_internal_silence_s=target_internal_silence_s,
        original_pause_s=original_pause_s or [],
        fade_s=fade_s,
    )
    faded = _apply_edge_fades(compressed, sr, fade_s)
    info.update(
        {
            "trimmed_duration": faded.shape[0] / float(sr),
            "leading_trimmed_s": leading,
            "trailing_trimmed_s": trailing,
            "internal_gaps_compressed": gap_info["compressed"],
            "kept_intentional_pauses": gap_info["kept"],
        }
    )
    return faded, info


def _compress_internal_silences(
    audio: np.ndarray,
    mono: np.ndarray,
    sr: int,
    *,
    thresh: float,
    max_internal_silence_s: float,
    target_internal_silence_s: float,
    original_pause_s: list[float],
    fade_s: float,
) -> tuple[np.ndarray, dict]:
    env, hop_s = frame_rms_envelope(mono, sr, frame_ms=10.0)
    voiced = env >= thresh
    if voiced.size == 0:
        return audio, {"compressed": 0, "kept": 0}

    regions: list[tuple[int, int, bool]] = []
    start = 0
    current = bool(voiced[0])
    for i, flag in enumerate(voiced):
        if bool(flag) == current:
            continue
        regions.append((start, i, current))
        start = i
        current = bool(flag)
    regions.append((start, len(voiced), current))

    keep_ranges: list[tuple[int, int]] = []
    compressed = 0
    kept = 0
    target = max(0.18, min(0.22, float(target_internal_silence_s)))
    hop = max(1, int(round(hop_s * sr)))
    for idx, (a, b, is_voiced) in enumerate(regions):
        sample_a = min(audio.shape[0], a * hop)
        sample_b = audio.shape[0] if b >= len(voiced) else min(audio.shape[0], b * hop)
        if sample_b <= sample_a:
            continue
        if is_voiced or idx == 0 or idx == len(regions) - 1:
            keep_ranges.append((sample_a, sample_b))
            continue
        gap_s = (sample_b - sample_a) / float(sr)
        if gap_s <= max_internal_silence_s:
            keep_ranges.append((sample_a, sample_b))
            continue
        if _matches_original_pause(gap_s, original_pause_s):
            keep_ranges.append((sample_a, sample_b))
            kept += 1
            continue
        keep_n = max(1, int(round(target * sr)))
        # Keep a little silence on both sides of the cut so the join stays smooth.
        head = min(sample_b - sample_a, keep_n // 2)
        tail = min(sample_b - sample_a - head, keep_n - head)
        keep_ranges.append((sample_a, sample_a + head))
        keep_ranges.append((sample_b - tail, sample_b))
        compressed += 1

    if not keep_ranges:
        return audio, {"compressed": compressed, "kept": kept}

    pieces = [audio[a:b] for a, b in keep_ranges if b > a]
    if not pieces:
        return audio, {"compressed": compressed, "kept": kept}
    joined = _crossfade_concat(pieces, sr, fade_s=min(0.012, fade_s))
    return joined, {"compressed": compressed, "kept": kept}


def _matches_original_pause(gap_s: float, original_pause_s: list[float], *, tol: float = 0.40) -> bool:
    for pause in original_pause_s:
        pause = float(pause)
        if pause <= 0:
            continue
        if abs(gap_s - pause) <= max(0.12, pause * tol):
            return True
        # Original held a long beat; keep a similarly long generated pause.
        if pause >= 0.35 and gap_s >= pause * 0.7:
            return True
    return False


def _crossfade_concat(pieces: list[np.ndarray], sr: int, fade_s: float) -> np.ndarray:
    if len(pieces) == 1:
        return pieces[0]
    fade = max(1, int(round(fade_s * sr)))
    out = pieces[0]
    for piece in pieces[1:]:
        if out.shape[0] < fade or piece.shape[0] < fade:
            out = np.concatenate([out, piece], axis=0)
            continue
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if out.ndim == 2:
            ramp = ramp[:, None]
        mixed = out[-fade:] * (1.0 - ramp) + piece[:fade] * ramp
        out = np.concatenate([out[:-fade], mixed, piece[fade:]], axis=0)
    return out.astype(np.float32)


def _apply_edge_fades(audio: np.ndarray, sr: int, fade_s: float) -> np.ndarray:
    out = np.asarray(audio, dtype=np.float32).copy()
    fade = min(max(1, int(round(fade_s * sr))), max(1, out.shape[0] // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    if out.ndim == 2:
        ramp = ramp[:, None]
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out
