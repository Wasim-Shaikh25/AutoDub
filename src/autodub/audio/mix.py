"""Three-layer mix: BGM, ambient vocal bed, background English, foreground English."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.ffmpeg import apply_loudnorm, resample_wav
from autodub.audio.io import load_wav, save_wav, to_stereo


def render_dialogue_stem(
    clips: list[tuple[float, Path]],
    output_path: Path,
    *,
    sample_rate: int = 44100,
    media_duration: float | None = None,
) -> Path:
    """Place dubbed clips on a silent timeline with no BGM, ambience, or crowd."""
    output_path = Path(output_path)
    work = output_path.parent / "_stem_tmp"
    work.mkdir(parents=True, exist_ok=True)
    total_frames = int(round((media_duration or 0.0) * sample_rate))
    loaded: list[tuple[int, np.ndarray]] = []
    for start, clip_path in clips:
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        clip_audio = to_stereo(clip_audio)
        offset = max(0, int(round(start * sample_rate)))
        loaded.append((offset, clip_audio))
        total_frames = max(total_frames, offset + clip_audio.shape[0])
    total_frames = max(total_frames, 1)
    stem = np.zeros((total_frames, 2), dtype=np.float32)
    for offset, clip_audio in loaded:
        end = min(total_frames, offset + clip_audio.shape[0])
        if end > offset:
            stem[offset:end] += clip_audio[: end - offset]
    peak = float(np.max(np.abs(stem))) if stem.size else 0.0
    if peak > 0.99:
        stem *= 0.99 / peak
    save_wav(output_path, stem, sample_rate)
    return output_path


def mix_timeline(
    bgm_path: Path,
    clips: list[tuple[float, Path]] | None = None,
    output_path: Path | None = None,
    *,
    sample_rate: int = 44100,
    duck_db: float = 8.0,
    loudness_lufs: float | None = -23.0,
    media_duration: float | None = None,
    vocals_path: Path | None = None,
    preserve_bg_vocals: bool = True,
    preserve_ambient_bed: bool = True,
    vocal_duck_db: float = 22.0,
    vocal_fade_ms: int = 80,
    foreground_clips: list[tuple[float, Path]] | None = None,
    background_clips: list[tuple[float, Path]] | None = None,
) -> Path:
    """Combine no_vocals + ambient vocal bed + Layer 2 English + Layer 1 English."""
    if output_path is None:
        raise ValueError("output_path is required")
    bgm_path = Path(bgm_path)
    output_path = Path(output_path)
    work = output_path.parent / "_mix_tmp"
    work.mkdir(parents=True, exist_ok=True)

    fg_clips = list(foreground_clips if foreground_clips is not None else (clips or []))
    bg_clips = list(background_clips or [])
    dubbed = fg_clips + bg_clips

    bgm_rs = work / "bgm_stereo.wav"
    resample_wav(bgm_path, bgm_rs, sample_rate=sample_rate, channels=2)
    bgm, sr = load_wav(bgm_rs)
    bgm = to_stereo(bgm)

    total_frames = bgm.shape[0]
    if media_duration:
        total_frames = max(total_frames, int(round(media_duration * sr)))
    for start, clip_path in dubbed:
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        end_frame = int(round(start * sr)) + clip_audio.shape[0]
        total_frames = max(total_frames, end_frame)

    bed = np.zeros((total_frames, 2), dtype=np.float32)
    bed[: bgm.shape[0]] = bgm[:total_frames]
    foreground = np.zeros((total_frames, 2), dtype=np.float32)
    background = np.zeros((total_frames, 2), dtype=np.float32)
    mask = np.zeros(total_frames, dtype=np.float32)

    _place_clips(fg_clips, foreground, mask, work, sample_rate, total_frames)
    _place_clips(bg_clips, background, mask, work, sample_rate, total_frames)

    ducked_bgm = _duck(bed, mask, sr, duck_db=duck_db, fade_ms=vocal_fade_ms)
    mixed = ducked_bgm.copy()

    keep_bed = bool(preserve_ambient_bed and preserve_bg_vocals)
    if keep_bed and vocals_path and Path(vocals_path).exists():
        voc_rs = work / "vocals_stereo.wav"
        resample_wav(vocals_path, voc_rs, sample_rate=sample_rate, channels=2)
        vocals, _ = load_wav(voc_rs)
        vocals = to_stereo(vocals)
        vocal_bed = np.zeros((total_frames, 2), dtype=np.float32)
        vocal_bed[: vocals.shape[0]] = vocals[:total_frames]
        # Layer 3: keep unintelligible crowd/laughs; duck original vocals only
        # where Layer 1 or Layer 2 English replaced the original speech.
        mixed = mixed + _duck(vocal_bed, mask, sr, duck_db=vocal_duck_db, fade_ms=vocal_fade_ms)

    mixed = mixed + background + foreground

    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.99:
        mixed *= 0.99 / peak

    raw_mix = work / "mixed_raw.wav"
    save_wav(raw_mix, mixed, sr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if loudness_lufs is None:
        save_wav(output_path, mixed, sr)
    else:
        apply_loudnorm(raw_mix, output_path, lufs=loudness_lufs)
    return output_path


def _place_clips(
    clips: list[tuple[float, Path]],
    dest: np.ndarray,
    mask: np.ndarray,
    work: Path,
    sample_rate: int,
    total_frames: int,
) -> None:
    for start, clip_path in clips:
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        clip_audio = to_stereo(clip_audio)
        offset = max(0, int(round(start * sample_rate)))
        end = min(total_frames, offset + clip_audio.shape[0])
        if end <= offset:
            continue
        sl = clip_audio[: end - offset]
        dest[offset:end] += sl
        mask[offset:end] = 1.0


def _load_clip(path: Path, work: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    path = Path(path)
    rs = work / f"{path.stem}_{sample_rate}.wav"
    if not rs.exists():
        resample_wav(path, rs, sample_rate=sample_rate, channels=2)
    return load_wav(rs)


def _duck(bed: np.ndarray, mask: np.ndarray, sr: int, duck_db: float, fade_ms: int) -> np.ndarray:
    if duck_db <= 0 or not np.any(mask):
        return bed
    gain = 10 ** (-duck_db / 20.0)
    fade = max(1, int((fade_ms / 1000.0) * sr))
    envelope = _smooth_mask(mask, fade, fade)
    scale = 1.0 - envelope * (1.0 - gain)
    return bed * scale[:, None]


def _smooth_mask(mask: np.ndarray, attack: int, release: int) -> np.ndarray:
    speech = mask > 0.5
    if not np.any(speech):
        return np.zeros_like(mask)
    kernel = np.ones(max(attack, 1), dtype=np.float32)
    dilated = np.convolve(speech.astype(np.float32), kernel, mode="same")
    dilated = np.clip(dilated, 0.0, 1.0)
    release_kernel = np.ones(max(release, 1), dtype=np.float32) / float(max(release, 1))
    smoothed = np.convolve(dilated, release_kernel, mode="same")
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)
