"""Three-layer mix: BGM, ambient vocal bed, background English, foreground English."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.ffmpeg import apply_loudnorm, resample_wav
from autodub.audio.intensity import dialogue_target_db, rms_to_db, slice_db
from autodub.audio.io import load_wav, save_wav, to_mono, to_stereo
from autodub.models import LAYER_BACKGROUND_SPEECH, LAYER_FOREGROUND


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
    clip_fade_ms: int = 12,
    fg_floor_db: float = -22.0,
    bg_floor_db: float = -30.0,
    fg_smr_db: float = 6.0,
    bg_smr_db: float = 1.5,
    speech_windows: list[tuple[float, float]] | None = None,
    speech_vocal_duck_db: float = 48.0,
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

    _place_clips(fg_clips, foreground, mask, work, sample_rate, total_frames, fade_ms=clip_fade_ms)
    _place_clips(bg_clips, background, mask, work, sample_rate, total_frames, fade_ms=clip_fade_ms)

    # Lift buried dialogue against the local accompaniment before ducking.
    fg_mask = np.zeros(total_frames, dtype=np.float32)
    bg_mask = np.zeros(total_frames, dtype=np.float32)
    _place_mask_only(fg_clips, fg_mask, work, sample_rate, total_frames)
    _place_mask_only(bg_clips, bg_mask, work, sample_rate, total_frames)
    foreground = _relevel_layer(
        foreground,
        bed,
        fg_mask,
        sr,
        layer=LAYER_FOREGROUND,
        floor_db=fg_floor_db,
        smr_db=fg_smr_db,
    )
    background = _relevel_layer(
        background,
        bed,
        bg_mask,
        sr,
        layer=LAYER_BACKGROUND_SPEECH,
        floor_db=bg_floor_db,
        smr_db=bg_smr_db,
        fg_ref_db=fg_floor_db,
    )

    ducked_bgm = _sidechain_duck(
        bed,
        foreground,
        fg_mask,
        sr,
        base_duck_db=duck_db,
        fade_ms=vocal_fade_ms,
        min_smr_db=fg_smr_db,
    )
    if np.any(bg_mask):
        ducked_bgm = _sidechain_duck(
            ducked_bgm,
            background,
            bg_mask,
            sr,
            base_duck_db=max(3.0, duck_db * 0.5),
            fade_ms=vocal_fade_ms,
            min_smr_db=bg_smr_db,
        )
    mixed = ducked_bgm.copy()

    keep_bed = bool(preserve_ambient_bed and preserve_bg_vocals)
    if keep_bed and vocals_path and Path(vocals_path).exists():
        voc_rs = work / "vocals_stereo.wav"
        resample_wav(vocals_path, voc_rs, sample_rate=sample_rate, channels=2)
        vocals, _ = load_wav(voc_rs)
        vocals = to_stereo(vocals)
        vocal_bed = np.zeros((total_frames, 2), dtype=np.float32)
        vocal_bed[: vocals.shape[0]] = vocals[:total_frames]
        # Layer 3: keep unintelligible crowd/laughs; duck original vocals
        # across the full acoustic Korean speech windows so cue-lag heads and
        # tails cannot leak under the English dub.
        duck_mask = mask.copy()
        if speech_windows:
            for start, end in speech_windows:
                a = max(0, int(round(float(start) * sr)))
                b = min(total_frames, int(round(float(end) * sr)))
                if b > a:
                    duck_mask[a:b] = 1.0
            mixed = mixed + _duck(
                vocal_bed,
                duck_mask,
                sr,
                duck_db=max(float(vocal_duck_db), float(speech_vocal_duck_db)),
                fade_ms=vocal_fade_ms,
            )
        else:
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
    fade_ms: int = 12,
) -> None:
    for start, clip_path in clips:
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        clip_audio = to_stereo(clip_audio)
        offset = max(0, int(round(start * sample_rate)))
        end = min(total_frames, offset + clip_audio.shape[0])
        if end <= offset:
            continue
        sl = clip_audio[: end - offset].copy()
        fade = max(1, int(sample_rate * max(0, fade_ms) / 1000.0))
        fade = min(fade, max(1, sl.shape[0] // 4))
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sl[:fade] *= ramp[:, None]
        sl[-fade:] *= ramp[::-1][:, None]
        dest[offset:end] += sl
        mask[offset:end] = 1.0


def _load_clip(path: Path, work: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    path = Path(path)
    rs = work / f"{path.stem}_{sample_rate}.wav"
    if not rs.exists():
        resample_wav(path, rs, sample_rate=sample_rate, channels=2)
    return load_wav(rs)


def _place_mask_only(
    clips: list[tuple[float, Path]],
    mask: np.ndarray,
    work: Path,
    sample_rate: int,
    total_frames: int,
) -> None:
    for start, clip_path in clips:
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        offset = max(0, int(round(start * sample_rate)))
        end = min(total_frames, offset + clip_audio.shape[0])
        if end > offset:
            mask[offset:end] = 1.0


def _relevel_layer(
    layer_audio: np.ndarray,
    bed: np.ndarray,
    mask: np.ndarray,
    sr: int,
    *,
    layer: str,
    floor_db: float,
    smr_db: float,
    fg_ref_db: float | None = None,
) -> np.ndarray:
    """Boost a dialogue layer when it would sit under the local music bed."""
    if not np.any(mask):
        return layer_audio
    out = layer_audio.copy()
    speech = mask > 0.5
    # Contiguous speech runs.
    padded = np.concatenate([[False], speech, [False]])
    edges = np.diff(padded.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    bed_mono = to_mono(bed)
    for start, end in zip(starts, ends):
        clip = to_mono(out[start:end])
        if clip.size == 0:
            continue
        speech_db = rms_to_db(float(np.sqrt(np.mean(np.square(clip)))))
        bed_db = slice_db(bed_mono, sr, start / sr, end / sr)
        target = dialogue_target_db(
            layer,
            speech_db,
            bed_db=bed_db,
            fg_ref_db=fg_ref_db,
            fg_floor_db=floor_db if layer == LAYER_FOREGROUND else -22.0,
            bg_floor_db=floor_db if layer == LAYER_BACKGROUND_SPEECH else -30.0,
            fg_smr_db=smr_db if layer == LAYER_FOREGROUND else 6.0,
            bg_smr_db=smr_db if layer == LAYER_BACKGROUND_SPEECH else 1.5,
        )
        if target > speech_db + 0.4:
            gain = 10 ** ((target - speech_db) / 20.0)
            boosted = out[start:end] * gain
            peak = float(np.max(np.abs(boosted))) if boosted.size else 0.0
            if peak > 0.99:
                boosted *= 0.99 / peak
            out[start:end] = boosted
    return out


def _sidechain_duck(
    bed: np.ndarray,
    speech: np.ndarray,
    mask: np.ndarray,
    sr: int,
    *,
    base_duck_db: float,
    fade_ms: int,
    min_smr_db: float,
) -> np.ndarray:
    """Duck the accompaniment enough that dialogue stays above the local bed."""
    if not np.any(mask):
        return bed
    fade = max(1, int((fade_ms / 1000.0) * sr))
    envelope = _smooth_mask(mask, fade, fade)
    bed_mono = to_mono(bed)
    speech_mono = to_mono(speech)
    hop = max(1, int(0.02 * sr))
    duck_db = np.full(bed.shape[0], float(base_duck_db), dtype=np.float32)
    for i in range(0, bed.shape[0], hop):
        sl = slice(i, min(bed.shape[0], i + hop))
        if not np.any(mask[sl] > 0.5):
            continue
        bed_rms = float(np.sqrt(np.mean(np.square(bed_mono[sl]))))
        speech_rms = float(np.sqrt(np.mean(np.square(speech_mono[sl]))))
        if speech_rms <= 1e-8:
            continue
        bed_db = rms_to_db(bed_rms)
        speech_db = rms_to_db(speech_rms)
        needed = (bed_db + min_smr_db) - speech_db
        duck_db[sl] = max(float(base_duck_db), needed, 0.0)
    gain = 10 ** (-duck_db / 20.0)
    scale = 1.0 - envelope * (1.0 - gain)
    return bed * scale[:, None]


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
