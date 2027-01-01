"""Three-layer mix: BGM, ambient vocal bed, background English, foreground English."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from concurrent.futures import ThreadPoolExecutor

from autodub.audio.buses import load_optional_stem, master_bus, recover_nonspeech_vocals
from autodub.audio.dynamics import compress_vocals, soft_limit, speech_activity_envelope
from autodub.audio.ffmpeg import apply_loudnorm_two_pass, resample_wav
from autodub.audio.intensity import BG_BELOW_FG_DB, dialogue_target_db, rms_to_db, slice_db
from autodub.audio.io import load_wav, save_wav, to_mono, to_stereo
from autodub.gpu import cpu_prep_workers
from autodub.models import LAYER_BACKGROUND_SPEECH, LAYER_FOREGROUND


def _clip_bounds(item) -> tuple[float, Path, float | None]:
    """Accept (start, path) or (start, path, end). End = the line's own bound."""
    if len(item) == 3:
        start, path, end = item
        return float(start), Path(path), (float(end) if end is not None else None)
    start, path = item
    return float(start), Path(path), None


def render_dialogue_stem(
    clips: list[tuple[float, Path] | tuple[float, Path, float | None]],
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
    loaded: list[tuple[int, np.ndarray, int | None]] = []
    _preload_clips([item[1] for item in clips], work, sample_rate)
    for item in clips:
        start, clip_path, end_s = _clip_bounds(item)
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        clip_audio = to_stereo(clip_audio)
        offset = max(0, int(round(start * sample_rate)))
        end_frame = None if end_s is None else max(0, int(round(end_s * sample_rate)))
        loaded.append((offset, clip_audio, end_frame))
        total_frames = max(total_frames, offset + clip_audio.shape[0])
    total_frames = max(total_frames, 1)
    stem = np.zeros((total_frames, 2), dtype=np.float32)
    loaded.sort(key=lambda item: item[0])
    for index, (offset, clip_audio, end_frame) in enumerate(loaded):
        end = min(total_frames, offset + clip_audio.shape[0])
        if end_frame is not None:
            # Rule 2: the line ends at its own timestamp. Never late.
            end = min(end, end_frame)
        if index + 1 < len(loaded):
            end = min(end, loaded[index + 1][0])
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
    duck_db: float = 4.5,
    loudness_lufs: float | None = -23.0,
    media_duration: float | None = None,
    vocals_path: Path | None = None,
    preserve_bg_vocals: bool = True,
    preserve_ambient_bed: bool = True,
    vocal_fade_ms: int = 80,
    drums_path: Path | None = None,
    bass_path: Path | None = None,
    other_path: Path | None = None,
    foreground_clips: list[tuple[float, Path]] | None = None,
    background_clips: list[tuple[float, Path]] | None = None,
    clip_fade_ms: int = 12,
    fg_floor_db: float = -22.0,
    bg_floor_db: float = -30.0,
    fg_smr_db: float = 10.5,
    bg_smr_db: float = 4.0,
    speech_windows: list[tuple[float, float]] | None = None,
    duck_attack_ms: float = 100.0,
    duck_release_ms: float = 400.0,
    duck_hold_ms: float = 90.0,
    compress_foreground: bool = True,
    bg_below_fg_db: float = BG_BELOW_FG_DB,
    max_duck_db: float = 8.0,
    dialogue_anchor_db: float | None = None,
    dialogue_anchor_max_lift_db: float = 6.0,
) -> Path:
    """DAW multi-bus mix: music, SFX/ambience, background English, foreground English."""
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
    _preload_clips([item[1] for item in dubbed], work, sample_rate)
    for item in dubbed:
        start, clip_path, _end_s = _clip_bounds(item)
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        end_frame = int(round(start * sr)) + clip_audio.shape[0]
        total_frames = max(total_frames, end_frame)

    bed = np.zeros((total_frames, 2), dtype=np.float32)
    music = load_optional_stem(bass_path, total_frames, sr)
    other = load_optional_stem(other_path, total_frames, sr)
    used_split_stems = music is not None or other is not None
    if used_split_stems:
        if music is not None:
            bed += music
        if other is not None:
            bed += other
    else:
        # bgm.wav already contains drums when the split stems are missing.
        bed[: bgm.shape[0]] = bgm[:total_frames]
    drums = load_optional_stem(drums_path, total_frames, sr)
    if drums is not None and used_split_stems:
        # Percussion competes with speech too: it sits on the same ducked bus.
        # Skip this when the bed fell back to bgm.wav, which already has drums.
        bed = bed + drums
    foreground = np.zeros((total_frames, 2), dtype=np.float32)
    background = np.zeros((total_frames, 2), dtype=np.float32)
    mask = np.zeros(total_frames, dtype=np.float32)

    _place_clips(fg_clips, foreground, mask, work, sample_rate, total_frames, fade_ms=clip_fade_ms)
    _place_clips(bg_clips, background, mask, work, sample_rate, total_frames, fade_ms=clip_fade_ms)

    if compress_foreground and np.any(np.abs(foreground) > 1e-6):
        foreground = compress_vocals(foreground, sr)
        foreground = soft_limit(foreground, ceiling=0.89)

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
    if dialogue_anchor_db is not None:
        foreground = _anchor_dialogue(
            foreground, fg_mask, sr, float(dialogue_anchor_db), max_lift_db=float(dialogue_anchor_max_lift_db)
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
        bg_below_fg_db=bg_below_fg_db,
    )
    background = _separate_background_from_foreground(
        background,
        foreground,
        bg_mask,
        fg_mask,
        sr,
        bg_below_fg_db=bg_below_fg_db,
    )

    ducked_bgm = _sidechain_duck(
        bed,
        foreground,
        fg_mask,
        sr,
        base_duck_db=min(6.0, max(3.0, float(duck_db))),
        fade_ms=vocal_fade_ms,
        min_smr_db=fg_smr_db,
        attack_ms=duck_attack_ms,
        release_ms=duck_release_ms,
        hold_ms=duck_hold_ms,
        max_duck_db=float(max_duck_db),
    )
    if np.any(bg_mask):
        ducked_bgm = _sidechain_duck(
            ducked_bgm,
            background,
            bg_mask,
            sr,
            base_duck_db=3.0,
            fade_ms=vocal_fade_ms,
            min_smr_db=bg_smr_db,
            attack_ms=duck_attack_ms,
            release_ms=duck_release_ms,
            hold_ms=duck_hold_ms,
            max_duck_db=6.0,
        )
    ducked_bgm = _restore_quiet_gaps(ducked_bgm, bed, fg_mask, sr)
    mixed = ducked_bgm.copy()

    keep_bed = bool(preserve_ambient_bed and preserve_bg_vocals)
    if keep_bed and vocals_path and Path(vocals_path).exists():
        voc_rs = work / "vocals_stereo.wav"
        resample_wav(vocals_path, voc_rs, sample_rate=sample_rate, channels=2)
        vocals, _ = load_wav(voc_rs)
        vocals = to_stereo(vocals)
        vocal_bed = np.zeros((total_frames, 2), dtype=np.float32)
        vocal_bed[: vocals.shape[0]] = vocals[:total_frames]
        # Never add raw vocals.wav back. Recover only non-speech laughs,
        # breaths, and transients; leftover Korean speech is gated out.
        windows = list(speech_windows or [])
        recovered = recover_nonspeech_vocals(vocal_bed, sr, windows, fade_ms=float(vocal_fade_ms))
        mixed = mixed + recovered

    mixed = mixed + background + foreground
    mixed = master_bus(mixed, sr, ceiling=0.891)

    raw_mix = work / "mixed_raw.wav"
    save_wav(raw_mix, mixed, sr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if loudness_lufs is None:
        save_wav(output_path, mixed, sr)
    else:
        apply_loudnorm_two_pass(raw_mix, output_path, lufs=loudness_lufs)
    return output_path


def _place_clips(
    clips: list[tuple[float, Path] | tuple[float, Path, float | None]],
    dest: np.ndarray,
    mask: np.ndarray,
    work: Path,
    sample_rate: int,
    total_frames: int,
    fade_ms: int = 12,
) -> None:
    ordered = sorted((_clip_bounds(item) for item in clips), key=lambda item: item[0])
    for index, (start, clip_path, end_s) in enumerate(ordered):
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        clip_audio = to_stereo(clip_audio)
        offset = max(0, int(round(start * sample_rate)))
        end = min(total_frames, offset + clip_audio.shape[0])
        if end_s is not None:
            # Rule 2: stop at the line's own timestamp — never end late.
            end = min(end, max(0, int(round(end_s * sample_rate))))
        if index + 1 < len(ordered):
            # Backstop: also stop before the next line's timestamp.
            next_offset = max(0, int(round(float(ordered[index + 1][0]) * sample_rate)))
            end = min(end, next_offset)
        if end <= offset:
            continue
        sl = clip_audio[: end - offset].copy()
        fade = max(1, int(sample_rate * max(0, fade_ms) / 1000.0))
        fade = min(fade, max(1, sl.shape[0] // 4))
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        eq = np.sin(0.5 * np.pi * ramp).astype(np.float32)
        sl[:fade] *= eq[:, None]
        sl[-fade:] *= eq[::-1][:, None]
        dest[offset:end] += sl
        mask[offset:end] = 1.0


def _clip_cache_token(path: Path) -> str:
    stat = Path(path).stat()
    mtime_ns = int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)))
    return f"{mtime_ns}_{int(stat.st_size)}"


def _preload_clips(paths: list[Path], work: Path, sample_rate: int) -> None:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(Path(path))
    workers = cpu_prep_workers(pending=len(unique) or 1)
    if workers == 1 or len(unique) <= 1:
        for path in unique:
            _load_clip(path, work, sample_rate)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage6-mix") as pool:
        list(pool.map(lambda p: _load_clip(p, work, sample_rate), unique))


def _load_clip(path: Path, work: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    path = Path(path)
    token = _clip_cache_token(path)
    try:
        audio, sr = load_wav(path)
        if int(sr) == int(sample_rate):
            return to_stereo(audio), int(sample_rate)
    except Exception:
        pass
    rs = work / f"{path.stem}_{sample_rate}_{token}.wav"
    if not rs.exists():
        resample_wav(path, rs, sample_rate=sample_rate, channels=2)
    return load_wav(rs)


def _place_mask_only(
    clips: list[tuple[float, Path] | tuple[float, Path, float | None]],
    mask: np.ndarray,
    work: Path,
    sample_rate: int,
    total_frames: int,
) -> None:
    for item in clips:
        start, clip_path, end_s = _clip_bounds(item)
        clip_audio, _ = _load_clip(clip_path, work, sample_rate)
        offset = max(0, int(round(start * sample_rate)))
        end = min(total_frames, offset + clip_audio.shape[0])
        if end_s is not None:
            end = min(end, int(round(end_s * sample_rate)))
        if end > offset:
            mask[offset:end] = 1.0


def _anchor_dialogue(
    layer_audio: np.ndarray,
    mask: np.ndarray,
    sr: int,
    anchor_db: float,
    *,
    max_lift_db: float = 6.0,
) -> np.ndarray:
    """Lift the whole dialogue layer when its median speech level sits under the anchor.

    One shared gain keeps line-to-line dynamics (whispers stay quiet, shouts stay loud)
    while making sure the main dialogue is not buried for the entire episode.
    """
    if not np.any(mask):
        return layer_audio
    speech = mask > 0.5
    padded = np.concatenate([[False], speech, [False]])
    edges = np.diff(padded.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    mono = to_mono(layer_audio)
    levels = []
    for a, b in zip(starts, ends):
        if b - a < int(0.2 * sr):
            continue
        levels.append(rms_to_db(float(np.sqrt(np.mean(np.square(mono[a:b]))))))
    if not levels:
        return layer_audio
    median_db = float(np.median(levels))
    lift = min(float(max_lift_db), float(anchor_db) - median_db)
    if lift < 0.5:
        return layer_audio
    out = layer_audio * (10 ** (lift / 20.0))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.97:
        out = soft_limit(out, ceiling=0.95)
    return out.astype(np.float32)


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
    bg_below_fg_db: float = BG_BELOW_FG_DB,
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
            fg_smr_db=smr_db if layer == LAYER_FOREGROUND else 10.5,
            bg_smr_db=smr_db if layer == LAYER_BACKGROUND_SPEECH else 4.0,
            bg_below_fg_db=bg_below_fg_db,
        )
        if target > speech_db + 0.4:
            gain = 10 ** ((target - speech_db) / 20.0)
            boosted = out[start:end] * gain
            peak = float(np.max(np.abs(boosted))) if boosted.size else 0.0
            if peak > 0.99:
                boosted *= 0.99 / peak
            out[start:end] = boosted
    return out


def _restore_quiet_gaps(
    ducked: np.ndarray,
    bed: np.ndarray,
    speech_mask: np.ndarray,
    sr: int,
    *,
    max_loss_db: float = 6.0,
) -> np.ndarray:
    """Put the cleaned bed back where ducking or gating left a gap too quiet."""
    out = ducked.copy()
    n = min(len(out), len(bed), len(speech_mask))
    hop = max(1, int(0.05 * sr))
    limit = 10 ** (-float(max_loss_db) / 20.0)
    for start in range(0, n, hop):
        end = min(n, start + hop)
        if float(np.mean(speech_mask[start:end])) > 0.15:
            continue
        bed_rms = float(np.sqrt(np.mean(np.square(bed[start:end])) + 1e-12))
        mix_rms = float(np.sqrt(np.mean(np.square(out[start:end])) + 1e-12))
        if bed_rms < 1e-4 or mix_rms >= bed_rms * limit:
            continue
        gain = min(4.0, (bed_rms * limit) / max(mix_rms, 1e-6))
        out[start:end] *= gain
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
    attack_ms: float = 100.0,
    release_ms: float = 400.0,
    hold_ms: float = 90.0,
    max_duck_db: float = 6.0,
) -> np.ndarray:
    """Envelope-following duck so BGM sits under speech without pumping."""
    if not np.any(mask) and not np.any(np.abs(speech) > 1e-5):
        return bed
    attack_ms = float(np.clip(attack_ms, 80.0, 120.0))
    release_ms = float(np.clip(release_ms, 300.0, 500.0))
    hold_ms = float(np.clip(hold_ms, 40.0, 160.0))
    activity = speech_activity_envelope(speech, sr, attack_ms=attack_ms, release_ms=release_ms)
    if activity.shape[0] < bed.shape[0]:
        pad = np.zeros(bed.shape[0] - activity.shape[0], dtype=np.float32)
        activity = np.concatenate([activity, pad])
    activity = activity[: bed.shape[0]]
    # Keep a little of the old mask so silent TTS pads still duck the window.
    mask_env = _smooth_mask(mask, max(1, int(attack_ms / 1000.0 * sr)), max(1, int(release_ms / 1000.0 * sr)))
    envelope = np.maximum(activity, mask_env * 0.85)
    bed_mono = to_mono(bed)
    speech_mono = to_mono(speech)
    hop = max(1, int(0.02 * sr))
    n = int(bed.shape[0])
    n_frames = int(np.ceil(n / hop))
    pad = n_frames * hop - n
    env_pad = np.pad(envelope[:n], (0, pad))
    bed_pad = np.pad(bed_mono[:n], (0, pad))
    speech_pad = np.pad(speech_mono[:n], (0, pad))
    env_frames = env_pad.reshape(n_frames, hop)
    bed_frames = bed_pad.reshape(n_frames, hop)
    speech_frames = speech_pad.reshape(n_frames, hop)
    active = np.max(env_frames, axis=1) >= 0.08
    bed_rms = np.sqrt(np.mean(np.square(bed_frames), axis=1))
    speech_rms = np.sqrt(np.mean(np.square(speech_frames), axis=1))
    duck_frames = np.full(n_frames, float(base_duck_db), dtype=np.float32)
    duck_frames[~active] = 0.0
    voiced = active & (speech_rms > 1e-8)
    if np.any(voiced):
        bed_db = 20.0 * np.log10(np.maximum(bed_rms[voiced], 1e-12))
        speech_db = 20.0 * np.log10(np.maximum(speech_rms[voiced], 1e-12))
        needed = (bed_db + float(min_smr_db)) - speech_db
        duck_frames[voiced] = np.minimum(
            float(max_duck_db),
            np.maximum(np.maximum(float(base_duck_db), needed), 0.0),
        )
    # Hold at 20 ms frame resolution (a few thousand steps) instead of per sample.
    hold_frames = int(round(hold_ms / 1000.0 * sr / hop))
    if hold_frames > 0 and duck_frames.size:
        held = duck_frames.copy()
        last = 0.0
        remain = 0
        for i in range(duck_frames.size):
            value = float(duck_frames[i])
            if value > 0.05:
                last = value
                remain = hold_frames
            elif remain > 0:
                held[i] = last
                remain -= 1
        duck_frames = held
    duck_db = np.repeat(duck_frames, hop)[:n].astype(np.float32)
    # Smooth the duck amount with the same attack/release so gain never jumps.
    duck_env = speech_activity_envelope(
        duck_db / max(1.0, float(np.max(duck_db) or 1.0)),
        sr,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )
    duck_db = duck_db * np.clip(np.maximum(envelope, duck_env), 0.0, 1.0)
    gain = 10 ** (-duck_db / 20.0)
    scale = 1.0 - envelope * (1.0 - gain)
    return bed * scale[:, None]


def _separate_background_from_foreground(
    background: np.ndarray,
    foreground: np.ndarray,
    bg_mask: np.ndarray,
    fg_mask: np.ndarray,
    sr: int,
    *,
    bg_below_fg_db: float,
) -> np.ndarray:
    """Keep Layer 2 about 7–10 dB under Layer 1 without dropping it into silence."""
    if not np.any(bg_mask):
        return background
    fg_db = rms_to_db(float(np.sqrt(np.mean(np.square(to_mono(foreground)[fg_mask > 0.5]))))) if np.any(fg_mask) else -22.0
    bg_speech = to_mono(background)[bg_mask > 0.5]
    if bg_speech.size == 0:
        return background
    bg_db = rms_to_db(float(np.sqrt(np.mean(np.square(bg_speech)))))
    target = fg_db - float(bg_below_fg_db)
    # Stay intelligible even when foreground is quiet.
    target = max(target, -32.0)
    if abs(bg_db - target) < 0.6:
        return background
    gain = 10 ** ((target - bg_db) / 20.0)
    out = background.copy()
    fade = max(1, int(0.04 * sr))
    envelope = _smooth_mask(bg_mask, fade, fade)
    scale = 1.0 + envelope * (gain - 1.0)
    out *= scale[:, None]
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.97:
        out *= 0.97 / peak
    return out


def _duck(bed: np.ndarray, mask: np.ndarray, sr: int, duck_db: float, fade_ms: int) -> np.ndarray:
    if duck_db <= 0 or not np.any(mask):
        return bed
    gain = 10 ** (-duck_db / 20.0)
    fade = max(1, int((fade_ms / 1000.0) * sr))
    envelope = _smooth_mask(mask, fade, fade)
    scale = 1.0 - envelope * (1.0 - gain)
    return bed * scale[:, None]


def _box_sum_same(values: np.ndarray, width: int) -> np.ndarray:
    """Centered moving sum via prefix sums, equivalent to ``np.convolve(..., ones(width), 'same')``."""
    x = np.asarray(values, dtype=np.float64)
    k = max(1, int(width))
    if x.size == 0:
        return x.astype(np.float32)
    if k == 1:
        return x.astype(np.float32)
    left = k // 2
    right = k - 1 - left
    padded = np.pad(x, (left, right), mode="constant")
    csum = np.cumsum(padded)
    total = csum[k - 1 :] - np.concatenate(([0.0], csum[:-k]))
    return total[: x.size].astype(np.float32)


def _smooth_mask(mask: np.ndarray, attack: int, release: int) -> np.ndarray:
    speech = mask > 0.5
    if not np.any(speech):
        return np.zeros_like(mask)
    dilated = np.clip(_box_sum_same(speech.astype(np.float32), max(attack, 1)), 0.0, 1.0)
    release_n = max(release, 1)
    smoothed = _box_sum_same(dilated, release_n) / float(release_n)
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)
