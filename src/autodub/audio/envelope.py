"""Time-aligned intensity envelope transfer from the original vocal onto TTS."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.vad import frame_rms_envelope


def transfer_intensity_envelope(
    tts_path: Path,
    reference_mono: np.ndarray,
    sr_ref: int,
    output_path: Path | None = None,
    *,
    min_gain: float = 0.35,
    max_gain: float = 2.20,
    smooth_frames: int = 5,
    peak_limit: float = 0.97,
    floor_rms: float = 0.012,
) -> Path:
    """Warp TTS loudness so rises, drops, and emphasis follow the original actor.

    Gains are bounded so speech stays intelligible and never clips or disappears.
    """
    tts_path = Path(tts_path)
    output_path = Path(output_path) if output_path else tts_path
    audio, sr = load_wav(tts_path)
    tts_mono = to_mono(audio)
    ref = to_mono(np.asarray(reference_mono, dtype=np.float32))
    if tts_mono.size < 16 or ref.size < 16:
        save_wav(output_path, audio, sr)
        return output_path

    tts_env, hop_s = frame_rms_envelope(tts_mono, sr, frame_ms=20.0)
    ref_env, _ = frame_rms_envelope(ref, sr_ref, frame_ms=20.0)
    if tts_env.size == 0 or ref_env.size == 0:
        save_wav(output_path, audio, sr)
        return output_path

    aligned_ref = np.interp(
        np.linspace(0.0, 1.0, tts_env.size),
        np.linspace(0.0, 1.0, ref_env.size),
        ref_env,
    ).astype(np.float32)
    tts_safe = np.maximum(tts_env, floor_rms)
    ref_safe = np.maximum(aligned_ref, floor_rms * 0.5)
    # Match relative contour, not absolute original loudness (Stage 5 already
    # levels each line to the dialogue target).
    tts_norm = tts_safe / (float(np.median(tts_safe)) + 1e-8)
    ref_norm = ref_safe / (float(np.median(ref_safe)) + 1e-8)
    gain = ref_norm / np.maximum(tts_norm, 1e-3)
    gain = np.clip(gain, min_gain, max_gain)
    if smooth_frames > 1:
        kernel = np.ones(int(smooth_frames), dtype=np.float32) / float(smooth_frames)
        gain = np.convolve(gain, kernel, mode="same")
        gain = np.clip(gain, min_gain, max_gain)

    hop = max(1, int(round(hop_s * sr)))
    sample_gain = np.ones(tts_mono.size, dtype=np.float32)
    for i, g in enumerate(gain):
        a = i * hop
        b = min(tts_mono.size, (i + 1) * hop)
        if b > a:
            sample_gain[a:b] = float(g)
    if audio.ndim == 1:
        shaped = audio * sample_gain
    else:
        shaped = audio * sample_gain[:, None]
    peak = float(np.max(np.abs(shaped))) if shaped.size else 0.0
    if peak > peak_limit:
        shaped *= peak_limit / peak
    # Never let the line collapse into silence.
    out_rms = float(np.sqrt(np.mean(np.square(to_mono(shaped))))) if shaped.size else 0.0
    if out_rms < floor_rms:
        shaped *= floor_rms / max(out_rms, 1e-8)
        peak = float(np.max(np.abs(shaped))) if shaped.size else 0.0
        if peak > peak_limit:
            shaped *= peak_limit / peak
    save_wav(output_path, shaped, sr)
    return output_path


def transfer_line_envelope(
    tts_path: Path,
    vocals_path: Path,
    start: float,
    end: float,
    output_path: Path | None = None,
    **kwargs,
) -> Path:
    audio, sr = load_wav(vocals_path)
    mono = to_mono(audio)
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    return transfer_intensity_envelope(tts_path, mono[a:b], sr, output_path, **kwargs)
