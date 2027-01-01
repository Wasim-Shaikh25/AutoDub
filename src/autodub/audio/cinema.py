"""Cinema acoustic blending so dubbed voices sit inside the original scene."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, load_wav_slice, save_wav, to_mono, to_stereo


def blend_clip_for_cinema(
    clip_path: Path,
    output_path: Path,
    *,
    reference_wav: Path | None = None,
    start: float = 0.0,
    end: float | None = None,
    layer: str = "foreground",
    sample_rate: int = 44100,
    fade_ms: int = 40,
    room: float | None = None,
    reference_audio: np.ndarray | None = None,
    reference_sr: int | None = None,
    early_reflections: bool = False,
) -> Path:
    """Match spectrum to the original stem, add light room, and fade edges."""
    audio, sr = load_wav(clip_path)
    stereo = to_stereo(audio)
    if sr != sample_rate:
        # Caller is expected to pass already-resampled clips; keep native rate otherwise.
        sample_rate = sr
    mono_ref = None
    if reference_audio is not None:
        ref_mono = to_mono(np.asarray(reference_audio, dtype=np.float32))
        ref_sr = int(reference_sr or sample_rate)
        mono_ref = ref_mono if ref_mono.size else None
        if mono_ref is not None and ref_sr != sample_rate and mono_ref.size:
            duration = mono_ref.size / float(ref_sr)
            target_n = max(1, int(round(duration * sample_rate)))
            idx = np.clip((np.arange(target_n) * (ref_sr / sample_rate)).astype(int), 0, mono_ref.size - 1)
            mono_ref = mono_ref[idx]
    elif reference_wav and Path(reference_wav).exists():
        slice_end = float(end) if end is not None else float(start) + max(0.04, stereo.shape[0] / float(sample_rate) + 0.05)
        ref, ref_sr = load_wav_slice(reference_wav, start, slice_end)
        ref_mono = to_mono(ref)
        mono_ref = ref_mono if ref_mono.size else None
        if mono_ref is not None and ref_sr != sample_rate and mono_ref.size:
            # Cheap nearest-neighbour resample of the short reference slice.
            duration = mono_ref.size / float(ref_sr)
            target_n = max(1, int(round(duration * sample_rate)))
            idx = np.clip((np.arange(target_n) * (ref_sr / sample_rate)).astype(int), 0, mono_ref.size - 1)
            mono_ref = mono_ref[idx]

    wet = 0.08 if (layer or "foreground") == "foreground" else 0.16
    if room is not None:
        wet = float(room)
    air_amount = 0.18 if layer == "foreground" else 0.28
    delay_ms = 18 if layer == "foreground" else 28
    blended = np.zeros_like(stereo)
    for ch in range(stereo.shape[1]):
        channel = stereo[:, ch]
        matched = match_spectrum(channel, mono_ref, sample_rate) if mono_ref is not None else channel
        softened = rolloff_air(matched, sample_rate, amount=air_amount)
        if early_reflections:
            blended[:, ch] = add_early_reflections(softened, sample_rate, wet=wet, delay_ms=delay_ms)
        else:
            blended[:, ch] = softened
    faded = apply_edge_fades(blended, sample_rate, fade_ms=fade_ms)
    peak = float(np.max(np.abs(faded))) if faded.size else 0.0
    if peak > 0.99:
        faded *= 0.99 / peak
    save_wav(output_path, faded, sample_rate)
    return Path(output_path)


def match_spectrum(signal: np.ndarray, reference: np.ndarray | None, sample_rate: int) -> np.ndarray:
    """Gently pull TTS brightness toward the original dialogue stem."""
    src = np.asarray(signal, dtype=np.float32)
    if reference is None or reference.size < 32 or src.size < 32:
        return src
    n = int(2 ** np.ceil(np.log2(max(src.size, 64))))
    src_spec = np.fft.rfft(src, n=n)
    ref = np.asarray(reference, dtype=np.float32)
    ref_spec = np.fft.rfft(ref, n=n)
    src_mag = np.abs(src_spec) + 1e-8
    ref_mag = np.abs(ref_spec) + 1e-8
    # Smooth the ratio so we match overall colour, not frame-level noise.
    ratio = ref_mag / src_mag
    kernel = np.ones(9, dtype=np.float32) / 9.0
    smooth = np.convolve(ratio, kernel, mode="same")
    # Limit correction so the clone identity stays intact.
    smooth = np.clip(smooth, 0.55, 1.45)
    # Bias the top octave toward the reference so close-mic AI sheen is reduced.
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    air = np.clip((freqs - 6000.0) / 6000.0, 0.0, 1.0)
    smooth = smooth * (1.0 - 0.25 * air) + np.minimum(smooth, 1.0) * (0.25 * air)
    shaped = np.fft.irfft(src_spec * smooth, n=n)[: src.size]
    return shaped.astype(np.float32)


def rolloff_air(signal: np.ndarray, sample_rate: int, *, amount: float = 0.2) -> np.ndarray:
    """One-pole high-shelf style roll-off above ~7 kHz."""
    src = np.asarray(signal, dtype=np.float32)
    if src.size == 0 or amount <= 0:
        return src
    n = int(2 ** np.ceil(np.log2(max(src.size, 64))))
    spec = np.fft.rfft(src, n=n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    shelf = 1.0 - amount * np.clip((freqs - 7000.0) / 5000.0, 0.0, 1.0)
    out = np.fft.irfft(spec * shelf, n=n)[: src.size]
    return out.astype(np.float32)


def add_early_reflections(
    signal: np.ndarray,
    sample_rate: int,
    *,
    wet: float = 0.08,
    delay_ms: float = 18.0,
) -> np.ndarray:
    """Short early-reflection pair; dry stays dominant so dialogue remains intelligible."""
    src = np.asarray(signal, dtype=np.float32)
    if src.size == 0 or wet <= 0:
        return src
    delay = max(1, int(sample_rate * delay_ms / 1000.0))
    delay2 = delay + max(1, int(sample_rate * 0.011))
    wet_buf = np.zeros_like(src)
    if delay < src.size:
        wet_buf[delay:] += src[:-delay] * 0.55
    if delay2 < src.size:
        wet_buf[delay2:] += src[:-delay2] * 0.28
    mixed = src * (1.0 - wet) + wet_buf * wet
    return mixed.astype(np.float32)


def apply_edge_fades(audio: np.ndarray, sample_rate: int, *, fade_ms: int = 40) -> np.ndarray:
    data = np.array(audio, dtype=np.float32, copy=True)
    if data.size == 0:
        return data
    frames = data.shape[0]
    fade = max(1, int(sample_rate * fade_ms / 1000.0))
    fade = min(fade, max(1, frames // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    if data.ndim == 1:
        data[:fade] *= ramp
        data[-fade:] *= ramp[::-1]
    else:
        data[:fade] *= ramp[:, None]
        data[-fade:] *= ramp[::-1][:, None]
    return data


def high_frequency_ratio(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 6000.0) -> float:
    mono = to_mono(audio) if audio.ndim > 1 else np.asarray(audio, dtype=np.float32)
    if mono.size < 16:
        return 0.0
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sample_rate)
    total = float(np.sum(spec) + 1e-8)
    high = float(np.sum(spec[freqs >= cutoff_hz]))
    return high / total
