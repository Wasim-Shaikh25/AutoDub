"""Remove residual source-language vocal bleed from the Demucs BGM stem."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono, to_stereo


VOCAL_BAND_HZ = (150.0, 4000.0)
# In-window floor: about -18 dB. The old -12 dB floor left most of the
# speech-band ghost under dubbed lines. Still above the v8 -30 dB hole.
GATE_FLOOR = 0.12


def suppress_vocal_bleed(
    bgm_path: Path,
    vocals_path: Path,
    windows: list[tuple[float, float]],
    output_path: Path | None = None,
    *,
    subtract_gain: float = 0.55,
    band_duck: float = GATE_FLOOR,
    dominate_ratio: float = 0.85,
    blend_weight: float = 0.62,
    fade_ms: float = 48.0,
) -> Path:
    """Gently gate residual vocal bleed inside speech windows only.

    Acts only on frequency bins where the vocal stem dominates the BGM, with a
    floor near -18 dB and smooth transitions so music stays rich at dialogue edges.
    ``dominate_ratio``/``blend_weight`` loosen up for stems that carry most of
    the ghost (e.g. the demucs ``other`` stem inside dubbed windows).
    """
    bgm_path = Path(bgm_path)
    vocals_path = Path(vocals_path)
    output_path = Path(output_path) if output_path else bgm_path
    bgm, sr = load_wav(bgm_path)
    bgm = to_stereo(bgm)
    if vocals_path.exists():
        vocals, voc_sr = load_wav(vocals_path)
        vocals = to_stereo(vocals)
        if voc_sr != sr:
            vocals = _resample_stereo(vocals, voc_sr, sr)
    else:
        vocals = np.zeros_like(bgm)

    n = bgm.shape[0]
    if vocals.shape[0] < n:
        pad = np.zeros((n - vocals.shape[0], 2), dtype=np.float32)
        vocals = np.concatenate([vocals, pad], axis=0)
    vocals = vocals[:n]
    cleaned = bgm.copy()
    if not windows:
        save_wav(output_path, cleaned, sr)
        return output_path

    fade = max(1, int(sr * fade_ms / 1000.0))
    mask = _window_mask(n, sr, windows, fade)
    for ch in range(2):
        cleaned[:, ch] = _suppress_channel(
            bgm[:, ch],
            vocals[:, ch],
            mask,
            sr,
            subtract_gain=subtract_gain,
            band_duck=band_duck,
            dominate_ratio=dominate_ratio,
            blend_weight=blend_weight,
        )
    peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if peak > 0.99:
        cleaned *= 0.99 / peak
    save_wav(output_path, cleaned, sr)
    return output_path


def speech_band_energy(audio: np.ndarray, sr: int, start: float, end: float) -> float:
    """RMS of the 150–4000 Hz band inside ``[start, end]`` (for tests / audits)."""
    mono = to_mono(audio)
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    clip = mono[a:b]
    if clip.size < 16:
        return 0.0
    band = _bandpass(clip, sr, *VOCAL_BAND_HZ)
    return float(np.sqrt(np.mean(np.square(band))))


def _suppress_channel(
    bgm: np.ndarray,
    vocals: np.ndarray,
    mask: np.ndarray,
    sr: int,
    *,
    subtract_gain: float,
    band_duck: float,
    dominate_ratio: float,
    blend_weight: float,
) -> np.ndarray:
    gated = _vocal_aware_spectral_gate(
        bgm, vocals, sr, floor=float(band_duck), dominate_ratio=dominate_ratio
    )
    # Light time-domain help only where the vocal reference is present.
    voc_band = _bandpass(vocals, sr, *VOCAL_BAND_HZ)
    bgm_band = _bandpass(bgm, sr, *VOCAL_BAND_HZ)
    residual = bgm - bgm_band
    subtracted = bgm_band - float(subtract_gain) * voc_band
    limit = np.maximum(np.abs(bgm_band) * 0.72, 1e-4)
    subtracted = np.clip(subtracted, -limit, limit)
    treated = residual + subtracted
    w = float(np.clip(blend_weight, 0.0, 1.0))
    blended = w * gated + (1.0 - w) * treated
    return bgm * (1.0 - mask) + blended * mask


def _vocal_aware_spectral_gate(
    bgm: np.ndarray,
    vocals: np.ndarray,
    sr: int,
    *,
    floor: float = GATE_FLOOR,
    dominate_ratio: float = 0.85,
    n_fft: int = 1024,
) -> np.ndarray:
    hop = n_fft // 4
    window = np.hanning(n_fft).astype(np.float32)
    n = len(bgm)
    out = np.zeros(n + n_fft, dtype=np.float32)
    norm = np.zeros(n + n_fft, dtype=np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = (freqs >= VOCAL_BAND_HZ[0]) & (freqs <= VOCAL_BAND_HZ[1])
    floor = float(np.clip(floor, 0.04, 0.55))
    dominate_ratio = float(np.clip(dominate_ratio, 0.4, 1.0))
    for start in range(0, max(1, n - 1), hop):
        bgm_frame = np.zeros(n_fft, dtype=np.float32)
        voc_frame = np.zeros(n_fft, dtype=np.float32)
        sl = slice(start, min(n, start + n_fft))
        bgm_frame[: sl.stop - sl.start] = bgm[sl]
        voc_frame[: sl.stop - sl.start] = vocals[sl]
        bgm_frame *= window
        voc_frame *= window
        bgm_spec = np.fft.rfft(bgm_frame)
        voc_spec = np.fft.rfft(voc_frame)
        mag = np.abs(bgm_spec)
        voc_mag = np.abs(voc_spec)
        cleaned_mag = mag.copy()
        dominate = voc_mag > (mag * dominate_ratio + 1e-6)
        gain = np.ones_like(mag)
        # Only bins where the vocal stem dominates are pulled toward the floor.
        ratio = np.clip(voc_mag / (mag + voc_mag + 1e-8), 0.0, 1.0)
        gain[band] = 1.0 - (1.0 - floor) * ratio[band] * dominate[band].astype(np.float32)
        cleaned_mag *= gain
        phase = np.angle(bgm_spec)
        rebuilt = np.fft.irfft(cleaned_mag * np.exp(1j * phase), n=n_fft).astype(np.float32)
        rebuilt *= window
        out[start : start + n_fft] += rebuilt
        norm[start : start + n_fft] += window * window
    norm = np.maximum(norm, 1e-6)
    return (out[:n] / norm[:n]).astype(np.float32)


def _bandpass(signal: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    src = np.asarray(signal, dtype=np.float32)
    if src.size < 16:
        return src.copy()
    n = int(2 ** np.ceil(np.log2(src.size)))
    spec = np.fft.rfft(src, n=n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    gain = np.ones_like(freqs, dtype=np.float32)
    low_ramp = np.clip((freqs - (low_hz * 0.7)) / max(1.0, low_hz * 0.3), 0.0, 1.0)
    high_ramp = np.clip(((high_hz * 1.25) - freqs) / max(1.0, high_hz * 0.25), 0.0, 1.0)
    gain *= low_ramp * high_ramp
    filtered = np.fft.irfft(spec * gain, n=n).astype(np.float32)
    return filtered[: src.size]


def _window_mask(n: int, sr: int, windows: list[tuple[float, float]], fade: int) -> np.ndarray:
    mask = np.zeros(n, dtype=np.float32)
    for start, end in windows:
        a = max(0, int(round(start * sr)))
        b = min(n, int(round(end * sr)))
        if b > a:
            mask[a:b] = 1.0
    if fade > 1 and np.any(mask):
        kernel = np.ones(fade, dtype=np.float32) / float(fade)
        mask = np.convolve(mask, kernel, mode="same")
        mask = np.clip(mask, 0.0, 1.0)
    return mask


def _resample_stereo(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.size == 0:
        return audio
    duration = audio.shape[0] / float(src_sr)
    target_n = max(1, int(round(duration * dst_sr)))
    src_idx = np.linspace(0.0, audio.shape[0] - 1, target_n)
    left = np.interp(src_idx, np.arange(audio.shape[0]), audio[:, 0])
    right = np.interp(src_idx, np.arange(audio.shape[0]), audio[:, 1] if audio.shape[1] > 1 else audio[:, 0])
    return np.stack([left, right], axis=1).astype(np.float32)
