"""Acoustic prosody features extracted from the original actor vocal windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, load_wav_slice, to_mono
from autodub.audio.vad import frame_rms_envelope, speech_threshold
from autodub.emotion import EmotionTag, clamp_intensity, normalize_emotion

# Pitch tracking does not need 44.1/48 kHz; 16 kHz keeps Stage 5 prep cheap.
F0_TRACK_SR = 16000


@dataclass
class PauseBeat:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class ProsodyFeatures:
    duration: float = 0.0
    intensity_mean: float = 0.0
    intensity_std: float = 0.0
    intensity_peak: float = 0.0
    intensity_trend: float = 0.0
    intensity_class: str = "normal"
    rms_envelope: list[float] = field(default_factory=list)
    f0_contour: list[float] = field(default_factory=list)
    f0_median: float = 0.0
    f0_std: float = 0.0
    f0_slope: float = 0.0
    tone: str = "mid"
    cadence: float = 0.0
    pauses: list[PauseBeat] = field(default_factory=list)
    hop_s: float = 0.02

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["pauses"] = [{"start": p.start, "end": p.end} for p in self.pauses]
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "ProsodyFeatures":
        pauses = [PauseBeat(float(p["start"]), float(p["end"])) for p in data.get("pauses") or []]
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data and k != "pauses"}
        feat = cls(**known)
        feat.pauses = pauses
        return feat


def extract_prosody(
    mono: np.ndarray,
    sr: int,
    *,
    pause_s: float = 0.25,
    frame_ms: float = 20.0,
) -> ProsodyFeatures:
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    duration = clip.size / float(sr) if sr else 0.0
    # F0 on a long concatenated window is wasted work; keep the original duration
    # but analyse pitch on a capped voiced slice.
    analysis = clip
    max_n = int(3.0 * sr) if sr else clip.size
    if clip.size > max_n > 0:
        analysis = clip[:max_n]
    env, hop_s = frame_rms_envelope(clip, sr, frame_ms=frame_ms)
    if env.size == 0:
        return ProsodyFeatures(duration=duration, hop_s=hop_s)

    intensity_mean = float(np.mean(env))
    intensity_std = float(np.std(env))
    intensity_peak = float(np.max(env))
    intensity_trend = _trend(env)
    intensity_class = classify_intensity(intensity_mean, intensity_peak, intensity_std)

    f0 = f0_contour(analysis, sr, hop_s=hop_s)
    voiced_f0 = np.array([v for v in f0 if v > 0], dtype=np.float32)
    f0_median = float(np.median(voiced_f0)) if voiced_f0.size else 0.0
    f0_std = float(np.std(voiced_f0)) if voiced_f0.size else 0.0
    f0_slope = _trend(voiced_f0) if voiced_f0.size else 0.0
    tone = classify_tone(f0_median, f0_slope, f0_std)

    pauses = detect_internal_pauses(env, hop_s, pause_s=pause_s)
    cadence = speaking_cadence(env, hop_s)

    return ProsodyFeatures(
        duration=float(duration),
        intensity_mean=intensity_mean,
        intensity_std=intensity_std,
        intensity_peak=intensity_peak,
        intensity_trend=intensity_trend,
        intensity_class=intensity_class,
        rms_envelope=[float(v) for v in env],
        f0_contour=[float(v) for v in f0],
        f0_median=f0_median,
        f0_std=f0_std,
        f0_slope=f0_slope,
        tone=tone,
        cadence=cadence,
        pauses=pauses,
        hop_s=float(hop_s),
    )


def extract_line_prosody(
    vocals_path: Path,
    start: float,
    end: float,
    *,
    pause_s: float = 0.25,
    mono: np.ndarray | None = None,
    sr: int | None = None,
) -> ProsodyFeatures:
    if mono is not None and sr:
        clip_sr = int(sr)
        a = max(0, int(start * clip_sr))
        b = min(len(mono), int(end * clip_sr))
        return extract_prosody(np.asarray(mono[a:b], dtype=np.float32), clip_sr, pause_s=pause_s)
    audio, clip_sr = load_wav_slice(vocals_path, start, end)
    return extract_prosody(to_mono(audio), clip_sr, pause_s=pause_s)


def classify_intensity(mean: float, peak: float, std: float) -> str:
    if peak < 0.035 or mean < 0.018:
        return "whisper"
    if peak < 0.07 or mean < 0.035:
        return "soft"
    if peak > 0.28 or mean > 0.16:
        return "shout"
    if peak > 0.18 or mean > 0.10 or std > 0.06:
        return "loud"
    return "normal"


def classify_tone(f0_median: float, f0_slope: float, f0_std: float) -> str:
    if f0_median <= 0:
        return "mid"
    if f0_median >= 240 or (f0_median >= 200 and f0_slope > 8):
        return "high"
    if f0_median <= 140 and f0_slope <= 4:
        return "low"
    if f0_slope > 18 or f0_std > 45:
        return "high"
    if f0_slope < -18:
        return "low"
    return "mid"


def detect_internal_pauses(
    envelope: np.ndarray,
    hop_s: float,
    *,
    pause_s: float = 0.25,
) -> list[PauseBeat]:
    if envelope.size == 0:
        return []
    thresh = max(0.008, speech_threshold(envelope) * 0.45)
    silent = envelope < thresh
    min_frames = max(1, int(round(pause_s / max(hop_s, 1e-4))))
    pauses: list[PauseBeat] = []
    start_idx: int | None = None
    n = silent.size
    for i, flag in enumerate(list(silent) + [False]):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            # Ignore leading/trailing silence; only internal dramatic beats.
            if start_idx > 1 and i < n - 1 and (i - start_idx) >= min_frames:
                pauses.append(PauseBeat(start_idx * hop_s, i * hop_s))
            start_idx = None
    return pauses


def speaking_cadence(envelope: np.ndarray, hop_s: float) -> float:
    """Estimate syllable-like energy peaks per second."""
    if envelope.size < 3 or hop_s <= 0:
        return 0.0
    thresh = speech_threshold(envelope)
    mid = envelope[1:-1]
    peaks = int(np.sum((mid >= thresh) & (mid >= envelope[:-2]) & (mid >= envelope[2:])))
    duration = envelope.size * hop_s
    return float(peaks / max(duration, 1e-3))


def f0_contour(mono: np.ndarray, sr: int, *, hop_s: float = 0.02) -> list[float]:
    """Autocorrelation F0 tracker, 70–400 Hz. Unvoiced frames are 0."""
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    if sr > F0_TRACK_SR:
        clip = _resample_mono(clip, sr, F0_TRACK_SR)
        sr = F0_TRACK_SR
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop * 2, int(0.04 * sr))
    if clip.size < win:
        return [0.0]
    min_lag = max(1, int(sr / 400.0))
    max_lag = min(win - 1, int(sr / 70.0))
    contour: list[float] = []
    for start in range(0, max(1, clip.size - win + 1), hop):
        frame = clip[start : start + win]
        contour.append(_frame_f0(frame, sr, min_lag, max_lag))
    return contour or [0.0]


def map_prosody_to_emotion(features: ProsodyFeatures, tagged: EmotionTag | None = None) -> EmotionTag:
    """Blend lexical emotion tags with measured intensity, tone, and contour."""
    base = tagged.clamped() if tagged is not None else EmotionTag()
    emotion = normalize_emotion(base.emotion)
    intensity = clamp_intensity(base.intensity)

    measured = {
        "whisper": 0.22,
        "soft": 0.34,
        "normal": 0.48,
        "loud": 0.72,
        "shout": 0.90,
    }.get(features.intensity_class, 0.48)
    if features.intensity_trend > 0.04:
        measured = min(1.0, measured + 0.08)
    intensity = clamp_intensity(0.40 * intensity + 0.60 * measured)

    if features.intensity_class == "whisper":
        emotion = "whisper"
    elif features.intensity_class == "shout" and emotion in {"neutral", "urgent"}:
        emotion = "angry" if features.tone == "high" else "excited"
    elif features.tone == "high" and features.f0_slope > 12 and emotion == "neutral":
        emotion = "excited"
    elif features.tone == "low" and features.intensity_class in {"whisper", "soft"} and emotion == "neutral":
        emotion = "sad"
    elif features.cadence > 6.5 and emotion == "neutral":
        emotion = "urgent"
    return EmotionTag(emotion, intensity).clamped()


def map_prosody_to_tts_params(
    features: ProsodyFeatures,
    emotion: str,
    intensity: float,
    *,
    base_exaggeration: float = 0.5,
    base_cfg: float = 0.5,
) -> dict[str, float | str]:
    """Drive Chatterbox / IndexTTS controls from measured acoustics."""
    from autodub.emotion import chatterbox_prosody, indextts_emotion_vector

    tag = map_prosody_to_emotion(features, EmotionTag(emotion, intensity))
    exaggeration, cfg = chatterbox_prosody(
        tag.emotion,
        tag.intensity,
        base_exaggeration=base_exaggeration,
        base_cfg=base_cfg,
    )
    # Extra acoustic nudge: whispers stay intimate, shouts open up.
    if features.intensity_class == "whisper":
        exaggeration = min(exaggeration, 0.38)
        cfg = max(cfg, 0.55)
    elif features.intensity_class == "shout":
        exaggeration = max(exaggeration, 0.92)
        cfg = min(cfg, 0.28)
    elif features.intensity_class == "loud":
        exaggeration = max(exaggeration, 0.74)
        cfg = min(cfg, 0.34)
    elif features.intensity_class == "soft":
        exaggeration = min(exaggeration, 0.50)
        cfg = max(cfg, 0.48)
    if features.tone == "high":
        exaggeration = min(1.25, exaggeration + 0.06)
    elif features.tone == "low":
        exaggeration = max(0.25, exaggeration - 0.04)
    return {
        "emotion": tag.emotion,
        "emotion_intensity": tag.intensity,
        "exaggeration": round(float(exaggeration), 3),
        "cfg_weight": round(float(cfg), 3),
        "indextts_alpha": round(float(tag.intensity), 3),
        "indextts_vector": indextts_emotion_vector(tag.emotion, tag.intensity),
    }


def split_english_on_pauses(text: str, pauses: list[PauseBeat], duration: float) -> list[str]:
    """Split a multi-beat English line so internal pauses can be re-inserted."""
    cleaned = " ".join((text or "").split())
    if not cleaned or not pauses or duration <= 0:
        return [cleaned] if cleaned else []
    words = cleaned.split()
    if len(words) < 2:
        return [cleaned]
    n_beats = len(pauses) + 1
    if len(words) < n_beats:
        return [cleaned]

    # Prefer punctuation boundaries when they exist.
    punct_parts = _split_on_punctuation(cleaned)
    if len(punct_parts) == n_beats:
        return punct_parts

    # Otherwise split proportionally to the original pause positions.
    cuts = []
    for pause in pauses:
        ratio = min(0.95, max(0.05, ((pause.start + pause.end) * 0.5) / duration))
        cuts.append(ratio)
    indices = [0]
    for ratio in cuts:
        idx = int(round(ratio * len(words)))
        idx = min(len(words) - (n_beats - len(indices)), max(indices[-1] + 1, idx))
        indices.append(idx)
    indices.append(len(words))
    beats = []
    for a, b in zip(indices, indices[1:]):
        piece = " ".join(words[a:b]).strip()
        if piece:
            beats.append(piece)
    return beats or [cleaned]


def _split_on_punctuation(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for token in text.split():
        buf.append(token)
        if token[-1:] in {".", "!", "?", ",", ";", ":", "…"}:
            parts.append(" ".join(buf))
            buf = []
    if buf:
        parts.append(" ".join(buf))
    return [p for p in parts if p]


def _trend(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size < 2:
        return 0.0
    x = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
    x = x - x.mean()
    y = arr - arr.mean()
    denom = float(np.dot(x, x)) or 1.0
    return float(np.dot(x, y) / denom)


def _frame_f0(frame: np.ndarray, sr: int, min_lag: int, max_lag: int) -> float:
    if frame.size < max_lag + 2:
        return 0.0
    windowed = frame * np.hanning(frame.size).astype(np.float32)
    windowed = windowed - float(np.mean(windowed))
    energy = float(np.dot(windowed, windowed))
    if energy < 1e-6:
        return 0.0
    n = int(windowed.size)
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(windowed.astype(np.float64), n=nfft)
    corr = np.fft.irfft(spec * np.conjugate(spec), n=nfft)[:n]
    corr = corr / (corr[0] + 1e-8)
    region = corr[min_lag : max_lag + 1]
    if region.size == 0:
        return 0.0
    peak_i = int(np.argmax(region))
    peak = float(region[peak_i])
    if peak < 0.35:
        return 0.0
    lag = min_lag + peak_i
    if lag <= 0:
        return 0.0
    return float(sr) / float(lag)


def _resample_mono(mono: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr <= 0 or target_sr <= 0 or sr == target_sr or mono.size == 0:
        return np.asarray(mono, dtype=np.float32)
    duration = mono.size / float(sr)
    n = max(1, int(round(duration * target_sr)))
    if mono.size == 1:
        return np.full(n, float(mono[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.interp(x_new, x_old, mono.astype(np.float64)).astype(np.float32)
