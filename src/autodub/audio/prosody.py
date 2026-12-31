"""Acoustic prosody features extracted from the original actor vocal windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, load_wav_slice, to_mono
from autodub.audio.vad import frame_rms_envelope, speech_threshold
from autodub.emotion import EmotionTag, clamp_intensity, normalize_emotion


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


MAX_INTERNAL_PAUSE_S = 0.60
SPLIT_INTERNAL_GAP_S = 0.90


def detect_internal_pauses(
    envelope: np.ndarray,
    hop_s: float,
    *,
    pause_s: float = 0.25,
    max_pause_s: float = MAX_INTERNAL_PAUSE_S,
    split_gap_s: float = SPLIT_INTERNAL_GAP_S,
) -> list[PauseBeat]:
    if envelope.size == 0:
        return []
    thresh = max(0.008, speech_threshold(envelope) * 0.45)
    silent = envelope < thresh
    min_frames = max(1, int(round(pause_s / max(hop_s, 1e-4))))
    max_frames = max(min_frames, int(round(max_pause_s / max(hop_s, 1e-4))))
    split_frames = max(max_frames + 1, int(round(split_gap_s / max(hop_s, 1e-4))))
    pauses: list[PauseBeat] = []
    start_idx: int | None = None
    n = silent.size
    for i, flag in enumerate(list(silent) + [False]):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            width = i - start_idx
            # Ignore leading/trailing silence. Long non-speech gaps are segment
            # splits, not dramatic beats to re-insert as digital silence.
            if start_idx > 1 and i < n - 1 and min_frames <= width < split_frames:
                capped = min(width, max_frames)
                pauses.append(PauseBeat(start_idx * hop_s, (start_idx + capped) * hop_s))
            start_idx = None
    return pauses


def speaking_cadence(envelope: np.ndarray, hop_s: float) -> float:
    """Estimate syllable-like energy peaks per second."""
    if envelope.size < 3 or hop_s <= 0:
        return 0.0
    thresh = speech_threshold(envelope)
    peaks = 0
    for i in range(1, envelope.size - 1):
        if envelope[i] >= thresh and envelope[i] >= envelope[i - 1] and envelope[i] >= envelope[i + 1]:
            peaks += 1
    duration = envelope.size * hop_s
    return float(peaks / max(duration, 1e-3))


def f0_contour(mono: np.ndarray, sr: int, *, hop_s: float = 0.02) -> list[float]:
    """Autocorrelation F0 tracker, 70–400 Hz. Unvoiced frames are 0."""
    clip = to_mono(np.asarray(mono, dtype=np.float32))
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


def map_prosody_to_emotion(
    features: ProsodyFeatures,
    tagged: EmotionTag | None = None,
    *,
    speaker_median_rms: float | None = None,
    text: str = "",
) -> EmotionTag:
    """Blend lexical emotion tags with measured intensity, tone, and contour."""
    from autodub.emotion import classify_line_emotion

    return classify_line_emotion(
        text,
        intensity_mean=features.intensity_mean,
        intensity_peak=features.intensity_peak,
        intensity_std=features.intensity_std,
        intensity_class=features.intensity_class,
        f0_std=features.f0_std,
        f0_slope=features.f0_slope,
        cadence=features.cadence,
        tone=features.tone,
        speaker_median_rms=speaker_median_rms,
        tagged=tagged,
    )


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

    tag = map_prosody_to_emotion(features, EmotionTag(emotion, intensity), text="")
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


def split_target_text_on_pauses(text: str, pauses: list[PauseBeat], duration: float) -> list[str]:
    """Split a multi-beat target-language line so internal pauses can be re-inserted.

    Whitespace word-splitting: works for space-delimited target languages (English,
    Spanish, Hindi, ...). Not generalized to non-space-delimited scripts (Chinese,
    Japanese, Thai) -- those would need a language-aware tokenizer instead of
    ``str.split()``, which is out of scope for this pass.
    """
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
    corr = np.correlate(windowed, windowed, mode="full")[frame.size - 1 :]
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
