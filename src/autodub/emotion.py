"""Per-line emotion labels and TTS prosody mapping."""

from __future__ import annotations

from dataclasses import dataclass

EMOTIONS = (
    "neutral",
    "angry",
    "sad",
    "happy",
    "excited",
    "fearful",
    "whisper",
    "sarcastic",
    "urgent",
    "surprised",
    "disgusted",
    "tender",
    "anxious",
    "determined",
    "playful",
)
EMOTION_LIST = ", ".join(EMOTIONS)

# IndexTTS2 vector order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
_INDEX_VECTORS: dict[str, list[float]] = {
    "neutral": [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.70],
    "happy": [0.75, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.00],
    "angry": [0.00, 0.80, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "sad": [0.00, 0.00, 0.75, 0.00, 0.00, 0.05, 0.00, 0.00],
    "excited": [0.40, 0.00, 0.00, 0.00, 0.00, 0.00, 0.40, 0.00],
    "fearful": [0.00, 0.00, 0.10, 0.70, 0.00, 0.00, 0.00, 0.00],
    "whisper": [0.00, 0.00, 0.10, 0.00, 0.00, 0.25, 0.00, 0.45],
    "sarcastic": [0.10, 0.25, 0.00, 0.00, 0.35, 0.00, 0.00, 0.10],
    "urgent": [0.00, 0.35, 0.00, 0.25, 0.00, 0.00, 0.20, 0.00],
    "surprised": [0.05, 0.00, 0.00, 0.05, 0.00, 0.00, 0.75, 0.00],
    "disgusted": [0.00, 0.15, 0.00, 0.00, 0.70, 0.00, 0.00, 0.00],
    "tender": [0.30, 0.00, 0.10, 0.00, 0.00, 0.20, 0.00, 0.35],
    "anxious": [0.00, 0.00, 0.10, 0.55, 0.00, 0.10, 0.15, 0.00],
    "determined": [0.00, 0.30, 0.00, 0.00, 0.00, 0.00, 0.00, 0.45],
    "playful": [0.55, 0.00, 0.00, 0.00, 0.00, 0.00, 0.20, 0.10],
}

# Chatterbox: (base_exaggeration, intensity_gain, cfg_weight)
# Excited / urgent / angry / crying lines get more exaggeration and a looser CFG
# so the clone keeps feeling instead of a flat studio read.
_CHATTERBOX: dict[str, tuple[float, float, float]] = {
    "neutral": (0.42, 0.14, 0.48),
    "happy": (0.62, 0.36, 0.34),
    "angry": (0.62, 0.22, 0.32),
    "sad": (0.52, 0.22, 0.40),
    "excited": (0.60, 0.20, 0.32),
    "fearful": (0.70, 0.36, 0.30),
    "whisper": (0.30, 0.12, 0.60),
    "sarcastic": (0.64, 0.30, 0.30),
    "urgent": (0.76, 0.36, 0.24),
    "surprised": (0.72, 0.34, 0.28),
    "disgusted": (0.62, 0.30, 0.34),
    "tender": (0.48, 0.22, 0.44),
    "anxious": (0.62, 0.34, 0.32),
    "determined": (0.66, 0.30, 0.34),
    "playful": (0.66, 0.30, 0.30),
}

_KO_CUES: list[tuple[str, tuple[str, ...]]] = [
    ("angry", ("닥쳐", "뭐야", "씨발", "짜증", "화가", "꺼져", "미쳤")),
    ("sad", ("미안", "슬프", "울", "보고 싶", "그리워", "아프")),
    ("happy", ("사랑", "좋아", "행복", "고마워", "기뻐")),
    ("fearful", ("무서", "안돼", "살려", "도망")),
    ("urgent", ("빨리", "지금", "당장", "위험")),
    ("whisper", ("쉿", "조용", "비밀")),
    ("surprised", ("헉", "어머", "세상에", "진짜?", "설마", "깜짝", "대박")),
    ("disgusted", ("역겨", "더러", "징그", "혐오", "토할")),
    ("tender", ("괜찮아", "걱정 마", "고생했", "소중", "안아", "곁에 있")),
    ("anxious", ("불안", "어떡해", "걱정", "떨려", "초조")),
    ("determined", ("반드시", "꼭 할", "포기 안", "끝까지", "약속할")),
    ("playful", ("ㅋㅋ", "장난", "놀리", "농담")),
]

_EN_CUES: list[tuple[str, tuple[str, ...]]] = [
    ("angry", ("shut up", "damn", "angry", "hate", "idiot", "get out", "how dare")),
    ("sad", ("sorry", "sad", "cry", "miss you", "hurt", "please don't")),
    ("happy", ("love", "happy", "thank", "glad")),
    ("fearful", ("scared", "afraid", "help", "run")),
    ("urgent", ("hurry", "now", "quickly", "danger", "call 911", "right now")),
    ("whisper", ("quiet", "whisper", "secret")),
    ("excited", ("wow", "amazing", "let's go", "yes!")),
    ("surprised", ("what?!", "no way", "you're kidding", "oh my god", "seriously?", "can't be")),
    ("disgusted", ("disgusting", "gross", "sick of", "revolting", "how could you")),
    ("tender", ("it's okay", "it's alright", "i'm here", "you did well", "take care", "my dear", "sweetheart")),
    ("anxious", ("what if", "i'm worried", "nervous", "oh no", "i don't know what to do")),
    ("determined", ("i will", "i won't give up", "i promise", "no matter what", "i'll make sure")),
    ("playful", ("just kidding", "teasing", "come on,", "haha", "silly")),
]

HIGH_EMOTIONS = frozenset({"angry", "excited", "urgent", "fearful", "shouting", "crying"})
HIGH_INTENSITY = 0.55


@dataclass(frozen=True)
class EmotionTag:
    emotion: str = "neutral"
    intensity: float = 0.4

    def clamped(self) -> "EmotionTag":
        return EmotionTag(normalize_emotion(self.emotion), clamp_intensity(self.intensity))


def normalize_emotion(value: str | None) -> str:
    key = (value or "neutral").strip().lower()
    aliases = {
        "anger": "angry",
        "mad": "angry",
        "fear": "fearful",
        "afraid": "fearful",
        "scared": "fearful",
        "joy": "happy",
        "surprise": "surprised",
        "shocked": "surprised",
        "shock": "surprised",
        "disgust": "disgusted",
        "gentle": "tender",
        "loving": "tender",
        "affectionate": "tender",
        "worried": "anxious",
        "nervous": "anxious",
        "resolute": "determined",
        "firm": "determined",
        "teasing": "playful",
        "joking": "playful",
        "calm": "neutral",
        "soft": "whisper",
        "shouting": "angry",
        "shout": "angry",
        "yell": "angry",
        "yelling": "angry",
        "crying": "sad",
        "cry": "sad",
        "panic": "urgent",
        "panicked": "urgent",
    }
    key = aliases.get(key, key)
    return key if key in EMOTIONS else "neutral"


def clamp_intensity(value: float | int | str | None, default: float = 0.4) -> float:
    try:
        number = float(value) if value is not None else default
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


def infer_emotion_offline(text: str) -> EmotionTag:
    """Heuristic tags for NLLB / stub runs that have no LLM emotion head."""
    raw = text or ""
    lowered = raw.lower()
    emotion = "neutral"
    intensity = 0.35
    for label, cues in _KO_CUES + _EN_CUES:
        if any(cue in raw or cue in lowered for cue in cues):
            emotion = label
            intensity = 0.62
            break
    if raw.strip().endswith("!"):
        if emotion == "neutral":
            emotion = "excited"
        intensity = max(intensity, 0.7)
    elif raw.strip().endswith("?"):
        # A question is not an emergency: keep the label, only lift intensity a little.
        intensity = max(intensity, 0.45)
    elif "..." in raw or "…" in raw:
        if emotion == "neutral":
            emotion = "sad"
        intensity = max(intensity, 0.45)
    return EmotionTag(emotion, clamp_intensity(intensity)).clamped()


def indextts_emotion_vector(emotion: str, intensity: float) -> list[float]:
    """Scale the IndexTTS2 8-vector by intensity and keep the sum <= 0.8."""
    tag = EmotionTag(emotion, intensity).clamped()
    base = list(_INDEX_VECTORS[tag.emotion])
    scaled = [v * (0.35 + 0.65 * tag.intensity) for v in base]
    total = sum(scaled)
    if total > 0.8:
        scaled = [v * (0.8 / total) for v in scaled]
    return [round(v, 4) for v in scaled]


def chatterbox_prosody(
    emotion: str,
    intensity: float,
    *,
    base_exaggeration: float = 0.5,
    base_cfg: float = 0.5,
) -> tuple[float, float]:
    """Map (emotion, intensity) onto Chatterbox exaggeration and cfg_weight."""
    tag = EmotionTag(emotion, intensity).clamped()
    base, gain, cfg = _CHATTERBOX[tag.emotion]
    # Blend the configured defaults with the emotion curve so calm lines stay natural.
    exaggeration = (0.25 * base_exaggeration) + (0.75 * (base + gain * tag.intensity))
    cfg_weight = (0.3 * base_cfg) + (0.7 * cfg)
    # Keep Chatterbox-Turbo in a natural band; high exaggeration drove token repetition.
    exaggeration = max(0.25, min(0.72, exaggeration))
    cfg_weight = max(0.18, min(0.80, cfg_weight))
    return round(exaggeration, 3), round(cfg_weight, 3)


def intensity_from_waveform(audio, sample_rate: int) -> float:
    """Estimate vocal excitement from energy, dynamics, and high-band motion."""
    import numpy as np

    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    if mono.size < 16:
        return 0.35
    hop = max(1, int(0.02 * sample_rate))
    n_frames = max(1, (len(mono) + hop - 1) // hop)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        frame = mono[i * hop : (i + 1) * hop]
        rms[i] = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0
    energy = float(np.median(rms))
    dynamics = float(np.std(rms) / (np.mean(rms) + 1e-6))
    peak = float(np.max(np.abs(mono)))
    # Trailer / documentary speech is often loud without being angry. Keep the
    # default band calm unless energy and dynamics are both high.
    score = 0.16 + min(0.32, energy * 1.8) + min(0.16, dynamics * 0.28) + min(0.12, peak * 0.18)
    return float(max(0.12, min(0.78, score)))


def blend_emotion_intensity(tagged: float, audio_intensity: float) -> float:
    tagged_v = float(tagged)
    audio_v = float(audio_intensity)
    # Keep shouted / tense delivery from being averaged back down to a calm tag.
    if audio_v >= 0.72:
        return clamp_intensity(max(tagged_v, 0.55 * tagged_v + 0.45 * audio_v, 0.50))
    return clamp_intensity(0.55 * tagged_v + 0.45 * audio_v)


def is_high_emotion(emotion: str | None, intensity: float | None = 0.4) -> bool:
    raw = (emotion or "neutral").strip().lower()
    name = normalize_emotion(raw)
    level = clamp_intensity(intensity, 0.4)
    if raw in {"shouting", "shout", "crying", "cry", "panic", "panicked"}:
        return True
    if name in HIGH_EMOTIONS and level >= 0.48:
        return True
    return level >= 0.72 and name not in {"whisper", "neutral"}


def score_vocal_arousal(
    *,
    intensity_mean: float,
    intensity_peak: float,
    intensity_std: float,
    f0_std: float = 0.0,
    f0_slope: float = 0.0,
    cadence: float = 0.0,
    speaker_median_rms: float | None = None,
) -> float:
    """Map acoustics onto 0–1 arousal using speaker-relative RMS and pitch motion."""
    rms = max(0.0, float(intensity_mean))
    peak = max(0.0, float(intensity_peak))
    median = float(speaker_median_rms) if speaker_median_rms and speaker_median_rms > 1e-5 else max(rms, 0.04)
    relative = rms / max(median, 1e-4)
    score = 0.20
    score += min(0.24, max(0.0, relative - 1.05) * 0.28)
    score += min(0.12, peak * 0.28)
    score += min(0.08, float(intensity_std) * 1.0)
    score += min(0.08, float(f0_std) / 220.0)
    score += min(0.06, abs(float(f0_slope)) / 100.0)
    score += min(0.08, max(0.0, float(cadence) - 4.5) * 0.03)
    return float(max(0.12, min(0.88, score)))


def classify_line_emotion(
    text: str,
    *,
    intensity_mean: float = 0.0,
    intensity_peak: float = 0.0,
    intensity_std: float = 0.0,
    intensity_class: str = "normal",
    f0_std: float = 0.0,
    f0_slope: float = 0.0,
    cadence: float = 0.0,
    tone: str = "mid",
    speaker_median_rms: float | None = None,
    tagged: EmotionTag | None = None,
) -> EmotionTag:
    """Combine lexical cues with speaker-relative acoustics so anger is not flattened."""
    lexical = tagged.clamped() if tagged is not None else infer_emotion_offline(text)
    arousal = score_vocal_arousal(
        intensity_mean=intensity_mean,
        intensity_peak=intensity_peak,
        intensity_std=intensity_std,
        f0_std=f0_std,
        f0_slope=f0_slope,
        cadence=cadence,
        speaker_median_rms=speaker_median_rms,
    )
    emotion = lexical.emotion
    intensity = max(lexical.intensity, arousal)
    raw = text or ""
    shouted = intensity_class == "shout" or (intensity_peak >= 0.55 and intensity_mean >= 0.28)
    tense = f0_std >= 42.0 or abs(f0_slope) >= 18.0 or cadence >= 6.8
    if intensity_class == "whisper":
        emotion = "whisper"
        intensity = min(intensity, 0.38)
    elif shouted and tense and (emotion in {"angry", "urgent"} or raw.strip().endswith("!")):
        if emotion in {"sad", "whisper"} and intensity < 0.7:
            pass
        elif emotion == "angry" or raw.strip().endswith("!"):
            emotion = "angry" if emotion in {"angry", "urgent", "neutral"} else emotion
        intensity = max(intensity, 0.62)
    elif shouted and emotion == "neutral" and tense:
        emotion = "determined"
        intensity = max(intensity, 0.52)
    elif cadence >= 6.8 and emotion in {"neutral", "urgent"} and lexical.emotion != "neutral":
        emotion = "urgent"
        intensity = max(intensity, 0.55)
    if raw.strip().endswith("!") and lexical.emotion != "neutral":
        intensity = max(intensity, 0.60)
    intensity = clamp_intensity(intensity)
    if emotion in {"neutral", "sad", "tender", "whisper"}:
        intensity = min(intensity, 0.52)
    elif is_high_emotion(emotion, intensity):
        intensity = max(intensity, 0.55)
        intensity = min(0.88, intensity)
    return EmotionTag(emotion, intensity).clamped()
