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
)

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
}

# Chatterbox: (base_exaggeration, intensity_gain, cfg_weight)
_CHATTERBOX: dict[str, tuple[float, float, float]] = {
    "neutral": (0.40, 0.12, 0.50),
    "happy": (0.52, 0.32, 0.40),
    "angry": (0.62, 0.38, 0.32),
    "sad": (0.50, 0.28, 0.45),
    "excited": (0.64, 0.34, 0.30),
    "fearful": (0.56, 0.32, 0.38),
    "whisper": (0.32, 0.12, 0.58),
    "sarcastic": (0.55, 0.28, 0.34),
    "urgent": (0.60, 0.30, 0.30),
}

_KO_CUES: list[tuple[str, tuple[str, ...]]] = [
    ("angry", ("닥쳐", "뭐야", "씨발", "짜증", "화가", "꺼져", "미쳤")),
    ("sad", ("미안", "슬프", "울", "보고 싶", "그리워", "아프")),
    ("happy", ("사랑", "좋아", "행복", "고마워", "기뻐")),
    ("fearful", ("무서", "안돼", "살려", "도망")),
    ("urgent", ("빨리", "지금", "당장", "위험")),
    ("whisper", ("쉿", "조용", "비밀")),
]

_EN_CUES: list[tuple[str, tuple[str, ...]]] = [
    ("angry", ("shut up", "damn", "angry", "hate", "idiot")),
    ("sad", ("sorry", "sad", "cry", "miss you", "hurt")),
    ("happy", ("love", "happy", "thank", "glad")),
    ("fearful", ("scared", "afraid", "help", "run")),
    ("urgent", ("hurry", "now", "quickly", "danger")),
    ("whisper", ("quiet", "whisper", "secret")),
]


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
        "surprise": "excited",
        "surprised": "excited",
        "calm": "neutral",
        "soft": "whisper",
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
        if emotion == "neutral":
            emotion = "urgent"
        intensity = max(intensity, 0.5)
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
    exaggeration = (0.35 * base_exaggeration) + (0.65 * (base + gain * tag.intensity))
    cfg_weight = (0.4 * base_cfg) + (0.6 * cfg)
    exaggeration = max(0.25, min(1.15, exaggeration))
    cfg_weight = max(0.20, min(0.80, cfg_weight))
    return round(exaggeration, 3), round(cfg_weight, 3)
