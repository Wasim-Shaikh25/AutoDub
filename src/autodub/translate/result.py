from __future__ import annotations

from dataclasses import dataclass

from autodub.emotion import EmotionTag, clamp_intensity, infer_emotion_offline, normalize_emotion


@dataclass
class TranslationResult:
    text: str
    emotion: str = "neutral"
    emotion_intensity: float = 0.4

    def normalized(self) -> "TranslationResult":
        return TranslationResult(
            text=(self.text or "").strip(),
            emotion=normalize_emotion(self.emotion),
            emotion_intensity=clamp_intensity(self.emotion_intensity),
        )

    @classmethod
    def from_text(cls, text: str, source_text: str = "") -> "TranslationResult":
        tag: EmotionTag = infer_emotion_offline(source_text or text)
        return cls(text=text, emotion=tag.emotion, emotion_intensity=tag.intensity)
