"""Deterministic translator for tests and CPU smoke runs."""

from __future__ import annotations

from autodub.emotion import infer_emotion_offline
from autodub.translate.base import Translator, compress_target_text, expand_target_text
from autodub.translate.result import TranslationResult


# Tiny KO→EN phrase table so stub runs look like a dub, not a no-op.
_PHRASES = {
    "안녕하세요": "Hello.",
    "사랑해": "I love you.",
    "뭐라고?": "What did you say?",
    "가지 마": "Don't go.",
    "미안해": "I'm sorry.",
}


class StubTranslator(Translator):
    name = "stub"

    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> str:
        stripped = text.strip()
        if stripped in _PHRASES:
            return _PHRASES[stripped]
        if target_lang.startswith("en") and source_lang.startswith("en"):
            return stripped
        # Keep a short speakable English stand-in proportional to the window.
        words = max(1, int(round(max(duration_s, 0.4) * 2.2)))
        return " ".join(["Okay"] + ["now"] * (words - 1)) + "."

    def translate_line(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> TranslationResult:
        translated = self.translate(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
            speaker=speaker,
        )
        tag = infer_emotion_offline(text)
        # Stub Korean lines used by the demo pipeline get distinct tags.
        if text.strip() == "가지 마":
            tag = infer_emotion_offline("Don't go!")
            return TranslationResult(translated, "urgent", 0.72)
        if text.strip() == "안녕하세요":
            return TranslationResult(translated, "happy", 0.55)
        return TranslationResult(translated, tag.emotion, tag.intensity)

    def rewrite_concise(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        tts_duration_s: float,
    ) -> str:
        return compress_target_text(current_translation, duration_s, target_lang=target_lang)

    def rewrite_fuller(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        tts_duration_s: float,
    ) -> str:
        return expand_target_text(current_translation, duration_s, target_lang=target_lang)
