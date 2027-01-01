"""Deterministic translator for tests and CPU smoke runs."""

from __future__ import annotations

from autodub.emotion import infer_emotion_offline
from autodub.translate.base import Translator, compress_target_text, expand_target_text
from autodub.translate.result import TranslationResult


# The KO->EN phrase table and English stand-in output were removed (static
# language data -- ISSUES/ISSUE-104 tracks dynamic replacements). The stub's job
# is deterministic pass-through for tests.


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
        return text.strip()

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
