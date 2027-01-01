from __future__ import annotations

import re
from abc import ABC, abstractmethod

from autodub.translate.result import TranslationResult


class Translator(ABC):
    name: str = "base"

    @abstractmethod
    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> str:
        raise NotImplementedError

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
        return TranslationResult.from_text(translated, source_text=text)

    def translate_batch(
        self,
        items: list[dict],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list[TranslationResult]:
        """Translate many lines. GPU backends override this with batched generate."""
        results: list[TranslationResult] = []
        for item in items:
            results.append(
                self.translate_line(
                    str(item.get("text") or ""),
                    source_lang=source_lang,
                    target_lang=target_lang,
                    duration_s=float(item.get("duration_s") or 1.0),
                    speaker=str(item.get("speaker") or ""),
                )
            )
        return results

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
        """Default offline compressor used when a backend has no rewrite model."""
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
        """Default offline expansion used when a line is shorter than the window."""
        return expand_target_text(current_translation, duration_s, target_lang=target_lang)

    def repair_translation(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
    ) -> str:
        """Optional repair hook. Offline backends keep the current line."""
        return current_translation

    def unload(self) -> None:
        return None


# Stage 5 rewrite may drop these discourse fillers. Grammatical words stay.
UPFRONT_WORDS_PER_SECOND = 2.6
UPFRONT_WORDS_PER_SECOND_MIN = 2.0
UPFRONT_WORDS_PER_SECOND_MAX = 3.4
_CHARS_PER_WORD = 5.5


def clamp_upfront_rate(words_per_second: float | None = None) -> float:
    rate = float(words_per_second if words_per_second is not None else UPFRONT_WORDS_PER_SECOND)
    return min(UPFRONT_WORDS_PER_SECOND_MAX, max(UPFRONT_WORDS_PER_SECOND_MIN, rate))


def target_word_budget(duration_s: float, words_per_second: float = 2.5) -> int:
    return max(1, int(round(max(0.3, duration_s) * words_per_second)))


def target_char_budget(duration_s: float, words_per_second: float = UPFRONT_WORDS_PER_SECOND) -> int:
    words = target_word_budget(duration_s, clamp_upfront_rate(words_per_second))
    return max(4, int(round(words * _CHARS_PER_WORD)))


def upfront_budgets(duration_s: float, words_per_second: float | None = None) -> tuple[int, int]:
    rate = clamp_upfront_rate(words_per_second)
    return target_word_budget(duration_s, rate), target_char_budget(duration_s, rate)


def compress_target_text(text: str, duration_s: float, *, target_lang: str, adapter=None) -> str:
    """Shorten a line for its window with the LLM adapter, in the target language.

    With no adapter the line is returned unchanged. No word list is applied.
    """
    from autodub.lang_llm import current_language_adapter, fit_text_to_window

    adapter = current_language_adapter() if adapter is None else adapter
    if adapter is None:
        return (text or "").strip()
    return fit_text_to_window(text, duration_s, target_lang, adapter, "compress")


def condense_to_window(
    text: str,
    duration_s: float,
    *,
    words_per_second: float | None = None,
    target_lang: str,
) -> str:
    """Non-destructive Stage 4 tightener. The contraction/discourse rewrite
    tables it applied were removed (ISSUES/ISSUE-104); it now only normalizes
    whitespace and dangling punctuation, which is script-agnostic. Over-budget
    rephrasing stays in Stage 5."""
    original = (text or "").strip()
    if not original:
        return original
    if _fits_upfront_budget(original, duration_s, words_per_second):
        return original
    from autodub.lang_llm import current_language_adapter, fit_text_to_window

    adapter = current_language_adapter()
    if adapter is not None:
        fitted = fit_text_to_window(original, duration_s, target_lang, adapter, "condense")
        if fitted and fitted != original:
            return fitted
    return _clean_dangling_punct(original) or original


def _fits_upfront_budget(text: str, duration_s: float, words_per_second: float | None) -> bool:
    word_budget, char_budget = upfront_budgets(duration_s, words_per_second)
    words = [w for w in text.split() if w]
    return len(words) <= word_budget and len(text) <= char_budget


def _clean_dangling_punct(text: str) -> str:
    out = re.sub(r"\s+", " ", (text or "").strip())
    out = re.sub(r"\s+,", ",", out)
    out = re.sub(r",\s*([.!?])", r"\1", out)
    out = re.sub(r",+$", "", out)
    return out.strip()


def expand_target_text(
    text: str, duration_s: float, words_per_second: float = 2.5, *, target_lang: str
) -> str:
    """Make a short line slightly fuller.

    The per-language expansion maps/tails this used were removed --
    static tables stamped fixed phrases onto another language's text;
    ISSUES/ISSUE-104 tracks the LLM-based replacement. Until then it
    returns ``text`` stripped."""
    from autodub.lang_llm import current_language_adapter, fit_text_to_window

    adapter = current_language_adapter()
    if adapter is None:
        return (text or "").strip() or text
    return fit_text_to_window(text, duration_s, target_lang, adapter, "expand")
