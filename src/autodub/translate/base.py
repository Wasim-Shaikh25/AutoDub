from __future__ import annotations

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
        return compress_english(current_translation, duration_s)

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
        return expand_english(current_translation, duration_s)

    def unload(self) -> None:
        return None


FILLER = {
    "just",
    "really",
    "very",
    "actually",
    "basically",
    "literally",
    "simply",
    "quite",
    "rather",
    "somewhat",
    "perhaps",
    "maybe",
    "well",
    "so",
    "then",
    "that",
}


UPFRONT_WORDS_PER_SECOND = 2.6
UPFRONT_WORDS_PER_SECOND_MIN = 2.5
UPFRONT_WORDS_PER_SECOND_MAX = 2.8
_CHARS_PER_WORD = 5.5
_CONTENT_KEEP = {
    "no",
    "not",
    "never",
    "don't",
    "dont",
    "can't",
    "cannot",
    "won't",
    "stop",
    "go",
    "stay",
    "wait",
    "please",
    "why",
    "what",
    "who",
    "where",
    "when",
    "how",
}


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


def compress_english(text: str, duration_s: float) -> str:
    return condense_to_window(text, duration_s, words_per_second=2.5)


def condense_to_window(
    text: str,
    duration_s: float,
    *,
    words_per_second: float | None = None,
    target_lang: str = "en",
) -> str:
    """Tighten a translated line to the speaking window without dropping the core meaning."""
    original = (text or "").strip()
    if not original:
        return original
    lang = (target_lang or "en").lower()[:2]
    if lang not in {"en", "es", "fr", "de", "pt"}:
        return original
    rate = clamp_upfront_rate(words_per_second)
    word_budget, char_budget = upfront_budgets(duration_s, rate)
    words = [w for w in original.replace("—", " ").replace("–", " ").split() if w]
    kept = [w for w in words if _token_key(w) not in FILLER]
    if not kept:
        kept = words
    if len(kept) > word_budget:
        kept = _fit_clause(kept, word_budget)
    if len(kept) > word_budget:
        kept = _drop_low_content(kept, word_budget)
    if len(kept) > word_budget:
        kept = kept[:word_budget]
    out = " ".join(kept).strip()
    while len(out) > char_budget and len(kept) > 1:
        drop_at = _lowest_content_index(kept)
        kept.pop(drop_at)
        out = " ".join(kept).strip()
    return _restore_terminal_punct(original, out) or original


def _token_key(word: str) -> str:
    return word.lower().strip(".,!?;:\"'`“”‘’")


def _fit_clause(words: list[str], budget: int) -> list[str]:
    """Prefer the first spoken clause when it already carries the line."""
    clause: list[str] = []
    for word in words:
        clause.append(word)
        if word.endswith((",", ";", ":")) and 1 < len(clause) <= budget:
            return clause
    return words


def _drop_low_content(words: list[str], budget: int) -> list[str]:
    kept = list(words)
    while len(kept) > budget and len(kept) > 1:
        drop_at = _lowest_content_index(kept)
        if drop_at is None:
            break
        kept.pop(drop_at)
    return kept


def _lowest_content_index(words: list[str]) -> int:
    ranked: list[tuple[int, int]] = []
    last = len(words) - 1
    for index, word in enumerate(words):
        key = _token_key(word)
        if not key:
            ranked.append((0, index))
            continue
        if key in _CONTENT_KEEP or index == 0:
            continue
        score = 1
        if key.endswith("ly") or key in {"here", "there", "now", "tonight", "today"}:
            score = 0
        elif index == last:
            score = 2
        ranked.append((score, index))
    if not ranked:
        return last
    ranked.sort()
    return ranked[0][1]


def _restore_terminal_punct(original: str, condensed: str) -> str:
    out = (condensed or "").strip()
    if not out:
        return original
    if original.endswith("?") and not out.endswith("?"):
        out = out.rstrip(".!,;:") + "?"
    elif original.endswith("!") and not out.endswith("!"):
        out = out.rstrip(".,;:?") + "!"
    elif original.endswith(".") and not out.endswith((".", "!", "?")):
        out += "."
    return out


_EXPAND_MAP = {
    "hello.": "Hello there.",
    "hello": "Hello there.",
    "don't go.": "Please, don't go.",
    "don't go": "Please, don't go.",
    "i'm sorry.": "I'm sorry about that.",
    "i love you.": "I love you so much.",
    "what did you say?": "Wait, what did you say?",
    "okay.": "Okay, I understand.",
    "mom?": "Mom, are you there?",
    "dad?": "Dad, are you there?",
    "oh, my god.": "Oh my God, what happened?",
    "oh my god.": "Oh my God, what happened?",
}

# Unique, content-aware tails. Never stamp the same "Please / I mean it / you know"
# boilerplate onto every short line.
_EXPAND_TAILS = (
    "right now",
    "over here",
    "for a second",
    "if you can",
    "before you go",
    "like I said",
    "this time",
    "with me",
)

_BOILERPLATE_MARKERS = ("i mean it", "you know.")


def expand_english(text: str, duration_s: float, words_per_second: float = 2.5) -> str:
    """Make a short line slightly fuller with natural conversational phrasing."""
    stripped = (text or "").strip()
    mapped = _EXPAND_MAP.get(stripped.lower())
    if mapped:
        stripped = mapped
    words = [w for w in stripped.split() if w]
    budget = target_word_budget(duration_s, words_per_second)
    if len(words) >= budget:
        return stripped or text
    lower = stripped.lower()
    if any(marker in lower for marker in _BOILERPLATE_MARKERS):
        return stripped or text
    tail = _EXPAND_TAILS[sum(ord(ch) for ch in stripped) % len(_EXPAND_TAILS)]
    if tail in lower:
        return stripped or text
    punct = ""
    body = stripped
    if body.endswith((".", "!", "?")):
        punct = body[-1]
        body = body[:-1].rstrip()
    expanded = f"{body} {tail}{punct or '.'}".strip()
    return expanded or text
