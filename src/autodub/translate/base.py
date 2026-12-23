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
}

# Never drop these: removing them mangles questions, pronouns, and clause structure.
PROTECTED = {
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "his",
    "our",
    "their",
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "am",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "shall",
    "should",
    "may",
    "might",
    "must",
    "have",
    "has",
    "had",
    "not",
    "no",
    "n't",
    "that",
    "this",
    "these",
    "those",
    "so",
    "then",
    "if",
    "because",
    "and",
    "or",
    "but",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "as",
    "at",
    "from",
    "what",
    "who",
    "whom",
    "whose",
    "which",
    "when",
    "where",
    "why",
    "how",
    "there",
    "here",
}


def target_word_budget(duration_s: float, words_per_second: float = 2.5) -> int:
    return max(1, int(round(max(0.3, duration_s) * words_per_second)))


def compress_english(text: str, duration_s: float) -> str:
    """Shorten a line by dropping optional fillers only. Never delete grammar."""
    original = (text or "").strip()
    words = [w for w in original.replace("—", " ").split() if w]
    if not words:
        return original
    budget = target_word_budget(duration_s)

    def _stem(token: str) -> str:
        return token.lower().strip(".,!?;:\"'")

    kept = [w for w in words if _stem(w) not in FILLER or _stem(w) in PROTECTED]
    if not kept:
        kept = list(words)
    # If still over budget, drop remaining optional fillers / intensifiers from
    # the end, never pronouns, auxiliaries, or clause markers, and never chop
    # the sentence down to a prefix.
    if len(kept) > budget:
        trimmed: list[str] = []
        overflow = len(kept) - budget
        for word in reversed(kept):
            stem = _stem(word)
            if overflow > 0 and stem in FILLER and stem not in PROTECTED:
                overflow -= 1
                continue
            trimmed.append(word)
        kept = list(reversed(trimmed)) or kept
    out = " ".join(kept).strip()
    if original.endswith("?") and not out.endswith("?"):
        out += "?"
    elif original.endswith("!") and not out.endswith("!"):
        out += "!"
    elif original.endswith(".") and out and not out.endswith((".", "!", "?")):
        out += "."
    return out or original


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
