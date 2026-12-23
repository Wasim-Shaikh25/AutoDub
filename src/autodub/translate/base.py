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


def target_word_budget(duration_s: float, words_per_second: float = 2.5) -> int:
    return max(1, int(round(max(0.3, duration_s) * words_per_second)))


def compress_english(text: str, duration_s: float) -> str:
    words = [w for w in text.replace("—", " ").split() if w]
    budget = target_word_budget(duration_s)
    kept = [w for w in words if w.lower().strip(".,!?;:") not in FILLER]
    if not kept:
        kept = words
    if len(kept) > budget:
        kept = kept[:budget]
    out = " ".join(kept).strip()
    if text.endswith("?") and not out.endswith("?"):
        out += "?"
    elif text.endswith("!") and not out.endswith("!"):
        out += "!"
    return out or text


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
