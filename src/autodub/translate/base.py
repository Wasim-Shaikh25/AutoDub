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

# Stage 4 only removes these when a line is already over budget.
_SAFE_DISCOURSE_RE = re.compile(
    r"(?i)(?:^|[\s,])(?:well|you know|actually|basically)\s*,\s*"
)
_CONTRACTIONS = (
    (re.compile(r"\bI am\b"), "I'm"),
    (re.compile(r"\bI have\b"), "I've"),
    (re.compile(r"\bI will\b"), "I'll"),
    (re.compile(r"\bI would\b"), "I'd"),
    (re.compile(r"\byou are\b", re.I), "you're"),
    (re.compile(r"\bwe are\b", re.I), "we're"),
    (re.compile(r"\bthey are\b", re.I), "they're"),
    (re.compile(r"\bit is\b", re.I), "it's"),
    (re.compile(r"\bthat is\b", re.I), "that's"),
    (re.compile(r"\bdo not\b", re.I), "don't"),
    (re.compile(r"\bdoes not\b", re.I), "doesn't"),
    (re.compile(r"\bdid not\b", re.I), "didn't"),
    (re.compile(r"\bcannot\b", re.I), "can't"),
    (re.compile(r"\bwill not\b", re.I), "won't"),
    (re.compile(r"\bis not\b", re.I), "isn't"),
    (re.compile(r"\bare not\b", re.I), "aren't"),
    (re.compile(r"\bwas not\b", re.I), "wasn't"),
    (re.compile(r"\bwere not\b", re.I), "weren't"),
)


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


def compress_target_text(text: str, duration_s: float, *, target_lang: str = "en") -> str:
    """Shorten a line by dropping optional fillers only. Never delete grammar.

    English-specific heuristic (FILLER/PROTECTED word lists and punctuation rules are
    tuned to English). Gated on ``target_lang``: for any non-English target this is a
    no-op that returns ``text`` unchanged, rather than silently applying English filler
    rules to another language's text. Not generalized to other target languages yet;
    see ISSUES/ for extending this per target language.
    """
    if (target_lang or "en").lower()[:2] != "en":
        return (text or "").strip()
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


def condense_to_window(
    text: str,
    duration_s: float,
    *,
    words_per_second: float | None = None,
    target_lang: str = "en",
) -> str:
    """Non-destructive Stage 4 tightener. Over-budget rephrasing stays in Stage 5."""
    original = (text or "").strip()
    if not original:
        return original
    lang = (target_lang or "en").lower()[:2]
    if lang not in {"en", "es", "fr", "de", "pt"}:
        return original
    if _fits_upfront_budget(original, duration_s, words_per_second):
        return original
    tightened = _apply_contractions(original)
    tightened = _strip_safe_discourse(tightened)
    tightened = _clean_dangling_punct(tightened)
    return tightened or original


def _fits_upfront_budget(text: str, duration_s: float, words_per_second: float | None) -> bool:
    word_budget, char_budget = upfront_budgets(duration_s, words_per_second)
    words = [w for w in text.split() if w]
    return len(words) <= word_budget and len(text) <= char_budget


def _apply_contractions(text: str) -> str:
    out = text
    for pattern, repl in _CONTRACTIONS:
        out = pattern.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


def _strip_safe_discourse(text: str) -> str:
    out = _SAFE_DISCOURSE_RE.sub(" ", text)
    return re.sub(r"\s+", " ", out).strip()


def _token_key(word: str) -> str:
    return word.lower().strip(".,!?;:\"'`“”‘’")


def _clean_dangling_punct(text: str) -> str:
    out = re.sub(r"\s+", " ", (text or "").strip())
    out = re.sub(r"\s+,", ",", out)
    out = re.sub(r",\s*([.!?])", r"\1", out)
    out = re.sub(r",+$", "", out)
    return out.strip()


def _restore_terminal_punct(original: str, condensed: str) -> str:
    out = _clean_dangling_punct(condensed)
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


def expand_target_text(
    text: str, duration_s: float, words_per_second: float = 2.5, *, target_lang: str = "en"
) -> str:
    """Make a short line slightly fuller with natural conversational phrasing.

    English-specific heuristic (the expansion map, tails, and boilerplate markers below
    are literal English phrases). Gated on ``target_lang``: for any non-English target
    this is a no-op that returns ``text`` unchanged, rather than stamping English phrases
    onto another language's text. Not generalized to other target languages yet; see
    ISSUES/ for extending this per target language.
    """
    if (target_lang or "en").lower()[:2] != "en":
        return (text or "").strip() or text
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
