"""Lightweight subtitle language checks from cue text, not container tags."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from autodub.subtitles.models import SubtitleCue

LATIN_LANGS = {"en", "es", "fr", "de", "pt", "id", "vi"}
SCRIPT_LANGS = {
    "ko": re.compile(r"[\uac00-\ud7af]"),
    "ja": re.compile(r"[\u3040-\u30ff]"),
    "zh": re.compile(r"[\u4e00-\u9fff]"),
    "ru": re.compile(r"[\u0400-\u04ff]"),
    "ar": re.compile(r"[\u0600-\u06ff]"),
    "hi": re.compile(r"[\u0900-\u097f]"),
    "th": re.compile(r"[\u0e00-\u0e7f]"),
}
_LATIN_RE = re.compile(r"[A-Za-zÀ-ÿ]")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ']+")

_STOPWORDS: dict[str, set[str]] = {
    "en": {
        "the", "and", "you", "that", "have", "for", "not", "with", "this", "are",
        "was", "what", "don't", "i'm", "it's", "your", "from", "they", "will",
        "hello", "there", "please", "sorry", "love", "wait",
    },
    "es": {
        "el", "la", "los", "las", "que", "de", "en", "un", "una", "por", "para",
        "con", "no", "es", "está", "qué", "cómo", "hola", "pero", "como", "más",
        "yo", "tú", "usted", "gracias", "adiós",
    },
    "fr": {
        "le", "la", "les", "des", "une", "est", "pas", "pour", "dans", "que",
        "qui", "vous", "nous", "avec", "bonjour", "merci", "je", "tu", "oui",
    },
    "de": {
        "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "ich", "sie",
        "wir", "mit", "auf", "für", "hallo", "danke", "nein", "ja",
    },
    "pt": {
        "o", "a", "os", "as", "que", "de", "em", "um", "uma", "para", "com",
        "não", "você", "olá", "obrigado", "por",
    },
}


@dataclass
class LanguageCheck:
    tagged_language: str = ""
    detected_language: str = ""
    expected_language: str = ""
    accepted_as: str = ""
    matched: bool = False
    sampled_cues: int = 0
    target_share: float = 0.0
    source_share: float = 0.0
    dropped_cues: int = 0
    reason: str = ""
    rejected_tracks: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tagged_language": self.tagged_language,
            "detected_language": self.detected_language,
            "expected_language": self.expected_language,
            "accepted_as": self.accepted_as,
            "matched": self.matched,
            "sampled_cues": self.sampled_cues,
            "target_share": round(self.target_share, 4),
            "source_share": round(self.source_share, 4),
            "dropped_cues": self.dropped_cues,
            "reason": self.reason,
            "rejected_tracks": list(self.rejected_tracks),
        }


def detect_text_language(text: str) -> str:
    """Detect language from script first, then Latin stop-word votes."""
    raw = text or ""
    scores = {lang: len(pattern.findall(raw)) for lang, pattern in SCRIPT_LANGS.items()}
    latin = len(_LATIN_RE.findall(raw))
    scores["latin"] = latin
    script, script_score = max(scores.items(), key=lambda item: item[1])
    if script_score <= 0:
        return ""
    if script != "latin":
        # Japanese often mixes kana + han; kana wins when present.
        if scores.get("ja", 0) > 0:
            return "ja"
        return script
    return _detect_latin_language(raw)


def cue_matches_language(text: str, language: str) -> bool:
    expected = _normalize(language)
    detected = detect_text_language(text)
    if not expected:
        return False
    if not detected:
        return True
    if detected == expected:
        return True
    # Short Latin lines such as "Hello there" have no stop-words; accept them
    # for Latin target languages unless another Latin language scored higher.
    if detected == "latin" and expected in LATIN_LANGS:
        return True
    return False


def verify_cues_language(
    cues: Iterable[SubtitleCue] | Iterable[str],
    expected_lang: str,
    *,
    source_lang: str = "",
    tagged_language: str = "",
    sample_limit: int = 24,
    min_share: float = 0.55,
) -> LanguageCheck:
    texts = [_cue_text(item) for item in cues]
    texts = [t for t in texts if t.strip()]
    sample = _sample(texts, sample_limit)
    expected = _normalize(expected_lang)
    source = _normalize(source_lang)
    check = LanguageCheck(
        tagged_language=_normalize(tagged_language) or tagged_language,
        expected_language=expected,
        sampled_cues=len(sample),
    )
    if not sample:
        check.reason = "no usable cue text to verify"
        return check

    detected_votes = Counter(detect_text_language(text) or "und" for text in sample)
    check.detected_language = detected_votes.most_common(1)[0][0]
    if check.detected_language == "latin" and expected in LATIN_LANGS:
        check.detected_language = expected if all(
            cue_matches_language(text, expected) for text in sample
        ) else "latin"

    target_hits = sum(1 for text in sample if cue_matches_language(text, expected))
    source_hits = sum(1 for text in sample if source and cue_matches_language(text, source) and not cue_matches_language(text, expected))
    check.target_share = target_hits / len(sample)
    check.source_share = source_hits / len(sample)

    if check.target_share >= min_share:
        check.matched = True
        check.accepted_as = "target"
        check.reason = (
            f"cue text matches target language {expected} "
            f"({check.target_share:.0%} of {len(sample)} sampled cues)"
        )
        if tagged_language and _normalize(tagged_language) not in {"", expected}:
            check.reason += f"; container tag {tagged_language!r} was ignored"
        return check

    if source and check.source_share >= min_share:
        check.matched = False
        check.accepted_as = "source"
        check.reason = (
            f"cue text matches source language {source}, not target {expected} "
            f"({check.source_share:.0%} of sampled cues)"
        )
        return check

    check.matched = False
    check.accepted_as = ""
    check.reason = (
        f"cue text language {check.detected_language or 'unknown'} does not match "
        f"target {expected} or source {source or 'n/a'}"
    )
    return check


def filter_cues_for_language(
    cues: list[SubtitleCue],
    language: str,
) -> tuple[list[SubtitleCue], int]:
    """Drop only cues that clearly belong to another language.

    Track language is decided at file level. Short or ambiguous Latin cues stay
    when the file was accepted, so a line such as "24 hours a day." is not lost.
    """
    expected = _normalize(language)
    kept: list[SubtitleCue] = []
    dropped = 0
    for cue in cues:
        detected = detect_text_language(cue.text)
        clear_mismatch = False
        if detected in SCRIPT_LANGS and expected not in SCRIPT_LANGS:
            clear_mismatch = True
        elif detected in SCRIPT_LANGS and expected in SCRIPT_LANGS and detected != expected:
            clear_mismatch = True
        elif detected in LATIN_LANGS and expected in LATIN_LANGS and detected != expected:
            clear_mismatch = True
        elif expected in SCRIPT_LANGS and detected in LATIN_LANGS:
            clear_mismatch = True
        if clear_mismatch:
            dropped += 1
        else:
            kept.append(cue)
    return kept, dropped


def _detect_latin_language(text: str) -> str:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return "latin"
    # Ignore one- and two-letter articles such as "a", which otherwise mark English as Portuguese.
    scores = {
        lang: sum(1 for w in words if len(w) >= 3 and w in vocab)
        for lang, vocab in _STOPWORDS.items()
    }
    best, score = max(scores.items(), key=lambda item: item[1])
    if score <= 0:
        return "latin"
    # Require a real content vote, not one ambiguous token.
    if score < 2 and best != "en":
        return "latin"
    # Require a clear winner so a single shared token cannot flip English to Spanish.
    ranked = sorted(scores.values(), reverse=True)
    if len(ranked) > 1 and ranked[0] == ranked[1]:
        return "latin"
    return best


def _sample(texts: list[str], limit: int) -> list[str]:
    if len(texts) <= limit:
        return texts
    step = len(texts) / float(limit)
    return [texts[min(len(texts) - 1, int(i * step))] for i in range(limit)]


def _cue_text(item: SubtitleCue | str) -> str:
    if isinstance(item, SubtitleCue):
        return item.text or ""
    return str(item or "")


def _normalize(lang: str) -> str:
    value = (lang or "").strip().lower()
    aliases = {
        "eng": "en",
        "english": "en",
        "kor": "ko",
        "korean": "ko",
        "jpn": "ja",
        "japanese": "ja",
        "chi": "zh",
        "zho": "zh",
        "spa": "es",
        "spanish": "es",
        "fra": "fr",
        "fre": "fr",
        "deu": "de",
        "ger": "de",
    }
    return aliases.get(value, value)
