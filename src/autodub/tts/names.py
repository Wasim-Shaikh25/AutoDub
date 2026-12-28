"""Language-agnostic proper-name preprocessing for TTS."""

from __future__ import annotations

import re

_HYPHEN_NAME = re.compile(r"\b([A-Za-z][A-Za-z']{1,})-([A-Za-z][A-Za-z']{1,})\b")
_MULTI_HYPHEN = re.compile(r"\b(?:[A-Za-z][A-Za-z']{1,}-){2,}[A-Za-z][A-Za-z']{1,}\b")
_APOSTROPHE = re.compile(r"([A-Za-z])['’]([A-Za-z])")


def normalize_tts_names(text: str) -> str:
    """Make hyphenated romanized names speakable without changing ordinary words.

    ``Hye-rin`` becomes ``Hye rin`` so the synthesizer does not glue the syllables
    or spell the hyphen. Lowercase compounds such as ``well-known`` stay intact.
    """
    value = (text or "").strip()
    if not value:
        return value

    def _split_multi(match: re.Match[str]) -> str:
        token = match.group(0)
        parts = token.split("-")
        if any(part[:1].isupper() for part in parts):
            return " ".join(parts)
        return token

    value = _MULTI_HYPHEN.sub(_split_multi, value)

    def _split_pair(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        if left[:1].isupper() or right[:1].isupper():
            return f"{left} {right}"
        return match.group(0)

    value = _HYPHEN_NAME.sub(_split_pair, value)
    value = _APOSTROPHE.sub(r"\1\2", value)
    return re.sub(r"\s+", " ", value).strip()
