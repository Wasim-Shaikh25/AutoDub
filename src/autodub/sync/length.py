"""Size each dubbed line from the *original* line's own delivery.

A fixed words-per-second budget treats a fast, clipped actor and a slow,
deliberate one the same. Here the budget follows the original: syllables the
actor actually spoke per second, compared with that speaker's median pace,
scales the English word budget for the line's acoustic window.
"""

from __future__ import annotations

import re
from statistics import median

from autodub.models import DialogueSegment

_HANGUL = re.compile(r"[\uac00-\ud7af]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_HAN = re.compile(r"[\u4e00-\u9fff]")
_LATIN_VOWELS = re.compile(r"[aeiouyAEIOUY]+")

MIN_WPS = 2.0
MAX_WPS = 3.4
PACE_LOW = 0.85
PACE_HIGH = 1.20


def count_syllables(text: str) -> int:
    """Rough syllable count: Hangul blocks, kana, ideographs, or Latin vowel groups."""
    value = text or ""
    cjk = len(_HANGUL.findall(value)) + len(_KANA.findall(value)) + len(_HAN.findall(value))
    latin = len(_LATIN_VOWELS.findall(_HANGUL.sub(" ", value)))
    return cjk + latin


def speech_seconds(seg: DialogueSegment) -> float:
    """Seconds the actor was actually speaking (word spans when known, else the window)."""
    spans = 0.0
    for word in seg.words or []:
        try:
            spans += max(0.0, float(word.get("end") or 0.0) - float(word.get("start") or 0.0))
        except (TypeError, ValueError):
            continue
    window = max(0.1, float(seg.duration))
    # Word timestamps leave out gaps between words, so keep them within the window.
    return max(0.1, min(window, spans)) if spans > 0.0 else window


def original_rate(seg: DialogueSegment) -> float:
    """Original delivery pace in syllables per second (0 when unknown)."""
    syllables = count_syllables(seg.text or "")
    if syllables < 2:
        return 0.0
    return syllables / speech_seconds(seg)


def speaker_median_rates(segments: list[DialogueSegment]) -> dict[str, float]:
    by_speaker: dict[str, list[float]] = {}
    for seg in segments:
        if not seg.is_dubbed:
            continue
        rate = original_rate(seg)
        if rate > 0.0:
            by_speaker.setdefault(seg.speaker or "SPEAKER_00", []).append(rate)
    return {speaker: float(median(rates)) for speaker, rates in by_speaker.items() if rates}


def line_words_per_second(
    seg: DialogueSegment,
    medians: dict[str, float],
    *,
    base_wps: float = 2.6,
) -> float:
    """English words/sec for this line: base pace scaled by how fast the actor spoke it."""
    rate = original_rate(seg)
    ref = medians.get(seg.speaker or "SPEAKER_00", 0.0)
    if rate <= 0.0 or ref <= 0.0:
        return float(min(MAX_WPS, max(MIN_WPS, base_wps)))
    pace = min(PACE_HIGH, max(PACE_LOW, rate / ref))
    return float(min(MAX_WPS, max(MIN_WPS, base_wps * pace)))


def line_word_budget(seg: DialogueSegment, medians: dict[str, float], *, base_wps: float = 2.6) -> int:
    wps = line_words_per_second(seg, medians, base_wps=base_wps)
    return max(1, int(round(max(0.3, float(seg.duration)) * wps)))
