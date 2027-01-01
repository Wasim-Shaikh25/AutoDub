"""Size each dubbed line from the original line's own delivery.

Pace comes from the original acoustic window and a script-neutral count of
spoken characters. No script tables and no syllable lists.
"""

from __future__ import annotations

from statistics import median

from autodub.models import DialogueSegment

MIN_WPS = 2.0
MAX_WPS = 3.4
PACE_LOW = 0.85
PACE_HIGH = 1.20


def spoken_characters(text: str) -> list[str]:
    """Letters and digits in any script. Punctuation and spaces are ignored."""
    return [ch for ch in (text or "") if ch.isalnum()]


def word_tokens(text: str) -> list[str]:
    """Whitespace tokens. A line with no spaces stays one token."""
    value = (text or "").strip()
    if not value:
        return []
    return [part.lower() for part in value.split() if part]


def speech_seconds(seg: DialogueSegment) -> float:
    """Seconds the actor was actually speaking (word spans when known, else the window)."""
    spans = 0.0
    for word in seg.words or []:
        try:
            spans += max(0.0, float(word.get("end") or 0.0) - float(word.get("start") or 0.0))
        except (TypeError, ValueError):
            continue
    window = max(0.1, float(seg.duration))
    return max(0.1, min(window, spans)) if spans > 0.0 else window


def original_rate(seg: DialogueSegment) -> float:
    """Original delivery pace in spoken characters per second (0 when unknown)."""
    units = len(spoken_characters(seg.text or ""))
    if units < 2:
        return 0.0
    return units / speech_seconds(seg)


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
    """Target words/sec for this line, scaled by how fast the actor spoke it."""
    rate = original_rate(seg)
    ref = medians.get(seg.speaker or "SPEAKER_00", 0.0)
    if rate <= 0.0 or ref <= 0.0:
        return float(min(MAX_WPS, max(MIN_WPS, base_wps)))
    pace = min(PACE_HIGH, max(PACE_LOW, rate / ref))
    return float(min(MAX_WPS, max(MIN_WPS, base_wps * pace)))


def line_word_budget(seg: DialogueSegment, medians: dict[str, float], *, base_wps: float = 2.6) -> int:
    wps = line_words_per_second(seg, medians, base_wps=base_wps)
    return max(1, int(round(max(0.3, float(seg.duration)) * wps)))
