"""Lightweight subtitle language checks from cue text, not container tags.

All language-keyed data (script tables, stop-word lists, aliases, the Latin set)
lives in ``autodub.languages`` — this module is detection logic only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from autodub.languages import normalize_lang
from autodub.subtitles.models import SubtitleCue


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
    """Detect a cue line's language. Currently always "" -- the script-range and
    stop-word heuristics were removed because they silently mis-gated other
    languages; ISSUES/ISSUE-104 tracks the LLM-based replacement. An empty
    return means "unknown", and callers treat unknown as accept (honest
    abstention, not a guessed match)."""
    return ""


def cue_matches_language(text: str, language: str) -> bool:
    expected = normalize_lang(language)
    detected = detect_text_language(text)
    if not expected:
        return False
    if not detected:
        return True
    return detected == expected


def verify_cues_language(
    cues: Iterable[SubtitleCue] | Iterable[str],
    expected_lang: str,
    *,
    source_lang: str = "",
    tagged_language: str = "",
    sample_limit: int = 24,
    min_share: float = 0.55,
    explicit: bool = False,
) -> LanguageCheck:
    texts = [_cue_text(item) for item in cues]
    texts = [t for t in texts if t.strip()]
    sample = _sample(texts, sample_limit)
    expected = normalize_lang(expected_lang)
    source = normalize_lang(source_lang)
    check = LanguageCheck(
        tagged_language=normalize_lang(tagged_language) or tagged_language,
        expected_language=expected,
        sampled_cues=len(sample),
    )
    if not sample:
        check.reason = "no usable cue text to verify"
        return check

    detected_votes = Counter(detect_text_language(text) or "und" for text in sample)
    check.detected_language = detected_votes.most_common(1)[0][0]

    # Detection abstains (ISSUE-104): a real container/filename tag is the only
    # signal left, so it must govern — accepting a ".ko." file as target on a
    # vacuous cue-text match would leak source text into the dub.
    tagged = normalize_lang(tagged_language)
    if check.detected_language == "und" and not tagged:
        if explicit and expected:
            check.matched = True
            check.accepted_as = "target"
            check.reason = "explicit subtitle file has no language tag; cue-text detection abstains"
        elif source and expected and source != expected:
            check.accepted_as = "source"
            check.reason = (
                f"cue-text detection abstains and the track has no language tag; "
                f"accepted as source {source} so it is translated into {expected}"
            )
        elif expected and source == expected:
            check.matched = True
            check.accepted_as = "target"
            check.reason = "cue-text detection abstains and source equals target"
        else:
            check.accepted_as = ""
            check.reason = "cue-text detection abstains and no language tag is available"
        return check
    if check.detected_language == "und" and tagged:
        if tagged == expected:
            check.matched = True
            check.accepted_as = "target"
            check.reason = f"container tag {tagged_language!r} matches target {expected} (cue-text detection abstains)"
        else:
            # Cue-text detection abstains, so a tag that is not the target
            # language cannot be spoken as the dub. Keep the track as source
            # text and translate it. Rejecting a mistagged track drops the
            # timestamps and forces the dub onto raw ASR.
            check.accepted_as = "source"
            check.reason = (
                f"container tag {tagged_language!r} is not target {expected}; "
                f"accepted as source track (cue-text detection abstains)"
            )
        return check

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
        if tagged_language and normalize_lang(tagged_language) not in {"", expected}:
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
    """Drop individual cues whose text is not in the accepted track language."""
    kept: list[SubtitleCue] = []
    dropped = 0
    for cue in cues:
        if cue_matches_language(cue.text, language):
            kept.append(cue)
        else:
            dropped += 1
    return kept, dropped


def _sample(texts: list[str], limit: int) -> list[str]:
    if len(texts) <= limit:
        return texts
    step = len(texts) / float(limit)
    return [texts[min(len(texts) - 1, int(i * step))] for i in range(limit)]


def _cue_text(item: SubtitleCue | str) -> str:
    if isinstance(item, SubtitleCue):
        return item.text or ""
    return str(item or "")
