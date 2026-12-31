"""Whisper hallucination guards for music, silence, and credit/YouTube outros."""

from __future__ import annotations

import re
from typing import Iterable

from autodub.languages import normalize_lang
from autodub.models import DialogueSegment
from autodub.subtitles.parse import detect_text_language

# Production Whisper confidence gates. A segment is dropped when any metric
# crosses the bound: no_speech_prob > 0.65, avg_logprob < -1.2, compression_ratio > 2.4.
DEFAULT_MAX_NO_SPEECH = 0.65
DEFAULT_MIN_LOGPROB = -1.2
DEFAULT_MAX_COMPRESSION = 2.4

# The Whisper-invented KO/EN phrase list and the subtitle-credit regex were
# removed -- static language data; ISSUES/ISSUE-104 tracks the LLM-based
# replacement. Confidence-metric guards below remain language-agnostic.
HALLUCINATION_PHRASES: tuple[str, ...] = ()

_CREDIT_RE = re.compile(
    r"(한글\s*자막|자막\s*(by|제공)|subtitles?\s+by|captions?\s+by|"
    r"translated\s+by|번역\s*[:：]|자막\s*제작|자막\s*제공)",
    re.I,
)
_REPEAT_SYLLABLE_RE = re.compile(r"^(.)\1{2,}$")
_TOKEN_RE = re.compile(r"[^\W_']+(?:'[^\W_]+)*", re.UNICODE)


def is_hallucinated_text(text: str) -> bool:
    """True when a transcript line is a known credit/outro or empty nonsense."""
    raw = (text or "").strip()
    if not raw:
        return True
    lowered = raw.lower()
    compact = re.sub(r"\s+", "", lowered)
    for phrase in HALLUCINATION_PHRASES:
        needle = phrase.lower()
        if needle in lowered or needle.replace(" ", "") in compact:
            return True
    if _is_repeated_phrase_loop(raw):
        return True
    tokens = [t for t in re.split(r"\s+", raw) if t]
    if tokens and all(_is_nonsense_token(t) for t in tokens) and len(tokens) <= 8:
        return True
    if _REPEAT_SYLLABLE_RE.match(compact):
        return True
    return False


def is_hallucinated_segment(
    seg: DialogueSegment,
    *,
    max_no_speech: float = DEFAULT_MAX_NO_SPEECH,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    max_compression: float = DEFAULT_MAX_COMPRESSION,
) -> bool:
    """Combine Whisper confidence stats with phrase guards."""
    if is_hallucinated_text(seg.text):
        return True
    no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
    if no_speech > float(max_no_speech):
        return True
    logprob = getattr(seg, "avg_logprob", None)
    if logprob is not None and float(logprob) != 0.0 and float(logprob) < float(min_logprob):
        return True
    compression = float(getattr(seg, "compression_ratio", 0.0) or 0.0)
    if compression > float(max_compression):
        return True
    return False


def drop_hallucinated_segments(
    segments: Iterable[DialogueSegment],
    *,
    max_no_speech: float = DEFAULT_MAX_NO_SPEECH,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    max_compression: float = DEFAULT_MAX_COMPRESSION,
) -> list[DialogueSegment]:
    """Keep real dialogue; demote hallucinations so they cannot be dubbed."""
    kept, _dropped = filter_hallucinated_segments(
        segments,
        max_no_speech=max_no_speech,
        min_logprob=min_logprob,
        max_compression=max_compression,
    )
    return kept


def filter_hallucinated_segments(
    segments: Iterable[DialogueSegment],
    *,
    max_no_speech: float = DEFAULT_MAX_NO_SPEECH,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    max_compression: float = DEFAULT_MAX_COMPRESSION,
) -> tuple[list[DialogueSegment], list[DialogueSegment]]:
    """Return (kept, dropped) so Stage 2 can log how many hallucinations were removed."""
    kept: list[DialogueSegment] = []
    dropped: list[DialogueSegment] = []
    for seg in segments:
        if is_hallucinated_segment(
            seg,
            max_no_speech=max_no_speech,
            min_logprob=min_logprob,
            max_compression=max_compression,
        ):
            dropped.append(seg)
            continue
        kept.append(seg)
    return kept, dropped


def looks_like_source_language(text: str, source_lang: str, target_lang: str) -> bool:
    """True when `text` is still written in the source language."""
    raw = (text or "").strip()
    if not raw:
        return False
    src = normalize_lang(source_lang)
    tgt = normalize_lang(target_lang)
    if src == tgt:
        return False
    detected = detect_text_language(raw)
    if detected and detected == src and detected != tgt:
        return True
    # Script-range leak rules were removed (regex heuristics silently mis-gated
    # other languages) -- ISSUES/ISSUE-104 tracks the LLM-based replacement.
    return False


def _is_repeated_phrase_loop(text: str) -> bool:
    """Catch Whisper loops such as 'thank you thank you thank you' or 'MBC 뉴스' spam."""
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text or "")]
    if len(tokens) >= 3 and len(set(tokens)) == 1:
        return True
    if len(tokens) >= 4:
        unique_ratio = len(set(tokens)) / len(tokens)
        if unique_ratio <= 0.40:
            return True
    if len(tokens) >= 6:
        bigrams = list(zip(tokens, tokens[1:]))
        if bigrams:
            most = max(bigrams.count(bg) for bg in set(bigrams))
            if most >= 3:
                return True
    if len(tokens) >= 6:
        for width in (2, 3):
            if len(tokens) < width * 3:
                continue
            unit = tuple(tokens[:width])
            repeats = 0
            for i in range(0, len(tokens) - width + 1, width):
                if tuple(tokens[i : i + width]) == unit:
                    repeats += 1
                else:
                    break
            if repeats >= 3:
                return True
    compact = re.sub(r"\s+", "", (text or "").lower())
    if len(compact) >= 8 and len(set(compact)) <= 2:
        return True
    return False


def _is_nonsense_token(token: str) -> bool:
    compact = re.sub(r"[^\w\uac00-\ud7af]+", "", token, flags=re.U)
    if not compact:
        return True
    if compact in {"...", "…", "음", "어", "아", "uh", "um", "ah"}:
        return True
    if len(set(compact)) == 1 and len(compact) >= 2:
        return True
    if _REPEAT_SYLLABLE_RE.match(compact):
        return True
    # ≥3 chars drawn from ≤2 unique characters is a loop in any script.
    if len(compact) >= 3 and len(set(compact)) <= 2:
        return True
    return False
