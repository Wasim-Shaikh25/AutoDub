"""Whisper hallucination guards for music, silence, and credit/YouTube outros."""

from __future__ import annotations

import re
from typing import Iterable

from autodub.models import DialogueSegment
from autodub.subtitles.parse import detect_text_language

# Production Whisper confidence gates. A segment is dropped when any metric
# crosses the bound: no_speech_prob > 0.65, avg_logprob < -1.2, compression_ratio > 2.4.
DEFAULT_MAX_NO_SPEECH = 0.65
DEFAULT_MIN_LOGPROB = -1.2
DEFAULT_MAX_COMPRESSION = 2.4

# Phrases Whisper commonly invents over music beds, logos, and quiet tails.
HALLUCINATION_PHRASES = (
    "한글자막",
    "한글 자막",
    "다음 영상에서 만나요",
    "다음 영상에서 만나요.",
    "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다",
    "구독과 좋아요",
    "구독 좋아요",
    "자막 제공",
    "자막제공",
    "아멘 아멘",
    "mbc 뉴스",
    "mbc뉴스",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "subtitle by",
    "captions by",
    "thank you thank you thank you",
)

_CREDIT_RE = re.compile(
    r"(한글\s*자막|자막\s*(by|제공)|subtitles?\s+by|captions?\s+by|"
    r"translated\s+by|번역\s*[:：]|자막\s*제작|자막\s*제공)",
    re.I,
)
_REPEAT_SYLLABLE_RE = re.compile(r"^(.)\1{2,}$")
_TOKEN_RE = re.compile(
    r"[A-Za-zÀ-ÿ0-9'\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff"
    r"\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u0590-\u05ff\u0370-\u03ff\u0e00-\u0e7f]+"
)
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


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
    if _CREDIT_RE.search(raw):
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


def looks_like_source_language(text: str, source_lang: str, target_lang: str = "en") -> bool:
    """True when `text` is still written in the source language."""
    raw = (text or "").strip()
    if not raw:
        return False
    src = (source_lang or "").lower()
    tgt = (target_lang or "").lower()
    if src == tgt:
        return False
    detected = detect_text_language(raw)
    if detected and detected == src and detected != tgt:
        return True
    if src.startswith("ko") and _HANGUL_RE.search(raw) and not _LATIN_RE.search(raw):
        return True
    if src.startswith("ja") and _KANA_RE.search(raw) and not _LATIN_RE.search(raw):
        return True
    if src.startswith("zh") and _HAN_RE.search(raw) and not _LATIN_RE.search(raw) and not _HANGUL_RE.search(raw):
        return True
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
    # "리이이", "아아아"
    if len(compact) >= 3 and len(set(compact)) <= 2 and _HANGUL_RE.search(compact):
        return True
    return False
