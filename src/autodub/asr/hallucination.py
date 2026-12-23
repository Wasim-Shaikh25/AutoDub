"""Whisper hallucination guards for music, silence, and credit/YouTube outros."""

from __future__ import annotations

import re
from typing import Iterable

from autodub.models import DialogueSegment
from autodub.subtitles.parse import detect_text_language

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
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "subtitle by",
    "captions by",
)

_CREDIT_RE = re.compile(
    r"(한글\s*자막|자막\s*(by|제공)|subtitles?\s+by|captions?\s+by|"
    r"translated\s+by|번역\s*[:：])",
    re.I,
)
_REPEAT_SYLLABLE_RE = re.compile(r"^(.)\1{2,}$")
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
    tokens = [t for t in re.split(r"\s+", raw) if t]
    if tokens and all(_is_nonsense_token(t) for t in tokens) and len(tokens) <= 8:
        return True
    if _REPEAT_SYLLABLE_RE.match(compact):
        return True
    return False


def is_hallucinated_segment(
    seg: DialogueSegment,
    *,
    max_no_speech: float = 0.45,
    min_logprob: float = -1.0,
    max_compression: float = 2.4,
) -> bool:
    """Combine Whisper confidence stats with phrase guards."""
    if is_hallucinated_text(seg.text):
        return True
    if seg.no_speech_prob and seg.no_speech_prob >= max_no_speech:
        return True
    if seg.avg_logprob and seg.avg_logprob < min_logprob:
        return True
    if seg.compression_ratio and seg.compression_ratio >= max_compression:
        return True
    return False


def drop_hallucinated_segments(
    segments: Iterable[DialogueSegment],
    *,
    max_no_speech: float = 0.45,
    min_logprob: float = -1.0,
    max_compression: float = 2.4,
) -> list[DialogueSegment]:
    """Keep real dialogue; demote hallucinations so they cannot be dubbed."""
    kept: list[DialogueSegment] = []
    for seg in segments:
        if is_hallucinated_segment(
            seg,
            max_no_speech=max_no_speech,
            min_logprob=min_logprob,
            max_compression=max_compression,
        ):
            continue
        kept.append(seg)
    return kept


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
