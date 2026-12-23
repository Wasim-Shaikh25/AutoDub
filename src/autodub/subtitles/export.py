"""Target-language subtitle export that never leaks source-language text."""

from __future__ import annotations

from autodub.asr.hallucination import looks_like_source_language
from autodub.models import DialogueSegment
from autodub.subtitles.language import cue_matches_language


def dubbed_subtitle_text(
    seg: DialogueSegment,
    *,
    source_lang: str,
    target_lang: str,
) -> str:
    """Return speakable target-language text, or empty when the line must be omitted."""
    if seg.is_ambient_bed:
        return ""
    candidate = (seg.translated or "").strip()
    if not candidate:
        return ""
    if looks_like_source_language(candidate, source_lang, target_lang):
        return ""
    if not cue_matches_language(candidate, target_lang):
        return ""
    if candidate in {".", "...", "…"}:
        return ""
    return candidate


def dubbed_export_segments(
    segments: list[DialogueSegment],
    *,
    source_lang: str,
    target_lang: str,
) -> list[DialogueSegment]:
    """Keep only dubbed lines that have clean target-language text."""
    out: list[DialogueSegment] = []
    for seg in segments:
        text = dubbed_subtitle_text(seg, source_lang=source_lang, target_lang=target_lang)
        if not text:
            continue
        cloned = DialogueSegment.from_dict(seg.to_dict())
        cloned.translated = text
        out.append(cloned)
    return out
