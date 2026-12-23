"""ASR helpers: hallucination filters and subtitle-first dialogue windows."""

from autodub.asr.hallucination import (
    drop_hallucinated_segments,
    filter_hallucinated_segments,
    is_hallucinated_segment,
    is_hallucinated_text,
    looks_like_source_language,
)

__all__ = [
    "drop_hallucinated_segments",
    "filter_hallucinated_segments",
    "is_hallucinated_segment",
    "is_hallucinated_text",
    "looks_like_source_language",
]
