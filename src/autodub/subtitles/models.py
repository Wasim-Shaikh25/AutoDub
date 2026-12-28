"""Subtitle cue and discovery records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SUBTITLE_MODES = (
    "external_target",
    "embedded_target",
    "external_source",
    "embedded_source",
    "none",
)

TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "mov_text",
    "webvtt",
    "text",
    "ttml",
}


@dataclass
class SubtitleCue:
    start: float
    end: float
    text: str
    raw_text: str = ""
    index: int = 0
    split_group: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubtitleDiscovery:
    mode: str = "none"
    path: Path | None = None
    language: str = ""
    source: str = "none"
    stream_index: int | None = None
    cues: list[SubtitleCue] = field(default_factory=list)
    language_check: dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.mode != "none" and bool(self.cues)

    @property
    def is_target(self) -> bool:
        return self.mode in {"external_target", "embedded_target"}

    @property
    def is_source(self) -> bool:
        return self.mode in {"external_source", "embedded_source"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtitle_mode": self.mode,
            "path": str(self.path) if self.path else "",
            "language": self.language,
            "source": self.source,
            "stream_index": self.stream_index,
            "cue_count": len(self.cues),
            "language_check": dict(self.language_check or {}),
        }
