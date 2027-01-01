"""Keep each dubbed cue on its own timestamp.

Stage 5 synthesizes one clip per cue and stacks that clip at the cue start.
Original cue IDs stay available for subtitle export and QA timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from autodub.models import DialogueSegment

@dataclass
class SpeakerTurn:
    """One continuous spoken thought assembled from one or more cues."""

    id: str
    start: float
    end: float
    text: str
    translated: str
    speaker: str
    layer: str
    gender: str = "unknown"
    median_f0_hz: float = 0.0
    emotion: str = "neutral"
    emotion_intensity: float = 0.4
    original_db: float = 0.0
    target_db: float = 0.0
    cue_ids: list[str] = field(default_factory=list)
    cues: list[DialogueSegment] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_segment(self) -> DialogueSegment:
        first = self.cues[0] if self.cues else None
        seg = DialogueSegment(
            id=self.id,
            start=self.start,
            end=self.end,
            text=self.text,
            speaker=self.speaker,
            translated=self.translated,
            emotion=self.emotion,
            emotion_intensity=self.emotion_intensity,
            layer=self.layer,
            role=self.layer,
            original_db=self.original_db,
            target_db=self.target_db,
            gender=self.gender,
            median_f0_hz=self.median_f0_hz,
        )
        if first is not None:
            seg.rms = first.rms
            seg.rms_db = first.rms_db
            seg.snr_db = first.snr_db
            words: list[dict] = []
            for cue in self.cues:
                words.extend(list(cue.words or []))
            seg.words = words
        return seg


def spoken_text(seg: DialogueSegment) -> str:
    return ((seg.translated or "").strip() or (seg.text or "").strip())


def merge_speaker_turns(
    segments: list[DialogueSegment],
) -> tuple[list[SpeakerTurn], dict[str, str]]:
    """One cue = one turn. Returns turns and cue_id -> turn_id.

    Cue merging was removed: grouping by "unfinished sentence" needed
    script- and punctuation-shaped heuristics that are not valid across
    languages, and stacked clips already land on their own cue timestamps.
    """
    dubbed = [seg for seg in segments if seg.is_dubbed]
    mapping: dict[str, str] = {}
    turns: list[SpeakerTurn] = []
    for seg in dubbed:
        turn = _join_group([seg])
        turns.append(turn)
        mapping[seg.id] = turn.id
    return turns, mapping


def expand_turn_window(
    turn: SpeakerTurn,
    placed_start: float,
    placed_end: float,
) -> list[dict]:
    """Split a placed turn window back onto original cue timestamps."""
    cues = list(turn.cues) or []
    if not cues:
        return []
    turn_dur = max(0.04, float(turn.end) - float(turn.start))
    placed_dur = max(0.04, float(placed_end) - float(placed_start))
    rows: list[dict] = []
    for cue in cues:
        rel_start = (float(cue.start) - float(turn.start)) / turn_dur
        rel_end = (float(cue.end) - float(turn.start)) / turn_dur
        cue_start = float(placed_start) + rel_start * placed_dur
        cue_end = float(placed_start) + rel_end * placed_dur
        rows.append(
            {
                "segment_id": cue.id,
                "turn_id": turn.id,
                "placed_start": cue_start,
                "placed_end": max(cue_start + 0.04, cue_end),
                "original_start": float(cue.start),
                "original_end": float(cue.end),
                "speaker": turn.speaker,
                "layer": turn.layer,
                "rewritten_text": spoken_text(cue),
                "original_text": cue.text,
            }
        )
    return rows


def _join_group(group: list[DialogueSegment]) -> SpeakerTurn:
    first = group[0]
    speaker = _majority_speaker(group)
    gender = _majority_gender(group)
    f0s = [float(seg.median_f0_hz) for seg in group if float(seg.median_f0_hz or 0.0) > 0.0]
    texts = [spoken_text(seg) for seg in group]
    sources = [(seg.text or "").strip() for seg in group if (seg.text or "").strip()]
    translated = _join_spoken(texts)
    source = _join_spoken(sources) or translated
    dbs = [float(seg.original_db) for seg in group if seg.original_db]
    original_db = sum(dbs) / len(dbs) if dbs else float(first.original_db or 0.0)
    target_db = float(first.target_db or original_db)
    emotion = first.emotion
    intensity = float(first.emotion_intensity or 0.4)
    for seg in group:
        if float(seg.emotion_intensity or 0.0) > intensity:
            emotion = seg.emotion
            intensity = float(seg.emotion_intensity)
    return SpeakerTurn(
        id=first.id,
        start=float(first.start),
        end=float(max(seg.end for seg in group)),
        text=source,
        translated=translated,
        speaker=speaker,
        layer=first.layer,
        gender=gender,
        median_f0_hz=(sum(f0s) / len(f0s)) if f0s else 0.0,
        emotion=emotion,
        emotion_intensity=intensity,
        original_db=original_db,
        target_db=target_db,
        cue_ids=[seg.id for seg in group],
        cues=list(group),
    )


def _join_spoken(parts: list[str]) -> str:
    cleaned = [part.strip() for part in parts if part and part.strip()]
    return " ".join(cleaned)


def _majority_speaker(group: list[DialogueSegment]) -> str:
    weights: dict[str, float] = {}
    for seg in group:
        speaker = seg.speaker or "SPEAKER_00"
        weights[speaker] = weights.get(speaker, 0.0) + max(0.05, float(seg.duration))
    return max(weights, key=lambda name: (weights[name], name == (group[0].speaker or "")))


def _majority_gender(group: list[DialogueSegment]) -> str:
    counts: dict[str, int] = {}
    for seg in group:
        gender = (seg.gender or "unknown").strip().lower() or "unknown"
        if gender == "unknown":
            continue
        counts[gender] = counts.get(gender, 0) + 1
    if not counts:
        return group[0].gender or "unknown"
    return max(counts, key=counts.get)
