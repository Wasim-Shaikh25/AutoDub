"""Merge continuation subtitle cues into spoken sentences / speaker turns.

Stage 5 synthesizes one clip per turn so a single thought is not split across
2–4 word fragments or mid-sentence voice switches. Original cue IDs stay
available for subtitle export and QA timestamps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from autodub.models import DialogueSegment

TERMINAL_PUNCT_RE = re.compile(r"""[.!?…]["')\]]*$""")
MAX_TURN_GAP_S = 1.00
SAME_SPEAKER_TURN_GAP_S = 1.00
DRAMATIC_SILENCE_S = 1.20
MAX_TURN_DURATION_S = 14.0
MAX_TURN_WORDS = 42
SHORT_FRAGMENT_WORDS = 4
MAX_MERGE_START_DRIFT_S = 0.25
MAX_MERGE_END_OVERRUN_S = 0.35
TURN_WORDS_PER_SECOND = 3.2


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
            seg.origin = first.origin
            seg.split_group = first.split_group
            seg.age_group = first.age_group
            words: list[dict] = []
            for cue in self.cues:
                words.extend(list(cue.words or []))
            seg.words = words
        return seg


def spoken_text(seg: DialogueSegment) -> str:
    return ((seg.translated or "").strip() or (seg.text or "").strip())


def word_count(text: str) -> int:
    return len([tok for tok in (text or "").split() if tok])


def has_terminal_punctuation(text: str) -> bool:
    return bool(TERMINAL_PUNCT_RE.search((text or "").strip()))


def starts_as_continuation(text: str) -> bool:
    stripped = (text or "").lstrip(" \"'`-–—")
    if not stripped:
        return False
    first = stripped[0]
    return first.islower() or first in {",", ";", ":"}


def is_continuation_cue(
    previous: DialogueSegment,
    current: DialogueSegment,
    *,
    max_gap_s: float = MAX_TURN_GAP_S,
) -> bool:
    """True when `current` continues the previous spoken sentence/turn."""
    if not previous.is_dubbed or not current.is_dubbed:
        return False
    if (previous.layer or "") != (current.layer or ""):
        return False
    gap = float(current.start) - float(previous.end)
    if gap < -0.12:
        return False
    prev_text = spoken_text(previous)
    curr_text = spoken_text(current)
    if not prev_text or not curr_text:
        return False
    same_speaker = (previous.speaker or "") == (current.speaker or "")
    # Different speaker IDs never share a turn, even when diarization shattered
    # a sentence. Cross-speaker merges (v8 seg_0009) mixed two voices into one TTS job.
    if not same_speaker:
        return False
    prev_group = str(getattr(previous, "split_group", "") or "")
    curr_group = str(getattr(current, "split_group", "") or "")
    if prev_group and prev_group == curr_group:
        # Dash-dialogue siblings are two people in one subtitle block.
        return False
    # Long dramatic silences stay split even for the same speaker.
    if gap > DRAMATIC_SILENCE_S:
        return False
    if gap <= SAME_SPEAKER_TURN_GAP_S:
        # Consecutive same-speaker cues with a natural pause up to ~1.0 s form
        # one river-like turn when the delivery is semantically continuous.
        return True
    if gap > float(max_gap_s):
        return False
    if not has_terminal_punctuation(prev_text):
        return True
    # Short leftover fragments of a finished sentence still belong with the
    # same speaker when the pause is tiny ("in this country.").
    if (
        gap <= 0.35
        and word_count(curr_text) <= SHORT_FRAGMENT_WORDS
        and starts_as_continuation(curr_text)
    ):
        return True
    return False


def merge_speaker_turns(
    segments: list[DialogueSegment],
    *,
    max_gap_s: float = MAX_TURN_GAP_S,
    max_duration_s: float = MAX_TURN_DURATION_S,
    max_words: int = MAX_TURN_WORDS,
) -> tuple[list[SpeakerTurn], dict[str, str]]:
    """Group contiguous continuation cues. Returns turns and cue_id -> turn_id."""
    dubbed = [seg for seg in segments if seg.is_dubbed]
    mapping: dict[str, str] = {}
    if not dubbed:
        return [], mapping

    groups: list[list[DialogueSegment]] = [[dubbed[0]]]
    for seg in dubbed[1:]:
        current = groups[-1]
        merged_start = current[0].start
        merged_end = max(item.end for item in current)
        merged_words = sum(word_count(spoken_text(item)) for item in current) + word_count(spoken_text(seg))
        would_duration = float(seg.end) - float(merged_start)
        estimated_tts = merged_words / TURN_WORDS_PER_SECOND
        # Extra speech beyond the window is borrowed before the turn, which moves
        # this cue earlier than seg.start. merged_start is always current[0].start.
        excess = max(0.0, estimated_tts - would_duration)
        # Placement borrows at most 0.25 s before the true start. The rest is
        # end overrun. A merge is refused when excess > 0.25 + 0.35.
        end_overrun = max(0.0, excess - MAX_MERGE_START_DRIFT_S)
        if (
            is_continuation_cue(current[-1], seg, max_gap_s=max_gap_s)
            and would_duration <= float(max_duration_s)
            and merged_words <= int(max_words)
            and (float(seg.start) - float(merged_end)) <= float(max_gap_s)
            and end_overrun <= MAX_MERGE_END_OVERRUN_S
        ):
            current.append(seg)
        else:
            groups.append([seg])

    turns: list[SpeakerTurn] = []
    for group in groups:
        turn = _join_group(group)
        turns.append(turn)
        for cue in group:
            mapping[cue.id] = turn.id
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
    if not cleaned:
        return ""
    out = cleaned[0]
    for part in cleaned[1:]:
        if out.endswith(("-", "—", "–")) or part.startswith((",", ".", "!", "?", ";", ":")):
            out = f"{out}{part}" if part[:1] in ",.!?;:" else f"{out} {part}"
        else:
            out = f"{out} {part}"
    return re.sub(r"\s+", " ", out).strip()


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
