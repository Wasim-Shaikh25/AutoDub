"""Split ASR segments that contain long internal pauses."""

from __future__ import annotations

from autodub.models import DialogueSegment


def split_on_internal_pauses(
    segments: list[DialogueSegment],
    pause_s: float = 1.0,
) -> list[DialogueSegment]:
    """Split a segment when consecutive word timestamps leave a gap > ``pause_s``."""
    out: list[DialogueSegment] = []
    next_idx = 0
    for seg in segments:
        words = [w for w in (seg.words or []) if w.get("start") is not None and w.get("end") is not None]
        if len(words) < 2:
            cloned = DialogueSegment.from_dict(seg.to_dict())
            cloned.id = f"seg_{next_idx:04d}"
            out.append(cloned)
            next_idx += 1
            continue
        groups: list[list[dict]] = [[words[0]]]
        for prev, curr in zip(words, words[1:]):
            gap = float(curr["start"]) - float(prev["end"])
            if gap >= pause_s:
                groups.append([curr])
            else:
                groups[-1].append(curr)
        if len(groups) == 1:
            cloned = DialogueSegment.from_dict(seg.to_dict())
            cloned.id = f"seg_{next_idx:04d}"
            out.append(cloned)
            next_idx += 1
            continue
        for group in groups:
            text = " ".join(str(w.get("word") or "").strip() for w in group).strip() or seg.text
            piece = DialogueSegment.from_dict(seg.to_dict())
            piece.id = f"seg_{next_idx:04d}"
            piece.start = float(group[0]["start"])
            piece.end = float(group[-1]["end"])
            piece.text = text
            piece.words = list(group)
            out.append(piece)
            next_idx += 1
    return out
