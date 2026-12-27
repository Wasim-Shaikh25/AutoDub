"""Frame-accurate placement: dubbed lines start and end on video frame boundaries."""

from __future__ import annotations

import logging
from typing import Sequence

from autodub.models import SyncDecision

logger = logging.getLogger(__name__)


def snap_decisions_to_frames(
    decisions: Sequence[SyncDecision],
    fps: float,
    *,
    min_speed: float,
    max_speed: float,
    gap_s: float = 0.0,
    media_duration: float | None = None,
) -> int:
    """Snap each foreground line's start and end to whole frames. Returns lines changed.

    The end is chosen as a whole number of frames after the snapped start, and only
    when the implied speed stays inside the polish band. A line is never moved past
    the next foreground line's original onset.
    """
    if not fps or fps <= 0:
        return 0
    frame = 1.0 / float(fps)
    ordered = sorted(decisions, key=lambda d: (d.original_start, d.original_end))
    foreground = [d for d in ordered if (d.layer or "foreground") == "foreground"]
    changed = 0
    for i, d in enumerate(foreground):
        start_frame = max(0, int(round(d.placed_start / frame)))
        start = start_frame * frame
        nxt = foreground[i + 1] if i + 1 < len(foreground) else None
        limit = (nxt.original_start - gap_s) if nxt is not None else (media_duration or d.placed_end + 1.0)
        length = max(0.04, d.placed_end - start)
        nearest = max(1, int(round(length / frame)))
        chosen = None
        # Prefer the nearest whole-frame length, then one frame either side.
        for frames in (nearest, nearest - 1, nearest + 1):
            if frames < 1:
                continue
            target = frames * frame
            speed = d.tts_duration / target if target else 0.0
            if start + target > limit + 1e-6:
                continue
            if min_speed - 1e-9 <= speed <= max_speed + 1e-9 or d.status in {"ok", "natural_extend", "short"}:
                chosen = target
                break
        if chosen is None:
            continue
        if abs(start - d.placed_start) < 1e-9 and abs(start + chosen - d.placed_end) < 1e-9:
            d.start_frame = start_frame
            d.end_frame = start_frame + int(round(chosen / frame))
            continue
        d.placed_start = start
        d.placed_end = start + chosen
        d.target_duration = chosen
        if d.status in {"polish", "capped"}:
            d.speed_factor = d.tts_duration / chosen
            d.stretch_ratio = d.speed_factor
        d.start_frame = start_frame
        d.end_frame = start_frame + int(round(chosen / frame))
        changed += 1
    for d in ordered:
        d.fps = float(fps)
        orig_frames = max(1, int(round((d.original_end - d.original_start) * fps)))
        d.original_frames = orig_frames
    return changed
