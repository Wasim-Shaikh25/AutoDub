"""Frame-accurate placement: dubbed lines start and end on video frame boundaries."""

from __future__ import annotations

import logging
import math
from typing import Sequence

from autodub.models import SyncDecision

logger = logging.getLogger(__name__)

_UNSTRETCHED = {"ok", "natural_extend", "short"}


def _band_distance(speed: float, lo: float, hi: float) -> float:
    return max(0.0, lo - speed, speed - hi)


def snap_decisions_to_frames(
    decisions: Sequence[SyncDecision],
    fps: float,
    *,
    min_speed: float,
    max_speed: float,
    gap_s: float = 0.0,
    media_duration: float | None = None,
    start_time: float = 0.0,
) -> int:
    """Snap each foreground line's start and end to whole frames. Returns lines changed.

    The end is chosen as a whole number of frames after the snapped start, and only
    when the implied speed stays inside the polish band. A line is never moved past
    the next foreground line's original onset. ``start_time`` is the video stream
    origin when it is not zero, so frame 0 is not assumed to sit at t=0.
    """
    if not fps or fps <= 0:
        return 0
    frame = 1.0 / float(fps)
    origin = float(start_time or 0.0)
    ordered = sorted(decisions, key=lambda d: (d.original_start, d.original_end))
    foreground = [d for d in ordered if (d.layer or "foreground") == "foreground"]
    changed = 0
    prev_end = 0.0
    has_prev = False
    for i, d in enumerate(foreground):
        start_frame = max(0, int(round((d.placed_start - origin) / frame)))
        if has_prev:
            # Never let rounding pull a start into (or too close to) the previous placed line.
            lower = prev_end + gap_s
            if origin + start_frame * frame < lower - 1e-9 <= d.placed_start + 1e-9:
                start_frame = int(math.ceil((lower - 1e-9 - origin) / frame))
            elif origin + start_frame * frame < lower - 1e-9:
                start_frame = max(0, int(math.ceil((d.placed_start - origin) / frame - 1e-9)))
        start = origin + start_frame * frame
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
            if min_speed - 1e-9 <= speed <= max_speed + 1e-9:
                chosen = target
                break
            # A line that was not stretched (ok/short) may already sit outside the band; allow the
            # snap only if it does not move the speed further outside, so the clip is not re-stretched.
            if d.status in _UNSTRETCHED:
                current = d.tts_duration / max(1e-6, d.placed_end - d.placed_start)
                if _band_distance(speed, min_speed, max_speed) <= _band_distance(current, min_speed, max_speed) + 1e-9:
                    chosen = target
                    break
        if chosen is None:
            prev_end, has_prev = d.placed_end, True
            continue
        if abs(start - d.placed_start) < 1e-9 and abs(start + chosen - d.placed_end) < 1e-9:
            d.start_frame = start_frame
            d.end_frame = start_frame + int(round(chosen / frame))
            prev_end, has_prev = d.placed_end, True
            continue
        d.placed_start = start
        d.placed_end = start + chosen
        d.target_duration = chosen
        # The clip is stretched to target_duration for every status, so the speed fields follow it.
        d.speed_factor = d.tts_duration / chosen
        d.stretch_ratio = d.speed_factor
        d.start_frame = start_frame
        d.end_frame = start_frame + int(round(chosen / frame))
        prev_end, has_prev = d.placed_end, True
        changed += 1
    for d in ordered:
        d.fps = float(fps)
        orig_frames = max(1, int(round((d.original_end - d.original_start) * fps)))
        d.original_frames = orig_frames
    return changed


def snap_cut_safe_frames(
    decisions: Sequence[SyncDecision],
    cuts: Sequence[float],
    fps: float,
    *,
    start_time: float = 0.0,
    margin_s: float = 0.12,
    min_speed: float = 0.92,
    max_speed: float = 1.08,
    min_duration_s: float = 0.2,
) -> int:
    """After cut avoidance, land each edited boundary on a frame that stays on the safe side of the cut."""
    if not fps or fps <= 0 or not cuts:
        return 0
    frame = 1.0 / float(fps)
    origin = float(start_time or 0.0)
    changed = 0
    for d in decisions:
        if (d.layer or "foreground") != "foreground":
            continue
        start_frame = max(0, int(round((d.placed_start - origin) / frame)))
        start = origin + start_frame * frame
        end_frame = max(start_frame + 1, int(round((d.placed_end - origin) / frame)))
        end = origin + end_frame * frame
        original_cross = {c for c in cuts if d.original_start + margin_s < c < d.original_end - margin_s}
        for cut in cuts:
            if cut in original_cross:
                continue
            # Same margin rule as avoid_cut_straddle._crosses. A cut within
            # margin_s of the start is left alone; do not collapse the line.
            crosses_now = start + margin_s < cut < end - margin_s
            # If avoidance already ended the line at/before the cut, keep the
            # snapped end on the safe side of that cut.
            snap_crossed_avoided = d.placed_end <= cut + 1e-9 and start < cut < end + 1e-9
            if not crosses_now and not snap_crossed_avoided:
                continue
            # Last whole frame that still ends at or before the cut.
            n = int((cut - origin) / frame)
            while n > start_frame and origin + n * frame > cut + 1e-9:
                n -= 1
            if origin + n * frame >= cut - 1e-9:
                n -= 1
            if n <= start_frame:
                continue
            candidate_end = origin + n * frame
            candidate_dur = candidate_end - start
            if candidate_dur + 1e-9 < float(min_duration_s):
                continue
            speed = d.tts_duration / candidate_dur if candidate_dur else 0.0
            if not (min_speed - 1e-9 <= speed <= max_speed + 1e-9):
                continue
            end_frame = n
            end = candidate_end
        if abs(start - d.placed_start) < 1e-9 and abs(end - d.placed_end) < 1e-9:
            d.start_frame = start_frame
            d.end_frame = end_frame
            d.fps = float(fps)
            continue
        if end <= start:
            continue
        new_duration = end - start
        if new_duration + 1e-9 < float(min_duration_s) and (d.placed_end - d.placed_start) >= float(min_duration_s):
            continue
        d.placed_start = start
        d.placed_end = end
        d.target_duration = new_duration
        if d.target_duration > 0:
            d.speed_factor = d.tts_duration / d.target_duration
            d.stretch_ratio = d.speed_factor
        d.start_frame = start_frame
        d.end_frame = end_frame
        d.fps = float(fps)
        changed += 1
    return changed
