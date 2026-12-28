"""Hard-cut detection and cut-aware placement.

A dubbed line that crosses a picture cut the original line did not cross reads as
badly timed even when it is on frame. After frame-accurate placement we pull such
lines back to the cut, or shift them slightly earlier when the band does not allow
shortening.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

from autodub.models import SyncDecision

logger = logging.getLogger(__name__)

_PTS = re.compile(r"pts_time:([0-9.]+)")


def detect_scene_cuts(video: Path | str, *, threshold: float = 0.4, cache: Path | None = None) -> list[float]:
    """Cut times in seconds (ffmpeg scene score). Cached when ``cache`` is given."""
    if cache and Path(cache).exists():
        try:
            return [float(x) for x in json.loads(Path(cache).read_text(encoding="utf-8"))]
        except (OSError, ValueError):
            pass
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-i", str(video), "-an", "-vf", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    cuts = sorted({round(float(m.group(1)), 3) for m in _PTS.finditer(proc.stderr or "")})
    if cache:
        try:
            Path(cache).write_text(json.dumps(cuts), encoding="utf-8")
        except OSError:
            pass
    return cuts


def _crosses(cuts: Sequence[float], start: float, end: float, margin: float) -> list[float]:
    return [c for c in cuts if start + margin < c < end - margin]


def avoid_cut_straddle(
    decisions: Sequence[SyncDecision],
    cuts: Sequence[float],
    *,
    min_speed: float,
    max_speed: float,
    max_shift_s: float = 0.35,
    margin_s: float = 0.12,
    fps: float = 0.0,
) -> int:
    """Fix dubbed lines that cross a cut the original did not. Returns lines changed."""
    if not cuts:
        return 0
    frame = 1.0 / fps if fps > 0 else 0.0
    ordered = sorted(decisions, key=lambda d: d.placed_start)
    foreground = [d for d in ordered if (d.layer or "foreground") == "foreground"]
    changed = 0
    for i, d in enumerate(foreground):
        crossed = _crosses(cuts, d.placed_start, d.placed_end, margin_s)
        original = set(_crosses(cuts, d.original_start, d.original_end, margin_s))
        bad = [c for c in crossed if c not in original]
        if not bad:
            continue
        cut = bad[0]
        # 1) end the line just before the cut if the speed band allows it
        new_end = cut - max(frame, 0.04)
        length = new_end - d.placed_start
        if length > 0.2 and min_speed <= d.tts_duration / length <= max_speed:
            d.placed_end, d.target_duration = new_end, length
            d.speed_factor = d.stretch_ratio = d.tts_duration / length
            changed += 1
            continue
        # 2) otherwise start the whole line just after the cut, or move it before it.
        # Only the previous foreground line constrains the shift; background speech
        # must never block foreground cut avoidance.
        prev_end = foreground[i - 1].placed_end if i > 0 else 0.0
        before_shift = d.placed_end - (cut - max(frame, 0.04))
        if before_shift <= max_shift_s and d.placed_start - before_shift >= prev_end:
            d.placed_start -= before_shift
            d.placed_end -= before_shift
            changed += 1
            continue
        d.warnings.append(f"crosses_cut@{cut:.2f}")
    return changed
