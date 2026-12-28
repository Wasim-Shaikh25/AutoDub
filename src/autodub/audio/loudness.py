"""Integrated loudness measurement and matching."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from autodub.proc import MEASURE_TIMEOUT_S, run_capture
from autodub.audio.ffmpeg import apply_loudnorm

logger = logging.getLogger(__name__)

# Quiet drama stems (v6 landed at -28.8 LUFS) stay intelligible only above this floor.
LOUDNESS_FLOOR_LUFS = -23.0

_I_RE = re.compile(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS")
_SUMMARY_RE = re.compile(r"Integrated loudness:.*?I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", re.S)


_TP_RE = re.compile(r"Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS")


def measure_loudness_and_peak(path: Path | str) -> tuple[float | None, float | None]:
    """One ebur128 pass: (integrated LUFS, true peak dBTP). Either is None when unavailable."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    try:
        result = run_capture(cmd, timeout=MEASURE_TIMEOUT_S)
    except Exception as exc:
        logger.warning("LUFS measurement failed: %s", exc)
        return None, None
    text = (result.stderr or "") + "\n" + (result.stdout or "")
    match = _SUMMARY_RE.search(text) or _I_RE.search(text)
    if not match:
        logger.warning("Could not parse ebur128 output for %s", path)
        return None, None
    value = float(match.group(1))
    if value < -70 or value > 0:
        return None, None
    peaks = _TP_RE.findall(text)
    return value, (float(peaks[-1]) if peaks else None)


def measure_integrated_lufs(path: Path | str) -> float | None:
    """Measure integrated loudness with FFmpeg ebur128. Returns None on failure."""
    return measure_loudness_and_peak(path)[0]


def resolve_target_lufs(
    source_media: Path | str,
    *,
    mode: str = "match",
    fallback_lufs: float = -23.0,
    explicit_lufs: float | None = None,
) -> float:
    """Match the original clip unless a fixed target was requested or measurement fails."""
    if mode == "fixed" or explicit_lufs is not None and mode == "fixed":
        return float(explicit_lufs if explicit_lufs is not None else fallback_lufs)
    measured = measure_integrated_lufs(source_media)
    if measured is None:
        logger.warning("Loudness match failed; falling back to %.1f LUFS", fallback_lufs)
        return float(fallback_lufs)
    floor = float(fallback_lufs if fallback_lufs is not None else LOUDNESS_FLOOR_LUFS)
    if measured < floor:
        logger.info(
            "Source loudness %.1f LUFS is below the %.1f LUFS floor; targeting the floor",
            measured,
            floor,
        )
        return floor
    return float(measured)


def match_loudness(src: Path, dst: Path, target_lufs: float) -> Path:
    return apply_loudnorm(src, dst, lufs=target_lufs)
