"""Run external tools (ffmpeg, ffprobe, rubberband) with a time limit so a hung process cannot stall a job."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Same code the `timeout` utility uses, so callers that already treat a non-zero exit as failure
# handle a timeout without any new branch.
TIMEOUT_RETURNCODE = 124

PROBE_TIMEOUT_S = 120.0
CLIP_TIMEOUT_S = 600.0
MEASURE_TIMEOUT_S = 1800.0


_long_timeout = 28800.0


def set_long_timeout(seconds: float) -> None:
    """Set the limit for whole-episode ffmpeg work; the pipeline passes ``Settings.ffmpeg_timeout_s``."""
    global _long_timeout
    _long_timeout = max(60.0, float(seconds))


def long_timeout_s() -> float:
    """Limit for whole-episode ffmpeg work (separation inputs, mixes, encodes, muxes). Default 8 hours."""
    return _long_timeout


def run_capture(cmd: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    """``subprocess.run(capture_output=True, text=True)`` that returns exit code 124 on a timeout."""
    try:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        name = str(cmd[0]) if cmd else "command"
        logger.warning("%s timed out after %.0fs and was stopped", name, timeout)
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return subprocess.CompletedProcess(list(cmd), TIMEOUT_RETURNCODE, out, f"{err}\n{name} timed out after {timeout:.0f}s".strip())
