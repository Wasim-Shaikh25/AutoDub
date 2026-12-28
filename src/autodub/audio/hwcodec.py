"""Hardware codec probes (NVDEC decode, NVENC encode) with software fallbacks."""

from __future__ import annotations

import logging
import shutil
from functools import lru_cache

from autodub.proc import PROBE_TIMEOUT_S, run_capture

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def nvdec_available() -> bool:
    """True when FFmpeg lists CUDA hwaccel and a trivial CUDA decode probe succeeds."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    hwaccels = run_capture([ffmpeg, "-hide_banner", "-hwaccels"], timeout=PROBE_TIMEOUT_S)
    if "cuda" not in (hwaccels.stdout or "").lower():
        return False
    probe = run_capture(
        [
            ffmpeg,
            "-hide_banner",
            "-hwaccel",
            "cuda",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.1",
            "-f",
            "null",
            "-",
        ],
        timeout=PROBE_TIMEOUT_S,
    )
    return probe.returncode == 0


@lru_cache(maxsize=1)
def nvenc_available() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    result = run_capture([ffmpeg, "-hide_banner", "-encoders"], timeout=PROBE_TIMEOUT_S)
    if "h264_nvenc" not in (result.stdout or ""):
        return False
    probe = run_capture(
        [
            ffmpeg,
            "-hide_banner",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.1",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ],
        timeout=PROBE_TIMEOUT_S,
    )
    return probe.returncode == 0


def video_encoder() -> str:
    if nvenc_available():
        return "h264_nvenc"
    logger.info("h264_nvenc unavailable; falling back to libx264")
    return "libx264"
