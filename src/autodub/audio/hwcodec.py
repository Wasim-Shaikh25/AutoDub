"""Hardware codec probes (NVDEC decode, NVENC encode) with software fallbacks."""

from __future__ import annotations

import logging
import shutil
import subprocess
from functools import lru_cache

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def nvdec_available() -> bool:
    """True when FFmpeg lists CUDA hwaccel and a trivial CUDA decode probe succeeds."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    hwaccels = subprocess.run([ffmpeg, "-hide_banner", "-hwaccels"], capture_output=True, text=True)
    if "cuda" not in (hwaccels.stdout or "").lower():
        return False
    probe = subprocess.run(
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
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


@lru_cache(maxsize=1)
def nvenc_available() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True)
    if "h264_nvenc" not in (result.stdout or ""):
        return False
    probe = subprocess.run(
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
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


def video_encoder() -> str:
    if nvenc_available():
        return "h264_nvenc"
    logger.info("h264_nvenc unavailable; falling back to libx264")
    return "libx264"
