"""FFmpeg helpers for extraction, probing, loudness, and muxing."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class FFmpegError(RuntimeError):
    pass


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegError("ffmpeg is not installed or not on PATH")
    return path


def run_ffmpeg(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    require_ffmpeg()
    cmd = ["ffmpeg", "-hide_banner", "-y", *args]
    logger.debug("ffmpeg %s", " ".join(args))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise FFmpegError(result.stderr.strip() or f"ffmpeg failed: {' '.join(cmd)}")
    return result


def probe_duration(path: Path | str) -> float:
    path = str(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FFmpegError(result.stderr.strip() or f"ffprobe failed for {path}")
    data = json.loads(result.stdout or "{}")
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    return duration


def extract_audio(video: Path, wav_out: Path, sample_rate: int = 44100) -> Path:
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(video),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            str(wav_out),
        ]
    )
    return wav_out


def resample_wav(src: Path, dst: Path, sample_rate: int = 44100, channels: int = 1) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-acodec",
            "pcm_s16le",
            str(dst),
        ]
    )
    return dst


def convert_to_wav(src: Path, dst: Path, sample_rate: int = 44100, channels: int = 1) -> Path:
    return resample_wav(src, dst, sample_rate=sample_rate, channels=channels)


def apply_loudnorm(src: Path, dst: Path, lufs: float = -23.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-af",
            f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
            "-ar",
            "44100",
            str(dst),
        ]
    )
    return dst


def mux_video(video: Path, audio: Path, output: Path) -> Path:
    """Mux dubbed audio with the original video stream (copy, no re-encode)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    audio_codec = "aac" if suffix in {".mp4", ".m4v", ".mov"} else "aac"
    run_ffmpeg(
        [
            "-i",
            str(video),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            audio_codec,
            "-b:a",
            "192k",
            "-shortest",
            str(output),
        ]
    )
    return output


def atempo_filter(speed: float) -> str:
    """Chain atempo filters so each stage stays inside FFmpeg's 0.5–2.0 range."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    filters: list[str] = []
    remaining = speed
    while remaining > 2.0 + 1e-9:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5 - 1e-9:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)
