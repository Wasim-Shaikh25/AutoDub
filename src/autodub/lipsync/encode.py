"""GPU/CPU video encode helpers with NVENC fallback and selective concat."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from autodub.audio.ffmpeg import FFmpegError, run_ffmpeg

logger = logging.getLogger(__name__)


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


def encode_video(src: Path, dst: Path, *, fps: float | None = None, encoder: str | None = None) -> Path:
    encoder = encoder or video_encoder()
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(src), "-c:v", encoder, "-pix_fmt", "yuv420p", "-an"]
    if fps:
        args.extend(["-r", f"{fps:.6f}"])
    if encoder == "h264_nvenc":
        args.extend(["-preset", "p4", "-cq", "19"])
    else:
        args.extend(["-preset", "veryfast", "-crf", "18"])
    args.append(str(dst))
    try:
        run_ffmpeg(args)
    except FFmpegError:
        if encoder != "libx264":
            logger.warning("NVENC encode failed; retrying with libx264")
            return encode_video(src, dst, fps=fps, encoder="libx264")
        raise
    return dst


def cut_copy(src: Path, dst: Path, start: float, end: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.04, end - start)
    try:
        run_ffmpeg(
            [
                "-ss",
                f"{start:.6f}",
                "-i",
                str(src),
                "-t",
                f"{duration:.6f}",
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                str(dst),
            ]
        )
        if dst.exists() and dst.stat().st_size > 0:
            return dst
    except FFmpegError:
        pass
    run_ffmpeg(
        [
            "-ss",
            f"{start:.6f}",
            "-i",
            str(src),
            "-t",
            f"{duration:.6f}",
            "-c:v",
            video_encoder(),
            "-an",
            str(dst),
        ]
    )
    return dst


def concat_segments(parts: list[Path], dst: Path, audio: Path | None = None, fps: float | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    listing = dst.parent / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    encoder = video_encoder()
    args = ["-f", "concat", "-safe", "0", "-i", str(listing)]
    if audio:
        args.extend(["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    args.extend(["-c:v", encoder, "-pix_fmt", "yuv420p"])
    if fps:
        args.extend(["-r", f"{fps:.6f}"])
    args.append(str(dst))
    try:
        run_ffmpeg(args)
    except FFmpegError:
        if encoder != "libx264":
            args = [a if a != encoder else "libx264" for a in args]
            run_ffmpeg(args)
        else:
            raise
    return dst


def mux_audio(video: Path, audio: Path, dst: Path) -> Path:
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
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(dst),
        ]
    )
    return dst
