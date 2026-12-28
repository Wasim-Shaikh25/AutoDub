"""Time-stretch speech with Rubber Band, falling back to FFmpeg atempo."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from autodub.proc import CLIP_TIMEOUT_S, run_capture
from autodub.audio.ffmpeg import FFmpegError, atempo_filter, run_ffmpeg
from autodub.audio.io import duration_seconds, load_wav, save_wav

logger = logging.getLogger(__name__)


def time_stretch_to_duration(src: Path, dst: Path, target_duration: float) -> Path:
    """Stretch or squash audio so the output lasts ``target_duration`` seconds."""
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    audio, sr = load_wav(src)
    current = duration_seconds(audio, sr)
    if current <= 0:
        save_wav(dst, audio, sr)
        return dst
    if target_duration <= 0:
        raise ValueError("target_duration must be positive")
    if abs(current - target_duration) <= 0.012:
        if src.resolve() != dst.resolve():
            save_wav(dst, audio, sr)
        return dst

    if _rubberband_cli(src, dst, target_duration):
        return dst
    if _pyrubberband(src, dst, target_duration):
        return dst
    _ffmpeg_atempo(src, dst, current / target_duration)
    return dst


def _rubberband_cli(src: Path, dst: Path, target_duration: float) -> bool:
    binary = shutil.which("rubberband")
    if not binary:
        return False
    cmd = [binary, "-D", f"{target_duration:.6f}", str(src), str(dst)]
    result = run_capture(cmd, timeout=CLIP_TIMEOUT_S)
    if result.returncode != 0 or not dst.exists():
        logger.warning("rubberband-cli failed: %s", result.stderr.strip())
        return False
    return True


def _pyrubberband(src: Path, dst: Path, target_duration: float) -> bool:
    try:
        import pyrubberband as pyrb
    except Exception:
        return False
    try:
        audio, sr = load_wav(src)
        current = duration_seconds(audio, sr)
        rate = current / target_duration
        stretched = pyrb.time_stretch(audio, sr, rate)
        save_wav(dst, stretched, sr)
        return True
    except Exception as exc:
        logger.warning("pyrubberband failed: %s", exc)
        return False


def _ffmpeg_atempo(src: Path, dst: Path, speed: float) -> None:
    try:
        run_ffmpeg(["-i", str(src), "-filter:a", atempo_filter(speed), str(dst)])
    except FFmpegError as exc:
        raise RuntimeError(f"time-stretch failed for {src}: {exc}") from exc
