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


def ffmpeg_thread_args() -> list[str]:
    from autodub.gpu import ffmpeg_threads

    return ["-threads", str(ffmpeg_threads())]


def run_ffmpeg(
    args: list[str],
    *,
    check: bool = True,
    attempts: int = 3,
    backoff_s: float = 0.25,
) -> subprocess.CompletedProcess[str]:
    require_ffmpeg()
    threaded = list(args)
    if "-threads" not in threaded:
        threaded = [*ffmpeg_thread_args(), *threaded]
    cmd = ["ffmpeg", "-hide_banner", "-y", *threaded]
    logger.debug("ffmpeg %s", " ".join(args))

    def _once() -> subprocess.CompletedProcess[str]:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if check and result.returncode != 0:
            raise FFmpegError(result.stderr.strip() or f"ffmpeg failed: {' '.join(cmd)}")
        return result

    from autodub.retry import retry_call

    return retry_call(_once, attempts=attempts, backoff_s=backoff_s, retry_on=(FFmpegError, OSError), label="ffmpeg")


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

    def _once() -> float:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise FFmpegError(result.stderr.strip() or f"ffprobe failed for {path}")
        data = json.loads(result.stdout or "{}")
        return float((data.get("format") or {}).get("duration") or 0.0)

    from autodub.retry import retry_call

    return retry_call(_once, attempts=3, backoff_s=0.2, retry_on=(FFmpegError, OSError, json.JSONDecodeError), label="ffprobe")


def cuda_hwaccel_args() -> list[str]:
    """NVDEC decode flags when the local FFmpeg build can use CUDA."""
    from autodub.lipsync.encode import nvdec_available

    if nvdec_available():
        return ["-hwaccel", "cuda"]
    return []


def extract_audio(video: Path, wav_out: Path, sample_rate: int = 44100) -> Path:
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    tail = [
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
    hwaccel = cuda_hwaccel_args()
    try:
        run_ffmpeg([*hwaccel, *tail] if hwaccel else tail)
    except FFmpegError:
        if not hwaccel:
            raise
        logger.warning("NVDEC extract failed; retrying audio extract on CPU")
        run_ffmpeg(tail)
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


def encode_audio(src: Path, dst: Path, *, bitrate: str = "256k") -> Path:
    """Encode a mixed WAV stem to high-quality AAC in an `.m4a` container."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-vn",
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            str(dst),
        ]
    )
    return dst


def mux_video(video: Path, audio: Path, output: Path, subtitle: Path | None = None) -> Path:
    """Mux dubbed audio with the original video stream (copy, no re-encode)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    audio_codec = "aac" if suffix in {".mp4", ".m4v", ".mov"} else "aac"
    args = [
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
    ]
    if subtitle and Path(subtitle).exists():
        args.extend(["-i", str(subtitle), "-map", "2:0", "-c:s", subtitle_codec_for_container(output)])
    args.append(str(output))
    try:
        run_ffmpeg(args)
    except FFmpegError:
        logger.warning("Stream-copy mux failed; re-encoding video")
        _mux_video_reencode(video, audio, output, subtitle=subtitle, audio_codec=audio_codec)
    return output


def _mux_video_reencode(
    video: Path,
    audio: Path,
    output: Path,
    *,
    subtitle: Path | None,
    audio_codec: str,
) -> None:
    from autodub.lipsync.encode import video_encoder

    encoder = video_encoder()
    args = [
        "-i",
        str(video),
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        audio_codec,
        "-b:a",
        "192k",
        "-shortest",
    ]
    if encoder == "h264_nvenc":
        args.extend(["-preset", "p4", "-cq", "19"])
    else:
        args.extend(["-preset", "veryfast", "-crf", "18"])
    if subtitle and Path(subtitle).exists():
        args.extend(["-i", str(subtitle), "-map", "2:0", "-c:s", subtitle_codec_for_container(output)])
    args.append(str(output))
    try:
        run_ffmpeg(args)
    except FFmpegError:
        if encoder == "libx264":
            raise
        logger.warning("NVENC mux failed; retrying with libx264")
        args = [a if a != encoder else "libx264" for a in args]
        if "-preset" in args:
            preset_at = args.index("-preset")
            args[preset_at + 1] = "veryfast"
        if "-cq" in args:
            cq_at = args.index("-cq")
            args[cq_at] = "-crf"
        run_ffmpeg(args)


def subtitle_codec_for_container(path: Path | str) -> str:
    """MP4 needs mov_text; Matroska/WebM reject that codec and want SubRip."""
    suffix = Path(path).suffix.lower()
    if suffix in {".mkv", ".webm", ".mka"}:
        return "srt"
    return "mov_text"


def mux_soft_subtitles(video: Path, subtitle: Path, output: Path) -> Path:
    """Attach a soft subtitle track while stream-copying video and audio."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".subs" + (output.suffix or ".mp4"))
    codec = subtitle_codec_for_container(output if Path(output).suffix else video)
    run_ffmpeg(
        [
            "-i",
            str(video),
            "-i",
            str(subtitle),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-map",
            "1:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-c:s",
            codec,
            str(tmp),
        ]
    )
    tmp.replace(output)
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
