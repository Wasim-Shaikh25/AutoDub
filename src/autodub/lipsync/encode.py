"""GPU/CPU video encode helpers with NVENC fallback and smart stream-copy stitching."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from functools import lru_cache

from autodub.audio.ffmpeg import FFmpegError, run_ffmpeg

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


def probe_keyframes(path: Path | str) -> list[float]:
    """Return keyframe timestamps in seconds."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_frames",
        "-show_entries",
        "frame=pts_time,pkt_pts_time,best_effort_timestamp_time",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return []
    data = json.loads(result.stdout or "{}")
    times: list[float] = []
    for frame in data.get("frames") or []:
        raw = frame.get("pts_time") or frame.get("pkt_pts_time") or frame.get("best_effort_timestamp_time")
        if raw is None:
            continue
        try:
            times.append(float(raw))
        except (TypeError, ValueError):
            continue
    times = sorted(set(round(t, 6) for t in times if t >= 0))
    return times


def snap_to_keyframe(timestamp: float, keyframes: list[float], *, direction: str = "before") -> float:
    if not keyframes:
        return max(0.0, float(timestamp))
    t = max(0.0, float(timestamp))
    if direction == "after":
        for kf in keyframes:
            if kf + 1e-4 >= t:
                return kf
        return keyframes[-1]
    chosen = keyframes[0]
    for kf in keyframes:
        if kf - 1e-4 <= t:
            chosen = kf
        else:
            break
    return chosen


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
    encode_video_cut(src, dst, start, end)
    return dst


def encode_video_cut(src: Path, dst: Path, start: float, end: float, *, fps: float | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.04, end - start)
    encoder = video_encoder()
    args = [
        "-ss",
        f"{start:.6f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.6f}",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-an",
    ]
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
            args = [a if a != encoder else "libx264" for a in args]
            if "-preset" in args:
                idx = args.index("-preset")
                args[idx + 1] = "veryfast"
            if "-cq" in args:
                cq = args.index("-cq")
                args[cq] = "-crf"
                args[cq + 1] = "18"
            run_ffmpeg(args)
        else:
            raise
    return dst


def concat_copy(parts: list[Path], dst: Path) -> Path:
    """Stream-copy concat. All parts must share codec parameters."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    listing = dst.parent / "concat_copy.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    run_ffmpeg(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(dst),
        ]
    )
    return dst


def concat_segments(parts: list[Path], dst: Path, audio: Path | None = None, fps: float | None = None) -> Path:
    """Prefer stream-copy concat; fall back to a fast re-encode if bitstreams differ."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not audio:
        try:
            concat_copy(parts, dst)
            if dst.exists() and dst.stat().st_size > 0:
                return dst
        except FFmpegError:
            logger.warning("Stream-copy concat failed; re-encoding stitched video")
    listing = dst.parent / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    encoder = video_encoder()
    args = ["-f", "concat", "-safe", "0", "-i", str(listing)]
    if audio:
        args.extend(["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    args.extend(["-c:v", encoder, "-pix_fmt", "yuv420p"])
    if encoder == "libx264":
        args.extend(["-preset", "veryfast", "-crf", "18"])
    else:
        args.extend(["-preset", "p4", "-cq", "19"])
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


def stitch_windows(
    source_video: Path,
    windows: list[tuple[float, float, Path | None]],
    dst: Path,
    *,
    duration: float,
    fps: float | None = None,
) -> Path:
    """Stitch original gaps (stream copy) with re-encoded lip-synced windows.

    `windows` items are `(start, end, synced_path_or_None)`. A None path means the
    original frames are kept for that range. Cuts snap to keyframes so concat
    copy stays A/V aligned.
    """
    source_video = Path(source_video)
    dst = Path(dst)
    work = dst.parent / "_stitch"
    work.mkdir(parents=True, exist_ok=True)
    keyframes = probe_keyframes(source_video)
    parts: list[Path] = []
    cursor = 0.0
    ordered = sorted(windows, key=lambda item: item[0])
    for i, (start, end, synced) in enumerate(ordered):
        start = max(cursor, float(start))
        end = max(start + 0.04, float(end))
        gap_end = snap_to_keyframe(start, keyframes, direction="before") if keyframes else start
        if gap_end < cursor:
            gap_end = cursor
        if gap_end > cursor + 0.02:
            gap = work / f"gap_{i:04d}.mp4"
            cut_copy(source_video, gap, cursor, gap_end)
            parts.append(gap)
        win_start = gap_end
        win_end = snap_to_keyframe(end, keyframes, direction="after") if keyframes else end
        if duration:
            win_end = min(win_end, duration)
        encoded = work / f"win_{i:04d}.mp4"
        if synced and Path(synced).exists():
            encode_video(Path(synced), encoded, fps=fps)
        else:
            encode_video_cut(source_video, encoded, win_start, win_end, fps=fps)
        parts.append(encoded)
        cursor = win_end
    if duration and cursor < duration - 0.02:
        tail = work / "gap_tail.mp4"
        cut_copy(source_video, tail, cursor, duration)
        parts.append(tail)
    if not parts:
        shutil.copy2(source_video, dst)
        return dst
    concat_segments(parts, dst, audio=None, fps=fps)
    return dst
