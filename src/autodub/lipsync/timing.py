"""Exact FPS and timestamp lock helpers for lip-sync."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path


def parse_fps(value: str | float | int | None, default: float = 25.0) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return float(value) if float(value) > 0 else default
    text = str(value).strip()
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            fps = float(Fraction(int(num), int(den)))
            return fps if fps > 0 else default
        except Exception:
            return default
    try:
        fps = float(text)
        return fps if fps > 0 else default
    except ValueError:
        return default


def probe_video_timing(path: Path | str) -> dict[str, float | str | int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    r_rate = stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "25/1"
    avg_rate = stream.get("avg_frame_rate") or r_rate
    fps = parse_fps(r_rate, default=parse_fps(avg_rate))
    duration = float(stream.get("duration") or (data.get("format") or {}).get("duration") or 0.0)
    nb_frames = int(stream.get("nb_frames") or 0)
    if nb_frames <= 0 and duration > 0 and fps > 0:
        nb_frames = int(round(duration * fps))
    return {
        "fps": fps,
        "fps_rational": str(r_rate),
        "avg_frame_rate": str(avg_rate),
        "duration": duration,
        "nb_frames": nb_frames,
    }


def time_to_frame(seconds: float, fps: float) -> int:
    return max(0, int(round(float(seconds) * float(fps))))


def frame_to_time(frame: int, fps: float) -> float:
    if fps <= 0:
        return 0.0
    return float(frame) / float(fps)


def window_frame_range(start: float, end: float, fps: float, total_frames: int | None = None) -> tuple[int, int]:
    start_f = time_to_frame(start, fps)
    end_f = max(start_f + 1, time_to_frame(end, fps))
    if total_frames:
        end_f = min(end_f, total_frames)
        start_f = min(start_f, max(0, total_frames - 1))
    return start_f, end_f


def blend_weights(n_frames: int, blend_frames: int) -> list[float]:
    """Raised-cosine mask so lip-synced frames ease in/out at window edges."""
    if n_frames <= 0:
        return []
    blend = max(0, min(int(blend_frames), n_frames // 2 or 1))
    weights = [1.0] * n_frames
    if blend <= 0:
        return weights
    for i in range(blend):
        w = 0.5 - 0.5 * __import__("math").cos(__import__("math").pi * (i + 1) / (blend + 1))
        weights[i] = w
        weights[n_frames - 1 - i] = w
    return weights
