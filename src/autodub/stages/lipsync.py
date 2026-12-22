"""Stage 7 — selective face-gated lip-sync driven by the clean Layer 1 vocal stem."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from autodub.audio.ffmpeg import run_ffmpeg
from autodub.config import Settings
from autodub.lipsync.encode import concat_segments, cut_copy, mux_audio, video_encoder
from autodub.lipsync.faces import analyze_window_faces, av_sync_correlation, vocal_envelope_for_window
from autodub.lipsync.factory import build_lipsync
from autodub.lipsync.timing import probe_video_timing, window_frame_range
from autodub.models import LAYER_FOREGROUND
from autodub.stages.synthesize import load_sync_report

logger = logging.getLogger(__name__)


def run_lipsync(
    video: Path,
    work_dir: Path,
    output_dir: Path,
    settings: Settings,
    assembled: dict[str, str] | None = None,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = work_dir / "stage7"
    stage_dir.mkdir(parents=True, exist_ok=True)
    assembled = assembled or {}
    source_video = Path(assembled.get("video") or next(output_dir.glob(f"{video.stem}.dubbed.*")))
    mixed_wav = Path(assembled.get("mixed_wav") or (output_dir / f"{video.stem}.dubbed.wav"))
    fg_stem = work_dir / "stage6" / "dubbed_fg_vocals.wav"
    if not fg_stem.exists():
        fg_stem = Path(assembled.get("dubbed_fg_vocals") or fg_stem)

    outputs = dict(assembled)
    if settings.lipsync == "none":
        report = {
            "lipsync": "none",
            "skipped": True,
            "reason": "lip-sync disabled",
            "windows": [],
        }
        (stage_dir / "lipsync_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        outputs["lipsync"] = "none"
        outputs["lipsync_report"] = str(stage_dir / "lipsync_report.json")
        return outputs

    backend = build_lipsync(settings)
    if backend is None:
        outputs["lipsync"] = "none"
        return outputs

    timing = probe_video_timing(source_video)
    fps = float(timing["fps"])
    total_frames = int(timing["nb_frames"] or 0)
    duration = float(timing["duration"] or 0.0)
    report_sync = load_sync_report(work_dir)
    windows = _foreground_windows(report_sync)
    encoder = video_encoder()
    processed: list[dict] = []
    parts: list[Path] = []
    cursor = 0.0
    stub_mode = settings.backend == "stub" or backend.name == "stub"
    # Original (source-language) vocal stem from stage 1, used for the AV-sync guard.
    original_vocals = work_dir / "stage1" / "vocals.wav"
    vocals_for_gate: Path | None = original_vocals if original_vocals.exists() else None
    if vocals_for_gate is None and not stub_mode:
        logger.warning("Original vocals %s not found; AV-sync lip-sync guard disabled", original_vocals)

    try:
        for i, window in enumerate(windows):
            start = float(window["placed_start"])
            end = float(window["placed_end"])
            if start > cursor + 0.02:
                gap = stage_dir / f"gap_{i:04d}.mp4"
                cut_copy(source_video, gap, cursor, start)
                parts.append(gap)
            start_f, end_f = window_frame_range(start, end, fps, total_frames or None)
            locked_start = start_f / fps
            locked_end = end_f / fps
            face_box = None
            skip_reason = ""
            if stub_mode:
                face_box = (0, 0, 160, 160)
            else:
                speaking, tracks = analyze_window_faces(
                    source_video,
                    locked_start,
                    locked_end,
                    fps,
                    min_face_px=settings.min_face_px,
                    vocals_wav=vocals_for_gate,
                    min_av_sync=settings.min_av_sync,
                )
                if speaking is None:
                    skip_reason, gate = _classify_skip(tracks, settings, vocals_for_gate, locked_start, locked_end)
                    window["gate"] = gate
                else:
                    face_box = speaking.as_tuple()
                    window["face_count"] = len(tracks)
                    window["speaker_track"] = speaking.track_id
                    window["mouth_motion"] = speaking.mouth_motion
                    window["gate"] = "synced"
                    if vocals_for_gate is not None:
                        track = next((t for t in tracks if t.track_id == speaking.track_id), None)
                        if track is not None:
                            env = vocal_envelope_for_window(
                                vocals_for_gate, locked_start, locked_end, len(track.mouth_series)
                            )
                            if env:
                                window["av_sync"] = round(av_sync_correlation(track.mouth_series, env), 4)

            clip_video = stage_dir / f"win_{i:04d}_src.mp4"
            clip_audio = stage_dir / f"win_{i:04d}_fg.wav"
            synced = stage_dir / f"win_{i:04d}_synced.mp4"
            cut_copy(source_video, clip_video, locked_start, locked_end)
            _slice_clean_stem(fg_stem, clip_audio, locked_start, locked_end)

            if skip_reason:
                parts.append(clip_video)
                processed.append(
                    {
                        **window,
                        "start_frame": start_f,
                        "end_frame": end_f,
                        "fps": fps,
                        "status": "skipped",
                        "reason": skip_reason,
                        "audio_stem": str(fg_stem),
                    }
                )
            else:
                backend.sync_window(
                    clip_video,
                    clip_audio,
                    synced,
                    start=locked_start,
                    end=locked_end,
                    fps=fps,
                    face_box=face_box,
                    half=settings.lipsync_half,
                    batch_size=settings.lipsync_batch_size,
                )
                blended = stage_dir / f"win_{i:04d}_blend.mp4"
                locked = stage_dir / f"win_{i:04d}_locked.mp4"
                _lock_fps(synced if synced.exists() else clip_video, locked, fps)
                _blend_window_edges(
                    clip_video,
                    locked,
                    blended,
                    fps=fps,
                    blend_frames=settings.lipsync_blend_frames,
                    face_box=face_box,
                )
                parts.append(blended)
                processed.append(
                    {
                        **window,
                        "start_frame": start_f,
                        "end_frame": end_f,
                        "locked_start": locked_start,
                        "locked_end": locked_end,
                        "fps": fps,
                        "face_box": list(face_box) if face_box else None,
                        "status": "synced",
                        "audio_stem": str(clip_audio),
                        "drive": "dubbed_fg_vocals",
                        "half": settings.lipsync_half,
                        "batch_size": settings.lipsync_batch_size,
                        "blend_frames": settings.lipsync_blend_frames,
                    }
                )
            cursor = locked_end

        if duration and cursor < duration - 0.02:
            tail = stage_dir / "gap_tail.mp4"
            cut_copy(source_video, tail, cursor, duration)
            parts.append(tail)

        lipsynced = output_dir / f"{video.stem}.dubbed{source_video.suffix or '.mp4'}"
        if parts:
            concat_tmp = stage_dir / "concat_video.mp4"
            concat_segments(parts, concat_tmp, audio=None, fps=fps)
            mux_audio(concat_tmp, mixed_wav, lipsynced)
        else:
            shutil.copy2(source_video, lipsynced)
    finally:
        backend.unload()

    report = {
        "lipsync": backend.name,
        "fps": fps,
        "fps_rational": timing.get("fps_rational"),
        "encoder": encoder,
        "half": settings.lipsync_half,
        "batch_size": settings.lipsync_batch_size,
        "min_face_px": settings.min_face_px,
        "min_av_sync": settings.min_av_sync,
        "av_sync_vocals": str(vocals_for_gate) if vocals_for_gate else None,
        "summary": {
            "windows": len(processed),
            "synced": sum(1 for w in processed if w.get("status") == "synced"),
            "skipped": sum(1 for w in processed if w.get("status") == "skipped"),
            "skipped_av_sync": sum(1 for w in processed if w.get("gate") == "av_sync"),
            "skipped_silent_face": sum(1 for w in processed if w.get("gate") == "silent_face"),
            "skipped_no_clear_face": sum(1 for w in processed if w.get("gate") == "no_clear_face"),
        },
        "drive_stem": str(fg_stem),
        "windows": processed,
    }
    report_path = stage_dir / "lipsync_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_report = output_dir / f"{video.stem}.lipsync_report.json"
    shutil.copy2(report_path, out_report)
    outputs["video"] = str(lipsynced)
    outputs["lipsync"] = backend.name
    outputs["lipsync_report"] = str(out_report)
    return outputs


def _foreground_windows(report: dict) -> list[dict]:
    windows = []
    for item in report.get("segments") or []:
        layer = item.get("layer") or item.get("role") or LAYER_FOREGROUND
        if layer != LAYER_FOREGROUND:
            continue
        windows.append(item)
    windows.sort(key=lambda w: float(w.get("placed_start") or 0.0))
    return windows


def _slice_clean_stem(stem: Path, dst: Path, start: float, end: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-ss",
            f"{start:.6f}",
            "-i",
            str(stem),
            "-t",
            f"{max(0.04, end - start):.6f}",
            "-acodec",
            "pcm_s16le",
            str(dst),
        ]
    )
    return dst


def _blend_window_edges(
    original: Path,
    synced: Path,
    dst: Path,
    *,
    fps: float,
    blend_frames: int,
    face_box: tuple[int, int, int, int] | None,
) -> Path:
    """Ease lip-synced frames in and out so segment boundaries do not pop."""
    import json
    import subprocess

    import numpy as np

    from autodub.lipsync.timing import blend_weights

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(synced),
        ],
        capture_output=True,
        text=True,
    )
    info = ((json.loads(probe.stdout or "{}").get("streams") or [{}])[0])
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    if width <= 0 or height <= 0:
        shutil.copy2(synced, dst)
        return dst

    def _read_frames(path: Path) -> list[np.ndarray]:
        raw = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
        )
        buf = np.frombuffer(raw.stdout, dtype=np.uint8)
        frame_size = width * height * 3
        if frame_size <= 0 or buf.size < frame_size:
            return []
        n = buf.size // frame_size
        return [buf[i * frame_size : (i + 1) * frame_size].reshape((height, width, 3)) for i in range(n)]

    frames_s = _read_frames(synced)
    frames_o = _read_frames(original)
    if not frames_s:
        shutil.copy2(synced, dst)
        return dst
    if len(frames_o) < len(frames_s):
        frames_o = frames_o + [frames_s[i] for i in range(len(frames_o), len(frames_s))]
    weights = blend_weights(len(frames_s), blend_frames)
    blended_frames = []
    for frame_o, frame_s, weight in zip(frames_o, frames_s, weights):
        if face_box and weight < 0.999:
            x, y, w, h = face_box
            mixed = frame_o.copy()
            x2, y2 = min(width, x + w), min(height, y + h)
            x, y = max(0, x), max(0, y)
            roi_s = frame_s[y:y2, x:x2].astype(np.float32)
            roi_o = frame_o[y:y2, x:x2].astype(np.float32)
            mixed[y:y2, x:x2] = (roi_s * weight + roi_o * (1.0 - weight)).astype(np.uint8)
            blended_frames.append(mixed)
        else:
            blended_frames.append(
                (frame_s.astype(np.float32) * weight + frame_o.astype(np.float32) * (1.0 - weight)).astype(np.uint8)
            )
    raw_out = b"".join(frame.tobytes() for frame in blended_frames)
    encode = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ],
        input=raw_out,
        capture_output=True,
    )
    if encode.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        shutil.copy2(synced, dst)
    return dst


def _lock_fps(src: Path, dst: Path, fps: float) -> Path:
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-r",
            f"{fps:.6f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ]
    )
    return dst


def _classify_skip(
    tracks: list,
    settings: Settings,
    vocals_wav: Path | None,
    start: float,
    end: float,
) -> tuple[str, str]:
    """Explain why the face gate skipped a window (for the lip-sync report)."""
    from autodub.lipsync.faces import is_clear_frontal_face, mouth_motion_variance

    clear = []
    for track in tracks:
        box = track.median_box
        if box is not None and is_clear_frontal_face(box, min_face_px=settings.min_face_px):
            clear.append((mouth_motion_variance(track.mouth_series) or box.mouth_motion, track))
    if not clear:
        return "no clear near-frontal face", "no_clear_face"
    if max(m for m, _ in clear) < 1e-5:
        return "silent/closed-mouth face (no lip movement)", "silent_face"
    if vocals_wav is not None:
        return (
            "lips moving but out of sync with original voice (narration/voiceover/montage)",
            "av_sync",
        )
    return "no clear near-frontal speaking face", "no_clear_face"
