"""Stage 7 — selective face-gated lip-sync driven by the clean Layer 1 vocal stem."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from autodub.audio.ffmpeg import cuda_hwaccel_args, run_ffmpeg
from autodub.config import Settings
from autodub.device import resolve_device
from autodub.gpu import auto_lipsync_batch_size, clamp_worker_count, log_worker_plan, plan_lipsync_workers, resolve_worker_count
from autodub.lipsync.base import LipSyncJob
from autodub.lipsync.encode import encode_video, mux_audio, stitch_windows, video_encoder
from autodub.lipsync.faces import analyze_window_faces, analyze_windows_parallel, av_sync_correlation, vocal_envelope_for_window
from autodub.lipsync.factory import build_lipsync
from autodub.lipsync.parallel import sync_windows_parallel
from autodub.lipsync.timing import probe_video_timing, window_frame_range
from autodub.models import LAYER_FOREGROUND
from autodub.retry import retry_call, retry_settings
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
    outputs = dict(assembled)
    if settings.audio_only:
        requested = settings.lipsync or "none"
        logger.info("Lip-sync skipped because audio-only mode is active")
        if requested != "none":
            logger.info(
                "Requested lipsync=%s was ignored because audio-only mode is active",
                requested,
            )
        outputs.pop("video", None)
        report = {
            "lipsync": "none",
            "skipped": True,
            "reason": "audio-only mode is active",
            "audio_only": True,
            "requested_lipsync": requested,
            "windows": [],
        }
        report_path = stage_dir / "lipsync_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        outputs["lipsync"] = "none"
        outputs["lipsync_report"] = str(report_path)
        outputs["audio_only"] = "true"
        return outputs

    source_video = Path(assembled.get("video") or next(output_dir.glob(f"{video.stem}.dubbed.*")))
    mixed_wav = Path(assembled.get("mixed_wav") or (output_dir / f"{video.stem}.dubbed.wav"))
    fg_stem = work_dir / "stage6" / "dubbed_fg_vocals.wav"
    if not fg_stem.exists():
        fg_stem = Path(assembled.get("dubbed_fg_vocals") or fg_stem)

    if settings.lipsync == "none":
        dubbed_srt = Path(assembled.get("dubbed_srt") or "")
        source_video = Path(assembled.get("video") or source_video)
        if dubbed_srt.exists() and source_video.exists():
            try:
                from autodub.audio.ffmpeg import mux_soft_subtitles

                mux_soft_subtitles(source_video, dubbed_srt, source_video)
                outputs["video"] = str(source_video)
                outputs["video_codec"] = "copy"
                outputs["subtitles_muxed"] = "soft"
            except Exception as exc:  # noqa: BLE001 — keep the copy-muxed dubbed video
                logger.warning("Soft subtitle mux skipped (%s); keeping stream-copied dubbed video", exc)
        report = {
            "lipsync": "none",
            "skipped": True,
            "reason": "lip-sync disabled",
            "video_codec": "copy",
            "windows": [],
        }
        (stage_dir / "lipsync_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        outputs["lipsync"] = "none"
        outputs["lipsync_report"] = str(stage_dir / "lipsync_report.json")
        outputs.setdefault("video_codec", "copy")
        return outputs

    backend = build_lipsync(settings)
    if backend is None:
        outputs["lipsync"] = "none"
        return outputs

    device = resolve_device(settings.device)
    lipsync_backend = "stub" if settings.backend == "stub" else backend.name
    lip_plan = plan_lipsync_workers(
        backend=lipsync_backend,
        device=device,
        chunk_workers=settings.chunk_workers,
        gpu_spec=getattr(settings, "gpus", "auto"),
    )
    log_worker_plan(lip_plan, stage="Stage 7 lip-sync")
    workers = resolve_worker_count(settings.lipsync_workers, lip_plan.clamped)
    if str(settings.lipsync_workers).strip().lower() in {"", "auto"}:
        workers = clamp_worker_count(workers)
    batch_size = auto_lipsync_batch_size(settings.lipsync_batch_size, device=device)
    attempts, backoff = retry_settings(settings)
    logger.info("Stage 7 lip-sync workers=%s batch=%s (requested workers %s)", workers, batch_size, settings.lipsync_workers)

    timing = probe_video_timing(source_video)
    fps = float(timing["fps"])
    total_frames = int(timing["nb_frames"] or 0)
    duration = float(timing["duration"] or 0.0)
    report_sync = load_sync_report(work_dir)
    windows = _foreground_windows(report_sync)
    encoder = video_encoder()
    processed: list[dict] = []
    stub_mode = settings.backend == "stub" or backend.name == "stub"
    original_vocals = work_dir / "stage1" / "vocals.wav"
    vocals_for_gate: Path | None = original_vocals if original_vocals.exists() else None
    if vocals_for_gate is None and not stub_mode:
        logger.warning("Original vocals %s not found; AV-sync lip-sync guard disabled", original_vocals)

    gated: list[dict] = []
    jobs: list[LipSyncJob] = []
    locked_windows: list[tuple[float, float, int, int]] = []
    for window in windows:
        start = float(window["placed_start"])
        end = float(window["placed_end"])
        start_f, end_f = window_frame_range(start, end, fps, total_frames or None)
        locked_windows.append((start_f / fps, end_f / fps, start_f, end_f))
    gate_workers = _face_gate_workers(settings)
    gated_faces: list[tuple] = []
    if not stub_mode and locked_windows:
        logger.info(
            "Stage 7 face-gating %s windows at %.1f fps, max_width=%s, workers=%s",
            len(locked_windows),
            settings.face_gate_fps,
            settings.face_gate_max_width,
            gate_workers,
        )
        gated_faces = analyze_windows_parallel(
            source_video,
            [(ls, le) for ls, le, _sf, _ef in locked_windows],
            fps,
            min_face_px=settings.min_face_px,
            vocals_wav=vocals_for_gate,
            min_av_sync=settings.min_av_sync,
            sample_fps=settings.face_gate_fps,
            max_width=settings.face_gate_max_width,
            workers=gate_workers,
        )
    try:
        for i, window in enumerate(windows):
            locked_start, locked_end, start_f, end_f = locked_windows[i]
            face_box = None
            skip_reason = ""
            gate = ""
            if stub_mode:
                face_box = (0, 0, 160, 160)
            else:
                speaking, tracks = gated_faces[i] if i < len(gated_faces) else (None, [])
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
            try:
                retry_call(
                    lambda sv=source_video, cv=clip_video, ls=locked_start, le=locked_end, f=fps: _cut_window(sv, cv, ls, le, f),
                    attempts=attempts,
                    backoff_s=backoff,
                    label=f"cut window {i}",
                )
                retry_call(
                    lambda stem=fg_stem, ca=clip_audio, ls=locked_start, le=locked_end: _slice_clean_stem(stem, ca, ls, le),
                    attempts=attempts,
                    backoff_s=backoff,
                    label=f"slice stem {i}",
                )
            except Exception as exc:  # noqa: BLE001 — isolate a single window
                logger.warning("Window %s media cut failed (%s); keeping original frames", window.get("segment_id"), exc)
                skip_reason = f"window_cut_failed: {exc}"
                window["gate"] = "lipsync_failed"
            item = {
                **window,
                "index": i,
                "start_frame": start_f,
                "end_frame": end_f,
                "locked_start": locked_start,
                "locked_end": locked_end,
                "fps": fps,
                "face_box": list(face_box) if face_box else None,
                "clip_video": clip_video,
                "clip_audio": clip_audio,
                "synced_path": synced,
                "skip_reason": skip_reason,
            }
            gated.append(item)
            if not skip_reason:
                jobs.append(
                    LipSyncJob(
                        video_path=clip_video,
                        audio_path=clip_audio,
                        output_path=synced,
                        start=locked_start,
                        end=locked_end,
                        fps=fps,
                        face_box=face_box,
                        half=settings.lipsync_half,
                        batch_size=batch_size,
                    )
                )

        job_results: list[Path | Exception] = []
        if jobs:
            try:
                if workers > 1 and len(jobs) > 1 and settings.backend != "stub":
                    job_results = sync_windows_parallel(jobs, settings, workers=workers)
                else:
                    job_results = retry_call(
                        lambda: backend.sync_windows(jobs),
                        attempts=attempts,
                        backoff_s=backoff,
                        label="lipsync windows",
                    )
            except Exception as exc:  # noqa: BLE001 — never crash Stage 7 on a backend failure
                logger.warning("Batched lip-sync failed (%s); marking gated windows as skipped", exc)
                job_results = [exc for _ in jobs]

        job_iter = iter(job_results)
        stitch_plan: list[tuple[float, float, Path | None]] = []
        for item in gated:
            locked_start = float(item["locked_start"])
            locked_end = float(item["locked_end"])
            skip_reason = item.get("skip_reason") or ""
            if skip_reason:
                processed.append(
                    {
                        **_public_window(item),
                        "status": "skipped",
                        "reason": skip_reason,
                        "audio_stem": str(fg_stem),
                    }
                )
                stitch_plan.append((locked_start, locked_end, None))
                continue
            result = next(job_iter, RuntimeError("missing lip-sync result"))
            if isinstance(result, Exception) or not Path(item["synced_path"]).exists():
                reason = f"lipsync_failed: {result}"
                logger.warning("Lip-sync window %s failed: %s", item.get("segment_id"), reason)
                processed.append(
                    {
                        **_public_window(item),
                        "status": "skipped",
                        "gate": "lipsync_failed",
                        "reason": reason,
                        "audio_stem": str(fg_stem),
                    }
                )
                stitch_plan.append((locked_start, locked_end, None))
                continue
            blended = stage_dir / f"win_{int(item['index']):04d}_blend.mp4"
            locked = stage_dir / f"win_{int(item['index']):04d}_locked.mp4"
            try:
                _lock_fps(Path(item["synced_path"]), locked, fps)
            except Exception as exc:  # noqa: BLE001
                reason = f"lipsync_failed: {exc}"
                processed.append(
                    {
                        **_public_window(item),
                        "status": "skipped",
                        "gate": "lipsync_failed",
                        "reason": reason,
                        "audio_stem": str(fg_stem),
                    }
                )
                stitch_plan.append((locked_start, locked_end, None))
                continue
            _blend_window_edges(
                Path(item["clip_video"]),
                locked,
                blended,
                fps=fps,
                blend_frames=settings.lipsync_blend_frames,
                face_box=tuple(item["face_box"]) if item.get("face_box") else None,
            )
            processed.append(
                {
                    **_public_window(item),
                    "status": "synced",
                    "audio_stem": str(item["clip_audio"]),
                    "drive": "dubbed_fg_vocals",
                    "half": settings.lipsync_half,
                    "batch_size": batch_size,
                    "blend_frames": settings.lipsync_blend_frames,
                }
            )
            stitch_plan.append((locked_start, locked_end, blended if blended.exists() else Path(item["synced_path"])))

        lipsynced = output_dir / f"{video.stem}.dubbed{source_video.suffix or '.mp4'}"
        concat_tmp = stage_dir / "concat_video.mp4"
        if stitch_plan:
            stitch_windows(source_video, stitch_plan, concat_tmp, duration=duration, fps=fps)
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
        "batch_size": batch_size,
        "lipsync_workers": workers,
        "min_face_px": settings.min_face_px,
        "min_av_sync": settings.min_av_sync,
        "face_gate_fps": settings.face_gate_fps,
        "face_gate_max_width": settings.face_gate_max_width,
        "face_gate_workers": _face_gate_workers(settings),
        "av_sync_vocals": str(vocals_for_gate) if vocals_for_gate else None,
        "batched": True,
        "summary": {
            "windows": len(processed),
            "synced": sum(1 for w in processed if w.get("status") == "synced"),
            "skipped": sum(1 for w in processed if w.get("status") == "skipped"),
            "skipped_av_sync": sum(1 for w in processed if w.get("gate") == "av_sync"),
            "skipped_silent_face": sum(1 for w in processed if w.get("gate") == "silent_face"),
            "skipped_no_clear_face": sum(1 for w in processed if w.get("gate") == "no_clear_face"),
            "skipped_lipsync_failed": sum(1 for w in processed if w.get("gate") == "lipsync_failed"),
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


def _face_gate_workers(settings: Settings) -> int:
    requested = (settings.face_gate_workers or "auto").strip().lower()
    if requested != "auto":
        return max(1, int(requested))
    cpu = os_cpu_count()
    return max(1, min(8, cpu))


def os_cpu_count() -> int:
    import os

    return max(1, int(os.cpu_count() or 1))


def _public_window(item: dict) -> dict:
    skip = {"clip_video", "clip_audio", "synced_path", "skip_reason", "index"}
    return {k: v for k, v in item.items() if k not in skip}


def _foreground_windows(report: dict) -> list[dict]:
    windows = []
    for item in report.get("segments") or []:
        layer = item.get("layer") or item.get("role") or LAYER_FOREGROUND
        if layer != LAYER_FOREGROUND:
            continue
        windows.append(item)
    windows.sort(key=lambda w: float(w.get("placed_start") or 0.0))
    return windows


def _cut_window(src: Path, dst: Path, start: float, end: float, fps: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.04, end - start)
    tail = [
        "-ss",
        f"{start:.6f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.6f}",
        "-r",
        f"{fps:.6f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dst),
    ]
    hwaccel = cuda_hwaccel_args()
    try:
        run_ffmpeg([*hwaccel, *tail] if hwaccel else tail)
    except Exception:
        if not hwaccel:
            raise
        run_ffmpeg(tail)
    return dst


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
    encoder = video_encoder()
    encode_args = [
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
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dst),
    ]
    encode = subprocess.run(encode_args, input=raw_out, capture_output=True)
    if encode.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        if encoder != "libx264":
            encode_args[encode_args.index(encoder)] = "libx264"
            encode = subprocess.run(encode_args, input=raw_out, capture_output=True)
        if encode.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
            shutil.copy2(synced, dst)
    return dst


def _lock_fps(src: Path, dst: Path, fps: float) -> Path:
    encode_video(src, dst, fps=fps)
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
