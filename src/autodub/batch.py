"""Season batch processor: stage-major execution with per-episode checkpoints."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from autodub.config import Settings
from autodub.cost import estimate_cost_usd, stop_runpod_pod
from autodub.pipeline import TOTAL_STAGES, DubPipeline, ProgressCb

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4v"}


def _episode_should_chunk(video: Path, settings: Settings, mode: str) -> bool:
    if mode in {"off", "false", "0", "no"}:
        return False
    if mode in {"on", "true", "1", "yes"}:
        return True
    try:
        from autodub.audio.ffmpeg import probe_duration

        return float(probe_duration(video)) >= float(settings.auto_chunk_after_s)
    except Exception:
        return False


def list_videos(input_dir: Path) -> list[Path]:
    files = [
        p
        for p in sorted(Path(input_dir).iterdir())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    return files


def ensure_model_cache(settings: Settings) -> Path:
    """Keep weights on the shared models volume so a season downloads once."""
    root = Path(settings.models_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("hf", "torch", "indextts2", "demucs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    marker = root / ".autodub_cache_ready"
    if not marker.exists():
        marker.write_text("cached\n", encoding="utf-8")
    return root


def run_batch(
    input_dir: Path,
    output_dir: Path,
    settings: Settings,
    *,
    resume: bool = True,
    progress: ProgressCb | None = None,
    auto_stop_pod: bool | None = None,
) -> dict:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = list_videos(input_dir)
    if not videos:
        raise FileNotFoundError(f"No videos found in {input_dir}")

    cache_root = ensure_model_cache(settings)
    voice_bank = output_dir / "voice_bank"
    pipeline = DubPipeline(settings, progress=progress)
    results = []
    episode_times: dict[str, float] = {v.name: 0.0 for v in videos}
    chunk_mode = str(getattr(settings, "chunks", "auto") or "auto").strip().lower()
    chunked_videos = []
    plain_videos = []
    for video in videos:
        if _episode_should_chunk(video, settings, chunk_mode):
            chunked_videos.append(video)
        else:
            plain_videos.append(video)
    videos = plain_videos
    batch_started = time.perf_counter()

    # Stage-major: finish a GPU stage for the whole season, then unload, then continue.
    # Weights stay on disk under models_dir across episodes.
    for stage in range(1, TOTAL_STAGES + 1):
        for video in videos:
            ep_out = output_dir / video.stem
            work = ep_out / f".work_{video.stem}"
            logger.info("Batch stage %s — %s (models=%s)", stage, video.name, cache_root)
            started = time.perf_counter()
            pipeline.run(
                video,
                ep_out,
                work_dir=work,
                resume=True if stage > 1 else resume,
                voice_bank_dir=voice_bank,
                stop_after=stage,
            )
            episode_times[video.name] += time.perf_counter() - started

    from autodub.chunks import run_chunked_episode

    chunk_errors: dict[str, str] = {}
    for video in chunked_videos:
        ep_out = output_dir / video.stem
        started = time.perf_counter()
        try:
            run_chunked_episode(
                video,
                ep_out,
                settings,
                chunk_seconds=float(settings.chunk_seconds),
                workers=settings.chunk_workers,
                resume=resume,
                voice_bank_dir=voice_bank,
            )
        except Exception as exc:
            logger.exception("Chunked dub failed for %s", video.name)
            chunk_errors[video.name] = str(exc)
        episode_times[video.name] = time.perf_counter() - started

    hourly = float(settings.gpu_hourly_usd)
    for video in list(plain_videos) + list(chunked_videos):
        ep_out = output_dir / video.stem
        report = ep_out / f"{video.stem}.sync_report.json"
        failed = video.name in chunk_errors
        dubbed = None if failed else next(ep_out.glob(f"{video.stem}.dubbed.*"), None)
        elapsed = episode_times[video.name]
        row = {
            "episode": video.name,
            "output_dir": str(ep_out),
            "video": str(dubbed) if dubbed else "",
            "sync_report": str(report) if report.exists() and not failed else "",
            "elapsed_s": round(elapsed, 3),
            "estimated_cost_usd": round(estimate_cost_usd(elapsed, hourly), 4),
            "failed": failed,
        }
        if failed:
            row["error"] = chunk_errors[video.name]
        results.append(row)

    elapsed_s = time.perf_counter() - batch_started
    summary = {
        "episodes": len(plain_videos) + len(chunked_videos),
        "output_dir": str(output_dir),
        "models_dir": str(cache_root),
        "elapsed_s": round(elapsed_s, 3),
        "gpu_hourly_usd": hourly,
        "estimated_cost_usd": round(estimate_cost_usd(elapsed_s, hourly), 4),
        "failed": sum(1 for row in results if row.get("failed")),
        "results": results,
    }
    should_stop = settings.auto_stop_pod if auto_stop_pod is None else auto_stop_pod
    if should_stop:
        summary["auto_stop"] = stop_runpod_pod()
    (output_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
