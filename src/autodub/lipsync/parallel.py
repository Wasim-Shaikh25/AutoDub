"""VRAM-sized MuseTalk workers: each process loads the model once for its windows."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from autodub.config import Settings
from autodub.gpu import (
    clear_cuda_cache,
    gpu_assignments,
    is_cuda_oom,
    log_worker_plan,
    plan_lipsync_workers,
    step_down_workers,
    visible_gpus,
)
from autodub.lipsync.base import LipSyncBackend, LipSyncJob
from autodub.lipsync.factory import build_lipsync

logger = logging.getLogger(__name__)


def _job_to_dict(job: LipSyncJob) -> dict[str, Any]:
    return {
        "video_path": str(job.video_path),
        "audio_path": str(job.audio_path),
        "output_path": str(job.output_path),
        "start": job.start,
        "end": job.end,
        "fps": job.fps,
        "face_box": list(job.face_box) if job.face_box else None,
        "half": job.half,
        "batch_size": job.batch_size,
    }


def _job_from_dict(data: dict[str, Any]) -> LipSyncJob:
    box = data.get("face_box")
    face_box = tuple(int(v) for v in box) if box else None
    return LipSyncJob(
        video_path=Path(data["video_path"]),
        audio_path=Path(data["audio_path"]),
        output_path=Path(data["output_path"]),
        start=float(data["start"]),
        end=float(data["end"]),
        fps=float(data["fps"]),
        face_box=face_box,  # type: ignore[arg-type]
        half=bool(data.get("half", True)),
        batch_size=int(data.get("batch_size") or 16),
    )


def _serialize_result(item: Path | Exception) -> dict[str, Any]:
    if isinstance(item, Exception):
        return {"ok": False, "error": str(item), "oom": is_cuda_oom(item), "path": ""}
    return {"ok": True, "error": "", "oom": False, "path": str(item)}


def _deserialize_result(item: dict[str, Any]) -> Path | Exception:
    if item.get("ok") and item.get("path"):
        return Path(item["path"])
    return RuntimeError(item.get("error") or "lip-sync worker failed")


def _lipsync_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_index = payload.get("gpu_index")
    if gpu_index is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    settings = Settings.model_validate(payload["settings"])
    if gpu_index is not None:
        settings = settings.model_copy(update={"device": "cuda"})
    backend = build_lipsync(settings)
    if backend is None:
        return [{"ok": False, "error": "lip-sync disabled", "oom": False, "path": ""} for _ in payload["jobs"]]
    jobs = [_job_from_dict(row) for row in payload["jobs"]]
    try:
        results = backend.sync_windows(jobs)
        return [_serialize_result(item) for item in results]
    except Exception as exc:  # noqa: BLE001
        oom = is_cuda_oom(exc)
        if oom:
            clear_cuda_cache()
        return [{"ok": False, "error": str(exc), "oom": oom, "path": ""} for _ in jobs]
    finally:
        try:
            backend.unload()
        except Exception:
            pass
        clear_cuda_cache()


def sync_windows_parallel(
    jobs: list[LipSyncJob],
    settings: Settings,
    *,
    workers: int,
    backend: LipSyncBackend | None = None,
) -> list[Path | Exception]:
    if not jobs:
        return []
    workers = max(1, int(workers))
    if backend is not None or workers <= 1 or len(jobs) == 1:
        owned = backend or build_lipsync(settings)
        if owned is None:
            return [RuntimeError("lip-sync disabled") for _ in jobs]
        try:
            return owned.sync_windows(jobs)
        finally:
            if backend is None:
                owned.unload()

    current = min(workers, len(jobs))
    last_error = ""
    pending_idx = list(range(len(jobs)))
    collected: dict[int, Path | Exception] = {}
    gpus = visible_gpus(spec=getattr(settings, "gpus", "auto")) if (settings.device or "auto") != "cpu" else []
    plan = plan_lipsync_workers(
        gpus,
        backend="stub" if settings.backend == "stub" else (settings.lipsync or "musetalk"),
        device="cpu" if (settings.device or "auto") == "cpu" else "cuda",
        pending=len(jobs),
        gpu_spec=getattr(settings, "gpus", "auto"),
    )
    log_worker_plan(plan, stage="Stage 7 lip-sync pool")
    while pending_idx and current >= 1:
        try:
            batch = _run_lipsync_pool([jobs[i] for i in pending_idx], settings, current)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            logger.warning("Lip-sync pool of %s workers failed (%s)", current, exc)
            if current == 1:
                for i in pending_idx:
                    collected[i] = exc
                pending_idx = []
                break
            current = step_down_workers(current)
            logger.warning("Stepping lip-sync pool down to %s workers after pool failure", current)
            clear_cuda_cache()
            continue
        failed: list[int] = []
        oom = False
        for local_i, result in enumerate(batch):
            global_i = pending_idx[local_i]
            if isinstance(result, Exception):
                oom = oom or is_cuda_oom(result)
                last_error = str(result)
                failed.append(global_i)
            else:
                collected[global_i] = result
        if not failed:
            pending_idx = []
            break
        pending_idx = failed
        if current > 1 and (oom or failed):
            current = step_down_workers(current) if oom else 1
            logger.warning("Retrying %s lip-sync windows with %s workers", len(pending_idx), current)
            clear_cuda_cache()
            continue
        for i in pending_idx:
            collected[i] = RuntimeError(last_error or "lip-sync failed")
        pending_idx = []

    return [collected.get(i, RuntimeError("missing lip-sync result")) for i in range(len(jobs))]


def _run_lipsync_pool(jobs: list[LipSyncJob], settings: Settings, workers: int) -> list[Path | Exception]:
    gpus = visible_gpus(spec=getattr(settings, "gpus", "auto")) if (settings.device or "auto") != "cpu" else []
    plan = plan_lipsync_workers(
        gpus,
        backend="stub" if settings.backend == "stub" else (settings.lipsync or "musetalk"),
        device="cpu" if (settings.device or "auto") == "cpu" else "cuda",
        pending=len(jobs),
        gpu_spec=getattr(settings, "gpus", "auto"),
    )
    assignments = gpu_assignments(workers, gpus, per_gpu=plan.per_gpu or None)
    groups: list[list[tuple[int, LipSyncJob]]] = [[] for _ in range(workers)]
    for i, job in enumerate(jobs):
        groups[i % workers].append((i, job))
    payload_settings = settings.model_dump(mode="json")
    ctx = mp.get_context("spawn")
    ordered: list[Path | Exception | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {}
        for worker_i, group in enumerate(groups):
            if not group:
                continue
            gpu = assignments[worker_i % len(assignments)]
            fut = pool.submit(
                _lipsync_worker,
                {
                    "gpu_index": gpu,
                    "settings": payload_settings,
                    "jobs": [_job_to_dict(job) for _, job in group],
                },
            )
            futures[fut] = group
        for fut in as_completed(futures):
            group = futures[fut]
            rows = fut.result()
            for (orig_i, _job), row in zip(group, rows):
                ordered[orig_i] = _deserialize_result(row)
    return [item if item is not None else RuntimeError("missing lip-sync result") for item in ordered]
