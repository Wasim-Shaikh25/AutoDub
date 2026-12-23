"""Spawn-based Stage 5 TTS worker pool with per-GPU model copies and OOM fallback."""

from __future__ import annotations

import atexit
import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from autodub.config import Settings
from autodub.gpu import clear_cuda_cache, gpu_assignments, is_cuda_oom, probe_gpus
from autodub.tts.base import TTSBackend
from autodub.tts.factory import build_tts

logger = logging.getLogger(__name__)

_WORKER_TTS: TTSBackend | None = None
_WORKER_SETTINGS: Settings | None = None


def settings_payload(settings: Settings) -> dict[str, Any]:
    return settings.model_dump(mode="json")


def _init_tts_worker(payload: dict[str, Any], gpu_index: int | None) -> None:
    global _WORKER_TTS, _WORKER_SETTINGS
    if gpu_index is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    _WORKER_SETTINGS = Settings.model_validate(payload)
    if gpu_index is not None:
        _WORKER_SETTINGS = _WORKER_SETTINGS.model_copy(update={"device": "cuda"})
    _WORKER_TTS = build_tts(_WORKER_SETTINGS)
    load = getattr(_WORKER_TTS, "_load", None)
    if callable(load):
        try:
            load()
        except Exception as exc:  # noqa: BLE001 — surface load errors on first job
            logger.warning("TTS worker failed to preload model: %s", exc)
    atexit.register(_shutdown_tts_worker)


def _shutdown_tts_worker() -> None:
    global _WORKER_TTS
    tts = _WORKER_TTS
    _WORKER_TTS = None
    if tts is not None:
        try:
            tts.unload()
        except Exception:
            pass
    clear_cuda_cache()


def _run_tts_job(job: dict[str, Any]) -> dict[str, Any]:
    tts = _WORKER_TTS
    if tts is None:
        return {"id": job.get("id"), "ok": False, "error": "TTS worker was not initialized", "oom": False}
    output = Path(job["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    speaker_ref = Path(job["speaker_ref"]) if job.get("speaker_ref") else None
    emotion_ref = Path(job["emotion_ref"]) if job.get("emotion_ref") else None
    try:
        tts.synthesize(
            job["text"],
            output,
            language=job["language"],
            speaker_ref=speaker_ref,
            exaggeration=float(job.get("exaggeration") or 0.5),
            cfg_weight=job.get("cfg_weight"),
            emotion=job.get("emotion") or "neutral",
            emotion_intensity=float(job.get("emotion_intensity") or 0.4),
            emotion_ref=emotion_ref,
            target_duration=job.get("target_duration"),
        )
        return {"id": job["id"], "ok": True, "path": str(output), "oom": False}
    except Exception as exc:  # noqa: BLE001
        oom = is_cuda_oom(exc)
        if oom:
            clear_cuda_cache()
        logger.warning("TTS worker failed on %s: %s", job.get("id"), exc)
        return {"id": job.get("id"), "ok": False, "error": str(exc), "oom": oom}


def synthesize_jobs_inprocess(jobs: list[dict[str, Any]], tts: TTSBackend) -> list[dict[str, Any]]:
    results = []
    for job in jobs:
        output = Path(job["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        speaker_ref = Path(job["speaker_ref"]) if job.get("speaker_ref") else None
        emotion_ref = Path(job["emotion_ref"]) if job.get("emotion_ref") else None
        tts.synthesize(
            job["text"],
            output,
            language=job["language"],
            speaker_ref=speaker_ref,
            exaggeration=float(job.get("exaggeration") or 0.5),
            cfg_weight=job.get("cfg_weight"),
            emotion=job.get("emotion") or "neutral",
            emotion_intensity=float(job.get("emotion_intensity") or 0.4),
            emotion_ref=emotion_ref,
            target_duration=job.get("target_duration"),
        )
        results.append({"id": job["id"], "ok": True, "path": str(output), "oom": False})
    return results


def synthesize_jobs_parallel(
    jobs: list[dict[str, Any]],
    settings: Settings,
    *,
    workers: int,
    tts: TTSBackend | None = None,
) -> list[dict[str, Any]]:
    """Synthesize jobs, preserving input order. Falls back to fewer workers on OOM."""
    if not jobs:
        return []
    workers = max(1, int(workers))
    if tts is not None or workers <= 1 or len(jobs) == 1:
        owned = tts or build_tts(settings)
        try:
            return synthesize_jobs_inprocess(jobs, owned)
        finally:
            if tts is None:
                owned.unload()

    remaining = list(jobs)
    collected: dict[str, dict[str, Any]] = {}
    current_workers = min(workers, len(remaining))
    last_error = ""
    while remaining and current_workers >= 1:
        try:
            batch = _run_pool(remaining, settings, current_workers)
        except Exception as exc:  # noqa: BLE001 — pool crash / OOM
            last_error = str(exc)
            logger.warning("TTS pool of %s workers failed (%s)", current_workers, exc)
            if current_workers == 1:
                raise
            current_workers = max(1, current_workers // 2)
            clear_cuda_cache()
            continue
        failed: list[dict[str, Any]] = []
        oom = False
        by_id = {job["id"]: job for job in remaining}
        for row in batch:
            job_id = row.get("id")
            if row.get("ok"):
                collected[str(job_id)] = row
            else:
                oom = oom or bool(row.get("oom"))
                last_error = str(row.get("error") or last_error)
                if job_id in by_id:
                    failed.append(by_id[job_id])
        if not failed:
            remaining = []
            break
        remaining = failed
        if oom and current_workers > 1:
            current_workers = max(1, current_workers // 2)
            logger.warning("TTS OOM; retrying %s leftover lines with %s workers", len(remaining), current_workers)
            clear_cuda_cache()
            continue
        if current_workers > 1:
            current_workers = 1
            continue
        raise RuntimeError(last_error or "TTS worker failed")

    ordered = []
    for job in jobs:
        row = collected.get(str(job["id"]))
        if row is None:
            raise RuntimeError(f"TTS produced no audio for {job['id']}: {last_error}")
        ordered.append(row)
    return ordered


def _run_pool(jobs: list[dict[str, Any]], settings: Settings, workers: int) -> list[dict[str, Any]]:
    payload = settings_payload(settings)
    gpus = probe_gpus() if (settings.device or "auto") != "cpu" else []
    assignments = gpu_assignments(workers, gpus)
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    # One process per worker so each copy of the model stays pinned to a GPU.
    # Jobs are striped across workers; each worker is a single-process pool
    # only when GPU assignment differs. A shared pool is fine when every
    # worker sees the same visible devices, so we pin via initializer groups.
    groups: dict[int | None, list[dict[str, Any]]] = {}
    for i, job in enumerate(jobs):
        gpu = assignments[i % len(assignments)]
        groups.setdefault(gpu, []).append(job)

    for gpu, group in groups.items():
        group_workers = max(1, min(workers, len(group), assignments.count(gpu) or 1))
        with ProcessPoolExecutor(
            max_workers=group_workers,
            mp_context=ctx,
            initializer=_init_tts_worker,
            initargs=(payload, gpu),
        ) as pool:
            futures = {pool.submit(_run_tts_job, job): job["id"] for job in group}
            for fut in as_completed(futures):
                results.append(fut.result())
    return results
