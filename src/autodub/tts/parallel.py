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
from autodub.gpu import (
    clear_cuda_cache,
    gpu_assignments,
    is_cuda_oom,
    log_worker_plan,
    plan_tts_workers,
    step_down_workers,
    visible_gpus,
)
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
    workers = max(1, min(int(workers), len(jobs)))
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
    gpus = visible_gpus(spec=getattr(settings, "gpus", "auto")) if (settings.device or "auto") != "cpu" else []
    plan = plan_tts_workers(
        gpus,
        backend="stub" if settings.backend == "stub" else settings.tts,
        device="cpu" if (settings.device or "auto") == "cpu" else "cuda",
        pending=len(remaining),
        gpu_spec=getattr(settings, "gpus", "auto"),
    )
    log_worker_plan(plan, stage="Stage 5 TTS pool")
    logger.info(
        "Stage 5 TTS pool starting with %s workers across GPU(s) %s",
        current_workers,
        [gpu.index for gpu in gpus] or "cpu",
    )
    while remaining and current_workers >= 1:
        try:
            batch = _run_pool(remaining, settings, current_workers)
        except Exception as exc:  # noqa: BLE001 — pool crash / OOM
            last_error = str(exc)
            logger.warning("TTS pool of %s workers failed (%s)", current_workers, exc)
            _keep_finished_outputs(remaining, collected)
            remaining = [job for job in remaining if str(job["id"]) not in collected]
            if current_workers == 1:
                raise
            current_workers = step_down_workers(current_workers)
            logger.warning("Stepping TTS pool down to %s workers after pool failure", current_workers)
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
            current_workers = step_down_workers(current_workers)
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


def _keep_finished_outputs(jobs: list[dict[str, Any]], collected: dict[str, dict[str, Any]]) -> None:
    for job in jobs:
        job_id = str(job.get("id"))
        if job_id in collected:
            continue
        output = Path(job.get("output") or "")
        if output.exists() and output.stat().st_size > 0:
            collected[job_id] = {"id": job_id, "ok": True, "path": str(output), "oom": False}


def _run_pool(jobs: list[dict[str, Any]], settings: Settings, workers: int) -> list[dict[str, Any]]:
    payload = settings_payload(settings)
    gpus = visible_gpus(spec=getattr(settings, "gpus", "auto")) if (settings.device or "auto") != "cpu" else []
    plan = plan_tts_workers(
        gpus,
        backend="stub" if settings.backend == "stub" else settings.tts,
        device="cpu" if (settings.device or "auto") == "cpu" else "cuda",
        pending=len(jobs),
        gpu_spec=getattr(settings, "gpus", "auto"),
    )
    per_gpu = dict(plan.per_gpu)
    if per_gpu and sum(per_gpu.values()) != workers:
        # Explicit --tts-workers or OOM step-down: keep the requested pool size.
        per_gpu = _redistribute(per_gpu, workers)
    assignments = gpu_assignments(workers, gpus, per_gpu=per_gpu or None)
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    groups: dict[int | None, list[dict[str, Any]]] = {}
    for i, job in enumerate(jobs):
        gpu = assignments[i % len(assignments)]
        groups.setdefault(gpu, []).append(job)

    for gpu, group in groups.items():
        group_workers = max(1, min(workers, len(group), assignments.count(gpu) or 1))
        logger.info("Stage 5 TTS spawning %s worker(s) on %s", group_workers, f"cuda:{gpu}" if gpu is not None else "cpu")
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


def _redistribute(per_gpu: dict[int, int], workers: int) -> dict[int, int]:
    if not per_gpu:
        return {}
    keys = list(per_gpu)
    base = max(1, workers // len(keys))
    out = {idx: base for idx in keys}
    leftover = workers - base * len(keys)
    for idx in keys:
        if leftover <= 0:
            break
        out[idx] += 1
        leftover -= 1
    while sum(out.values()) > workers:
        richest = max(out, key=lambda k: out[k])
        if out[richest] <= 1:
            break
        out[richest] -= 1
    return out
