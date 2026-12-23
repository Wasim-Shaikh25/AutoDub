"""In-process job queue with disk persistence."""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from autodub.config import Settings, get_settings
from autodub.models import JobRecord
from autodub.pipeline import DubPipeline


class JobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autodub")
        self._load_existing()

    def _job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _persist(self, job: JobRecord) -> None:
        path = self._job_dir(job.id) / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")

    def _load_existing(self) -> None:
        for path in self.root.glob("*/job.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                job = JobRecord(**{k: data[k] for k in JobRecord.__dataclass_fields__ if k in data})
                if job.status == "running":
                    job.status = "queued"
                    job.message = "Re-queued after restart"
                self._jobs[job.id] = job
            except Exception:
                continue

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in jobs]

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def create(self, video_path: Path, config: dict[str, Any], settings: Settings) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        out = self._job_dir(job_id) / "output"
        job = JobRecord(
            id=job_id,
            video_path=str(video_path),
            output_dir=str(out),
            status="queued",
            created_at=now,
            updated_at=now,
            config=config,
            message="Queued",
        )
        with self._lock:
            self._jobs[job_id] = job
            self._persist(job)
        self._executor.submit(self._run_job, job_id, settings)
        return job

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = time.time()
            if "message" in fields and fields["message"]:
                job.logs.append(str(fields["message"]))
                job.logs = job.logs[-200:]
            self._persist(job)

    def _run_job(self, job_id: str, base_settings: Settings) -> None:
        job = self.get(job_id)
        if not job:
            return
        self._update(job_id, status="running", message="Starting pipeline")
        cfg = job.config or {}
        settings = base_settings.model_copy(
            update={
                k: cfg[k]
                for k in (
                    "source_lang",
                    "target_lang",
                    "sync_mode",
                    "tts",
                    "translator",
                    "one_shot_llm",
                    "device",
                    "backend",
                    "llm_base_url",
                    "llm_api_key",
                    "llm_model",
                    "min_gap_ms",
                    "max_rewrite_attempts",
                    "tts_workers",
                    "lipsync_workers",
                    "gpus",
                    "retry_attempts",
                    "max_stretch_pct",
                    "smooth_stretch_max",
                    "cautious_stretch_max",
                    "use_line_emotion_ref",
                    "lipsync",
                    "audio_only",
                    "preserve_bg_vocals",
                    "preserve_ambient_bed",
                    "fg_snr_db",
                    "bg_speech_snr_db",
                    "lipsync_batch_size",
                    "lipsync_half",
                    "min_face_px",
                    "loudness_mode",
                    "use_subtitles",
                    "subtitle_path",
                    "subtitle_first",
                    "cinema_blend",
                )
                if k in cfg and cfg[k] is not None
            }
        )

        def on_progress(stage: int, pct: float, message: str) -> None:
            self._update(job_id, stage=stage, progress=pct, message=message, stage_name=message)

        try:
            pipeline = DubPipeline(settings, progress=on_progress)
            dense = float(cfg.get("pick_dense_window") or 0.0)
            outputs = pipeline.run(
                Path(job.video_path),
                Path(job.output_dir),
                resume=bool(cfg.get("resume", True)),
                pick_dense_window=dense if dense > 0 else None,
            )
            self._update(
                job_id,
                status="completed",
                progress=1.0,
                stage=7,
                message="Completed",
                outputs=outputs,
            )
        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                error=str(exc),
                message=f"Failed: {exc}",
            )
            log_path = self._job_dir(job_id) / "error.log"
            log_path.write_text(traceback.format_exc(), encoding="utf-8")


_STORE: JobStore | None = None


def get_store(settings: Settings | None = None) -> JobStore:
    global _STORE
    if _STORE is None:
        settings = settings or get_settings()
        _STORE = JobStore(settings.data_dir / "jobs")
    return _STORE
