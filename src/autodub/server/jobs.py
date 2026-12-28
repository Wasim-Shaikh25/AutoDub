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

from autodub.config import Settings, apply_settings_overrides, get_settings
from autodub.models import JobRecord
from autodub.pipeline import TOTAL_STAGES, DubPipeline

SECRET_CONFIG_KEYS = ("llm_api_key", "hf_token", "api_token")

JOB_SETTING_KEYS = (
    "source_lang",
    "target_lang",
    "sync_mode",
    "tts",
    "translator",
    "one_shot_llm",
    "llm_verify",
    "verify_tts_intelligibility",
    "device",
    "backend",
    "llm_base_url",
    "llm_api_key",
    "llm_model",
    "min_gap_ms",
    "max_rewrite_attempts",
    "tts_workers",
    "retry_attempts",
    "ffmpeg_timeout_s",
    "max_stretch_pct",
    "dialogue_pitch_semitones",
    "dialogue_variants",
    "max_variant_synths",
    "use_line_emotion_ref",
    "hybrid_expressive",
    "audio_only",
    "preserve_bg_vocals",
    "preserve_ambient_bed",
    "fg_snr_db",
    "bg_speech_snr_db",
    "loudness_mode",
    "words_per_second",
    "use_subtitles",
    "subtitle_path",
    "subtitle_first",
    "cinema_blend",
    "context_translate",
    "frame_snap",
    "recover_speech_gaps",
    "fill_uncovered_speech",
    "smart_chunking",
    "chunk_seconds",
    "chunk_workers",
    "keep_models_loaded",
    "mux_once",
    "use_native_anchors",
    "chunks",
    "length_from_original",
    "scene_cut_avoid",
    "neural_gender",
    "face_gender",
    "age_estimation",
    "neural_age_model",
    "whisper_draft",
    "glossary_path",
    "speaker_overrides",
    "dialogue_anchor",
)


def redact_config(config: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(config or {})
    for key in SECRET_CONFIG_KEYS:
        if key in payload:
            payload[key] = ""
    return payload


def public_job_dict(job: JobRecord) -> dict[str, Any]:
    payload = job.to_dict()
    payload["config"] = redact_config(payload.get("config") or {})
    return payload


def resolve_job_llm_credentials(cfg: dict[str, Any], settings: Settings) -> tuple[str, str]:
    """Return (base_url, api_key) without attaching the server key to a custom URL."""
    client_url = str(cfg.get("llm_base_url") or "").strip()
    client_key = str(cfg.get("llm_api_key") or "").strip()
    server_url = str(settings.llm_base_url or "").strip()
    server_key = str(settings.llm_api_key or "").strip()
    if client_url:
        custom_url = client_url.rstrip("/") != server_url.rstrip("/")
        if client_key:
            return client_url, client_key
        if custom_url:
            return client_url, ""
        return client_url, server_key
    return server_url, client_key or server_key


def settings_from_job_config(base_settings: Settings, cfg: dict[str, Any]) -> Settings:
    overrides = {k: cfg[k] for k in JOB_SETTING_KEYS if k in cfg and cfg[k] is not None}
    url, key = resolve_job_llm_credentials(cfg, base_settings)
    overrides["llm_base_url"] = url
    overrides["llm_api_key"] = key
    settings = apply_settings_overrides(base_settings, overrides)
    # Settings validation refills a blank key from OPENAI_API_KEY / AUTODUB_LLM_API_KEY. For a job that
    # points at its own base URL with no key, that would send the server's key to someone else's host.
    # Keep exactly the key resolve_job_llm_credentials chose.
    if settings.llm_api_key != key:
        settings = settings.model_copy(update={"llm_api_key": key})
    return settings


class JobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autodub")
        self._load_existing()
        self._resubmit_queued()

    def _job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _persist(self, job: JobRecord) -> None:
        path = self._job_dir(job.id) / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(public_job_dict(job), indent=2), encoding="utf-8")
        tmp.replace(path)

    def _load_existing(self) -> None:
        for path in self.root.glob("*/job.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                job = JobRecord(**{k: data[k] for k in JobRecord.__dataclass_fields__ if k in data})
                job.config = redact_config(job.config)
                if job.status in {"running", "queued"}:
                    job.status = "queued"
                    job.message = "Re-queued after restart"
                self._jobs[job.id] = job
            except Exception:
                continue

    def _resubmit_queued(self) -> None:
        settings = get_settings()
        queued_ids = [job.id for job in self._jobs.values() if job.status == "queued"]
        for job_id in queued_ids:
            self._persist(self._jobs[job_id])
            self._executor.submit(self._run_job, job_id, settings)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [public_job_dict(j) for j in jobs]

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def create(self, video_path: Path, config: dict[str, Any], settings: Settings) -> JobRecord:
        settings_from_job_config(settings, config)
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
        try:
            settings = settings_from_job_config(base_settings, cfg)
        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                error=str(exc),
                message=f"Failed: {exc}",
            )
            return

        def on_progress(stage: int, pct: float, message: str) -> None:
            self._update(job_id, stage=stage, progress=pct, message=message, stage_name=message)

        try:
            dense = float(cfg.get("pick_dense_window") or 0.0)
            raw_chunks = cfg.get("chunks")
            if raw_chunks is False or raw_chunks is None:
                chunks_mode = "auto"
            else:
                chunks_mode = str(raw_chunks).strip().lower() or "auto"
            # Legacy jobs stored chunks=false for the old unchecked box, which meant auto.
            if chunks_mode == "false":
                chunks_mode = "auto"
            if chunks_mode in {"off", "0", "no"}:
                use_chunks = False
            elif chunks_mode in {"on", "true", "1", "yes"}:
                use_chunks = True
            else:
                use_chunks = False
                if dense <= 0:
                    try:
                        from autodub.audio.ffmpeg import probe_duration

                        use_chunks = float(probe_duration(Path(job.video_path))) >= float(settings.auto_chunk_after_s)
                    except Exception:
                        use_chunks = False
            if use_chunks and dense <= 0:
                from autodub.chunks import run_chunked_episode

                summary = run_chunked_episode(
                    Path(job.video_path),
                    Path(job.output_dir),
                    settings,
                    chunk_seconds=float(cfg.get("chunk_seconds") or settings.chunk_seconds),
                    workers=cfg.get("chunk_workers") or settings.chunk_workers,
                    resume=bool(cfg.get("resume", True)),
                )
                outputs = dict(summary.get("merged") or {})
                outputs["chunk_summary"] = str(Path(job.output_dir) / "chunk_summary.json")
            else:
                pipeline = DubPipeline(settings, progress=on_progress)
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
                stage=TOTAL_STAGES,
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
