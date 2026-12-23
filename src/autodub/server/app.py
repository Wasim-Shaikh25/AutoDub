"""FastAPI backend for the AutoDub Web UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from autodub.config import get_settings
from autodub.device import describe_device, resolve_device
from autodub.gpu import describe_profile, gpu_inventory
from autodub.server.jobs import get_store

STATIC_DIR = Path(__file__).resolve().parent / "static"
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4v"}

app = FastAPI(title="AutoDub", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _check_token(authorization: str | None) -> None:
    settings = get_settings()
    token = settings.api_token or os.environ.get("AUTODUB_API_TOKEN", "")
    if not token:
        return
    expected = f"Bearer {token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    device = resolve_device(settings.device)
    return {
        "ok": True,
        "device": describe_device(device),
        "backend": settings.backend,
        "media_root": str(settings.media_root.resolve()),
        "gpu": describe_profile(),
        "tts_workers": settings.tts_workers,
        "lipsync_workers": settings.lipsync_workers,
        "gpus": settings.gpus,
    }


@app.get("/api/gpus")
def list_gpus(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_token(authorization)
    settings = get_settings()
    payload = gpu_inventory(settings.gpus)
    payload["ok"] = True
    return payload


@app.get("/api/browse")
def browse(path: str = "", authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_token(authorization)
    settings = get_settings()
    root = settings.media_root.resolve()
    target = (root / path).resolve() if path else root
    if root not in target.parents and target != root:
        raise HTTPException(status_code=400, detail="Path is outside media root")
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Directory not found")
    entries = []
    for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        rel = str(child.relative_to(root))
        if child.is_dir():
            if child.name in {"jobs", "uploads"}:
                continue
            entries.append({"name": child.name, "path": rel, "type": "dir"})
        elif child.suffix.lower() in VIDEO_EXTS:
            entries.append({"name": child.name, "path": rel, "type": "video", "size": child.stat().st_size})
    parent = ""
    if target != root:
        parent = str(target.parent.relative_to(root)) if target.parent != root else ""
    return {"root": str(root), "path": "" if target == root else str(target.relative_to(root)), "parent": parent, "entries": entries}


@app.post("/api/jobs")
async def create_job(
    authorization: str | None = Header(default=None),
    video: UploadFile | None = File(default=None),
    subtitle: UploadFile | None = File(default=None),
    media_path: str | None = Form(default=None),
    source_lang: str = Form(default="ko"),
    target_lang: str = Form(default="en"),
    sync_mode: str = Form(default="natural"),
    tts: str = Form(default="chatterbox"),
    translator: str = Form(default="nllb"),
    one_shot_llm: bool = Form(default=False),
    backend: str = Form(default="auto"),
    device: str = Form(default="auto"),
    llm_base_url: str = Form(default=""),
    llm_api_key: str = Form(default=""),
    llm_model: str = Form(default=""),
    min_gap_ms: int = Form(default=150),
    max_rewrite_attempts: int = Form(default=1),
    tts_workers: str = Form(default="auto"),
    lipsync_workers: str = Form(default="auto"),
    gpus: str = Form(default="auto"),
    max_stretch_pct: float = Form(default=8.0),
    resume: bool = Form(default=True),
    use_line_emotion_ref: bool = Form(default=False),
    lipsync: str = Form(default="none"),
    lip_sync: bool = Form(default=False),
    audio_only: bool = Form(default=False),
    preserve_bg_vocals: bool = Form(default=True),
    fg_snr_db: float = Form(default=8.0),
    lipsync_batch_size: int = Form(default=16),
    min_face_px: int = Form(default=80),
    use_subtitles: bool = Form(default=True),
    subtitle_first: bool = Form(default=True),
    cinema_blend: bool = Form(default=True),
    pick_dense_window: float = Form(default=0.0),
) -> dict[str, Any]:
    _check_token(authorization)
    settings = get_settings()
    store = get_store(settings)
    uploads = settings.data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    video_path: Path | None = None
    if video is not None and video.filename:
        suffix = Path(video.filename).suffix.lower() or ".mp4"
        if suffix not in VIDEO_EXTS:
            raise HTTPException(status_code=400, detail="Unsupported video type")
        dest = uploads / f"{os.urandom(6).hex()}_{Path(video.filename).name}"
        dest.write_bytes(await video.read())
        video_path = dest
    elif media_path:
        root = settings.media_root.resolve()
        candidate = (root / media_path).resolve()
        if root not in candidate.parents and candidate != root:
            raise HTTPException(status_code=400, detail="Path is outside media root")
        if not candidate.exists():
            raise HTTPException(status_code=404, detail="Video not found")
        video_path = candidate
    else:
        raise HTTPException(status_code=400, detail="Upload a video or pick a media_path")

    subtitle_path = ""
    if subtitle is not None and subtitle.filename:
        suffix = Path(subtitle.filename).suffix.lower()
        if suffix not in {".srt", ".ass", ".ssa", ".vtt"}:
            raise HTTPException(status_code=400, detail="Unsupported subtitle type")
        dest = uploads / f"{os.urandom(6).hex()}_{Path(subtitle.filename).name}"
        dest.write_bytes(await subtitle.read())
        subtitle_path = str(dest)

    config = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "sync_mode": sync_mode,
        "tts": tts,
        "translator": "llm" if one_shot_llm else translator,
        "one_shot_llm": bool(one_shot_llm or translator == "llm"),
        "backend": backend,
        "device": device,
        "llm_base_url": llm_base_url or settings.llm_base_url,
        "llm_api_key": llm_api_key or settings.llm_api_key,
        "llm_model": llm_model or settings.llm_model,
        "min_gap_ms": min_gap_ms,
        "max_rewrite_attempts": max_rewrite_attempts,
        "tts_workers": tts_workers,
        "lipsync_workers": lipsync_workers,
        "gpus": gpus,
        "max_stretch_pct": max_stretch_pct,
        "resume": resume,
        "use_line_emotion_ref": use_line_emotion_ref,
        "audio_only": bool(audio_only),
        "lipsync": "none" if audio_only else (lipsync if lipsync not in {"", "none"} else ("musetalk" if lip_sync else "none")),
        "preserve_bg_vocals": preserve_bg_vocals,
        "fg_snr_db": fg_snr_db,
        "lipsync_batch_size": lipsync_batch_size,
        "min_face_px": min_face_px,
        "use_subtitles": use_subtitles,
        "subtitle_path": subtitle_path or None,
        "subtitle_first": subtitle_first,
        "cinema_blend": cinema_blend,
        "pick_dense_window": pick_dense_window,
    }
    job = store.create(video_path, config, settings)
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_token(authorization)
    return {"jobs": get_store().list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_token(authorization)
    job = get_store().get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    payload = job.to_dict()
    report_path = _report_path(job)
    if report_path and report_path.exists():
        payload["sync_report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return payload


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, authorization: str | None = Header(default=None)):
    _check_token(authorization)
    import asyncio

    async def gen():
        last = None
        while True:
            job = get_store().get(job_id)
            if not job:
                yield "data: {\"error\": \"not found\"}\n\n"
                break
            payload = json.dumps(job.to_dict())
            if payload != last:
                yield f"data: {payload}\n\n"
                last = payload
            if job.status in {"completed", "failed"}:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/jobs/{job_id}/download/{kind}")
def download(job_id: str, kind: str, authorization: str | None = Header(default=None)):
    _check_token(authorization)
    job = get_store().get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    mapping = {
        "video": "video",
        "original_srt": "original_srt",
        "dubbed_srt": "dubbed_srt",
        "sync_report": "sync_report",
        "mixed_wav": "mixed_wav",
        "audio": "dubbed_audio",
        "mixed_m4a": "mixed_m4a",
    }
    key = mapping.get(kind)
    outputs = job.outputs or {}
    if kind == "audio":
        path_value = outputs.get("dubbed_audio") or outputs.get("mixed_m4a") or outputs.get("mixed_wav")
        if not path_value:
            raise HTTPException(status_code=404, detail="Artifact not ready")
        path = Path(path_value)
    else:
        if not key or key not in outputs or not outputs.get(key):
            raise HTTPException(status_code=404, detail="Artifact not ready")
        path = Path(outputs[key])
    if not path.exists():
        raise HTTPException(status_code=404, detail="File missing")
    return FileResponse(path, filename=path.name)


def _report_path(job) -> Path | None:
    outputs = job.outputs or {}
    if outputs.get("sync_report"):
        return Path(outputs["sync_report"])
    return None
