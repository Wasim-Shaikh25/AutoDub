"""FastAPI backend for the AutoDub Web UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import Cookie, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from autodub.config import get_settings
from autodub.device import describe_device, resolve_device
from autodub.gpu import describe_profile
from autodub.server.jobs import get_store, public_job_dict, resolve_job_llm_credentials, settings_from_job_config

STATIC_DIR = Path(__file__).resolve().parent / "static"
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4v"}
AUTH_COOKIE = "autodub_token"
UPLOAD_CHUNK_SIZE = 1024 * 1024

app = FastAPI(title="AutoDub", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AuthRequest(BaseModel):
    token: str = ""


def _configured_token() -> str:
    settings = get_settings()
    return (settings.api_token or os.environ.get("AUTODUB_API_TOKEN", "") or "").strip()


def serve_exposure_problem(host: str, *, allow_open: bool = False) -> str | None:
    """Why serving on ``host`` is unsafe (a network interface, no API token), or None when it is fine."""
    loopback = {"127.0.0.1", "localhost", "::1", ""}
    if host.strip().lower() in loopback or allow_open or os.environ.get("AUTODUB_ALLOW_OPEN", "") == "1":
        return None
    if _configured_token():
        return None
    return (
        f"Refusing to listen on {host} without an API token: anyone who can reach the port could start jobs "
        "and browse the media folder. Set AUTODUB_API_TOKEN (or api_token), serve on 127.0.0.1, "
        "or pass --allow-open to accept the risk."
    )


def _provided_token(authorization: str | None, cookie_token: str | None) -> str:
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    return (cookie_token or "").strip()


def _check_token(
    authorization: str | None,
    autodub_token: str | None = None,
) -> None:
    expected = _configured_token()
    if not expected:
        return
    if _provided_token(authorization, autodub_token) != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


def _safe_upload_name(filename: str | None, default: str) -> str:
    name = Path(filename or default).name.strip()
    return name or default


async def _save_upload(upload: UploadFile, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)


def _resolve_job_llm_fields(llm_base_url: str, llm_api_key: str, settings) -> tuple[str, str]:
    return resolve_job_llm_credentials(
        {"llm_base_url": llm_base_url, "llm_api_key": llm_api_key},
        settings,
    )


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
        "auth_required": bool(_configured_token()),
    }


@app.post("/api/auth")
def login(payload: AuthRequest) -> JSONResponse:
    expected = _configured_token()
    if not expected:
        return JSONResponse({"ok": True, "auth_required": False})
    if (payload.token or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
    response = JSONResponse({"ok": True, "auth_required": True})
    response.set_cookie(
        key=AUTH_COOKIE,
        value=expected,
        httponly=True,
        samesite="strict",
        path="/",
        secure=False,
    )
    return response


@app.get("/api/browse")
def browse(
    path: str = "",
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    _check_token(authorization, autodub_token)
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
    autodub_token: str | None = Cookie(default=None),
    video: UploadFile | None = File(default=None),
    subtitle: UploadFile | None = File(default=None),
    media_path: str | None = Form(default=None),
    source_lang: str = Form(default="ko"),
    target_lang: str = Form(default="en"),
    sync_mode: str = Form(default="natural"),
    tts: str = Form(default="chatterbox"),
    translator: str = Form(default="nllb"),
    one_shot_llm: bool = Form(default=False),
    llm_verify: str = Form(default="true"),
    verify_tts_intelligibility: str = Form(default="suspect"),
    backend: str = Form(default="auto"),
    device: str = Form(default="auto"),
    llm_base_url: str = Form(default=""),
    llm_api_key: str = Form(default=""),
    llm_model: str = Form(default=""),
    min_gap_ms: int = Form(default=150),
    max_rewrite_attempts: int = Form(default=3),
    tts_workers: str = Form(default="auto"),
    max_stretch_pct: float = Form(default=0.0),
    dialogue_pitch_semitones: float = Form(default=0.0),
    dialogue_variants: bool = Form(default=True),
    max_variant_synths: int = Form(default=2),
    resume: bool = Form(default=True),
    use_line_emotion_ref: bool = Form(default=True),
    hybrid_expressive: bool = Form(default=True),
    audio_only: bool = Form(default=False),
    preserve_bg_vocals: bool = Form(default=False),
    preserve_ambient_bed: bool = Form(default=False),
    fg_snr_db: float = Form(default=8.0),
    loudness_mode: str = Form(default="match"),
    words_per_second: float = Form(default=2.5),
    use_subtitles: bool = Form(default=True),
    subtitle_first: bool = Form(default=True),
    cinema_blend: bool = Form(default=True),
    pick_dense_window: float = Form(default=0.0),
    context_translate: bool = Form(default=True),
    frame_snap: bool = Form(default=True),
    length_from_original: bool = Form(default=True),
    scene_cuts: bool = Form(default=True),
    neural_gender: bool = Form(default=True),
    face_gender: bool = Form(default=True),
    age_estimation: bool = Form(default=True),
    neural_age_model: str = Form(default=""),
    whisper_draft: bool = Form(default=False),
    dialogue_anchor: bool = Form(default=True),
    glossary: UploadFile | None = File(default=None),
    speaker_overrides: UploadFile | None = File(default=None),
    bg_speech_snr_db: float = Form(default=3.0),
    retry_attempts: int = Form(default=3),
    ffmpeg_timeout_s: float = Form(default=28800.0),
    turbo_paralinguistics: bool = Form(default=False),
    voice_bank: str = Form(default=""),
    show_id: str = Form(default="default"),
    show_dir: str = Form(default="./shows"),
) -> dict[str, Any]:
    _check_token(authorization, autodub_token)
    settings = get_settings()
    store = get_store(settings)
    uploads = settings.data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    video_path: Path | None = None
    if video is not None and video.filename:
        suffix = Path(video.filename).suffix.lower() or ".mp4"
        if suffix not in VIDEO_EXTS:
            raise HTTPException(status_code=400, detail="Unsupported video type")
        dest = uploads / f"{os.urandom(6).hex()}_{_safe_upload_name(video.filename, 'upload.mp4')}"
        await _save_upload(video, dest)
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
        dest = uploads / f"{os.urandom(6).hex()}_{_safe_upload_name(subtitle.filename, 'upload.srt')}"
        await _save_upload(subtitle, dest)
        subtitle_path = str(dest)

    glossary_path = ""
    if glossary is not None and glossary.filename:
        suffix = Path(glossary.filename).suffix.lower()
        if suffix != ".json":
            raise HTTPException(status_code=400, detail="Glossary must be a .json file")
        dest = uploads / f"{os.urandom(6).hex()}_{_safe_upload_name(glossary.filename, 'glossary.json')}"
        await _save_upload(glossary, dest)
        glossary_path = str(dest)

    speaker_overrides_path = ""
    if speaker_overrides is not None and speaker_overrides.filename:
        suffix = Path(speaker_overrides.filename).suffix.lower()
        if suffix != ".json":
            raise HTTPException(status_code=400, detail="Speaker overrides must be a .json file")
        dest = uploads / f"{os.urandom(6).hex()}_{_safe_upload_name(speaker_overrides.filename, 'speaker_overrides.json')}"
        await _save_upload(speaker_overrides, dest)
        speaker_overrides_path = str(dest)

    resolved_url, resolved_key = _resolve_job_llm_fields(llm_base_url, llm_api_key, settings)
    config = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "sync_mode": sync_mode,
        "tts": tts,
        "translator": "llm" if one_shot_llm else translator,
        "one_shot_llm": bool(one_shot_llm or translator == "llm"),
        "llm_verify": llm_verify if str(llm_verify).strip() else "auto",
        "verify_tts_intelligibility": verify_tts_intelligibility or "suspect",
        "backend": backend,
        "device": device,
        "llm_base_url": resolved_url,
        "llm_api_key": resolved_key,
        "llm_model": llm_model or settings.llm_model,
        "min_gap_ms": min_gap_ms,
        "max_rewrite_attempts": max_rewrite_attempts,
        "tts_workers": tts_workers,
        "max_stretch_pct": max_stretch_pct,
        "dialogue_pitch_semitones": dialogue_pitch_semitones,
        "dialogue_variants": dialogue_variants,
        "max_variant_synths": max_variant_synths,
        "resume": resume,
        "use_line_emotion_ref": use_line_emotion_ref,
        "hybrid_expressive": hybrid_expressive,
        "audio_only": bool(audio_only),
        "preserve_bg_vocals": preserve_bg_vocals,
        "preserve_ambient_bed": preserve_ambient_bed,
        "fg_snr_db": fg_snr_db,
        "loudness_mode": loudness_mode,
        "words_per_second": words_per_second,
        "use_subtitles": use_subtitles,
        "subtitle_path": subtitle_path or None,
        "subtitle_first": subtitle_first,
        "cinema_blend": cinema_blend,
        "pick_dense_window": pick_dense_window,
        "context_translate": bool(context_translate),
        "frame_snap": bool(frame_snap),
        "length_from_original": bool(length_from_original),
        "scene_cut_avoid": bool(scene_cuts),
        "neural_gender": bool(neural_gender),
        "face_gender": bool(face_gender),
        "age_estimation": bool(age_estimation),
        "neural_age_model": (neural_age_model or "").strip(),
        "whisper_draft": bool(whisper_draft),
        "dialogue_anchor": bool(dialogue_anchor),
        "glossary_path": glossary_path or None,
        "speaker_overrides": speaker_overrides_path or None,
        "bg_speech_snr_db": bg_speech_snr_db,
        "retry_attempts": retry_attempts,
        "ffmpeg_timeout_s": ffmpeg_timeout_s,
        "turbo_paralinguistics": bool(turbo_paralinguistics),
        "preserve_ambient_bed": bool(preserve_ambient_bed),
        "loudness_mode": loudness_mode or "match",
        "words_per_second": words_per_second,
        "voice_bank": (voice_bank or "").strip() or None,
        "show_id": (show_id or "default").strip() or "default",
        "show_dir": (show_dir or "./shows").strip() or "./shows",
    }
    try:
        settings_from_job_config(settings, config)
        job = store.create(video_path, config, settings)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    return public_job_dict(job)


@app.get("/api/jobs")
def list_jobs(
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    _check_token(authorization, autodub_token)
    return {"jobs": get_store().list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_job(
    job_id: str,
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    _check_token(authorization, autodub_token)
    job = get_store().get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    payload = public_job_dict(job)
    report_path = _report_path(job)
    if report_path and report_path.exists():
        payload["sync_report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return payload


@app.get("/api/jobs/{job_id}/events")
async def job_events(
    job_id: str,
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
):
    _check_token(authorization, autodub_token)
    import asyncio

    async def gen():
        last = None
        while True:
            job = get_store().get(job_id)
            if not job:
                yield "data: {\"error\": \"not found\"}\n\n"
                break
            payload = json.dumps(public_job_dict(job))
            if payload != last:
                yield f"data: {payload}\n\n"
                last = payload
            if job.status in {"completed", "failed"}:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/jobs/{job_id}/download/{kind}")
def download(
    job_id: str,
    kind: str,
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
):
    _check_token(authorization, autodub_token)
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


class VoiceSwapRequest(BaseModel):
    path: str
    character_id: str
    anchor_voice: str
    locked: bool = True


@app.get("/api/voice-bank")
def get_voice_bank(
    path: str,
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    _check_token(authorization, autodub_token)
    from autodub.layering.voice import load_voice_bank

    bank_path = Path(path)
    if not bank_path.exists():
        raise HTTPException(status_code=404, detail="Voice bank not found")
    if bank_path.name == "characters.json":
        data = __import__("json").loads(bank_path.read_text(encoding="utf-8"))
        chars = []
        for row in data.get("characters") or []:
            chars.append(
                {
                    "character_id": row.get("id") or row.get("character_id"),
                    "gender": row.get("gender"),
                    "age": row.get("age"),
                    "anchor_voice": row.get("anchor_voice"),
                    "locked": row.get("locked"),
                    "display_name": row.get("display_name") or "",
                }
            )
        return {"show": data.get("show_id") or bank_path.parent.name, "characters": chars}
    return load_voice_bank(bank_path)


@app.post("/api/voice-bank/swap")
def swap_voice(
    payload: VoiceSwapRequest,
    authorization: str | None = Header(default=None),
    autodub_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    _check_token(authorization, autodub_token)
    from autodub.layering.voice import swap_character_voice

    bank_path = Path(payload.path)
    if bank_path.name == "characters.json":
        import json

        data = json.loads(bank_path.read_text(encoding="utf-8")) if bank_path.exists() else {"characters": []}
        found = False
        for row in data.get("characters") or []:
            if (row.get("id") or row.get("character_id")) == payload.character_id:
                row["anchor_voice"] = payload.anchor_voice
                row["locked"] = bool(payload.locked)
                found = True
                break
        if not found:
            data.setdefault("characters", []).append(
                {"id": payload.character_id, "anchor_voice": payload.anchor_voice, "locked": bool(payload.locked)}
            )
        bank_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    return swap_character_voice(
        bank_path,
        payload.character_id,
        payload.anchor_voice,
        lock=payload.locked,
    )


def _report_path(job) -> Path | None:
    outputs = job.outputs or {}
    if outputs.get("sync_report"):
        return Path(outputs["sync_report"])
    return None
