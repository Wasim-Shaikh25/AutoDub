from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from autodub.server import jobs as jobs_mod
from autodub.server.app import app


def _client(tmp_data: Path) -> TestClient:
    jobs_mod._STORE = None
    return TestClient(app)


def test_web_ui_renders(tmp_data: Path):
    client = _client(tmp_data)
    res = client.get("/")
    assert res.status_code == 200
    assert "AutoDub" in res.text
    assert "Dialogue timing audit" in res.text
    assert "IndexTTS2" in res.text
    assert "Chatterbox Turbo (Fastest" in res.text
    assert "Chatterbox Multilingual" in res.text
    assert "Hindi" in res.text
    assert "fill_uncovered_speech" in res.text
    assert "smart_chunking" in res.text
    assert 'value="auto"' in res.text
    assert "Episode chunking" in res.text
    assert 'value="chatterbox-turbo"' in res.text
    assert "Emotion" in res.text
    assert "TTS workers" in res.text
    assert "One-shot LLM" in res.text
    assert "LLM verify" in res.text
    assert "verify_tts_intelligibility" in res.text
    assert "Qwen/Qwen2.5-7B-Instruct" in res.text
    assert "Audio only" in res.text
    assert "dialogue_pitch_semitones" in res.text
    assert "dialogue_variants" in res.text
    assert "context_translate" in res.text
    assert "frame_snap" in res.text
    assert "dialogue_anchor" in res.text
    assert "audio_only" in res.text
    assert "audio-player" in res.text
    assert "Layer" in res.text
    assert "subtitle" in res.text.lower()
    css = client.get("/static/styles.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200
    assert js.status_code == 200
    assert "sync_report" in js.text
    assert "audio_only" in js.text
    assert "llm_verify" in js.text
    assert "syncAudioOnlyUi" in js.text
    assert "download/audio" in js.text
    assert "textContent" in js.text
    assert "/api/auth" in js.text


def test_health_and_browse(tmp_data: Path, synth_video: Path):
    media = Path(tmp_data / "media")
    target = media / "show.mp4"
    target.write_bytes(synth_video.read_bytes())
    client = _client(tmp_data)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True
    browse = client.get("/api/browse")
    assert browse.status_code == 200
    names = [e["name"] for e in browse.json()["entries"]]
    assert "show.mp4" in names


def test_create_job_requires_video(tmp_data: Path):
    client = _client(tmp_data)
    res = client.post("/api/jobs", data={"source_lang": "ko"})
    assert res.status_code == 400


def test_job_lifecycle_stub(tmp_data: Path, synth_video: Path):
    client = _client(tmp_data)
    with synth_video.open("rb") as fh:
        res = client.post(
            "/api/jobs",
            data={
                "source_lang": "ko",
                "target_lang": "en",
                "sync_mode": "natural",
                "tts": "stub",
                "translator": "stub",
                "backend": "stub",
                "device": "cpu",
            },
            files={"video": ("episode.mp4", fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    job_id = res.json()["id"]
    deadline = time.time() + 60
    status = "queued"
    payload = {}
    while time.time() < deadline:
        payload = client.get(f"/api/jobs/{job_id}").json()
        status = payload["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.3)
    assert status == "completed", payload
    assert payload["outputs"]["video"]
    report = client.get(f"/api/jobs/{job_id}").json().get("sync_report")
    assert report and report["segments"]
    video = client.get(f"/api/jobs/{job_id}/download/video")
    assert video.status_code == 200
    srt = client.get(f"/api/jobs/{job_id}/download/dubbed_srt")
    assert srt.status_code == 200
