from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from autodub.server import jobs as jobs_mod
from autodub.server.app import app
from autodub.server.jobs import resolve_job_llm_credentials
from autodub.config import get_settings


SERVER_KEY = "server-secret-llm-key-do-not-leak"


def _client(tmp_data: Path) -> TestClient:
    jobs_mod._STORE = None
    return TestClient(app)


def _job_json_paths(tmp_data: Path) -> list[Path]:
    root = Path(tmp_data / "data" / "jobs")
    return list(root.glob("*/job.json"))


def test_server_llm_key_never_persisted_or_listed(tmp_data: Path, synth_video: Path, monkeypatch):
    monkeypatch.setenv("AUTODUB_LLM_API_KEY", SERVER_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", SERVER_KEY)
    client = _client(tmp_data)
    with synth_video.open("rb") as fh:
        res = client.post(
            "/api/jobs",
            data={
                "source_lang": "ko",
                "target_lang": "en",
                "tts": "stub",
                "translator": "stub",
                "backend": "stub",
                "device": "cpu",
            },
            files={"video": ("episode.mp4", fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    body = json.dumps(res.json())
    assert SERVER_KEY not in body
    listed = client.get("/api/jobs")
    assert listed.status_code == 200
    assert SERVER_KEY not in listed.text
    job_id = res.json()["id"]
    detail = client.get(f"/api/jobs/{job_id}")
    assert SERVER_KEY not in detail.text
    paths = _job_json_paths(tmp_data)
    assert paths
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert SERVER_KEY not in text
        payload = json.loads(text)
        assert payload.get("config", {}).get("llm_api_key", "") == ""


def test_custom_llm_base_url_blank_key_does_not_receive_server_key(
    tmp_data: Path, synth_video: Path, monkeypatch
):
    monkeypatch.setenv("AUTODUB_LLM_API_KEY", SERVER_KEY)
    monkeypatch.setenv("AUTODUB_LLM_BASE_URL", "https://llm.internal.example/v1")
    client = _client(tmp_data)
    attacker = "https://attacker.example/v1"
    with synth_video.open("rb") as fh:
        res = client.post(
            "/api/jobs",
            data={
                "tts": "stub",
                "translator": "llm",
                "backend": "stub",
                "device": "cpu",
                "llm_base_url": attacker,
                "llm_api_key": "",
            },
            files={"video": ("episode.mp4", fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    job_id = res.json()["id"]
    stored = jobs_mod.get_store().get(job_id)
    assert stored is not None
    assert stored.config.get("llm_base_url") == attacker
    assert stored.config.get("llm_api_key") in {"", None}
    settings = get_settings()
    url, key = resolve_job_llm_credentials(stored.config, settings)
    assert url == attacker
    assert key == ""
    assert SERVER_KEY not in json.dumps(res.json())
    for path in _job_json_paths(tmp_data):
        assert SERVER_KEY not in path.read_text(encoding="utf-8")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["config"].get("llm_api_key", "") == ""
        assert payload["config"].get("llm_base_url") == attacker


def test_protected_endpoints_require_auth_and_accept_bearer_or_cookie(
    tmp_data: Path, monkeypatch
):
    monkeypatch.setenv("AUTODUB_API_TOKEN", "ui-secret-token")
    client = _client(tmp_data)
    denied = client.get("/api/jobs")
    assert denied.status_code == 401
    browse = client.get("/api/browse")
    assert browse.status_code == 401
    events = client.get("/api/jobs/missing/events")
    assert events.status_code == 401
    download = client.get("/api/jobs/missing/download/video")
    assert download.status_code == 401

    bearer = client.get("/api/jobs", headers={"Authorization": "Bearer ui-secret-token"})
    assert bearer.status_code == 200

    bad_login = client.post("/api/auth", json={"token": "wrong"})
    assert bad_login.status_code == 401
    login = client.post("/api/auth", json={"token": "ui-secret-token"})
    assert login.status_code == 200
    cookie = login.cookies.get("autodub_token")
    assert cookie == "ui-secret-token"
    set_cookie = login.headers.get("set-cookie", "")
    assert "HttpOnly" in set_cookie
    assert "SameSite=strict" in set_cookie or "samesite=strict" in set_cookie.lower()

    cookie_jobs = client.get("/api/jobs")
    assert cookie_jobs.status_code == 200
    cookie_browse = client.get("/api/browse")
    assert cookie_browse.status_code == 200


def test_invalid_job_enums_return_422(tmp_data: Path, synth_video: Path):
    client = _client(tmp_data)
    for field, value in (("tts", "foo"), ("sync_mode", "zzz"), ("translator", "qq")):
        with synth_video.open("rb") as fh:
            data = {
                "tts": "stub",
                "translator": "stub",
                "backend": "stub",
                "device": "cpu",
                "sync_mode": "natural",
            }
            data[field] = value
            res = client.post("/api/jobs", data=data, files={"video": ("episode.mp4", fh, "video/mp4")})
        assert res.status_code == 422, (field, res.status_code, res.text)


def test_create_job_defaults_line_emotion_ref_true(tmp_data: Path, synth_video: Path):
    client = _client(tmp_data)
    with synth_video.open("rb") as fh:
        res = client.post(
            "/api/jobs",
            data={"tts": "stub", "translator": "stub", "backend": "stub", "device": "cpu"},
            files={"video": ("episode.mp4", fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    assert res.json()["config"]["use_line_emotion_ref"] is True


def test_requeued_jobs_are_resubmitted(tmp_data: Path, synth_video: Path):
    client = _client(tmp_data)
    with synth_video.open("rb") as fh:
        res = client.post(
            "/api/jobs",
            data={"tts": "stub", "translator": "stub", "backend": "stub", "device": "cpu"},
            files={"video": ("episode.mp4", fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    job_id = res.json()["id"]
    store = jobs_mod.get_store()
    job = store.get(job_id)
    assert job is not None
    # Wait until the original run finishes so the restart path is deterministic.
    import time

    deadline = time.time() + 60
    while time.time() < deadline and job.status not in {"completed", "failed"}:
        time.sleep(0.2)
        job = store.get(job_id)
    assert job is not None and job.status == "completed"

    job.status = "running"
    job.message = "Running"
    store._persist(job)
    jobs_mod._STORE = None
    restarted = jobs_mod.get_store()
    restored = restarted.get(job_id)
    assert restored is not None
    deadline = time.time() + 60
    while time.time() < deadline and restored.status not in {"completed", "failed"}:
        time.sleep(0.2)
        restored = restarted.get(job_id)
    assert restored is not None
    assert restored.status == "completed", restored.message


def test_app_js_avoids_innerhtml_for_untrusted_text(tmp_data: Path):
    client = _client(tmp_data)
    js = client.get("/static/app.js")
    assert js.status_code == 200
    text = js.text
    assert "textContent" in text
    assert "label.textContent" in text
    assert "message.textContent" in text
    assert "li.innerHTML" not in text
    assert "<div class=\"muted\">${job.message" not in text
    assert "promptForToken" in text
    assert "/api/auth" in text
    assert "withCredentials" in text


def test_job_with_custom_llm_url_and_no_key_never_gets_the_server_key(monkeypatch):
    """Settings validation refills a blank key from the environment; a job's own URL must not get it."""
    from autodub.config import Settings
    from autodub.server.jobs import settings_from_job_config

    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret")
    base = Settings()
    assert base.llm_api_key == "sk-server-secret"
    custom = settings_from_job_config(base, {"llm_base_url": "http://other.example/v1", "llm_api_key": ""})
    assert custom.llm_base_url == "http://other.example/v1"
    assert custom.llm_api_key == ""
    own = settings_from_job_config(base, {"llm_base_url": "http://other.example/v1", "llm_api_key": "mine"})
    assert own.llm_api_key == "mine"
    server = settings_from_job_config(base, {"llm_base_url": "", "llm_api_key": ""})
    assert server.llm_api_key == "sk-server-secret"


def test_serving_on_a_network_interface_needs_a_token(monkeypatch):
    from autodub.config import Settings
    import importlib

    server_app = importlib.import_module("autodub.server.app")

    assert Settings().host == "127.0.0.1"
    monkeypatch.delenv("AUTODUB_API_TOKEN", raising=False)
    monkeypatch.delenv("AUTODUB_ALLOW_OPEN", raising=False)
    assert server_app.serve_exposure_problem("127.0.0.1") is None
    assert server_app.serve_exposure_problem("localhost") is None
    assert "API token" in server_app.serve_exposure_problem("0.0.0.0")
    assert server_app.serve_exposure_problem("0.0.0.0", allow_open=True) is None
    monkeypatch.setenv("AUTODUB_API_TOKEN", "secret")
    assert server_app.serve_exposure_problem("0.0.0.0") is None


def test_serve_command_refuses_open_network_listen(monkeypatch):
    from typer.testing import CliRunner

    from autodub.cli import app

    monkeypatch.delenv("AUTODUB_API_TOKEN", raising=False)
    monkeypatch.delenv("AUTODUB_ALLOW_OPEN", raising=False)
    result = CliRunner().invoke(app, ["serve", "--host", "0.0.0.0", "--port", "9"])
    assert result.exit_code == 2
    assert "Refusing to listen" in result.stdout


def test_environment_key_only_goes_to_the_endpoint_it_was_set_up_for(monkeypatch):
    """Re-validating settings (chunk workers, apply_settings_overrides) must never refill a blank key for another host."""
    from autodub.config import Settings

    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret")
    monkeypatch.delenv("AUTODUB_LLM_BASE_URL", raising=False)
    assert Settings().llm_api_key == "sk-server-secret"
    assert Settings(llm_base_url="https://api.openai.com/v1").llm_api_key == "sk-server-secret"
    assert Settings(llm_base_url="http://other.example/v1").llm_api_key == ""
    again = Settings.model_validate(Settings(llm_base_url="http://other.example/v1").model_dump())
    assert again.llm_api_key == ""
    monkeypatch.setenv("AUTODUB_LLM_BASE_URL", "http://my-vllm:8000/v1")
    assert Settings().llm_api_key == "sk-server-secret" and Settings().llm_base_url == "http://my-vllm:8000/v1"


def test_ffmpeg_timeout_setting_reaches_the_pipeline(monkeypatch):
    from autodub import proc
    from autodub.config import Settings
    from autodub.pipeline import DubPipeline

    monkeypatch.setattr(proc, "_long_timeout", proc._long_timeout)
    DubPipeline(Settings(ffmpeg_timeout_s=1234.0))
    assert proc.long_timeout_s() == 1234.0
    monkeypatch.setenv("AUTODUB_FFMPEG_TIMEOUT_S", "4321")
    assert Settings().ffmpeg_timeout_s == 4321.0


def test_unused_environment_key_is_reported_not_silently_dropped(monkeypatch, caplog):
    import logging

    from autodub import config
    from autodub.config import Settings

    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret")
    monkeypatch.delenv("AUTODUB_LLM_BASE_URL", raising=False)
    config._WARNED_ENV_KEY_URLS.clear()
    with caplog.at_level(logging.WARNING, logger="autodub.config"):
        assert Settings(llm_base_url="http://runpod.example/v1").llm_api_key == ""
        Settings(llm_base_url="http://runpod.example/v1")
    messages = [r.getMessage() for r in caplog.records if "not sent to" in r.getMessage()]
    assert len(messages) == 1 and "--llm-api-key" in messages[0]


def test_prepare_pass_and_batch_use_the_ffmpeg_timeout_setting(monkeypatch, tmp_path):
    import pytest

    from autodub import chunks, proc
    from autodub.cli import app
    from autodub.config import Settings
    monkeypatch.setattr(proc, "_long_timeout", 28800.0)

    def stop(*a, **k):
        raise RuntimeError("stop after the timeout is set")

    monkeypatch.setattr(chunks, "run_extract", stop)
    with pytest.raises(RuntimeError):
        chunks.prepare_shared_voice_bank(tmp_path / "v.mp4", tmp_path / "w", Settings(ffmpeg_timeout_s=777.0))
    assert proc.long_timeout_s() == 777.0
    import typer.main

    batch = typer.main.get_command(app).commands["batch"]
    assert any("--ffmpeg-timeout-s" in getattr(p, "opts", []) for p in batch.params)
