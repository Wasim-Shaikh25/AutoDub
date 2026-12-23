from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autodub.chunks import merge_chunks, run_chunked_episode
from autodub.cli import app
from autodub.config import get_settings
from autodub.pipeline import DubPipeline
from autodub.server import jobs as jobs_mod
from autodub.server.app import app as web_app

runner = CliRunner()


def test_audio_only_defaults_off():
    settings = get_settings()
    assert settings.audio_only is False


def test_cli_audio_only_flag_sets_settings_and_overrides_lipsync(tmp_data: Path, synth_video: Path, monkeypatch):
    captured: dict[str, object] = {}

    def fake_run(self, video, output, **kwargs):
        captured["audio_only"] = self.settings.audio_only
        captured["lipsync"] = self.settings.lipsync
        out = Path(output)
        audio = out / "episode.dubbed.m4a"
        audio.write_bytes(b"fake")
        return {"dubbed_audio": str(audio)}

    monkeypatch.setattr(DubPipeline, "run", fake_run)
    out = tmp_data / "cli_audio"
    result = runner.invoke(
        app,
        [
            "dub",
            str(synth_video),
            "--audio-only",
            "--lip-sync",
            "--lipsync",
            "musetalk",
            "--backend",
            "stub",
            "--tts",
            "stub",
            "--translator",
            "stub",
            "--device",
            "cpu",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert captured["audio_only"] is True
    assert captured["lipsync"] == "musetalk"
    combined = (result.stdout or "") + (result.stderr or "")
    assert "audio-only" in combined.lower() or "dubbed_audio" in combined


def test_audio_only_pipeline_skips_mux_and_lipsync(tmp_data: Path, synth_video: Path, monkeypatch, caplog):
    def boom_mux(*_a, **_k):
        raise AssertionError("video mux must be skipped in audio-only mode")

    def boom_lipsync(*_a, **_k):
        raise AssertionError("lip-sync backend must not load in audio-only mode")

    monkeypatch.setattr("autodub.stages.assemble.mux_video", boom_mux)
    monkeypatch.setattr("autodub.stages.lipsync.build_lipsync", boom_lipsync)
    settings = get_settings(
        backend="stub",
        tts="stub",
        translator="stub",
        device="cpu",
        audio_only=True,
        lipsync="stub",
    )
    out = tmp_data / "audio_only_out"
    with caplog.at_level("INFO"):
        outputs = DubPipeline(settings).run(synth_video, out, resume=False)

    primary = Path(outputs["dubbed_audio"])
    assert primary.exists()
    assert primary.suffix in {".m4a", ".wav"}
    assert Path(outputs["mixed_wav"]).exists()
    assert Path(outputs["dubbed_srt"]).exists()
    assert Path(outputs["sync_report"]).exists()
    assert "video" not in outputs or not outputs.get("video")
    assert not (out / "episode.dubbed.mp4").exists()
    assert not list(out.glob("*.dubbed.mp4"))
    assert not list(out.glob("*.dubbed.mkv"))
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    assert report.get("audio_only") is True
    lipsync_report = json.loads(Path(outputs["lipsync_report"]).read_text(encoding="utf-8"))
    assert lipsync_report["skipped"] is True
    assert lipsync_report["reason"] == "audio-only mode is active"
    assert lipsync_report["requested_lipsync"] == "stub"
    assert "audio-only mode is active" in caplog.text
    assert "Lip-sync skipped because audio-only mode is active" in caplog.text


def test_audio_only_chunk_merge_writes_audio_without_video(tmp_data: Path, synth_video: Path):
    settings = get_settings(
        backend="stub",
        tts="stub",
        translator="stub",
        device="cpu",
        audio_only=True,
        lipsync="stub",
    )
    out = tmp_data / "chunked_audio"
    summary = run_chunked_episode(synth_video, out, settings, chunk_seconds=3.0, workers=1, resume=False)
    merged = summary["merged"]
    assert merged.get("dubbed_audio")
    assert Path(merged["dubbed_audio"]).exists()
    assert Path(merged["mixed_wav"]).exists()
    assert Path(merged["dubbed_srt"]).exists()
    assert not merged.get("video")
    assert not (out / f"{synth_video.stem}.dubbed.mp4").exists()


def test_merge_chunks_audio_only_flag(tmp_path: Path):
    from tests.conftest import write_tone

    root = tmp_path / "chunks"
    for i, start in enumerate((0.0, 3.0)):
        chunk = root / f"chunk_{i:03d}"
        chunk.mkdir(parents=True)
        srt = chunk / "c.dubbed.srt"
        srt.write_text("1\n00:00:00,400 --> 00:00:01,200\nHello\n", encoding="utf-8")
        wav = chunk / "c.wav"
        write_tone(wav, 3.0, freq=220 + i * 40)
        meta = {
            "index": i,
            "start": start,
            "end": start + 3.0,
            "outputs": {"dubbed_srt": str(srt), "mixed_wav": str(wav), "dubbed_audio": str(wav), "video": ""},
        }
        (chunk / "chunk_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    merged = merge_chunks(root, "episode", duration=6.0, audio_only=True)
    assert Path(merged["dubbed_audio"]).exists()
    assert Path(merged["mixed_wav"]).exists()
    assert Path(merged["dubbed_srt"]).exists()
    assert not merged.get("video")
    assert not (root / "episode.dubbed.mp4").exists()


def test_web_ui_audio_only_job_returns_audio(tmp_data: Path, synth_video: Path):
    jobs_mod._STORE = None
    client = TestClient(web_app)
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
                "audio_only": "true",
                "lip_sync": "true",
                "lipsync": "musetalk",
            },
            files={"video": ("episode.mp4", fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["config"]["audio_only"] is True
    assert payload["config"]["lipsync"] == "none"
    job_id = payload["id"]
    deadline = time.time() + 60
    status = "queued"
    job = {}
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        status = job["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.3)
    assert status == "completed", job
    outputs = job["outputs"]
    assert outputs.get("dubbed_audio")
    assert Path(outputs["dubbed_audio"]).exists()
    assert Path(outputs["mixed_wav"]).exists()
    assert not outputs.get("video")
    audio = client.get(f"/api/jobs/{job_id}/download/audio")
    assert audio.status_code == 200
    wav = client.get(f"/api/jobs/{job_id}/download/mixed_wav")
    assert wav.status_code == 200
    video = client.get(f"/api/jobs/{job_id}/download/video")
    assert video.status_code == 404
