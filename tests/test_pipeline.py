from __future__ import annotations

import json
from pathlib import Path

from autodub.batch import run_batch
from autodub.config import get_settings
from autodub.pipeline import DubPipeline


def test_stub_pipeline_end_to_end(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "episode_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    video = Path(outputs["video"])
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    assert video.exists()
    assert Path(outputs["original_srt"]).exists()
    assert Path(outputs["dubbed_srt"]).read_text(encoding="utf-8").strip()
    assert report["segments"]
    assert report.get("subtitle_mode") == "none"
    for seg in report["segments"]:
        assert "stretch_ratio" in seg
        assert "rewrite_count" in seg
        assert "emotion" in seg
        assert "emotion_intensity" in seg
        assert "layer" in seg
        assert "original_db" in seg
        assert "target_db" in seg
        assert "original_text" in seg
        assert "rewritten_text" in seg
        assert "raw_duration" in seg
        assert seg["placed_end"] >= seg["placed_start"]
        assert 0.92 - 1e-6 <= float(seg["speed_factor"]) <= 1.08 + 1e-6


def test_batch_chunk_routing_uses_season_voice_bank(tmp_data: Path, monkeypatch):
    season = tmp_data / "season"
    season.mkdir()
    (season / "ep01.mp4").write_bytes(b"episode")
    seen: dict[str, str] = {}

    def fake_chunked(video, output_dir, settings, **kwargs):
        seen["bank"] = str(kwargs.get("voice_bank_dir"))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return {"merged": {}}

    monkeypatch.setattr("autodub.audio.ffmpeg.probe_duration", lambda _path: 800.0)
    monkeypatch.setattr("autodub.chunks.run_chunked_episode", fake_chunked)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", chunks="auto")
    out = tmp_data / "season_out"
    summary = run_batch(season, out, settings, resume=False)
    assert summary["episodes"] == 1
    assert seen["bank"] == str(out / "voice_bank")


def test_batch_records_a_failed_chunked_episode(tmp_data: Path, monkeypatch):
    season = tmp_data / "season"
    season.mkdir()
    (season / "ep01.mp4").write_bytes(b"episode")
    out = tmp_data / "season_out"
    stale = out / "ep01"
    stale.mkdir(parents=True)
    (stale / "ep01.dubbed.mp4").write_bytes(b"stale")

    def boom(*_args, **_kwargs):
        raise RuntimeError("chunk failed")

    monkeypatch.setattr("autodub.audio.ffmpeg.probe_duration", lambda _path: 800.0)
    monkeypatch.setattr("autodub.chunks.run_chunked_episode", boom)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", chunks="auto")
    summary = run_batch(season, out, settings, resume=True)
    assert summary["failed"] == 1
    assert summary["results"][0]["failed"] is True
    assert "chunk failed" in summary["results"][0]["error"]
    assert summary["results"][0]["video"] == ""


def test_batch_two_episodes(tmp_data: Path, synth_video: Path):
    season = tmp_data / "season"
    season.mkdir()
    ep1 = season / "ep01.mp4"
    ep2 = season / "ep02.mp4"
    ep1.write_bytes(synth_video.read_bytes())
    ep2.write_bytes(synth_video.read_bytes())
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "season_out"
    summary = run_batch(season, out, settings, resume=True)
    assert summary["episodes"] == 2
    assert (out / "batch_summary.json").exists()
    assert (out / "voice_bank").exists()
    assert (out / "ep01" / "ep01.dubbed.mp4").exists()
    assert (out / "ep02" / "ep02.dubbed.mp4").exists()
