from __future__ import annotations

import pytest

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


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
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
