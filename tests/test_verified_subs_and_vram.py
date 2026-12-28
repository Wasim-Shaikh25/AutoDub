from __future__ import annotations

import json
from pathlib import Path

from autodub.config import get_settings
from autodub.gpu import fake_gpu, plan_tts_workers
from autodub.models import DialogueSegment
from autodub.stages.qa import repair_translations_before_tts
from autodub.tts.parallel import synthesize_jobs_parallel
from autodub.tts.stub import StubTTS


class _BoomTranslator:
    def translate_line(self, *args, **kwargs):
        raise AssertionError("verified target subtitles must not be retranslated")

    def unload(self) -> None:
        return None


def test_verified_embedded_english_is_not_overwritten_by_nllb(tmp_path: Path):
    work = tmp_path / "work"
    (work / "stage2").mkdir(parents=True)
    (work / "stage4").mkdir(parents=True)
    (work / "stage2" / "subtitle_meta.json").write_text(
        json.dumps({"subtitle_mode": "embedded_target", "cue_count": 2}),
        encoding="utf-8",
    )
    segs = [
        DialogueSegment("seg_0000", 0.0, 2.2, "아가씨!", translated="Ma'am!", speaker="SPEAKER_00"),
        DialogueSegment(
            "seg_0053",
            3.0,
            6.4,
            "피디님",
            translated="Mr. PD, they want us to cut the feed for a second.",
            speaker="SPEAKER_01",
        ),
    ]
    settings = get_settings(backend="stub", translator="stub", device="cpu", source_lang="ko", target_lang="en")
    repaired, flags = repair_translations_before_tts(work, segs, settings, translator=_BoomTranslator())
    assert repaired[0].translated == "Ma'am!"
    assert repaired[1].translated.startswith("Mr. PD")
    assert flags == []


def test_retry_pool_obeys_vram_clamp(monkeypatch, tmp_path: Path):
    settings = get_settings(backend="auto", tts="chatterbox-turbo", translator="stub", device="cuda")
    spawned: list[int] = []

    def fake_probe():
        return [fake_gpu(20.0, name="NVIDIA RTX 4000 Ada", free_gb=9.16)]

    def fake_plan(*args, **kwargs):
        return plan_tts_workers(
            fake_probe(),
            backend="chatterbox-turbo",
            device="cuda",
            pending=4,
            ram_limit_gb=256,
            ram_available_gb=256,
        )

    def fake_run_pool(jobs, settings, workers, on_complete=None):
        spawned.append(int(workers))
        rows = []
        for job in jobs:
            StubTTS().synthesize(job["text"], Path(job["output"]), language="en")
            rows.append({"id": job["id"], "ok": True, "path": job["output"], "oom": False})
        return rows

    monkeypatch.setattr("autodub.tts.parallel.probe_gpus", fake_probe)
    monkeypatch.setattr("autodub.tts.parallel.plan_tts_workers", fake_plan)
    monkeypatch.setattr("autodub.tts.parallel._run_pool", fake_run_pool)
    jobs = []
    for i in range(4):
        jobs.append(
            {
                "id": f"seg_{i:04d}",
                "text": "Please stay with me tonight.",
                "output": str(tmp_path / f"line_{i}.wav"),
                "language": "en",
            }
        )
    synthesize_jobs_parallel(jobs, settings, workers=4, tts=None)
    assert spawned, "retry pool should spawn workers"
    assert spawned[0] <= 2
    plan = fake_plan()
    assert plan.clamped <= 2
    assert spawned[0] <= plan.clamped
