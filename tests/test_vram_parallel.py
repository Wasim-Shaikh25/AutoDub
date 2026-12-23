from __future__ import annotations

from pathlib import Path

import pytest

from autodub.config import get_settings
from autodub.gpu import (
    auto_lipsync_batch_size,
    auto_lipsync_workers,
    auto_tts_workers,
    auto_whisper_batch_size,
    fake_gpu,
    gpu_assignments,
    lipsync_workers_for_gpu,
    parse_gpu_setting,
    parse_worker_setting,
    plan_tts_workers,
    resolve_selected_gpus,
    resolve_worker_count,
    step_down_workers,
    tts_workers_for_gpu,
)
from autodub.lipsync.base import LipSyncJob
from autodub.lipsync.parallel import sync_windows_parallel
from autodub.retry import retry_call
from autodub.sync.engine import SyncConfig, line_fits_window
from autodub.tts.cache import load_cached_segment, save_cached_segment, segment_fingerprint
from autodub.tts.chatterbox import ChatterboxTTSBackend
from autodub.tts.parallel import synthesize_jobs_parallel
from autodub.tts.stub import StubTTS
from tests.conftest import write_tone


def test_tts_worker_sizing_across_gpu_classes():
    assert tts_workers_for_gpu(8) == 1
    assert tts_workers_for_gpu(12) == 2
    assert tts_workers_for_gpu(16) == 3
    assert tts_workers_for_gpu(24) == 5
    assert tts_workers_for_gpu(40) == 9
    assert tts_workers_for_gpu(48) == 11
    assert 8 <= tts_workers_for_gpu(48) <= 12
    assert tts_workers_for_gpu(80) == 16
    assert tts_workers_for_gpu(48, backend="indextts2") == 7


def test_lipsync_worker_sizing_across_gpu_classes():
    assert lipsync_workers_for_gpu(8) == 1
    assert lipsync_workers_for_gpu(12) == 1
    assert lipsync_workers_for_gpu(16) == 2
    assert lipsync_workers_for_gpu(24) == 3
    assert lipsync_workers_for_gpu(48) == 7
    assert lipsync_workers_for_gpu(80) == 10
    assert lipsync_workers_for_gpu(48, backend="latentsync") == 5
    assert lipsync_workers_for_gpu(24, backend="wav2lip") == 5


def test_cpu_fallback_is_one_worker():
    assert auto_tts_workers([], backend="chatterbox", device="cpu") == 1
    assert auto_tts_workers([], backend="stub", device="cuda") == 1
    assert auto_lipsync_workers([], backend="musetalk", device="cpu") == 1
    assert auto_whisper_batch_size("cpu") == 4
    assert auto_lipsync_batch_size(16, device="cpu") == 16
    assert auto_lipsync_batch_size(0, device="cuda", gpus=[fake_gpu(48)]) == 32


def test_auto_workers_use_injected_48gb_a40():
    gpus = [fake_gpu(48, name="NVIDIA A40")]
    # VRAM would allow 11 Chatterbox workers; a 9-vCPU RunPod A40 clamps to 9.
    assert auto_tts_workers(gpus, backend="chatterbox", device="cuda", cpu_count=9) == 9
    assert auto_tts_workers(gpus, backend="chatterbox", device="cuda", cpu_count=32) == 11
    assert auto_lipsync_workers(gpus, backend="musetalk", device="cuda", cpu_count=32) == 7
    shared = auto_tts_workers(gpus, backend="chatterbox", device="cuda", chunk_workers=2, cpu_count=32)
    assert shared == 5
    assert auto_tts_workers(gpus, backend="chatterbox", device="cuda", cpu_count=32, pending=4) == 4


def test_auto_workers_scale_on_80gb_and_do_not_halve_cpu():
    gpus = [fake_gpu(80, name="NVIDIA A100")]
    assert auto_tts_workers(gpus, backend="chatterbox", device="cuda", cpu_count=32) == 16
    # 9-vCPU hosts must still be allowed 9 workers, not cpu_count // 2.
    assert auto_tts_workers([fake_gpu(48)], backend="chatterbox", device="cuda", cpu_count=9) == 9


def test_multi_gpu_worker_distribution():
    gpus = [fake_gpu(24, index=0, name="A"), fake_gpu(24, index=1, name="B")]
    plan = plan_tts_workers(gpus, backend="chatterbox", device="cuda", cpu_count=16)
    assert plan.clamped == 10
    assert plan.per_gpu[0] == 5
    assert plan.per_gpu[1] == 5
    assigned = gpu_assignments(plan.clamped, gpus, per_gpu=plan.per_gpu)
    assert assigned.count(0) == 5
    assert assigned.count(1) == 5
    dual48 = [fake_gpu(48, index=0), fake_gpu(48, index=1)]
    plan48 = plan_tts_workers(dual48, backend="chatterbox", device="cuda", cpu_count=32)
    assert plan48.per_gpu[0] == 11
    assert plan48.per_gpu[1] == 11
    assert plan48.clamped == 22
    selected = resolve_selected_gpus("1", dual48)
    assert [gpu.index for gpu in selected] == [1]
    assert parse_gpu_setting("all") == "all"
    assert parse_gpu_setting("0,1") == "0,1"


def test_oom_step_down_is_gradual():
    assert step_down_workers(9) == 7
    assert step_down_workers(2) == 1
    assert step_down_workers(1) == 1


def test_worker_setting_parser():
    assert parse_worker_setting("auto") == "auto"
    assert parse_worker_setting(4) == "4"
    assert resolve_worker_count("auto", 6) == 6
    assert resolve_worker_count("2", 6) == 2
    settings = get_settings(tts_workers="auto", lipsync_workers=3)
    assert settings.tts_workers == "auto"
    assert settings.lipsync_workers == "3"
    assert settings.max_rewrite_attempts == 1


def test_natural_timing_accepts_line_that_fits_borrowed_window():
    natural = SyncConfig(mode="natural")
    exact = SyncConfig(mode="exact")
    # 2.22s speech in a 2.00s window that can borrow 0.40s of silence.
    assert line_fits_window(2.22, 2.40, natural)
    assert not line_fits_window(2.80, 2.40, natural)
    # Short lines stay natural; they are not rewritten fuller.
    assert line_fits_window(1.10, 2.40, natural)
    assert not line_fits_window(1.10, 2.00, exact)


def test_stage5_disk_cache_and_fingerprint_mismatch(tmp_path: Path):
    wav = write_tone(tmp_path / "src.wav", 0.4)
    fingerprint = segment_fingerprint(
        text="Hello there.",
        speaker="SPEAKER_00",
        emotion="neutral",
        emotion_intensity=0.4,
        tts="stub",
        target_lang="en",
        sample_rate=44100,
        exaggeration=0.5,
        cfg_weight=0.5,
    )
    save_cached_segment(
        tmp_path,
        "seg_0000",
        wav_src=wav,
        fingerprint=fingerprint,
        text="Hello there.",
        speaker="SPEAKER_00",
        duration=0.4,
        rewrite_count=0,
    )
    hit = load_cached_segment(tmp_path, "seg_0000", fingerprint)
    assert hit is not None
    assert hit["text"] == "Hello there."
    miss = load_cached_segment(tmp_path, "seg_0000", fingerprint + "x")
    assert miss is None


def test_parallel_tts_jobs_keep_input_order(tmp_data: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", tts_workers=2)
    jobs = []
    for i, text in enumerate(["Hello there friend", "Stay with me", "Don't go now"]):
        jobs.append(
            {
                "id": f"seg_{i:04d}",
                "text": text,
                "output": str(tmp_data / f"line_{i}.wav"),
                "language": "en",
                "speaker_ref": "",
                "emotion_ref": "",
                "exaggeration": 0.5,
                "cfg_weight": 0.5,
                "emotion": "neutral",
                "emotion_intensity": 0.4,
                "target_duration": 1.0,
            }
        )
    results = synthesize_jobs_parallel(jobs, settings, workers=2)
    assert [row["id"] for row in results] == ["seg_0000", "seg_0001", "seg_0002"]
    for row in results:
        assert row["ok"] is True
        assert Path(row["path"]).exists()


def test_chatterbox_retries_transient_generate_errors(tmp_path: Path):
    class BoomThenOk:
        sr = 24000

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, text, language_id=None, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise IndexError("sample index out of range")
            import numpy as np

            return np.zeros(2400, dtype=np.float32)

    backend = ChatterboxTTSBackend(device="cpu")
    backend._model = BoomThenOk()
    backend._multilingual = True
    out = tmp_path / "line.wav"
    backend.synthesize("Hello there.", out, language="en")
    assert out.exists()
    assert backend._model.calls == 3


def test_retry_call_recovers_then_stops():
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("transient cuda sampling error")
        return "ok"

    assert retry_call(flaky, attempts=4, backoff_s=0.0, label="flaky") == "ok"
    assert state["n"] == 3

    def always():
        raise RuntimeError("still broken")

    try:
        retry_call(always, attempts=2, backoff_s=0.0, label="always")
        raise AssertionError("expected retry_call to raise")
    except RuntimeError as exc:
        assert "still broken" in str(exc)


def test_parallel_lipsync_windows_keep_order(tmp_path: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="stub", lipsync_workers=2)
    jobs = []
    for i in range(3):
        jobs.append(
            LipSyncJob(
                video_path=synth_video,
                audio_path=synth_video,
                output_path=tmp_path / f"win_{i}.mp4",
                start=0.0,
                end=0.4,
                fps=25.0,
            )
        )
    results = sync_windows_parallel(jobs, settings, workers=2)
    assert len(results) == 3
    for path in results:
        assert Path(path).exists()


def test_stage5_resume_skips_cached_line(tmp_data: Path, synth_video: Path):
    from autodub.pipeline import DubPipeline
    from autodub.stages.synthesize import run_synthesize

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="none")
    out = tmp_data / "resume_out"
    work = out / "work"
    pipe = DubPipeline(settings)
    pipe.run(synth_video, out, work_dir=work, resume=False, stop_after=4)
    report = run_synthesize(work, settings)
    cached = list((work / "stage5").glob("seg_*.wav"))
    assert cached
    first = cached[0]
    stamp = first.stat().st_mtime
    report2 = run_synthesize(work, settings)
    assert report2["cached_segments"]
    assert first.stat().st_mtime == stamp
    assert report["segments"]


def test_parallel_tts_oom_steps_down_and_keeps_finished_wavs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    jobs = []
    for i, text in enumerate(["Hello there friend", "Stay with me", "Don't go now", "Wait here please"]):
        jobs.append(
            {
                "id": f"seg_{i:04d}",
                "text": text,
                "output": str(tmp_path / f"line_{i}.wav"),
                "language": "en",
                "speaker_ref": "",
                "emotion_ref": "",
                "exaggeration": 0.5,
                "cfg_weight": 0.5,
                "emotion": "neutral",
                "emotion_intensity": 0.4,
                "target_duration": 1.0,
            }
        )
    seen: list[tuple[int, tuple[str, ...]]] = []

    def fake_pool(batch, settings, workers):
        seen.append((workers, tuple(job["id"] for job in batch)))
        rows = []
        for i, job in enumerate(batch):
            path = Path(job["output"])
            if workers > 1 and i > 0:
                rows.append({"id": job["id"], "ok": False, "error": "CUDA out of memory", "oom": True})
                continue
            path.write_bytes(b"RIFF" + b"\x00" * 64)
            rows.append({"id": job["id"], "ok": True, "path": str(path), "oom": False})
        return rows

    monkeypatch.setattr("autodub.tts.parallel._run_pool", fake_pool)
    settings = get_settings(backend="auto", tts="chatterbox", translator="stub", device="cuda", tts_workers=4)
    results = synthesize_jobs_parallel(jobs, settings, workers=4)
    assert [row["id"] for row in results] == [job["id"] for job in jobs]
    assert seen[0][0] == 4
    assert seen[1][0] == 3  # 25% step-down from 4
    # Finished wavs from the first attempt are not resubmitted.
    assert "seg_0000" not in seen[1][1]
    for job in jobs:
        assert Path(job["output"]).exists()


def test_stage5_releases_main_process_vram_and_preps_in_parallel(tmp_data: Path, synth_video: Path, monkeypatch: pytest.MonkeyPatch):
    from autodub.pipeline import DubPipeline
    from autodub.stages import synthesize as synth_mod

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="none")
    out = tmp_data / "prep_out"
    work = out / "work"
    DubPipeline(settings).run(synth_video, out, work_dir=work, resume=False, stop_after=4)

    released: list[str] = []
    monkeypatch.setattr(synth_mod, "release_cuda_memory", lambda reason="": released.append(reason) or {})

    pools: list[int] = []
    real_pool = synth_mod.ThreadPoolExecutor

    class SpyPool(real_pool):
        def __init__(self, *args, **kwargs):
            pools.append(int(kwargs.get("max_workers") or (args[0] if args else 1)))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(synth_mod, "ThreadPoolExecutor", SpyPool)
    report = synth_mod.run_synthesize(work, settings)
    assert released and "Stage 5" in released[0]
    assert pools and pools[0] >= 1
    assert report["segments"]


def test_api_gpus_cpu_fallback(tmp_data: Path, monkeypatch: pytest.MonkeyPatch):
    from autodub.server.app import app
    from fastapi.testclient import TestClient

    monkeypatch.setattr("autodub.gpu.probe_gpus", lambda: [])
    client = TestClient(app)
    res = client.get("/api/gpus")
    assert res.status_code == 200
    payload = res.json()
    assert payload["ok"] is True
    assert payload["cpu_only"] is True
    assert payload["gpus"] == []


def test_api_gpus_reports_inventory(tmp_data: Path, monkeypatch: pytest.MonkeyPatch):
    from autodub.server.app import app
    from fastapi.testclient import TestClient

    monkeypatch.setattr(
        "autodub.gpu.probe_gpus",
        lambda: [fake_gpu(48, name="NVIDIA A40", utilization_pct=78.0)],
    )
    client = TestClient(app)
    payload = client.get("/api/gpus").json()
    assert payload["cpu_only"] is False
    assert payload["gpus"][0]["name"] == "NVIDIA A40"
    assert payload["gpus"][0]["total_mib"] > 0
    assert payload["gpus"][0]["utilization_pct"] == 78.0
    assert payload["gpus"][0]["recommended_tts_workers"] == 11
