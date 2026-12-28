from __future__ import annotations

from autodub.chunks import plan_chunks
from autodub.gpu import fake_gpu, plan_chunk_workers
from autodub.model_pool import keep_models, release_all, set_keep_models


def test_plan_chunks_never_cuts_inside_speech():
    spans = [(10.0, 40.0), (50.0, 90.0), (100.0, 150.0), (200.0, 260.0), (300.0, 360.0)]
    chunks = plan_chunks(400.0, chunk_seconds=120.0, speech_spans=spans)
    assert chunks[0]["start"] == 0.0
    assert chunks[-1]["end"] == 400.0
    for chunk in chunks[:-1]:
        cut = chunk["end"]
        assert not any(a + 0.05 < cut < b - 0.05 for a, b in spans)


def test_chunk_workers_fall_back_when_vram_is_tight():
    tight = plan_chunk_workers(
        [fake_gpu(24, free_gb=10)],
        device="cuda",
        backend="chatterbox-turbo",
        requested="auto",
        ram_available_gb=16,
        pending=8,
        cpu_count=8,
    )
    assert tight.clamped == 1
    assert tight.sequential

    roomy = plan_chunk_workers(
        [fake_gpu(80, free_gb=70)],
        device="cuda",
        backend="chatterbox-turbo",
        requested="auto",
        ram_available_gb=64,
        pending=8,
        cpu_count=16,
    )
    assert roomy.clamped >= 1
    assert roomy.vram_workers >= 1


def test_stub_chunk_workers_are_ram_sized():
    plan = plan_chunk_workers(
        device="cpu",
        backend="stub",
        requested="auto",
        ram_available_gb=48,
        pending=6,
        cpu_count=8,
    )
    assert plan.clamped >= 1
    assert plan.clamped <= 4


def test_model_keep_alive_flag_roundtrip():
    set_keep_models(True)
    assert keep_models() is True
    release_all()
    assert keep_models() is False
