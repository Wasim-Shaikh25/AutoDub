from __future__ import annotations

from pathlib import Path

from autodub.config import get_settings
from autodub.gpu import (
    can_run_local_llm,
    effective_tts_workers_with_llm,
    fake_gpu,
    tts_workers_for_gpu,
)
from autodub.pipeline import DubPipeline
from autodub.stages.synthesize import _pause_tts_for_llm, _translator_uses_local_llm
from autodub.translate.factory import build_translator
from autodub.translate.fallback import FallbackTranslator
from autodub.translate.llm_budget import apply_llm_vram_guard, local_llm_allowed
from autodub.translate.local_llm import LocalLLMTranslator
from autodub.translate.nllb import NLLBTranslator


def test_can_run_local_llm_vram_floor():
    assert not can_run_local_llm(0.0, 0.0)
    assert not can_run_local_llm(6.0, 6.0)
    assert not can_run_local_llm(8.0, 8.0)
    assert not can_run_local_llm(12.0, 7.4)
    assert can_run_local_llm(12.0, 7.5)
    assert can_run_local_llm(24.0, 20.0)
    assert can_run_local_llm(48.0, 40.0)


def test_one_shot_and_llm_verify_ignored_on_cpu_and_small_gpus(monkeypatch):
    cpu = get_settings(backend="auto", translator="nllb", one_shot_llm=True, llm_verify=True, device="cpu")
    apply_llm_vram_guard(cpu)
    assert cpu.one_shot_llm is False
    assert cpu.llm_verify is False
    assert cpu.translator == "nllb"
    translator = build_translator(get_settings(backend="auto", one_shot_llm=True, device="cpu"))
    assert isinstance(translator, NLLBTranslator)

    monkeypatch.setattr("autodub.translate.llm_budget.resolve_device", lambda requested="auto": "cuda")
    for total in (6.0, 8.0):
        settings = get_settings(backend="auto", one_shot_llm=True, llm_verify=True, device="cuda")
        apply_llm_vram_guard(settings, gpus=[fake_gpu(total)], total_vram_gib=total, free_vram_gib=total)
        assert settings.one_shot_llm is False
        assert settings.llm_verify is False
        allowed, reason = local_llm_allowed(
            get_settings(backend="auto", device="cuda"),
            total_vram_gib=total,
            free_vram_gib=total,
        )
        assert not allowed
        assert "GiB" in reason


def test_local_llm_allowed_on_12_24_48_gb(monkeypatch):
    monkeypatch.setattr("autodub.translate.llm_budget.resolve_device", lambda requested="auto": "cuda")
    for total, free in ((12.0, 10.0), (24.0, 20.0), (48.0, 40.0)):
        settings = get_settings(backend="auto", one_shot_llm=True, device="cuda")
        allowed, reason = local_llm_allowed(settings, total_vram_gib=total, free_vram_gib=free)
        assert allowed, reason
        apply_llm_vram_guard(settings, total_vram_gib=total, free_vram_gib=free)
        assert settings.one_shot_llm is True


def test_effective_tts_workers_subtract_llm_footprint():
    assert effective_tts_workers_with_llm(8, llm_loaded=False) == tts_workers_for_gpu(8)
    assert effective_tts_workers_with_llm(12, llm_loaded=False) == tts_workers_for_gpu(12)
    assert effective_tts_workers_with_llm(24, llm_loaded=False) == tts_workers_for_gpu(24)
    assert effective_tts_workers_with_llm(48, llm_loaded=False) == tts_workers_for_gpu(48)
    assert effective_tts_workers_with_llm(8, llm_loaded=True) <= tts_workers_for_gpu(8)
    assert effective_tts_workers_with_llm(12, llm_loaded=True) < tts_workers_for_gpu(12) or tts_workers_for_gpu(12) == 1
    assert effective_tts_workers_with_llm(24, llm_loaded=True) < tts_workers_for_gpu(24)
    assert effective_tts_workers_with_llm(48, llm_loaded=True) < tts_workers_for_gpu(48)
    assert effective_tts_workers_with_llm(24, llm_loaded=True) == tts_workers_for_gpu(24 - 6.5)
    assert effective_tts_workers_with_llm(48, llm_loaded=True) == tts_workers_for_gpu(48 - 6.5)


def test_stage4_unloads_llm_before_stage5(tmp_data: Path, synth_video: Path, monkeypatch):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "unload_out"
    work = out / "work"
    released: list[str] = []

    def spy(reason: str = ""):
        released.append(reason)
        return {}

    monkeypatch.setattr("autodub.stages.translate.release_cuda_memory", spy)
    monkeypatch.setattr("autodub.pipeline.release_cuda_memory", spy)
    monkeypatch.setattr("autodub.layering.pipeline.release_cuda_memory", spy)
    DubPipeline(settings).run(synth_video, out, work_dir=work, resume=False, stop_after=5)
    assert any("Stage 4" in reason for reason in released)
    assert any("Stage 5" in reason for reason in released)


def test_stage5_pauses_tts_workers_around_local_llm_rewrite(monkeypatch):
    settings = get_settings(backend="auto", tts="chatterbox", translator="llm", one_shot_llm=True, device="cpu")
    llm = LocalLLMTranslator("Qwen/Qwen2.5-7B-Instruct", device="cpu")
    wrapped = FallbackTranslator(llm, llm)
    assert _translator_uses_local_llm(wrapped, settings)
    paused = {"n": 0}

    class Dummy:
        def unload(self):
            paused["n"] += 1

    monkeypatch.setattr("autodub.stages.synthesize.release_cuda_memory", lambda reason="": {})
    result = _pause_tts_for_llm(Dummy(), workers=4, settings=settings)
    assert result is None
    assert paused["n"] == 1


def test_unload_moves_torch_modules_to_cpu_even_if_caller_keeps_them(monkeypatch):
    import types

    from autodub import vram

    moved = []

    class FakeModule:
        def cpu(self):
            moved.append(1)
            return self

    fake_torch = types.SimpleNamespace(nn=types.SimpleNamespace(Module=FakeModule))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    released = []
    monkeypatch.setattr(vram, "release_cuda_memory", lambda reason="": released.append(reason))
    vram.unload(FakeModule(), object())
    assert moved == [1] and released == ["unload"]


def test_unload_also_moves_torch_modules_held_by_a_wrapper(monkeypatch):
    import sys
    import types

    from autodub import vram

    moved = []

    class FakeModule:
        def __init__(self, name):
            self.name = name

        def cpu(self):
            moved.append(self.name)
            return self

    class Wrapper:  # like ChatterboxTTS: not an nn.Module itself, holds t3 / s3gen / ve
        def __init__(self):
            self.t3, self.s3gen, self.ve, self.sr = FakeModule("t3"), FakeModule("s3gen"), FakeModule("ve"), 24000

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(nn=types.SimpleNamespace(Module=FakeModule)))
    monkeypatch.setattr(vram, "release_cuda_memory", lambda reason="": None)
    vram.unload(Wrapper(), 5, "text")
    assert moved == ["t3", "s3gen", "ve"]
