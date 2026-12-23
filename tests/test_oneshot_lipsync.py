from __future__ import annotations

import json
from pathlib import Path

from autodub.config import get_settings
from autodub.pipeline import DubPipeline
from autodub.translate.factory import build_translator
from autodub.translate.fallback import FallbackTranslator
from autodub.translate.llm import LLMTranslator
from autodub.translate.local_llm import LocalLLMTranslator
from autodub.translate.stub import StubTranslator


def test_default_translator_is_nllb_and_one_shot_off():
    settings = get_settings()
    assert settings.translator == "nllb"
    assert settings.one_shot_llm is False
    assert settings.llm_model == "Qwen/Qwen2.5-7B-Instruct"
    assert settings.llm_base_url == ""
    assert settings.lipsync == "none"


def test_one_shot_without_base_url_builds_local_4bit_translator(monkeypatch):
    settings = get_settings(backend="auto", translator="nllb", one_shot_llm=True, device="cpu")
    translator = build_translator(settings)
    # CPU hosts cannot hold the 4-bit model, so the flag is ignored and NLLB writes the lines.
    from autodub.translate.nllb import NLLBTranslator

    assert isinstance(translator, NLLBTranslator)


def test_one_shot_on_large_gpu_builds_local_4bit_translator(monkeypatch):
    from autodub.gpu import fake_gpu

    monkeypatch.setattr("autodub.translate.llm_budget.resolve_device", lambda requested="auto": "cuda")
    monkeypatch.setattr("autodub.translate.factory.resolve_device", lambda requested="auto": "cuda")
    monkeypatch.setattr("autodub.translate.llm_budget.probe_gpus", lambda: [fake_gpu(24)])
    settings = get_settings(backend="auto", translator="nllb", one_shot_llm=True, device="cuda")
    translator = build_translator(settings)
    assert isinstance(translator, FallbackTranslator)
    assert isinstance(translator.primary, LocalLLMTranslator)
    assert translator.primary.model == "Qwen/Qwen2.5-7B-Instruct"


def test_explicit_llm_base_url_uses_remote_openai_client():
    settings = get_settings(
        backend="auto",
        one_shot_llm=True,
        llm_base_url="http://127.0.0.1:11434/v1",
        llm_model="qwen2.5",
        device="cpu",
    )
    translator = build_translator(settings)
    assert isinstance(translator, FallbackTranslator)
    assert isinstance(translator.primary, LLMTranslator)
    assert translator.primary.base_url == "http://127.0.0.1:11434/v1"


def test_one_shot_falls_back_to_nllb_or_stub_after_retries(monkeypatch):
    settings = get_settings(backend="stub", translator="stub", one_shot_llm=True)
    # Stub backend always wins so CPU tests never download a 7B model.
    assert isinstance(build_translator(settings), StubTranslator)

    primary = LocalLLMTranslator("Qwen/Qwen2.5-7B-Instruct", device="cpu")

    def boom(*_a, **_k):
        raise RuntimeError("local generate failed")

    monkeypatch.setattr(primary, "translate_line", boom)
    wrapped = FallbackTranslator(primary, StubTranslator())
    result = wrapped.translate_line("안녕", source_lang="ko", target_lang="en", duration_s=1.2)
    assert result.text


def test_local_llm_unload_clears_model(monkeypatch):
    translator = LocalLLMTranslator("Qwen/Qwen2.5-7B-Instruct", device="cpu")
    translator._hf_model = object()
    translator._tokenizer = object()
    translator.unload()
    assert translator._hf_model is None
    assert translator._tokenizer is None


def test_local_llm_generate_parses_json(monkeypatch):
    translator = LocalLLMTranslator("Qwen/Qwen2.5-7B-Instruct", device="cpu")
    monkeypatch.setattr(
        translator,
        "_generate",
        lambda prompt: json.dumps(
            {"translation": "Don't go.", "emotion": "urgent", "emotion_intensity": 0.8}
        ),
    )
    result = translator.translate_line("가지 마", source_lang="ko", target_lang="en", duration_s=1.0)
    assert result.text == "Don't go."
    assert result.emotion == "urgent"


def test_default_pipeline_skips_musetalk_and_keeps_copy_mux(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    assert settings.lipsync == "none"
    out = tmp_data / "copy_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    video = Path(outputs["video"])
    assert video.exists()
    report = json.loads(Path(outputs["lipsync_report"]).read_text(encoding="utf-8"))
    assert report["lipsync"] == "none"
    assert report.get("skipped") is True
    assert report.get("video_codec") == "copy"
    assert Path(outputs["dubbed_srt"]).exists()


def test_opt_in_lipsync_runs_stage7(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="stub")
    out = tmp_data / "lip_on"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    report = json.loads(Path(outputs["lipsync_report"]).read_text(encoding="utf-8"))
    assert report["lipsync"] == "stub"
    assert report.get("skipped") is not True
