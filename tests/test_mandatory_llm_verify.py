from __future__ import annotations

import pytest

import logging
from pathlib import Path

import typer
from typer.testing import CliRunner

from autodub.cli import app
from autodub.config import get_settings
from autodub.gpu import fake_gpu
from autodub.models import DialogueSegment
from autodub.stages.transcribe import save_segments
from autodub.stages.translate import run_translate
from autodub.subtitles.meta import save_subtitle_meta
from autodub.translate.stub import StubTranslator


class _NllbLike(StubTranslator):
    name = "nllb-like"

    def translate(self, text: str, *, source_lang: str, target_lang: str, duration_s: float, speaker: str = "") -> str:
        if "가지" in text:
            return "가지 마 please"
        return super().translate(text, source_lang=source_lang, target_lang=target_lang, duration_s=duration_s, speaker=speaker)


class _RepairLLM(StubTranslator):
    name = "repair-llm"

    def __init__(self, repaired: str = "Don't go, please.") -> None:
        self.repaired = repaired
        self.calls = 0
        self.unloaded = False

    def repair_translation(self, source_text: str, current_translation: str, **kwargs) -> str:
        self.calls += 1
        return self.repaired

    def unload(self) -> None:
        self.unloaded = True


class _OneShotLLM(StubTranslator):
    name = "one-shot-llm"

    def __init__(self) -> None:
        self.calls = 0
        self.unloaded = False

    def translate(self, text: str, *, source_lang: str, target_lang: str, duration_s: float, speaker: str = "") -> str:
        self.calls += 1
        return "Don't go, please."

    def unload(self) -> None:
        self.unloaded = True


def _write_stage2(work: Path, text: str = "가지 마 제발", translated: str = "") -> None:
    save_segments(
        work,
        [
            DialogueSegment(
                "seg_0000",
                0.4,
                2.0,
                text,
                translated=translated,
                avg_logprob=-0.2,
                no_speech_prob=0.04,
            )
        ],
    )
    (work / "stage2").mkdir(parents=True, exist_ok=True)


def _mock_large_gpu(monkeypatch) -> None:
    monkeypatch.setattr("autodub.translate.llm_budget.resolve_device", lambda requested="auto": "cuda")
    monkeypatch.setattr("autodub.translate.llm_budget.probe_gpus", lambda: [fake_gpu(24)])


def test_verified_target_subtitles_skip_llm_verify_by_default(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    _write_stage2(work, text="가지 마", translated="Don't go.")
    save_subtitle_meta(work, {"subtitle_mode": "external_target", "cue_count": 1})
    loaded = {"translator": 0, "verifier": 0}

    def boom_translator(_settings):
        loaded["translator"] += 1
        raise AssertionError("translator should stay unloaded when verified target subtitles are used")

    def boom_verifier(_settings):
        loaded["verifier"] += 1
        raise AssertionError("LLM verify should stay unloaded when verified target subtitles are used")

    monkeypatch.setattr("autodub.stages.translate.build_translator", boom_translator)
    monkeypatch.setattr("autodub.stages.translate.build_llm_verifier", boom_verifier)
    settings = get_settings(backend="auto", translator="nllb", device="cpu", source_lang="ko", target_lang="en")
    assert settings.llm_verify is None
    translated = run_translate(work, settings)
    assert translated[0].translated == "Don't go."
    assert loaded["translator"] == 0
    assert loaded["verifier"] == 0
    assert settings.llm_verify is False


@pytest.mark.skip(reason="heuristic check deferred to LLM -- ISSUE-104")
def test_missing_target_subtitles_auto_enable_llm_verify_on_large_gpu(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    _write_stage2(work)
    save_subtitle_meta(work, {"subtitle_mode": "none", "cue_count": 0})
    _mock_large_gpu(monkeypatch)
    verifier = _RepairLLM("Don't go, please.")
    monkeypatch.setattr("autodub.stages.translate.build_translator", lambda _settings: _NllbLike())
    monkeypatch.setattr("autodub.stages.translate.build_llm_verifier", lambda _settings: verifier)
    settings = get_settings(
        backend="auto",
        translator="nllb",
        device="cuda",
        source_lang="ko",
        target_lang="en",
    )
    assert settings.llm_verify is None
    translated = run_translate(work, settings)
    assert settings.llm_verify is True
    assert verifier.calls == 1
    assert verifier.unloaded
    assert translated[0].translated == "Don't go, please."


def test_one_shot_llm_does_not_double_verify_when_target_subtitles_missing(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    _write_stage2(work)
    save_subtitle_meta(work, {"subtitle_mode": "none", "cue_count": 0})
    _mock_large_gpu(monkeypatch)
    oneshot = _OneShotLLM()
    loaded = {"verifier": 0}

    def boom_verifier(_settings):
        loaded["verifier"] += 1
        raise AssertionError("one-shot LLM should not run a second verify pass")

    monkeypatch.setattr("autodub.stages.translate.build_llm_verifier", boom_verifier)
    settings = get_settings(
        backend="auto",
        translator="nllb",
        one_shot_llm=True,
        device="cuda",
        source_lang="ko",
        target_lang="en",
    )
    translated = run_translate(work, settings, translator=oneshot)
    assert oneshot.calls == 1
    assert oneshot.unloaded
    assert loaded["verifier"] == 0
    assert translated[0].translated == "Don't go, please."
    assert settings.llm_verify is False


def test_missing_target_subtitles_vram_guard_falls_back_to_nllb(tmp_path: Path, monkeypatch, caplog):
    work = tmp_path / "work"
    _write_stage2(work)
    save_subtitle_meta(work, {"subtitle_mode": "none", "cue_count": 0})
    loaded = {"verifier": 0}

    def boom_verifier(_settings):
        loaded["verifier"] += 1
        raise AssertionError("VRAM guard must not load the local LLM")

    monkeypatch.setattr("autodub.stages.translate.build_translator", lambda _settings: _NllbLike())
    monkeypatch.setattr("autodub.stages.translate.build_llm_verifier", boom_verifier)
    settings = get_settings(backend="auto", translator="nllb", device="cpu", source_lang="ko", target_lang="en")
    with caplog.at_level(logging.WARNING):
        translated = run_translate(work, settings)
    assert loaded["verifier"] == 0
    assert translated[0].translated == "가지 마 please"
    assert settings.llm_verify is False
    warning = " ".join(record.getMessage() for record in caplog.records)
    assert "Target-language subtitles are missing" in warning
    assert "VRAM is too small" in warning

    monkeypatch.setattr("autodub.translate.llm_budget.resolve_device", lambda requested="auto": "cuda")
    monkeypatch.setattr("autodub.translate.llm_budget.probe_gpus", lambda: [fake_gpu(8)])
    work_small = tmp_path / "small"
    _write_stage2(work_small)
    save_subtitle_meta(work_small, {"subtitle_mode": "none", "cue_count": 0})
    small = get_settings(backend="auto", translator="nllb", device="cuda", source_lang="ko", target_lang="en")
    with caplog.at_level(logging.WARNING):
        translated_small = run_translate(work_small, small)
    assert translated_small[0].translated == "가지 마 please"
    assert small.llm_verify is False
    assert loaded["verifier"] == 0


def test_explicit_no_llm_verify_opt_out_is_respected(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    _write_stage2(work)
    save_subtitle_meta(work, {"subtitle_mode": "none", "cue_count": 0})
    _mock_large_gpu(monkeypatch)
    loaded = {"verifier": 0}

    def boom_verifier(_settings):
        loaded["verifier"] += 1
        raise AssertionError("explicit --no-llm-verify must skip verification")

    monkeypatch.setattr("autodub.stages.translate.build_translator", lambda _settings: _NllbLike())
    monkeypatch.setattr("autodub.stages.translate.build_llm_verifier", boom_verifier)
    settings = get_settings(
        backend="auto",
        translator="nllb",
        device="cuda",
        llm_verify=False,
        source_lang="ko",
        target_lang="en",
    )
    translated = run_translate(work, settings)
    assert loaded["verifier"] == 0
    assert translated[0].translated == "가지 마 please"
    assert settings.llm_verify is False


def test_boolean_json_callers_still_force_verify_or_opt_out():
    assert get_settings(llm_verify=True).llm_verify is True
    assert get_settings(llm_verify=False).llm_verify is False
    assert get_settings(llm_verify="true").llm_verify is True
    assert get_settings(llm_verify="false").llm_verify is False
    assert get_settings(llm_verify="auto").llm_verify is None


def test_cli_llm_verify_defaults_to_auto_and_help_mentions_target_subtitles():
    runner = CliRunner()
    command = typer.main.get_command(app)
    for name in ("dub", "batch"):
        param = next(
            p
            for p in command.commands[name].params
            if "--llm-verify" in getattr(p, "opts", []) or "--no-llm-verify" in getattr(p, "secondary_opts", [])
        )
        assert param.default is None
        help_text = str(param.help or "")
        assert "target" in help_text.lower()
        result = runner.invoke(app, [name, "--help"], env={"COLUMNS": "400", "TERMINAL_WIDTH": "400"})
        assert result.exit_code == 0
