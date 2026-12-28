from __future__ import annotations

import json
from pathlib import Path

from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.transcribe import save_segments
from autodub.stages.translate import _verify_suspicious_translations, run_translate
from autodub.subtitles.meta import save_subtitle_meta
from autodub.translate.factory import build_translator
from autodub.translate.llm_budget import apply_llm_vram_guard
from autodub.translate.nllb import NLLBTranslator
from autodub.translate.stub import StubTranslator
from autodub.translate.verify import is_suspicious_translation, verify_translation_line


class _NllbLike(StubTranslator):
    name = "nllb-like"

    def translate(self, text: str, *, source_lang: str, target_lang: str, duration_s: float, speaker: str = "") -> str:
        if "가지" in text:
            return "가지 마 please"
        return super().translate(text, source_lang=source_lang, target_lang=target_lang, duration_s=duration_s, speaker=speaker)


class _RepairLLM(StubTranslator):
    name = "repair-llm"

    def __init__(self, repaired: str = "Don't go, please.", *, force_rewrite: bool = False) -> None:
        self.repaired = repaired
        self.force_rewrite = force_rewrite
        self.calls = 0
        self.unloaded = False

    def repair_translation(self, source_text: str, current_translation: str, **kwargs) -> str:
        self.calls += 1
        return self.repaired

    def judge_translation(self, source_text: str, current_translation: str, **kwargs) -> tuple[str, str]:
        self.calls += 1
        if self.force_rewrite:
            return "rewrite", self.repaired
        return "keep", current_translation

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


def test_llm_verify_defaults_off_and_does_not_switch_translator_to_llm():
    settings = get_settings()
    assert settings.llm_verify is None
    flagged = get_settings(llm_verify=True, translator="nllb")
    assert flagged.llm_verify is True
    assert flagged.translator == "nllb"
    assert flagged.one_shot_llm is False
    opted_out = get_settings(llm_verify=False)
    assert opted_out.llm_verify is False
    auto = get_settings(llm_verify="auto")
    assert auto.llm_verify is None


def test_llm_verify_repairs_suspicious_nllb_line_after_translation(tmp_path: Path):
    work = tmp_path / "work"
    _write_stage2(work)
    settings = get_settings(backend="stub", translator="stub", device="cpu", llm_verify=True, source_lang="ko", target_lang="en")
    verifier = _RepairLLM("Don't go, please.")
    translated = run_translate(work, settings, translator=_NllbLike(), llm_verifier=verifier)
    assert verifier.calls == 1
    assert verifier.unloaded
    assert translated[0].translated == "Don't go, please."
    payload = json.loads((work / "stage4" / "translated.json").read_text(encoding="utf-8"))
    assert payload[0]["translated"] == "Don't go, please."


def test_llm_verify_keeps_original_when_repair_fails_verify_gate(tmp_path: Path):
    work = tmp_path / "work"
    _write_stage2(work)
    settings = get_settings(backend="stub", translator="stub", device="cpu", llm_verify=True)
    verifier = _RepairLLM("Here is the translation: 가지 마")
    translated = run_translate(work, settings, translator=_NllbLike(), llm_verifier=verifier)
    assert verifier.calls == 1
    checked = verify_translation_line(
        translated[0].translated,
        source_text="가지 마 제발",
        source_lang="ko",
        target_lang="en",
        duration_s=1.6,
    )
    # Garbage repair is rejected; the NLLB-like line is kept even if it was suspicious.
    assert "Here is the translation" not in translated[0].translated
    assert translated[0].translated == "가지 마 please"
    assert not checked.ok


def test_llm_verify_does_not_rewrite_clean_lines(tmp_path: Path):
    work = tmp_path / "work"
    _write_stage2(work, text="가지 마")
    settings = get_settings(backend="stub", translator="stub", device="cpu", llm_verify=True)
    verifier = _RepairLLM("Don't go, please.")
    translated = run_translate(work, settings, translator=StubTranslator(), llm_verifier=verifier)
    assert translated[0].translated == "Don't go."
    assert verifier.calls == 1


def test_llm_verify_replaces_fluent_wrong_nllb(tmp_path: Path):
    work = tmp_path / "work"
    _write_stage2(work, text="한국도 더 이상 마약청정국이 아닙니다.")
    settings = get_settings(backend="stub", translator="stub", device="cpu", llm_verify=True, source_lang="ko", target_lang="en")

    class _Wrong(StubTranslator):
        def translate(self, text, *, source_lang, target_lang, duration_s, speaker=""):
            return "South Korea is no longer a drug control agency."

    verifier = _RepairLLM("South Korea is no longer a drug-free country.", force_rewrite=True)
    translated = run_translate(work, settings, translator=_Wrong(), llm_verifier=verifier)
    assert verifier.calls == 1
    assert translated[0].translated == "South Korea is no longer a drug-free country."


def test_uncovered_verify_does_not_rewrite_target_subtitles(tmp_path: Path):
    settings = get_settings(backend="stub", translator="stub", device="cpu", llm_verify=False, source_lang="ko", target_lang="en")
    subtitle = DialogueSegment(
        "seg_sub",
        0.4,
        2.0,
        "가지 마",
        translated="Don't go.",
        origin="subtitle",
        avg_logprob=-0.2,
        no_speech_prob=0.04,
    )
    uncovered = DialogueSegment(
        "seg_gap",
        3.0,
        4.4,
        "한국도 더 이상 마약청정국이 아닙니다.",
        translated="South Korea is no longer a drug control agency.",
        origin="uncovered",
        avg_logprob=-0.2,
        no_speech_prob=0.04,
    )
    verifier = _RepairLLM("South Korea is no longer a drug-free country.", force_rewrite=True)
    out = _verify_suspicious_translations(
        [subtitle, uncovered],
        settings,
        llm_verifier=verifier,
        faults=[],
        only_origin="uncovered",
        force=True,
    )
    by_id = {seg.id: seg for seg in out}
    assert by_id["seg_sub"].translated == "Don't go."
    assert verifier.calls == 1
    assert by_id["seg_gap"].translated == "South Korea is no longer a drug-free country."


def test_run_translate_builds_verifier_for_uncovered_lines(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    save_segments(
        work,
        [
            DialogueSegment(
                "seg_sub",
                0.4,
                2.0,
                "가지 마",
                translated="Don't go.",
                origin="subtitle",
            ),
            DialogueSegment(
                "seg_gap",
                3.0,
                4.4,
                "한국도 더 이상 마약청정국이 아닙니다.",
                translated="South Korea is no longer a drug control agency.",
                origin="uncovered",
            ),
        ],
    )
    save_subtitle_meta(work, {"subtitle_mode": "external_target", "cue_count": 1})
    settings = get_settings(
        backend="auto",
        translator="nllb",
        device="cpu",
        source_lang="ko",
        target_lang="en",
        context_translate=False,
        llm_base_url="http://127.0.0.1:9",
    )
    seen: dict[str, object] = {}
    verifier = _RepairLLM("South Korea is no longer a drug-free country.", force_rewrite=True)

    def fake_build(scoped):
        seen["calls"] = int(seen.get("calls") or 0) + 1
        if scoped.llm_verify is not True:
            return None
        seen["llm_verify"] = scoped.llm_verify
        return verifier

    monkeypatch.setattr("autodub.stages.translate.build_llm_verifier", fake_build)
    translated = run_translate(work, settings)
    by_id = {seg.id: seg for seg in translated}
    assert int(seen.get("calls") or 0) >= 1
    assert seen.get("llm_verify") is True
    assert settings.llm_verify is not True
    assert by_id["seg_sub"].translated == "Don't go."
    assert by_id["seg_gap"].translated == "South Korea is no longer a drug-free country."


def test_target_subtitles_keep_verify_off_for_the_stage(tmp_path: Path):
    work = tmp_path / "work"
    save_segments(
        work,
        [
            DialogueSegment("seg_sub", 0.4, 2.0, "가지 마", translated="Don't go.", origin="subtitle"),
            DialogueSegment("seg_gap", 3.0, 4.2, "가지 마 제발", translated="Don't go, please.", origin="uncovered"),
        ],
    )
    save_subtitle_meta(work, {"subtitle_mode": "external_target", "cue_count": 1})
    settings = get_settings(backend="stub", translator="stub", device="cpu", source_lang="ko", target_lang="en")
    translated = run_translate(work, settings, translator=StubTranslator())
    assert settings.llm_verify is not True
    assert translated[0].translated == "Don't go."


def test_llm_verify_auto_ignored_on_small_vram():
    settings = get_settings(backend="auto", translator="nllb", llm_verify=True, device="cpu")
    apply_llm_vram_guard(settings)
    assert settings.llm_verify is False
    built = build_translator(get_settings(backend="auto", translator="nllb", llm_verify=True, device="cpu"))
    assert isinstance(built, NLLBTranslator)
    suspicious, reason = is_suspicious_translation(
        "",
        source_text="가지 마",
        source_lang="ko",
        target_lang="en",
        duration_s=1.2,
    )
    assert suspicious
    assert reason
