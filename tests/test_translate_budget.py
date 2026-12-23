from __future__ import annotations

from autodub.translate.base import (
    condense_to_window,
    target_char_budget,
    target_word_budget,
    upfront_budgets,
)
from autodub.translate.llm import LLMTranslator
from autodub.translate.nllb import NLLBTranslator


def test_upfront_budget_tracks_window_duration():
    words, chars = upfront_budgets(2.0)
    assert words == target_word_budget(2.0, 2.6)
    assert words >= 1
    assert chars == target_char_budget(2.0, 2.6)
    assert upfront_budgets(0.1)[0] == 1


def test_condense_keeps_short_line_and_meaning():
    assert condense_to_window("Don't go.", 1.6) == "Don't go."
    wordy = "I really just actually want you to stay here with me tonight please"
    condensed = condense_to_window(wordy, 2.0)
    budget, _chars = upfront_budgets(2.0)
    assert len(condensed.split()) <= budget
    assert "stay" in condensed.lower()
    assert condensed != wordy


def test_condense_respects_character_budget_on_long_tokens():
    text = "Please remain seated throughout this extraordinarily uncomfortable conversation"
    condensed = condense_to_window(text, 1.2)
    _words, chars = upfront_budgets(1.2)
    assert len(condensed) <= max(chars, len("Please."))
    assert condensed.split()


def test_nllb_translate_line_condenses_wordy_output(monkeypatch):
    translator = NLLBTranslator("facebook/nllb-200-distilled-600M", "cpu")
    monkeypatch.setattr(
        translator,
        "translate",
        lambda *a, **k: "I really just actually want you to stay here with me tonight please",
    )
    result = translator.translate_line(
        "제발 여기 있어",
        source_lang="ko",
        target_lang="en",
        duration_s=1.6,
    )
    budget, _chars = upfront_budgets(1.6)
    assert len(result.text.split()) <= budget
    assert "stay" in result.text.lower()


def test_one_shot_prompt_enforces_tight_window_budget(monkeypatch):
    llm = LLMTranslator(base_url="http://example.invalid/v1", api_key="", model="qwen")
    seen: list[str] = []

    def fake_raw(prompt: str) -> str:
        seen.append(prompt)
        return '{"translation": "I really just actually want you to stay here with me tonight please", "emotion": "urgent", "emotion_intensity": 0.7}'

    monkeypatch.setattr(llm, "_complete_raw", fake_raw)
    result = llm.translate_line("제발 여기 있어", source_lang="ko", target_lang="en", duration_s=1.6)
    assert seen
    assert "at most" in seen[0]
    assert "characters" in seen[0]
    budget, _chars = upfront_budgets(1.6)
    assert f"at most {budget} words" in seen[0]
    assert len(result.text.split()) <= budget
    assert "stay" in result.text.lower()
