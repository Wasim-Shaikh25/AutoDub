from __future__ import annotations

import re

from autodub.translate.base import (
    condense_to_window,
    target_char_budget,
    target_word_budget,
    upfront_budgets,
)
from autodub.translate.llm import LLMTranslator
from autodub.translate.nllb import NLLBTranslator

_BROKEN_GRAMMAR = (
    "Is you?",
    "I lied to me.",
    "Don't do again.",
    "Mr. Kim,.",
    "What doing mom?",
)
_REVIEW_LINES = (
    ("Is that you?", 5.0),
    ("I know that you lied to me.", 1.5),
    ("Don't do that again.", 1.2),
    ("Are you sure about that?", 1.4),
    ("Mr. Kim, please wait.", 1.0),
    ("I'm so sorry, I didn't mean to hurt you.", 2.4),
    ("Thank you so much for today.", 1.8),
    ("What are you doing here, mom?", 1.2),
)


def _assert_natural_english(original: str, condensed: str) -> None:
    assert condensed
    assert condensed not in _BROKEN_GRAMMAR
    assert not condensed.endswith(",.")
    assert ",." not in condensed
    assert not re.search(r"\s{2,}", condensed)
    # Grammatical words from the source line must survive Stage 4.
    for token in ("that", "so", "here"):
        if re.search(rf"\b{token}\b", original, re.I):
            assert re.search(rf"\b{token}\b", condensed, re.I), (original, condensed)


def test_upfront_budget_tracks_window_duration():
    words, chars = upfront_budgets(2.0)
    assert words == target_word_budget(2.0, 2.6)
    assert words >= 1
    assert chars == target_char_budget(2.0, 2.6)
    assert upfront_budgets(0.1)[0] == 1


def test_condense_leaves_in_budget_lines_unchanged():
    assert condense_to_window("Don't go.", 1.6, target_lang="en") == "Don't go."
    assert condense_to_window("Is that you?", 5.0, target_lang="en") == "Is that you?"


def test_stage4_review_lines_keep_grammar_and_punctuation():
    for text, duration in _REVIEW_LINES:
        condensed = condense_to_window(text, duration, target_lang="en")
        _assert_natural_english(text, condensed)
        words, chars = upfront_budgets(duration)
        if len(text.split()) <= words and len(text) <= chars:
            assert condensed == text


def test_condense_uses_contractions_without_chopping_when_over_budget():
    # Contraction tables removed (ISSUE-104): condense now only normalizes
    # whitespace/dangling punctuation, which is script-agnostic.
    text = "I am actually, not going to leave you here tonight."
    condensed = condense_to_window(text, 1.2, target_lang="en")
    _assert_natural_english(text, condensed)
    assert condensed == "I am actually, not going to leave you here tonight."
    assert "here" in condensed
    assert "tonight" in condensed
    assert not condensed.endswith("I")


def test_nllb_translate_line_does_not_destroy_short_lines(monkeypatch):
    translator = NLLBTranslator("facebook/nllb-200-distilled-600M", "cpu")
    monkeypatch.setattr(translator, "translate", lambda *a, **k: "Is that you?")
    result = translator.translate_line(
        "너야?",
        source_lang="ko",
        target_lang="en",
        duration_s=5.0,
    )
    assert result.text == "Is that you?"


def test_one_shot_prompt_keeps_tight_window_guidance(monkeypatch):
    llm = LLMTranslator(base_url="http://example.invalid/v1", api_key="", model="qwen")
    seen: list[str] = []

    def fake_raw(prompt: str) -> str:
        seen.append(prompt)
        return '{"translation": "I know that you lied to me.", "emotion": "angry", "emotion_intensity": 0.7}'

    monkeypatch.setattr(llm, "_complete_raw", fake_raw)
    result = llm.translate_line("네가 거짓말한 거 알아", source_lang="ko", target_lang="en", duration_s=2.4)
    assert seen
    assert "at most" in seen[0]
    assert "characters" in seen[0]
    budget, _chars = upfront_budgets(2.4)
    assert f"at most {budget} words" in seen[0]
    assert result.text == "I know that you lied to me."
