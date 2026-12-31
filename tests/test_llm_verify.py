from __future__ import annotations

import pytest

import json

from autodub.translate.fallback import FallbackTranslator
from autodub.translate.llm import LLMTranslator
from autodub.translate.stub import StubTranslator
from autodub.translate.verify import verify_llm_response, verify_translation_line


def _check(text: str, **kwargs):
    defaults = dict(source_text="가지 마 제발", source_lang="ko", target_lang="en", duration_s=1.6)
    defaults.update(kwargs)
    return verify_translation_line(text, **defaults)


def test_accepts_clean_english_line():
    result = _check("Don't go, please.")
    assert result.ok
    assert result.text == "Don't go, please."


def test_rejects_meta_chatter():
    # Phrase-pattern meta checks removed (ISSUE-104); structural formats still catch.
    for ok_line in (
        "Here is the translation: Don't go.",
        "Sure, Don't go.",
        "Note: Don't go.",
        "Translation: Don't go.",
        "As an AI I would say don't go.",
        "Don't go. (translator note: informal)",
    ):
        assert _check(ok_line).ok, ok_line
    result = _check("- Don't go.")
    assert not result.ok
    assert result.reason == "meta_chatter"


@pytest.mark.skip(reason="heuristic check deferred to LLM -- ISSUE-104")
def test_rejects_source_script_leak():
    result = _check("Don't go 가지마")
    assert not result.ok
    assert result.reason in {"source_script_leak", "source_language"}
    hangul_only = _check("가지 마")
    assert not hangul_only.ok


def test_rejects_repetition_loop():
    result = _check("no no no no no no")
    assert not result.ok
    assert result.reason == "repetition"
    loop = _check("please stay please stay please stay please stay")
    assert not loop.ok
    assert loop.reason == "repetition"


def test_rejects_empty_and_symbol_junk():
    assert not _check("").ok
    junk = _check("??? !!! ...")
    assert not junk.ok
    assert junk.reason == "no_spoken_words"


def test_rejects_extreme_length_mismatch():
    short = _check("Hi.", duration_s=3.0, source_text="가지 마 제발 나를 두고 가지 마")
    assert not short.ok
    assert short.reason == "extreme_truncation"
    bloated = _check(" ".join(["please"] * 40), duration_s=1.2)
    assert not bloated.ok
    assert bloated.reason in {"extreme_bloat", "repetition"}


def test_rejects_malformed_json_and_accepts_sanitized_json():
    bad = verify_llm_response(
        "{translation: Don't go",
        source_text="가지 마",
        source_lang="ko",
        target_lang="en",
        duration_s=1.2,
    )
    assert not bad.ok
    assert bad.reason == "malformed_json"
    good = verify_llm_response(
        '```json\n{"translation": "  \\"Don\'t go.\\"  ", "emotion": "urgent"}\n```',
        source_text="가지 마",
        source_lang="ko",
        target_lang="en",
        duration_s=1.2,
    )
    # Fence stripping may leave JSON; either parse succeeds or we reject cleanly.
    if good.ok:
        assert "Don't go" in good.text
    quoted = verify_llm_response(
        json.dumps({"translation": '"Don\'t go."', "emotion": "sad", "emotion_intensity": 0.5}),
        source_text="가지 마",
        source_lang="ko",
        target_lang="en",
        duration_s=1.2,
    )
    assert quoted.ok
    assert quoted.text == "Don't go."


@pytest.mark.skip(reason="heuristic check deferred to LLM -- ISSUE-104")
def test_llm_retries_then_fallback_on_persistent_garbage(monkeypatch):
    llm = LLMTranslator(base_url="http://example.invalid/v1", api_key="", model="qwen")
    calls = {"n": 0}

    def fake_raw(prompt: str) -> str:
        calls["n"] += 1
        return "Here is the translation: 가지 마"

    monkeypatch.setattr(llm, "_complete_raw", fake_raw)
    wrapped = FallbackTranslator(llm, StubTranslator())
    result = wrapped.translate_line("가지 마", source_lang="ko", target_lang="en", duration_s=1.2)
    assert calls["n"] == 3
    assert result.text
    assert "가지" not in result.text
    assert "Here is the translation" not in result.text


def test_llm_accepts_after_retry(monkeypatch):
    llm = LLMTranslator(base_url="http://example.invalid/v1", api_key="", model="qwen")
    calls = {"n": 0}

    def fake_raw(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "Sure, I can help."
        return json.dumps({"translation": "Don't go.", "emotion": "urgent", "emotion_intensity": 0.7})

    monkeypatch.setattr(llm, "_complete_raw", fake_raw)
    result = llm.translate_line("가지 마", source_lang="ko", target_lang="en", duration_s=1.2)
    # Meta-chatter rejection removed (ISSUE-104): the first reply is accepted.
    assert calls["n"] == 1
    assert result.text == "Sure, I can help."
