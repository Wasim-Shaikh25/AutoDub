from __future__ import annotations

from autodub.emotion import (
    chatterbox_prosody,
    clamp_intensity,
    indextts_emotion_vector,
    infer_emotion_offline,
    normalize_emotion,
)
from autodub.translate.llm import parse_translation_payload
from autodub.translate.nllb import NLLBTranslator
from autodub.translate.stub import StubTranslator


def test_normalize_and_clamp_emotion():
    assert normalize_emotion("Anger") == "angry"
    assert normalize_emotion("nope") == "neutral"
    assert clamp_intensity(1.7) == 1.0
    assert clamp_intensity(-2) == 0.0


def test_offline_defaults_for_nllb_style_lines():
    # Cue tables removed (ISSUE-104): only punctuation rules remain, so "!" reads
    # excited rather than angry until the LLM emotion path replaces the heuristics.
    excited = infer_emotion_offline("뭐야! 닥쳐!")
    sad = infer_emotion_offline("미안해...")
    question = infer_emotion_offline("어디 가?")
    assert excited.emotion == "excited"
    assert excited.intensity >= 0.6
    assert sad.emotion == "sad"
    assert question.emotion in {"urgent", "neutral"}


def test_llm_payload_reads_emotion_fields():
    payload = parse_translation_payload(
        '{"translation": "Get out!", "emotion": "angry", "emotion_intensity": 0.91}'
    )
    assert payload["translation"] == "Get out!"
    assert payload["emotion"] == "angry"
    assert payload["emotion_intensity"] == 0.91


def test_stub_translator_returns_emotion_tags():
    result = StubTranslator().translate_line(
        "가지 마",
        source_lang="ko",
        target_lang="en",
        duration_s=1.2,
    )
    assert result.text
    assert result.emotion in {"neutral", "urgent", "angry", "sad", "happy"}
    assert 0.0 <= result.emotion_intensity <= 1.0


def test_nllb_translate_line_uses_offline_emotion(monkeypatch):
    translator = NLLBTranslator("facebook/nllb-200-distilled-600M", "cpu")
    monkeypatch.setattr(translator, "translate", lambda *a, **k: "Don't go.")
    result = translator.translate_line(
        "가지 마",
        source_lang="ko",
        target_lang="en",
        duration_s=1.0,
    )
    assert result.text == "Don't go."
    assert result.emotion in {"urgent", "neutral", "angry", "sad"}
    assert 0.0 <= result.emotion_intensity <= 1.0


def test_chatterbox_angry_is_more_expressive_than_neutral():
    calm_ex, calm_cfg = chatterbox_prosody("neutral", 0.2, base_exaggeration=0.5, base_cfg=0.5)
    angry_ex, angry_cfg = chatterbox_prosody("angry", 0.95, base_exaggeration=0.5, base_cfg=0.5)
    assert angry_ex > calm_ex
    assert angry_cfg < calm_cfg
    assert 0.25 <= calm_ex <= 1.25
    assert 0.18 <= angry_cfg <= 0.80


def test_indextts_vector_is_eight_dims_and_bounded():
    vec = indextts_emotion_vector("angry", 1.0)
    assert len(vec) == 8
    assert vec[1] > vec[0]
    assert sum(vec) <= 0.8 + 1e-6
    calm = indextts_emotion_vector("neutral", 0.2)
    assert calm[7] > 0
