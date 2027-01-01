from __future__ import annotations

from autodub.lang_llm import (
    check_source_language_leak,
    check_translation_candidate,
    correct_transcript_segments,
    fit_text_to_window,
    llm_text_gender_votes,
    route_lines,
    tag_emotion,
)
from autodub.subtitles.language import verify_cues_language
from autodub.subtitles.models import SubtitleCue
from autodub.translate.llm_adapter import LLMAdapter
from autodub.asr.hallucination import is_hallucinated_text, looks_like_source_language


class _Stub(LLMAdapter):
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def complete_raw(self, prompt: str, *, system: str = "", temperature: float = 0.0) -> str:
        import json

        return json.dumps(self.payload)


def test_router_uses_adapter_labels_not_script_tables():
    adapter = _Stub({"lines": [{"index": 0, "lang": "ja"}, {"index": 1, "lang": "en"}]})
    routed = route_lines(["一行目", "Hello there"], ("ja", "en"), adapter)
    assert routed[0]["lang"] == "ja" and routed[0]["in_scope"] is True
    assert routed[1]["lang"] == "en" and routed[1]["in_scope"] is False


def test_subtitle_check_rejects_source_track_when_adapter_labels_it():
    adapter = _Stub({"lines": [{"index": 0, "lang": "ko"}]})
    cues = [SubtitleCue(index=1, start=0.0, end=1.0, text="안녕하세요")]
    check = verify_cues_language(cues, "en", source_lang="ko", llm_adapter=adapter)
    assert check.accepted_as == "source"
    assert check.matched is False


def test_leak_and_translation_checks_abstain_without_adapter():
    assert looks_like_source_language("안녕하세요", "ko", "en") is False
    assert check_source_language_leak("Hello", "ko", "en", None) is False
    assert check_translation_candidate("Hello", source_text="안녕", source_lang="ko", target_lang="en", adapter=None) == ""


def test_translation_check_fails_when_adapter_flags_a_fact_swap():
    adapter = _Stub({"violation": True, "reason": "fact changed"})
    reason = check_translation_candidate(
        "They discussed the relationship.",
        source_text="source line",
        source_lang="ja",
        target_lang="en",
        adapter=adapter,
    )
    assert reason == "meta_chatter"


def test_short_real_words_are_not_hallucinations():
    assert not is_hallucinated_text("See")
    assert not is_hallucinated_text("mom")
    assert is_hallucinated_text("aaaa")


def test_transcript_correction_marks_drop_and_vocalization():
    adapter = _Stub(
        {
            "lines": [
                {"index": 0, "text": "", "drop": True, "vocalization": False},
                {"index": 1, "text": "keep", "drop": False, "vocalization": True},
            ]
        }
    )
    rows = correct_transcript_segments(
        [{"text": "credit line"}, {"text": "laugh"}],
        "fr",
        adapter,
    )
    assert rows[0]["correction"]["drop_candidate"] is True
    assert rows[1]["correction"]["nonlexical"] is True


def test_fit_keeps_numbers_and_abstains_without_adapter():
    assert fit_text_to_window("Meet at 7.", 1.0, "en", None, "compress") == "Meet at 7."
    adapter = _Stub({"text": "Meet later."})
    assert fit_text_to_window("Meet me at 7 tonight.", 1.0, "en", adapter, "condense") == "Meet me at 7 tonight."


def test_emotion_and_gender_use_adapter_and_abstain_otherwise():
    adapter = _Stub({"emotion": "anger", "intensity": 0.9})
    assert tag_emotion("line", None, adapter)["label"] == "angry"
    gender = _Stub({"lines": [{"index": 0, "evidence": "female"}]})
    assert llm_text_gender_votes(["line"], "es", gender)["female"] == 1
    assert llm_text_gender_votes(["line"], "es", None) == {"male": 0, "female": 0, "neutral": 0}
