#!/usr/bin/env python3
"""CPU unit tests for v3.6 name pronunciation / back-ASR fix (HANDOFF.md item 30 & section 10 priority 2, known bug #4).

Covers:
  1. v353_fixes.build_name_map_v353 preferring "Um" over "Ume" when both variants appear.
  2. The llm_fn fallback resolving a *consistently* mis-romanized name (no alternate
     spelling ever appears) to one canonical spelling, from the Korean source.
  3. KNOWN_NAME_RESPELL being found by a fuzzy match, not only an exact string match.
  4. layer_dub_v34.check_proper_nouns_heard skipping the phonetic check for known names,
     against the exact dash_0001_s2 / dash_0002_s1 heard-text from the v3.5.3-dev GPU run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import multi_character_fixes as fx353  # noqa: E402
import layer_dub_base as v34  # noqa: E402


def test_build_name_map_prefers_um_over_ume_when_both_seen():
    texts = ["Did Ume Hye-rin go there?", "Um Hye-rin left early.", "Why did Ume Hye-rin lie?"]
    names = fx353.build_name_map_v353(texts)
    canon = names["canonical"]
    assert canon.get("Ume Hye-rin") == "Um Hye-rin"
    assert canon.get("Um Hye-rin") == "Um Hye-rin"
    # KNOWN_NAME_RESPELL has an exact entry for "Um Hye-rin" -> TTS respelling.
    assert names["tts"]["Um Hye-rin"] == fx353.KNOWN_NAME_RESPELL["Um Hye-rin"]


def test_llm_fn_resolves_consistently_wrong_spelling():
    """No 'Um Hye-rin' variant ever appears -- only the llm_fn fallback (Korean source) can fix it."""
    texts = ["Did Ume Hye-rin pass away?", "Who is she to Ume Hye-rin?"]
    ko_texts = ["엄혜린 씨가 돌아가셨나요?", "그녀가 엄혜린 씨와 무슨 사이죠?"]
    names = fx353.build_name_map_v353(
        texts, ko_texts, llm_fn=lambda p: "Um Hye-rin",
    )
    canon = names["canonical"]
    assert canon.get("Ume Hye-rin") == "Um Hye-rin", canon
    # The fuzzy KNOWN_NAME_RESPELL lookup must still fire for the LLM-derived canonical spelling.
    assert names["tts"]["Um Hye-rin"] == fx353.KNOWN_NAME_RESPELL["Um Hye-rin"]


def test_known_name_respell_fuzzy_match():
    """An LLM answer that differs only in hyphenation/casing from the curated key still matches."""
    texts = ["Did Ume Hye-rin pass away?"]
    names = fx353.build_name_map_v353(texts, [""], llm_fn=lambda p: "Um Hyerin")
    assert names["canonical"]["Ume Hye-rin"] == "Um Hyerin"
    assert names["tts"]["Um Hyerin"] == fx353.KNOWN_NAME_RESPELL["Um Hye-rin"]


def test_apply_name_map_rewrites_every_line():
    texts = ["Did Ume Hye-rin go there?", "Um Hye-rin left early."]
    names = fx353.build_name_map_v353(texts)
    out = [fx353.apply_name_map_v353(t, names) for t in texts]
    assert out == ["Did Um Hye-rin go there?", "Um Hye-rin left early."]


def test_back_asr_dash_0001_s2_passes_for_known_name():
    """Exact case from NOTES.md 1.2: tts_text='Who is she to Ume Hye-rin?',
    heard='Who is she to Amély Hyren?' -- none of 'ume'/'hye'/'rin' survive even a fuzzy
    prefix in the garbled heard text, so a fuzzy-matching loosening alone can't pass this; a
    KNOWN name is trusted and skipped outright (the line's word_ov=0.714 < 0.85 still fails
    gate_b on its own, unaffected by this check)."""
    cand = "Who is she to Ume Hye-rin?"
    heard = "Who is she to Amély Hyren?"
    known = {"Ume Hye-rin", "Um Hye-rin"}
    assert v34.check_proper_nouns_heard(cand, heard, known_names=known)
    # An unknown name with the same garble is still held to the stricter bar.
    assert not v34.check_proper_nouns_heard(cand, heard, known_names=set())


def test_back_asr_dash_0002_s1_known_vs_unknown():
    """dash_0002_s1: tts_text='Did Ume Hye-rin pass away?',
    heard='Did you hear me? Here, ring, pass away.' (word_overlap=1.0, otherwise a correct
    dub) -- rejected only by the proper-noun check before this fix."""
    cand = "Did Ume Hye-rin pass away?"
    heard = "Did you hear me? Here, ring, pass away."
    known = {"Ume Hye-rin", "Um Hye-rin"}
    assert v34.check_proper_nouns_heard(cand, heard, known_names=known)
    assert not v34.check_proper_nouns_heard(cand, heard, known_names=set())


def test_back_asr_unknown_name_without_any_trace_still_fails():
    """An UNKNOWN proper noun that leaves no phonetic trace at all still fails -- this check
    only loosens for names the glossary has already locked."""
    cand = "Did Yoon Seo-yeon pass away?"
    heard = "The weather today is quite nice."
    assert not v34.check_proper_nouns_heard(cand, heard, known_names=set())


if __name__ == "__main__":
    test_build_name_map_prefers_um_over_ume_when_both_seen()
    test_llm_fn_resolves_consistently_wrong_spelling()
    test_known_name_respell_fuzzy_match()
    test_apply_name_map_rewrites_every_line()
    test_back_asr_dash_0001_s2_passes_for_known_name()
    test_back_asr_dash_0002_s1_known_vs_unknown()
    test_back_asr_unknown_name_without_any_trace_still_fails()
    print("ALL v3.6 name-fix tests PASSED")
