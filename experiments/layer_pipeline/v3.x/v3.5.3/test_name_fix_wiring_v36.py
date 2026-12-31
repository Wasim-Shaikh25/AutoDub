#!/usr/bin/env python3
"""Regression tests for v3.6 (improves/partially resolves item 30): the final TTS-text name
respelling step (layer_dub_pipeline.py's `tts_in = v34.apply_name_respelling(cand_text,
name_map)`) must not regress to an unanchored, unordered substring replace, and
check_proper_nouns_heard's token-match threshold must actually match its own docstring
contract ("at least half of a name's tokens must match"), not "any one token".

No GPU/model dependency.

Run: python test_name_fix_wiring_v36.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_dub_base as v34  # noqa: E402

PIPELINE_SRC = (Path(__file__).parent / "layer_dub_pipeline.py").read_text(encoding="utf-8")


class TestApplyNameRespellingIsSafe(unittest.TestCase):
    def test_longer_key_wins_over_a_shorter_key_that_is_its_substring(self):
        # "Hye" alone must not eat part of "Hye-rin" if "Hye-rin" is also a mapped key.
        name_map = {"Hye-rin": "Hyerin-respelled", "Hye": "WRONG"}
        out = v34.apply_name_respelling("Did Hye-rin leave?", name_map)
        self.assertIn("Hyerin-respelled", out)
        self.assertNotIn("WRONG", out)

    def test_does_not_rewrite_inside_an_unrelated_word(self):
        # A bare word-boundary-unsafe `str.replace` would turn "ring" into "respelledg".
        name_map = {"rin": "respelled"}
        out = v34.apply_name_respelling("Give me the ring, please.", name_map)
        self.assertEqual(out, "Give me the ring, please.")

    def test_hyphen_space_variant_is_still_matched(self):
        name_map = {"Hye-rin": "Hyerin2"}
        out = v34.apply_name_respelling("Hye rin smiled.", name_map)
        self.assertIn("Hyerin2", out)

    def test_plain_name_still_replaced_as_before(self):
        name_map = {"Ume Hye-rin": "Um Hye-rin"}
        out = v34.apply_name_respelling("Did Ume Hye-rin go there?", name_map)
        self.assertEqual(out, "Did Um Hye-rin go there?")


class TestCheckProperNounsHeardHalfThreshold(unittest.TestCase):
    def test_rin_inside_ring_no_longer_false_positives(self):
        cand = "Did Rin pass away?"
        heard = "Did you hear me? Here, ring, pass away."
        self.assertFalse(v34.check_proper_nouns_heard(cand, heard, known_names=set()))

    def test_genuine_half_or_more_token_match_still_passes(self):
        # 3-token name "Kim Min-jun" + "arrived" -- "kim" and "min" are heard exactly (2 of 3
        # tokens, >= half), only "jun" is garbled away as "june"; this must still pass.
        cand = "Kim Min-jun arrived."
        heard = "kim min june arrived"
        self.assertTrue(v34.check_proper_nouns_heard(cand, heard, known_names=set()))

    def test_only_one_of_three_tokens_heard_now_fails(self):
        # Previously hits != 0 was enough for ANY single token; now half of 3 (rounded up) is 2,
        # so hearing only 1 of 3 tokens must fail.
        cand = "Park Wang Yeol arrived."
        heard = "park arrived"
        self.assertFalse(v34.check_proper_nouns_heard(cand, heard, known_names=set()))


class TestPipelineStillUsesTheCombinedNameMapAtSynthesisTime(unittest.TestCase):
    """Static guard: the real pipeline's final synthesis-text respelling call must keep going
    through v34.apply_name_respelling (now safe), not silently regress to a different,
    unsafe inline replace."""

    def test_pipeline_calls_apply_name_respelling_for_tts_input(self):
        self.assertRegex(PIPELINE_SRC, r"tts_in = v34\.apply_name_respelling\(cand_text, name_map\)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
