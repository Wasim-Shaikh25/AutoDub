#!/usr/bin/env python3
"""Regression tests for v3.6 (Finding C): multi_character_fixes.drop_bg_same_character was
fully written but never called anywhere in the real pipeline, so a background-chatter line
could get double-voiced by the same character already speaking in the foreground. It is now
wired into layer_dub_pipeline.py right after cluster_characters_v35 (where character_id first
becomes known), and dropped lines are marked has_speech=False so every existing
"if not it.get('has_speech', True): continue" downstream guard skips them, same as any other
skip decision in that file.

No GPU/model dependency.

Run: python test_drop_bg_same_character_wiring_v36.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_character_fixes as fx353  # noqa: E402

PIPELINE_SRC = (Path(__file__).parent / "layer_dub_pipeline.py").read_text(encoding="utf-8")


class TestDropBgSameCharacterEffect(unittest.TestCase):
    def test_bg_line_overlapping_same_character_foreground_is_dropped(self):
        lines = [
            {"dialogue_id": "fg1", "start": 0.0, "end": 2.0, "character_id": "charA", "is_bg_speech": False},
            {"dialogue_id": "bg1", "start": 0.5, "end": 1.5, "character_id": "charA", "is_bg_speech": True},
        ]
        kept, dropped = fx353.drop_bg_same_character(lines)
        kept_ids = {d["dialogue_id"] for d in kept}
        self.assertEqual(kept_ids, {"fg1"})
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["dialogue_id"], "bg1")
        self.assertIn("fg1", dropped[0]["reason"])

    def test_bg_line_of_a_different_character_is_kept(self):
        lines = [
            {"dialogue_id": "fg1", "start": 0.0, "end": 2.0, "character_id": "charA", "is_bg_speech": False},
            {"dialogue_id": "bg1", "start": 0.5, "end": 1.5, "character_id": "charB", "is_bg_speech": True},
        ]
        kept, dropped = fx353.drop_bg_same_character(lines)
        kept_ids = {d["dialogue_id"] for d in kept}
        self.assertEqual(kept_ids, {"fg1", "bg1"})
        self.assertEqual(dropped, [])

    def test_non_overlapping_same_character_bg_line_is_kept(self):
        lines = [
            {"dialogue_id": "fg1", "start": 0.0, "end": 1.0, "character_id": "charA", "is_bg_speech": False},
            {"dialogue_id": "bg1", "start": 5.0, "end": 6.0, "character_id": "charA", "is_bg_speech": True},
        ]
        kept, dropped = fx353.drop_bg_same_character(lines)
        self.assertEqual({d["dialogue_id"] for d in kept}, {"fg1", "bg1"})
        self.assertEqual(dropped, [])


class TestRealPipelineActuallyCallsDropBgSameCharacter(unittest.TestCase):
    def test_pipeline_calls_drop_bg_same_character(self):
        self.assertRegex(PIPELINE_SRC, r"fx353\.drop_bg_same_character\(snapped\)")

    def test_dropped_lines_are_marked_has_speech_false(self):
        self.assertRegex(PIPELINE_SRC, r'it\["has_speech"\]\s*=\s*False')

    def test_call_site_is_after_speaker_clustering(self):
        cluster_idx = PIPELINE_SRC.index("cluster_characters_v35(")
        call_idx = PIPELINE_SRC.index("fx353.drop_bg_same_character(snapped)")
        self.assertLess(cluster_idx, call_idx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
