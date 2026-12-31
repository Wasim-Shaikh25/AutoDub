#!/usr/bin/env python3
"""Regression tests for v3.6 (Finding D, extends item 40): nonverbal_gate.py's classify()/
split_mixed() implement splitting a segment that mixes real words with a non-verbal sound
(e.g. a laugh mid-sentence), but used to be imported ONLY by preflight_check.py's import
sanity check and by test_nonverbal_classifier.py -- never by the real pipeline. They are now
called from layer_dub_pipeline.py's per-line voice-branch decision (right next to the
existing fx353.classify_nonverbal_v353 call), recording the mixed detection + computed
word/vocalisation split onto the item and into the ledger.

Caveat this test documents rather than hides: split_mixed()'s word_spans come from a real
need_words=True re-ASR of the line's own segment when that succeeds; if it fails, split_mixed
itself already defines graceful "no timestamps" behaviour (whole segment kept for review) and
that is what gets recorded. Actually re-splicing the final mix audio to dub only the word
portion and keep the vocalisation portion's original audio is NOT done here -- the per-line
TTS placement system places exactly one clip for the whole dialogue line, and carving that
into sub-spans is a design change beyond this wiring fix.

No GPU/model dependency.

Run: python test_nonverbal_gate_wiring_v36.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nonverbal_gate as nvgate  # noqa: E402

PIPELINE_SRC = (Path(__file__).parent / "layer_dub_pipeline.py").read_text(encoding="utf-8")


class TestNonverbalGateClassifyDetectsMixedLines(unittest.TestCase):
    def test_words_plus_laughter_event_is_mixed(self):
        line = {"dialogue_id": "d1", "start": 0.0, "end": 3.0, "src_asr": "진짜요 하하",
                "ref_text": "Really, haha"}
        out = nvgate.classify(line, sv_events=["laughter"])
        self.assertTrue(out["mixed_words_and_vocalisation"])
        self.assertFalse(out["nonverbal"])

    def test_pure_words_no_event_is_not_mixed(self):
        line = {"dialogue_id": "d2", "start": 0.0, "end": 3.0, "src_asr": "안녕하세요",
                "ref_text": "Hello there"}
        out = nvgate.classify(line, sv_events=[])
        self.assertFalse(out["mixed_words_and_vocalisation"])


class TestSplitMixedGracefulWithoutTimestamps(unittest.TestCase):
    def test_no_word_spans_returns_review_note(self):
        import numpy as np
        vocals = np.zeros(16000 * 3, dtype=np.float32)
        out = nvgate.split_mixed({"start": 0.0, "end": 3.0}, vocals, 16000, word_spans=None)
        self.assertEqual(out["word_spans"], [])
        self.assertEqual(out["vocalisation_spans"], [])
        self.assertIn("no word timestamps", out["note"])


class TestRealPipelineActuallyUsesNonverbalGate(unittest.TestCase):
    def test_pipeline_imports_nonverbal_gate_as_nvgate(self):
        self.assertRegex(PIPELINE_SRC, r"import nonverbal_gate as nvgate")

    def test_pipeline_calls_classify(self):
        self.assertRegex(PIPELINE_SRC, r"nvgate\.classify\(")

    def test_pipeline_calls_split_mixed_when_mixed_detected(self):
        self.assertRegex(PIPELINE_SRC, r"nvgate\.split_mixed\(")
        self.assertRegex(PIPELINE_SRC, r'_nv_gate\.get\("mixed_words_and_vocalisation"\)')

    def test_mixed_flag_is_recorded_on_the_item_and_frozen_to_the_ledger(self):
        self.assertRegex(PIPELINE_SRC, r'it\["nonverbal_gate"\]\s*=\s*_nv_gate')
        self.assertRegex(PIPELINE_SRC, r'"mixed_words_and_vocalisation":\s*bool\(_nv_gate')


if __name__ == "__main__":
    unittest.main(verbosity=2)
