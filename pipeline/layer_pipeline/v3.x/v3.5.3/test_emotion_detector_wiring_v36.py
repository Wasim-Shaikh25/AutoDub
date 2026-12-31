#!/usr/bin/env python3
"""Regression tests for v3.6 (closes item 26, "flat emotion"): predict_sensevoice and
predict_emotion2vec must actually be invoked by the real pipeline (layer_dub_pipeline.py),
not just exist as unused functions in emotion_speaker_detectors.py, and their votes must
reach fuse_emotion()'s _votes dict under the "sensevoice"/"emotion2vec" keys it expects.

No GPU/funasr/torch-model dependency: this exercises (1) fuse_emotion() directly with
synthetic sensevoice/emotion2vec votes to prove the fusion logic actually uses them, and
(2) a static check on the real pipeline source so the wiring itself can't silently regress
back to dead code.

Run: python test_emotion_detector_wiring_v36.py
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import emotion_fusion as ef

PIPELINE_SRC = (Path(__file__).parent / "layer_dub_pipeline.py").read_text(encoding="utf-8")


class TestSenseVoiceAndEmotion2vecVotesReachFusion(unittest.TestCase):
    def test_sensevoice_vote_is_the_category_owner_when_native_language(self):
        votes = {"sensevoice": {"cat": "angry", "conf": 0.9}}
        out = ef.fuse_emotion(votes, lang="ko")
        self.assertEqual(out["final_emotion"], "angry")
        self.assertEqual(out["category_owner"], "sensevoice")

    def test_emotion2vec_breaks_the_tie_when_sensevoice_confidence_is_low(self):
        votes = {
            "sensevoice": {"cat": "sad", "conf": 0.2},
            "emotion2vec": {"cat": "angry", "conf": 0.8, "top2": ["angry", "sad"]},
        }
        out = ef.fuse_emotion(votes, lang="ko")
        self.assertIn("tiebreak_emotion2vec", out["fusion_reason"])

    def test_emotion2vec_only_vote_used_when_sensevoice_absent(self):
        votes = {"emotion2vec": {"cat": "happy", "conf": 0.7, "top2": ["happy", "neutral"]}}
        out = ef.fuse_emotion(votes, lang="en")
        self.assertEqual(out["final_emotion"], "happy")
        self.assertEqual(out["category_owner"], "emotion2vec(no-sensevoice)")

    def test_raw_votes_echo_back_both_detectors(self):
        votes = {
            "sensevoice": {"cat": "neutral", "conf": 0.1},
            "emotion2vec": {"cat": "fearful", "conf": 0.9, "top2": ["fearful", "sad"]},
        }
        out = ef.fuse_emotion(votes, lang="ko")
        self.assertIsNotNone(out["raw_votes"]["sensevoice"])
        self.assertIsNotNone(out["raw_votes"]["emotion2vec"])


class TestRealPipelineActuallyCallsBothDetectors(unittest.TestCase):
    """Static guards: these fail if the wiring added for item 26 is ever reverted, i.e. if
    the real pipeline goes back to only building dims/scene_text/legacy votes."""

    def test_pipeline_imports_both_predict_functions(self):
        self.assertIn("predict_sensevoice", PIPELINE_SRC)
        self.assertIn("predict_emotion2vec", PIPELINE_SRC)
        self.assertRegex(PIPELINE_SRC, r"from emotion_speaker_detectors import \(")

    def test_pipeline_calls_both_predict_functions_not_just_imports_them(self):
        self.assertRegex(PIPELINE_SRC, r"predict_sensevoice\(sv_model")
        self.assertRegex(PIPELINE_SRC, r"predict_emotion2vec\(e2v_model")

    def test_pipeline_adds_sensevoice_and_emotion2vec_keys_to_votes_dict(self):
        self.assertRegex(PIPELINE_SRC, r'_votes\["sensevoice"\]\s*=')
        self.assertRegex(PIPELINE_SRC, r'_votes\["emotion2vec"\]\s*=')

    def test_detector_loading_is_gated_by_the_same_condition_fuse_emotion_uses(self):
        # Both the detector-loading block and the fuse_emotion call site must agree on when
        # fusion (and therefore the detectors feeding it) is actually active, so the ledger's
        # emotion_category_model provenance is no longer a false record of a model that was
        # never run.
        gate = re.search(r'_detectors_on = (.+)', PIPELINE_SRC)
        fusion_gate = re.search(r'if (model_sel\.get\("emotion_fusion"\) == "auto" and cfg\.baseline != "v3\.2"):',
                                 PIPELINE_SRC)
        self.assertIsNotNone(gate)
        self.assertIsNotNone(fusion_gate)
        self.assertEqual(gate.group(1).strip(), fusion_gate.group(1).strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
