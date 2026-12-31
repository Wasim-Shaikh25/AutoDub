#!/usr/bin/env python3
"""Pure-Python regression tests for v3.6 item 43: a sad or death-topic line must never be
synthesized as "happy", regardless of what the (possibly Demucs-degraded) acoustic emotion
classifiers decide on their own. No GPU/TTS/ASR dependencies -- exercises v353_emotion.py's
decide() / apply_text_override() / pipeline_emotion() directly with constructed inputs.

Run: python test_emotion_fix_v36.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import v353_emotion as em353


class TestNeverHappyForDeathOrSadText(unittest.TestCase):
    def test_death_topic_with_misleadingly_positive_dims_is_sad_not_happy(self):
        """Degraded Demucs-separated audio can read as positive valence even on a grim line.
        SenseVoice gives no usable raw answer (cat_raw=unknown): dims alone would read
        aro>=0.75 & val>=0.65 -> 'happy' per decide(); the text override must block that."""
        sv = {"cat_raw": "unknown", "cat": "unknown"}
        dims = {"arousal": 0.80, "valence": 0.70, "dominance": 0.55}
        text = "Did Ume Hye-rin pass away?"
        dec = em353.pipeline_emotion(sv, dims, text, source_text="")
        self.assertNotEqual(dec["emotion"], "happy")
        self.assertIn(dec["emotion"], ("sad", "surprised", "angry", "fearful"))

    def test_sensevoice_raw_happy_overridden_by_death_text(self):
        """Even when SenseVoice's own unconstrained answer is 'happy' (misclassified from a
        degraded/noisy clone reference), a death/violence-topic line must still end up sad."""
        sv = {"cat_raw": "happy", "cat": "happy"}
        dims = {"arousal": 0.6, "valence": 0.6, "dominance": 0.5}
        text = "He killed himself. I can't believe it."
        dec = em353.pipeline_emotion(sv, dims, text, source_text="")
        self.assertEqual(dec["emotion"], "sad")

    def test_korean_source_death_keyword_forces_topic_even_if_english_is_vague(self):
        """The translated English line can be bland/short while the Korean source is explicit
        about death (자살/사망/죽었/살해) -- pipeline_emotion must still catch the topic."""
        sv = {"cat_raw": "unknown", "cat": "unknown"}
        dims = {"arousal": 0.55, "valence": 0.60, "dominance": 0.5}
        text = "What happened to her?"
        source_text = "그녀는 자살했어요"  # "she committed suicide"
        dec = em353.pipeline_emotion(sv, dims, text, source_text=source_text)
        self.assertNotEqual(dec["emotion"], "happy")

    def test_genuinely_happy_line_is_not_over_corrected(self):
        """A real toast/celebration line must still come out happy -- the override is one-directional
        (negative/death text can't be happy), not a blanket suppression of happy."""
        sv = {"cat_raw": "happy", "cat": "happy"}
        dims = {"arousal": 0.75, "valence": 0.80, "dominance": 0.6}
        text = "Cheers! Champagne for everyone, congratulations!"
        dec = em353.pipeline_emotion(sv, dims, text, source_text="")
        self.assertEqual(dec["emotion"], "happy")

    def test_neighbor_death_topic_with_negative_local_audio_flips_neutral_to_sad(self):
        """A line with no explicit death wording of its own ('What now?') still gets pulled to sad
        when a nearby line (within the 5s window) is about death and this line's own audio valence
        is negative -- the scene-context safety net in pipeline_emotion()."""
        sv = {"cat_raw": "unknown", "cat": "unknown"}
        dims = {"arousal": 0.55, "valence": 0.40, "dominance": 0.5}
        text = "What now?"
        neighbors = [{"dialogue_id": "d2", "text": "She died yesterday.", "source_text": ""}]
        dec = em353.pipeline_emotion(sv, dims, text, source_text="", neighbors=neighbors)
        self.assertEqual(dec["emotion"], "sad")

    def test_angry_shout_not_forced_happy_by_positive_dims_noise(self):
        """An imperative shout ('Step aside!') must read as angry even if the dims model's
        valence misreads positive -- regression guard for the decide() text/scene branch."""
        sv = {"cat_raw": "unknown", "cat": "unknown"}
        dims = {"arousal": 0.85, "valence": 0.70, "dominance": 0.80}
        text = "Step aside! Get out of my way!"
        dec = em353.pipeline_emotion(sv, dims, text, source_text="")
        self.assertEqual(dec["emotion"], "angry")

    def test_text_polarity_helper_classifies_death_as_negative(self):
        pol = em353.text_polarity("He died. It was murder.")
        self.assertEqual(pol, "neg")

    def test_topic_regex_flags_death_violence_accusation(self):
        self.assertTrue(em353.TOPIC_WORDS.search("What was the cause of death?"))
        self.assertFalse(em353.TOPIC_WORDS.search("Would you like some champagne?"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
