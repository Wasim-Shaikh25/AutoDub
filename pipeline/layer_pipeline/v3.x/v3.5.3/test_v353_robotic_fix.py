#!/usr/bin/env python3
"""CPU regression test for the item 25 ("robotic sound") Chatterbox control-range fix in the
incremental M/ line. See v3.x/v3.6/NOTES.md section 1.3 and
v3.5.3-dev/code/test_v353_robotic_fix.py (which also covers the voice-reference SNR gate that
only exists in the D/ dev line so far)."""
import itertools

from emotion_and_chunking import (
    EMO_TO_STYLE,
    emotion_to_tts_controls_v35,
)

# Issue #97: pin the expected literal safety-cap values here instead of importing
# MAX_EXAG_ROBUST/MIN_CFG_W_ROBUST from the module under test. Importing them meant a regression
# that weakened the caps in emotion_and_chunking.py would silently re-import the weakened value and
# this test would keep "passing" against whatever the module now says, instead of against the
# values it was actually written to enforce.
EXPECTED_MAX_EXAG_ROBUST = 0.75
EXPECTED_MIN_CFG_W_ROBUST = 0.30


def main():
    emotions = list(EMO_TO_STYLE.keys()) + ["unknown_emotion"]
    for emo, gender, inten, aro in itertools.product(
        emotions, ("M", "F"), (0.0, 0.3, 0.6, 1.0), (0.0, 0.45, 0.8, 1.0)
    ):
        temp, exag, cfg_w, style = emotion_to_tts_controls_v35(emo, inten, aro, 0.0, gender)
        assert exag <= EXPECTED_MAX_EXAG_ROBUST + 1e-9, (emo, gender, inten, aro, exag)
        assert cfg_w >= EXPECTED_MIN_CFG_W_ROBUST - 1e-9, (emo, gender, inten, aro, cfg_w)
        assert 0.0 < temp <= 1.0
    print("EXAGGERATION/CFG_WEIGHT CAP TESTS PASS")


if __name__ == "__main__":
    main()
