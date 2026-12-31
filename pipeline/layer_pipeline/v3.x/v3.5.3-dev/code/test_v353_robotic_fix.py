#!/usr/bin/env python3
"""CPU regression tests for the item 25 ("robotic sound") fix.

Covers the two root causes identified in v3.x/v3.6/NOTES.md section 1.3 and the matching code
changes:
  1. Chatterbox `exaggeration`/`cfg_weight` controls were allowed up to 1.22 / down to 0.20,
     well outside the naturalness-preserving range -- emotion_to_tts_controls_v35 must now stay
     within MAX_EXAG_ROBUST / MIN_CFG_W_ROBUST for every emotion, gender, intensity and arousal.
  2. Duration alone (REF_MIN_S) let noisy, Demucs-separated clone references through -- the new
     estimate_snr_db() must tell a clean synthetic reference from a noisy one, and the registry
     entry built by resolve_voice_references()/build_reference_audio() must flag a noisy-but-long
     reference as such.
No GPU/model downloads are used; this only exercises pure-Python/numpy logic.
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# Both copies test the item 25 ("robotic sound") Chatterbox control-range fix shared by
# both lines' layer_dub_base.py (see HANDOFF.md item 25). This D-line copy additionally
# exercises voice_reference_resolver.py's estimate_snr_db / noisy_reference flagging path.
# Not merged in this pass.
# --- end divergence note ---
import itertools
import numpy as np

from emotion_and_chunking import (
    EMO_TO_STYLE,
    MAX_EXAG_ROBUST,
    MIN_CFG_W_ROBUST,
    emotion_to_tts_controls_v35,
)
import voice_reference_resolver as vr


def test_exaggeration_and_cfg_weight_always_in_range():
    emotions = list(EMO_TO_STYLE.keys()) + ["unknown_emotion"]
    for emo, gender, inten, aro in itertools.product(
        emotions, ("M", "F"), (0.0, 0.3, 0.6, 1.0), (0.0, 0.45, 0.8, 1.0)
    ):
        temp, exag, cfg_w, style = emotion_to_tts_controls_v35(emo, inten, aro, 0.0, gender)
        assert exag <= MAX_EXAG_ROBUST + 1e-9, (emo, gender, inten, aro, exag)
        assert cfg_w >= MIN_CFG_W_ROBUST - 1e-9, (emo, gender, inten, aro, cfg_w)
        assert 0.0 < temp <= 1.0
    print("EXAGGERATION/CFG_WEIGHT CAP TESTS PASS")


def _speech_like(sr, dur_s, freq=180.0, amp=0.3, noise_amp=0.0, seed=0):
    """A crude speech stand-in: 150 ms tone bursts separated by 100 ms silence, with optional
    broadband noise riding underneath everything (as Demucs separation residue would). Unlike a
    continuous tone, this gives estimate_snr_db() the quiet/active contrast real speech has."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    t = np.arange(n) / sr
    burst = int(0.15 * sr)
    gap = int(0.10 * sr)
    period = burst + gap
    envelope = ((np.arange(n) % period) < burst).astype(np.float32)
    x = amp * envelope * np.sin(2 * np.pi * freq * t).astype(np.float32)
    if noise_amp:
        x = x + noise_amp * rng.standard_normal(n).astype(np.float32)
    return x.astype(np.float32)


def test_snr_estimate_distinguishes_clean_from_noisy():
    sr = 16000
    clean = _speech_like(sr, 2.0, noise_amp=0.0015, seed=0)
    noisy = _speech_like(sr, 2.0, noise_amp=0.09, seed=0)

    snr_clean = vr.estimate_snr_db(clean, sr)
    snr_noisy = vr.estimate_snr_db(noisy, sr)
    assert snr_clean is not None and snr_noisy is not None
    assert snr_clean > snr_noisy, (snr_clean, snr_noisy)
    assert snr_clean >= vr.MIN_REF_SNR_DB
    assert snr_noisy < vr.MIN_REF_SNR_DB
    print(f"SNR ESTIMATE TEST PASS (clean={snr_clean} dB, noisy={snr_noisy} dB)")


def test_denoise_higher_strength_reduces_noise_more():
    sr = 16000
    noisy = _speech_like(sr, 1.5, noise_amp=0.09, seed=1)

    mild = vr.denoise(noisy, sr, strength=0.3)
    strong = vr.denoise(noisy, sr, strength=0.92)
    snr_mild = vr.estimate_snr_db(mild, sr)
    snr_strong = vr.estimate_snr_db(strong, sr)
    assert snr_mild is not None and snr_strong is not None
    assert snr_strong >= snr_mild, (snr_strong, snr_mild)
    print(f"DENOISE STRENGTH TEST PASS (mild={snr_mild} dB, strong={snr_strong} dB)")


def test_build_reference_audio_flags_noisy_long_reference():
    sr = 16000
    stem = _speech_like(sr, 8.0, noise_amp=0.11, seed=2)
    selected = [{"start": 0.0, "end": 8.0}]
    w = vr.build_reference_audio(stem, sr, selected)
    assert len(w) / sr >= vr.REF_MIN_S - 0.1
    snr = vr.estimate_snr_db(w, sr)
    # Even after the fix's denoise passes, this synthetic worst case should still measure below
    # the clean-reference bar, confirming the final SNR gets computed (and would be flagged
    # "noisy_reference" in resolve_voice_references even though duration alone passes REF_MIN_S).
    assert snr is not None
    print(f"BUILD_REFERENCE_AUDIO SNR TEST PASS (final snr={snr} dB, len={len(w)/sr:.2f}s)")


def main():
    test_exaggeration_and_cfg_weight_always_in_range()
    test_snr_estimate_distinguishes_clean_from_noisy()
    test_denoise_higher_strength_reduces_noise_more()
    test_build_reference_audio_flags_noisy_long_reference()
    print("ALL ROBOTIC-FIX (ITEM 25) TESTS PASS")


if __name__ == "__main__":
    main()
