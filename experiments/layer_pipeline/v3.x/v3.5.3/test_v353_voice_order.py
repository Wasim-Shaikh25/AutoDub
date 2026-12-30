#!/usr/bin/env python3
"""CPU regression tests for v3.5.3 items 41/42: voice order + fingerprint-gated retries.

These tests exercise the pure decision logic (v353_voice_fingerprint.py) and the line-level adapter
(v353_voice_refs.build_line_level_res) that layer_dub_v35.py wires into the pipeline when
--voice-source dataset_or_clone (the default outside --baseline v3.2). They do not require Chatterbox,
WavLM, or any other model weights, so they can run anywhere this repo's dependencies are installed.

A full end-to-end check (real audio cloning quality, UTMOS, back-ASR) still needs a CPU scorecard run
with real ChatterboxTTS (experiments/layer_pipeline/v3.x/tools/cpu_scorecard.sh) or a GPU listen; that is
explicitly NOT claimed to be covered here.
"""
import numpy as np

import v353_voice_fingerprint as vfp
import v353_voice_refs as vr


def _vec(bucket: int, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[bucket % dim] = 1.0
    v[(bucket + 1) % dim] = 0.25
    return v


def test_decide_voice_branch_order():
    # Branch 1: fingerprint already in the show dataset -> reuse the stored voice.
    br = vfp.decide_voice_branch(fingerprint_found=True, similarity=0.91, has_words=True, dataset_character="show_char_001_F")
    assert br["branch"] == "1_dataset_fingerprint" and br["voice"] == "stored:show_char_001_F"
    # Branch 2: no fingerprint AND no words -> keep original audio, never clone.
    br = vfp.decide_voice_branch(fingerprint_found=False, similarity=None, has_words=False)
    assert br["branch"] == "2_no_fingerprint_no_words_keep_original" and br["voice"] == "original_audio"
    # Branch 3: no fingerprint but the line has words -> clone from the character's own clean lines.
    br = vfp.decide_voice_branch(fingerprint_found=False, similarity=None, has_words=True)
    assert br["branch"] == "3_no_fingerprint_words_clone_and_register"
    print("decide_voice_branch: PASS")


def test_decide_line_voice_nonverbal_always_wins():
    # A wordless vocalisation keeps the original audio even when the character DOES have a fingerprint
    # (the nonverbal rule overrides branch 1; HANDOFF.md rule 11).
    lookup = {"fingerprint_found": True, "dataset_character": "show_char_002_M", "similarity": 0.88}
    br = vfp.decide_line_voice(lookup=lookup, has_words=False, nonverbal=True, nonverbal_reason="scream")
    assert br["branch"] == "nonverbal_gate_keep_original" and br["voice"] == "original_audio"
    print("decide_line_voice nonverbal override: PASS")


def test_lookup_dataset_fingerprint_threshold_and_gender():
    own = _vec(10)
    registry_fps = {"show_char_001_F": _vec(10), "show_char_002_M": _vec(50)}
    # Same vector, same gender -> found.
    lk = vfp.lookup_dataset_fingerprint(own, registry_fps, gender="F")
    assert lk["fingerprint_found"] and lk["dataset_character"] == "show_char_001_F"
    # Same vector, but restricted to the other gender's registry id -> not found (id filtered out).
    lk = vfp.lookup_dataset_fingerprint(own, registry_fps, gender="M")
    assert not lk["fingerprint_found"]
    # Below threshold -> not found even without a gender filter.
    lk = vfp.lookup_dataset_fingerprint(_vec(10), {"show_char_003_F": _vec(200)}, gender="F")
    assert not lk["fingerprint_found"]
    print("lookup_dataset_fingerprint: PASS")


def test_tts_identity_gate_bounded_retries():
    own_fp, other_fp = _vec(1), _vec(99)
    calls = {"n": 0}

    def embed_fn(wav, sr):
        # First call (original TTS) returns the WRONG voice; every rerender fixes it.
        return other_fp if calls["n"] == 0 else own_fp

    def rerender(_k):
        calls["n"] += 1
        return np.ones(4, dtype=np.float32)

    res = vfp.tts_identity_gate(embed_fn, np.ones(4, dtype=np.float32), 16000, own_fp, {"other": other_fp},
                                rerender=rerender, max_retries=2)
    assert res["status"] == "PASS" and res["replaced"] and res["ledger"]["rerenders"] == 1
    assert calls["n"] == 1, "should stop re-rendering once the identity check passes"

    # Now force every rerender to still mismatch; it must give up after exactly max_retries=2 and FLAG.
    calls["n"] = 0

    def embed_fn_always_wrong(wav, sr):
        return other_fp

    def rerender_counting(_k):
        calls["n"] += 1
        return np.ones(4, dtype=np.float32)

    res = vfp.tts_identity_gate(embed_fn_always_wrong, np.ones(4, dtype=np.float32), 16000, own_fp,
                                {"other": other_fp}, rerender=rerender_counting, max_retries=2)
    assert res["status"] == "FLAG"
    assert calls["n"] == 2, f"must re-render at most 2 times, got {calls['n']}"
    print("tts_identity_gate bounded retries: PASS")


def test_build_line_level_res_excludes_overlap_as_clone_material():
    vocals = np.zeros(16000, dtype=np.float32)
    snapped = [
        {"dialogue_id": "a1", "character_id": "char_01_F", "has_speech": True, "is_overlapping": False,
         "snap_start": 0.0, "snap_end": 1.0, "ko_active_start": 0.0, "ko_active_end": 1.0,
         "orig_gender": "F", "orig_f0_hz": 210.0, "ko_asr": "hi", "ref_text": "Hi"},
        {"dialogue_id": "a2", "character_id": "char_01_F", "has_speech": True, "is_overlapping": True,
         "snap_start": 1.0, "snap_end": 2.0, "ko_active_start": 1.0, "ko_active_end": 2.0,
         "orig_gender": "F", "orig_f0_hz": 215.0, "ko_asr": "both talk", "ref_text": "Both talk"},
        {"dialogue_id": "b1", "character_id": "char_02_M", "has_speech": True, "is_overlapping": False,
         "snap_start": 2.0, "snap_end": 3.0, "ko_active_start": 2.0, "ko_active_end": 3.0,
         "orig_gender": "M", "orig_f0_hz": 110.0, "ko_asr": "hey", "ref_text": "Hey"},
        # has_speech False lines must be left out of the reference material entirely.
        {"dialogue_id": "a3", "character_id": "char_01_F", "has_speech": False, "is_overlapping": False,
         "snap_start": 3.0, "snap_end": 4.0, "ko_active_start": 3.0, "ko_active_end": 4.0,
         "orig_gender": "F", "orig_f0_hz": 200.0, "ko_asr": "", "ref_text": ""},
    ]
    voice_bank = {"char_01_F": {"gender": "F"}, "char_02_M": {"gender": "M"}}
    res, analysis = vr.build_line_level_res(snapped, voice_bank, vocals)

    assert set(res["stems"]) == {"char_01_F", "char_02_M"}
    assert res["overlaps"] == [] and res["fingerprints"] == {}
    f_segs = res["segments"]["char_01_F"]
    assert len(f_segs) == 2, "only the 2 has_speech lines for char_01_F, not the dropped a3"
    sources = {round(s["start"]): s["source"] for s in f_segs}
    assert sources[0] == "single" and sources[1] == "overlap"
    assert analysis["char_01_F"]["gender"] == "F" and analysis["char_02_M"]["gender"] == "M"
    m_segs = res["segments"]["char_02_M"]
    assert len(m_segs) == 1 and m_segs[0]["source"] == "single"
    print("build_line_level_res: PASS")


def main():
    test_decide_voice_branch_order()
    test_decide_line_voice_nonverbal_always_wins()
    test_lookup_dataset_fingerprint_threshold_and_gender()
    test_tts_identity_gate_bounded_retries()
    test_build_line_level_res_excludes_overlap_as_clone_material()
    print("VOICE-ORDER TESTS PASS")


if __name__ == "__main__":
    main()
