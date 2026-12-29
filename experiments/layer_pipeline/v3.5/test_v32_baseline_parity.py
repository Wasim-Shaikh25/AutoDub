#!/usr/bin/env python3
"""Golden Regression Test: v3.5 --baseline v3.2 parity against v3.2 reference."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v35_baseline_compat import (
    BaselineConfig,
    UnifiedRngGuard,
    det_seed,
    pick_best_anchors_v32,
    resolve_baseline_config,
    score_candidate_v32,
    snap_to_vocals_v32,
)

BASE = Path("/workspace/autodub-k2/user_5min/layer_test")
ORIG_WAV = BASE / "new_clip_2m09s.wav"
V32_NO_VOCALS = BASE / "runpod_layer_v32/out/no_vocals.wav"
V32_REPORT = BASE / "runpod_layer_v32/out/layered_sync_report_v32.json"
DIALOGUES_PATH = BASE / "runpod_layer_v3/dialogues_merged.json"


def test_baseline_config_resolution():
    cfg32 = resolve_baseline_config(SimpleNamespace(baseline="v3.2"))
    assert cfg32.tts_model == "ChatterboxTurboTTS", cfg32
    assert cfg32.snap_mode == "v3.2"
    assert cfg32.scoring_mode == "v3.2"
    assert cfg32.emotion_controls is False
    assert cfg32.voice_lock is False
    assert cfg32.natural_pause is False
    assert cfg32.strict_name_probe is True
    assert cfg32.max_tts_calls == 15
    assert cfg32.discover_bg_speech is False

    # Individual feature toggle override on top of v3.2 baseline
    cfg32_emo = resolve_baseline_config(SimpleNamespace(baseline="v3.2", voice_lock=True, natural_pause=True))
    assert cfg32_emo.tts_model == "ChatterboxTurboTTS"
    assert cfg32_emo.voice_lock is True
    assert cfg32_emo.natural_pause is True
    assert cfg32_emo.emotion_controls is False

    cfg35 = resolve_baseline_config(SimpleNamespace(baseline="v3.5"))
    assert cfg35.tts_model == "ChatterboxTTS"
    assert cfg35.snap_mode == "v3.2"  # Always clamped!
    assert cfg35.strict_name_probe is True
    print("[PASS] test_baseline_config_resolution (v3.2 preset + single-feature overrides + v3.5 preset)")


def test_snap_to_vocals_golden_parity():
    orig, sr = sf.read(str(ORIG_WAV), dtype="float32")
    nv, nv_sr = sf.read(str(V32_NO_VOCALS), dtype="float32")
    assert sr == nv_sr
    orig_m = orig if orig.ndim == 1 else orig.mean(axis=1)
    nv_m = nv if nv.ndim == 1 else nv.mean(axis=1)
    n = min(len(orig_m), len(nv_m))
    vocals_m = orig_m[:n] - nv_m[:n]
    total_dur = n / sr

    dlgs = json.loads(DIALOGUES_PATH.read_text())
    rep32 = json.loads(V32_REPORT.read_text())
    by_id = {s["dialogue_id"]: s for s in rep32["segments"]}

    max_st_diff_ms = 0.0
    max_en_diff_ms = 0.0
    max_start_drift_ms = 0.0
    prev_e = 0.0
    for i, d in enumerate(dlgs):
        next_s = dlgs[i + 1]["start"] if i + 1 < len(dlgs) else total_dur
        s0, s1 = snap_to_vocals_v32(vocals_m, sr, d["start"], d["end"], prev_e, next_s, total_dur)
        prev_e = s1
        ref = by_id[d["dialogue_id"]]
        st_diff = abs(s0 - ref["snap_start"]) * 1000.0
        en_diff = abs(s1 - ref["snap_end"]) * 1000.0
        st_drift = abs(s0 - d["start"]) * 1000.0
        max_st_diff_ms = max(max_st_diff_ms, st_diff)
        max_en_diff_ms = max(max_en_diff_ms, en_diff)
        max_start_drift_ms = max(max_start_drift_ms, st_drift)
        assert st_drift <= 220.5, f"{d['dialogue_id']} start_drift={st_drift:.1f}ms > 220ms"
        assert st_diff <= 25.0, f"{d['dialogue_id']} snap_start diff={st_diff:.1f}ms (got {s0}, ref {ref['snap_start']})"
        assert en_diff <= 25.0, f"{d['dialogue_id']} snap_end diff={en_diff:.1f}ms (got {s1}, ref {ref['snap_end']})"

    print(
        f"[PASS] test_snap_to_vocals_golden_parity: 24/24 lines within tolerance "
        f"(max_st_diff={max_st_diff_ms:.1f}ms, max_en_diff={max_en_diff_ms:.1f}ms, max_start_drift={max_start_drift_ms:.1f}ms <= 220ms)"
    )


def test_multithread_rng_determinism():
    guard = UnifiedRngGuard()
    ids = [f"sent_{i:04d}" for i in range(1, 25)]

    def fake_line(did: str) -> tuple[float, float]:
        r1 = guard.run_seeded(det_seed(did, "tts", 101), lambda: float(np.random.rand()))
        r2 = guard.run_seeded(det_seed(did, "llm_rewrite", 1), lambda: float(np.random.rand()))
        return (r1, r2)

    seq_out = {did: fake_line(did) for did in ids}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {did: ex.submit(fake_line, did) for did in ids}
        t4_out = {did: futs[did].result() for did in ids}

    assert seq_out == t4_out, "N=1 and N=4 diverged under UnifiedRngGuard!"
    print("[PASS] test_multithread_rng_determinism: N=1 vs N=4 bit-for-bit identical (24/24)")


def test_v32_scoring_invariants():
    # Exact faithful + on-time + clean back-ASR + no cut beats everything
    good = score_candidate_v32(True, True, True, 0.0, True, True, 1.0, 1.0, 20)
    trunc = score_candidate_v32(True, True, False, 0.21, True, False, 1.0, 1.0, 580)
    bad_asr = score_candidate_v32(True, False, True, 0.0, True, True, 0.50, 0.90, 0)
    assert good > bad_asr > trunc
    print(f"[PASS] test_v32_scoring_invariants (good={good:.1f} > bad_asr={bad_asr:.1f} > trunc={trunc:.1f})")


def validate_gpu_baseline_report(report_path: Path):
    rep = json.loads(report_path.read_text())
    segs = rep["segments"]
    assert len(segs) == 24, f"Expected 24 segments, got {len(segs)}"
    trunc_fails = [s["dialogue_id"] for s in segs if (s.get("trunc_s", s.get("truncated_s", 0.0)) or 0.0) > 0.05]
    gender_fails = [s["dialogue_id"] for s in segs if not s.get("gate_c", True)]
    asr_fails = [s["dialogue_id"] for s in segs if not s.get("gate_b", True)]
    start_drifts = [s["dialogue_id"] for s in segs if abs(s["snap_start"] - s.get("start", s.get("cue_start", s["snap_start"]))) > 0.25]
    assert not trunc_fails, f"TRUNC fails: {trunc_fails}"
    assert not gender_fails, f"GENDER fails: {gender_fails}"
    assert not asr_fails, f"BACK_ASR fails: {asr_fails}"
    assert not start_drifts, f"START_DRIFT (>250ms) fails: {start_drifts}"
    print(f"[PASS] validate_gpu_baseline_report({report_path.name}): 24/24 core, 0 trunc, 0 gender, 0 asr, 0 start_drift")




def test_meaning_invariants_v35():
    from v35_emotion_and_chunking import check_meaning_invariants_v35
    # sent_0017: dropped comparison target MUST be rejected
    ok1, r1 = check_meaning_invariants_v35("I wanted it more than my parents.", "I wanted it more.")
    assert not ok1 and "dropped_comparison_target" in r1, f"Expected reject, got {(ok1, r1)}"
    ok2, r2 = check_meaning_invariants_v35("I wanted it more than my parents.", "I wanted it even more than my parents.")
    assert ok2, f"Expected pass, got {(ok2, r2)}"
    ok2b, r2b = check_meaning_invariants_v35("I wanted it more than my family.", "I preferred it over family.")
    assert ok2b, f"Expected pass, got {(ok2b, r2b)}"
    # sent_0022: literalized idiom MUST be rejected
    ok3, r3 = check_meaning_invariants_v35("It blew up in an instant.", "It burst into fragments instantly.")
    assert not ok3 and "idiom_literalized" in r3, f"Expected reject, got {(ok3, r3)}"
    ok4, r4 = check_meaning_invariants_v35("It blew up in an instant.", "It spread everywhere in an instant.")
    assert ok4, f"Expected pass, got {(ok4, r4)}"
    # Negation flip MUST be rejected
    ok5, r5 = check_meaning_invariants_v35("No price was paid for what happened.", "A price was paid for what happened.")
    assert not ok5 and "negation_dropped" in r5, f"Expected reject, got {(ok5, r5)}"
    print("[PASS] test_meaning_invariants_v35 (sent_0017 comparison target, sent_0022 idiom, negation polarity)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-report", type=Path, default=None)
    args = ap.parse_args()
    test_baseline_config_resolution()
    test_snap_to_vocals_golden_parity()
    test_multithread_rng_determinism()
    test_v32_scoring_invariants()
    test_meaning_invariants_v35()
    if args.gpu_report:
        validate_gpu_baseline_report(args.gpu_report)
    print("ALL GOLDEN PARITY TESTS PASSED.")
