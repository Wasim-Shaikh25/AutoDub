#!/usr/bin/env python3
"""Phase C.2: Isolated Ablation Ladder on 2m09s (reusing Demucs + shared_models)."""
import json, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
sys.path.insert(0, str(W))
import layer_dub_v35 as v35
from run_v351_suite import make_args, score_run, SUMMARY_P

summary = json.loads(SUMMARY_P.read_text(encoding="utf-8")) if SUMMARY_P.exists() else {"runs": {}, "ladder": []}
demucs_2m = W / "demucs_v351_2m09s_n4"
shared_models = {}

rungs = [
    ("R0_baseline_v32", "v3.2", dict(max_tts_calls=6, discover_bg_speech=False, preserve_nonverbals=False)),
    ("R1_plus_voice_lock", "v3.2", dict(voice_lock=True, max_tts_calls=6, discover_bg_speech=False, preserve_nonverbals=False)),
    ("R2_plus_emotion_controls", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=True, max_tts_calls=6, discover_bg_speech=False)),
    ("R3_plus_directional_debias", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=True, debias_valence=True, max_tts_calls=6, discover_bg_speech=False)),
    ("R4_plus_retry_fix", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=True, debias_valence=True, retry_on_late=True, max_tts_calls=6, discover_bg_speech=False)),
]

summary["ladder"] = []
for rname, base, ov in rungs:
    print(f"\n================ [C.2 LADDER] {rname} ================", flush=True)
    v35.run_pipeline(make_args(
        W / "new_clip_2m09s.wav", W / "dialogues_merged.json", f"ladder_{rname}",
        threads=4, baseline=base, reuse_demucs=demucs_2m, **ov
    ), shared_models=shared_models)
    mr = score_run(f"ladder_{rname}", W / "new_clip_2m09s.wav", rname)
    summary["ladder"].append(mr)
    SUMMARY_P.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LADDER {rname}]", json.dumps(mr), flush=True)

if "v351_2m09s_n4" in summary.get("runs", {}):
    r5 = dict(summary["runs"]["v351_2m09s_n4"])
    r5["label"] = "R5_plus_syllable_calibration_v351"
    summary["ladder"].append(r5)
    SUMMARY_P.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("[LADDER DONE]", flush=True)
