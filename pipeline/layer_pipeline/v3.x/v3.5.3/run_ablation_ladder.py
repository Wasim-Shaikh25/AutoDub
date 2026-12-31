#!/usr/bin/env python3
"""v3.5.2 ablation ladder on 2m09s: R0 = --baseline v3.2 golden, add one v3.5.x feature per rung; score every rung on the same comparator."""
import json, os, subprocess, sys, time, traceback
from pathlib import Path
os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
W = Path("/workspace/layer_test_v35")
sys.path.insert(0, str(W))
import layer_dub_pipeline as v35

from types import SimpleNamespace
def make_args(wav, dialogues, prefix, threads=4, baseline="v3.5", reuse_demucs=None, show_ds=None, **overrides):
    d = dict(
        work_dir=str(W), wav=str(wav), dialogues=(str(dialogues) if dialogues else None),
        out_prefix=prefix, source_lang="ko", target_lang="en",
        baseline=baseline, tts_model=None, snap_mode=None, scoring_mode=None,
        timing_rule=None, emotion_controls=None, voice_lock=None, natural_pause=None,
        strict_name_probe=None, debias_valence=None, retry_on_late=None,
        syllable_calibration=None, hybrid_tts=False, threads=threads,
        section_target_s=45.0, max_tts_calls=None,
        anchor_dir=str(W / "anchors_v35_cache"),
        show_dataset=(str(show_ds) if show_ds else None),
        reuse_demucs_dir=(str(reuse_demucs) if reuse_demucs else None),
        discover_bg_speech=None, preserve_nonverbals=None, probe_indextts2=False,
        emotion_model=None, speaker_model=None, emotion_fusion=None, instances=None,
    )
    d.update(overrides)
    return SimpleNamespace(**d)

OUT = W / "out"
demucs_2m = W / "demucs_reuse"
shared_models = {}
rungs = [
    ("R0_baseline_v32", "v3.2", dict(max_tts_calls=6, discover_bg_speech=False, preserve_nonverbals=False)),
    ("R1_plus_voice_lock", "v3.2", dict(voice_lock=True, max_tts_calls=6, discover_bg_speech=False, preserve_nonverbals=False)),
    ("R2_plus_emotion_controls", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=True, max_tts_calls=6, discover_bg_speech=False)),
    ("R3_plus_directional_debias", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=True, debias_valence=True, max_tts_calls=6, discover_bg_speech=False)),
    ("R4_plus_retry_fix", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=True, debias_valence=True, retry_on_late=True, max_tts_calls=6, discover_bg_speech=False)),
    ("R5_plus_syllable_calibration_v351", "v3.5", dict()),
]
ladder = []
for rname, base, ov in rungs:
    prefix = f"ladder_{rname}"
    print(f"\n================ [LADDER] {rname} ================", flush=True)
    t0 = time.time()
    try:
        v35.run_pipeline(make_args(W / "new_clip_2m09s.wav", W / "dialogues_merged.json", prefix,
                                   threads=4, baseline=base, reuse_demucs=demucs_2m, **ov), shared_models=shared_models)
    except Exception:
        print(f"[LADDER {rname}] ERROR", traceback.format_exc(), flush=True)
        ladder.append({"rung": rname, "error": traceback.format_exc()[-1500:]})
        continue
    subprocess.run([sys.executable, str(W / "compare_timing_report.py"),
                    "--report-json", str(OUT / f"layered_sync_report_{prefix}.json"),
                    "--orig-wav", str(W / "new_clip_2m09s.wav"),
                    "--no-vocals", str(OUT / f"no_vocals_{prefix}.wav"),
                    "--dub-mix", str(OUT / f"layered_dub_{prefix}.wav"),
                    "--dub-fg", str(OUT / f"dubbed_fg_vocals_{prefix}.wav"),
                    "--out-csv", str(OUT / f"metadata_comparison_{prefix}.csv"),
                    "--out-txt", str(OUT / f"metadata_comparison_{prefix}.txt"),
                    "--out-html", str(OUT / f"metadata_comparison_{prefix}.html"),
                    "--label", rname], check=False)
    sc_p = OUT / f"metadata_comparison_{prefix}.scorecard.json"
    sc = json.loads(sc_p.read_text()) if sc_p.exists() else {}
    sc["rung"] = rname
    sc["wall_s"] = round(time.time() - t0, 1)
    rep = json.loads((OUT / f"layered_sync_report_{prefix}.json").read_text())
    sc["lines_brief"] = [{k: s.get(k) for k in ("dialogue_id", "tts_text", "heard", "end_delta_ms", "trunc_s", "gate_cut", "tts_calls", "locked_anchor", "character_id", "emo_pass")} for s in rep["segments"]]
    ladder.append(sc)
    (OUT / "ladder_v352_summary.json").write_text(json.dumps(ladder, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[LADDER {rname}]", json.dumps({k: v for k, v in sc.items() if k != "lines_brief"}), flush=True)
print("[LADDER DONE]", flush=True)
