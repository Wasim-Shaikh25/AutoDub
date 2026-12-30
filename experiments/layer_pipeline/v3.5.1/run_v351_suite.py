#!/usr/bin/env python3
"""AutoDub v3.5.1 Stage 1: Score already-completed 2m09s, run clip3 (N=4) and bg_chatter_60s (models loaded ONCE)."""
import json, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
sys.path.insert(0, str(W))
import layer_dub_v35 as v35

OUT = W / "out"
OUT.mkdir(parents=True, exist_ok=True)
SUMMARY_P = OUT / "v351_suite_summary.json"
summary = json.loads(SUMMARY_P.read_text(encoding="utf-8")) if SUMMARY_P.exists() else {"runs": {}, "ladder": [], "bg_speech": {}}

def save_summary():
    SUMMARY_P.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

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
    )
    d.update(overrides)
    return SimpleNamespace(**d)

def score_run(prefix, orig_wav, label):
    rep_p = OUT / f"layered_sync_report_{prefix}.json"
    csv_p = OUT / f"metadata_comparison_{prefix}.csv"
    txt_p = OUT / f"metadata_comparison_{prefix}.txt"
    html_p = OUT / f"metadata_comparison_{prefix}.html"
    subprocess.run([
        sys.executable, str(W / "compare_metadata_v35.py"),
        "--report-json", str(rep_p),
        "--orig-wav", str(orig_wav),
        "--no-vocals", str(OUT / f"no_vocals_{prefix}.wav"),
        "--dub-mix", str(OUT / f"layered_dub_{prefix}.wav"),
        "--dub-fg", str(OUT / f"dubbed_fg_vocals_{prefix}.wav"),
        "--out-csv", str(csv_p), "--out-txt", str(txt_p), "--out-html", str(html_p),
        "--label", label,
    ], check=True)
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    segs = rep["segments"]
    n = len(segs)
    late = sum(1 for s in segs if int(s["end_delta_ms"]) > 150)
    unfilled = sum(1 for s in segs if int(s["end_delta_ms"]) < -150)
    w150 = sum(1 for s in segs if abs(int(s["end_delta_ms"])) <= 150)
    overlaps = int(rep.get("global_overlap_count", 0))
    timing_ok = sum(1 for s in segs if s.get("gate_timing", (int(s["end_delta_ms"]) <= 150 and s["gate_cut"])))
    core_ok = sum(1 for s in segs if s["meaning_gate_pass"] and s["gate_b"] and s["gate_c"] and s["gate_cut"] and int(s["end_delta_ms"]) <= 150 and not s.get("crosses_next", False))
    emo_ok = sum(1 for s in segs if s.get("emo_pass", False))
    cat_ok = sum(1 for s in segs if s.get("emo_cat_match", False))
    all_ok = sum(1 for s in segs if s["meaning_gate_pass"] and s["gate_b"] and s["gate_c"] and s["gate_cut"] and int(s["end_delta_ms"]) <= 150 and not s.get("crosses_next", False) and (s.get("utmos") is None or s["utmos"] >= 3.4) and s.get("emo_pass", False))
    char_anchors = {}
    inconsistencies = 0
    for s in segs:
        cid, anc = s["character_id"], s["locked_anchor"]
        if cid in char_anchors and char_anchors[cid] != anc:
            inconsistencies += 1
        char_anchors[cid] = anc
    child_used = sum(1 for s in segs if "child" in str(s.get("locked_anchor", "")))
    return {
        "prefix": prefix, "label": label, "n": n,
        "all_col_pass": all_ok, "core_pass": core_ok, "timing_pass": timing_ok,
        "within_150ms": w150, "late_gt_150ms": late, "global_overlaps": overlaps,
        "unfilled_red_gaps": unfilled, "emo_pass": emo_ok, "emo_cat_match": cat_ok,
        "mean_emo_cos": rep.get("mean_emo_emb_cos"), "avg_calls": rep.get("avg_tts_calls_per_line"),
        "chars": rep.get("character_count"), "child_anchors": child_used,
        "char_anchor_inconsistencies": inconsistencies,
        "elapsed_s": rep.get("elapsed_s"), "l3_elapsed_s": rep.get("l3_elapsed_s"),
    }

# C.1a already finished! Just score it cleanly.
if (OUT / "layered_sync_report_v351_2m09s_n4.json").exists():
    m_2m = score_run("v351_2m09s_n4", W / "new_clip_2m09s.wav", "v3.5.1_2m09s_N4")
    summary["runs"]["v351_2m09s_n4"] = m_2m
    save_summary()
    print("[C.1a SCORED]", json.dumps(m_2m), flush=True)

shared_models = {}

# C.1b: v3.5.1 on clip3 (N=4)
print("\n================ [C.1b] v3.5.1 on clip3 (N=4) ================", flush=True)
v35.run_pipeline(make_args(
    W / "clip3_44k.wav", None, "v351_clip3_n4",
    threads=4, baseline="v3.5", show_ds=W / "show_ds_v351_clip3",
    discover_bg_speech=True,
), shared_models=shared_models)
m_c3 = score_run("v351_clip3_n4", W / "clip3_44k.wav", "v3.5.1_clip3_N4")
summary["runs"]["v351_clip3_n4"] = m_c3
save_summary()
print("[C.1b RESULT]", json.dumps(m_c3), flush=True)

# C.5: Background Speech on real unsubtitled chatter scene (bg_chatter_60s)
print("\n================ [C.5] Background Speech on bg_chatter_60s ================", flush=True)
v35.run_pipeline(make_args(
    W / "bg_chatter_60s.wav", W / "dialogues_bg_chatter_60s.json", "v351_bg_chatter",
    threads=4, baseline="v3.5", show_ds=W / "show_ds_v351_bg",
    discover_bg_speech=True,
), shared_models=shared_models)
bg_rep = json.loads((OUT / "layered_sync_report_v351_bg_chatter.json").read_text(encoding="utf-8"))
bg_lines = [s for s in bg_rep["segments"] if s.get("is_bg_speech")]
fg_lines = [s for s in bg_rep["segments"] if not s.get("is_bg_speech")]
summary["bg_speech"] = {
    "total_lines": len(bg_rep["segments"]),
    "fg_lines": len(fg_lines),
    "bg_lines_detected": len(bg_lines),
    "bg_details": [
        {
            "id": s["dialogue_id"], "start": s["start"], "end": s["end"],
            "ko_asr": s["ko_asr"], "tts_text": s["tts_text"],
            "end_delta_ms": s["end_delta_ms"], "char": s["character_id"],
        } for s in bg_lines
    ],
}
save_summary()
print("[C.5 BG RESULT]", json.dumps(summary["bg_speech"], ensure_ascii=False), flush=True)
