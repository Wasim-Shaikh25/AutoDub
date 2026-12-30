#!/usr/bin/env python3
"""Single-session GPU runner for AutoDub v3.5 Proof Run + POC 2 (N=1 vs N=4) + POC 3 (BG Speech & Overlaps).
Loads ALL models ONCE and reuses them across all 4 runs with ZERO cold starts."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf

W = Path("/workspace/layer_test_v35")
sys.path.insert(0, str(W))
import layer_dub_v35 as v35


def make_args(**kw):
    defaults = dict(
        work_dir=str(W),
        wav=str(W / "new_clip_2m09s.wav"),
        dialogues=str(W / "dialogues_merged.json"),
        out_prefix="poc",
        source_lang="auto",
        target_lang="en",
        baseline="v3.5",
        tts_model=None,
        snap_mode=None,
        scoring_mode=None,
        emotion_controls=None,
        voice_lock=None,
        natural_pause=None,
        strict_name_probe=True,
        debias_valence=True,
        hybrid_tts=False,
        threads=1,
        section_target_s=40.0,
        max_tts_calls=6,
        anchor_dir=str(W / "anchors_v35_cache"),
        show_dataset=None,
        reuse_demucs_dir=None,
        discover_bg_speech=False,
        preserve_nonverbals=False,
        probe_indextts2=False,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def run_cm(prefix: str, orig_wav: str):
    out = W / "out"
    cmd = [
        sys.executable, "-u", str(W / "compare_metadata_v35.py"),
        "--label", prefix,
        "--orig-wav", orig_wav,
        "--no-vocals", str(out / f"no_vocals_{prefix}.wav"),
        "--dub-mix", str(out / f"layered_dub_{prefix}.wav"),
        "--dub-fg", str(out / f"dubbed_fg_vocals_{prefix}.wav"),
        "--report-json", str(out / f"layered_sync_report_{prefix}.json"),
        "--out-csv", str(out / f"metadata_comparison_{prefix}.csv"),
        "--out-txt", str(out / f"metadata_comparison_{prefix}.txt"),
    ]
    subprocess.run(cmd, check=True)


def compare_n1_n4(p1: str, p4: str) -> dict:
    out = W / "out"
    r1 = json.loads((out / f"layered_sync_report_{p1}.json").read_text())
    r4 = json.loads((out / f"layered_sync_report_{p4}.json").read_text())
    s1 = {s["dialogue_id"]: s for s in r1["segments"]}
    s4 = {s["dialogue_id"]: s for s in r4["segments"]}
    ids = sorted(s1.keys())
    text_match, char_match, emo_match, gender_match, end_diffs = 0, 0, 0, 0, []
    diffs = []
    for did in ids:
        a, b = s1[did], s4[did]
        tm = (a["tts_text"] == b["tts_text"])
        cm = (a["character_id"] == b["character_id"] and a["locked_anchor"] == b["locked_anchor"])
        em = (a["target_emo_cat"] == b["target_emo_cat"])
        gm = (a["dub_gender"] == b["dub_gender"])
        ed = abs(int(a["end_delta_ms"]) - int(b["end_delta_ms"]))
        end_diffs.append(ed)
        text_match += int(tm)
        char_match += int(cm)
        emo_match += int(em)
        gender_match += int(gm)
        if not tm or ed > 20:
            diffs.append({
                "id": did, "text_match": tm, "n1_text": a["tts_text"], "n4_text": b["tts_text"],
                "n1_end_ms": a["end_delta_ms"], "n4_end_ms": b["end_delta_ms"],
            })
    w1, _ = sf.read(str(out / f"dubbed_fg_vocals_{p1}.wav"), dtype="float32")
    w4, _ = sf.read(str(out / f"dubbed_fg_vocals_{p4}.wav"), dtype="float32")
    n = min(len(w1), len(w4))
    w1m = w1[:n].mean(axis=1) if w1.ndim > 1 else w1[:n]
    w4m = w4[:n].mean(axis=1) if w4.ndim > 1 else w4[:n]
    max_abs = float(np.max(np.abs(w1m - w4m))) if n else 0.0
    corr = float(np.corrcoef(w1m, w4m)[0, 1]) if (n > 10 and np.std(w1m) > 1e-8 and np.std(w4m) > 1e-8) else 0.0
    res = {
        "total_lines": len(ids),
        "text_exact_match": text_match,
        "char_voice_match": char_match,
        "emo_target_match": emo_match,
        "gender_match": gender_match,
        "max_end_delta_diff_ms": max(end_diffs) if end_diffs else 0,
        "audio_corr": round(corr, 6),
        "audio_max_abs_diff": round(max_abs, 6),
        "diffs": diffs,
    }
    (out / "poc2_determinism_report.json").write_text(json.dumps(res, indent=2))
    print(f"=== [POC 2] N=1 vs N=4: text={text_match}/{len(ids)}, char={char_match}/{len(ids)}, audio_corr={corr:.6f}, max_abs={max_abs:.6f} ===", flush=True)
    return res


def main():
    t0 = time.time()
    shared_models = {}
    out = W / "out"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Proof run N=1 (2m09s)
    print("\n================ [RUN 1/4] PROOF 2m09s N=1 ================", flush=True)
    v35.run_pipeline(make_args(
        out_prefix="poc_2m09s_n1",
        threads=1,
        discover_bg_speech=False,
        preserve_nonverbals=False,
        show_dataset=str(W / "show_ds_poc_n1"),
    ), shared_models=shared_models)
    run_cm("poc_2m09s_n1", str(W / "new_clip_2m09s.wav"))

    # 2. Proof run N=4 (2m09s) — reuses Demucs + ALL models!
    print("\n================ [RUN 2/4] PROOF 2m09s N=4 ================", flush=True)
    v35.run_pipeline(make_args(
        out_prefix="poc_2m09s_n4",
        threads=4,
        discover_bg_speech=False,
        preserve_nonverbals=False,
        reuse_demucs_dir=str(W / "demucs_poc_2m09s_n1"),
        show_dataset=str(W / "show_ds_poc_n4"),
    ), shared_models=shared_models)
    run_cm("poc_2m09s_n4", str(W / "new_clip_2m09s.wav"))
    poc2 = compare_n1_n4("poc_2m09s_n1", "poc_2m09s_n4")

    # 3. POC 3a: 2m09s WITH background speech + nonverbals enabled
    print("\n================ [RUN 3/4] POC 3a: 2m09s WITH BG SPEECH ================", flush=True)
    v35.run_pipeline(make_args(
        out_prefix="poc_2m09s_bg",
        threads=4,
        discover_bg_speech=True,
        preserve_nonverbals=True,
        reuse_demucs_dir=str(W / "demucs_poc_2m09s_n1"),
        show_dataset=str(W / "show_ds_poc_bg"),
    ), shared_models=shared_models)
    run_cm("poc_2m09s_bg", str(W / "new_clip_2m09s.wav"))

    # 4. POC 3b: clip3 (no subtitles) WITH background speech + nonverbals enabled
    print("\n================ [RUN 4/4] POC 3b: clip3 WITH BG SPEECH ================", flush=True)
    v35.run_pipeline(make_args(
        wav=str(W / "clip3.wav"),
        dialogues=None,
        out_prefix="poc_clip3_bg",
        threads=4,
        discover_bg_speech=True,
        preserve_nonverbals=True,
        show_dataset=str(W / "show_ds_poc_clip3"),
    ), shared_models=shared_models)
    run_cm("poc_clip3_bg", str(W / "clip3.wav"))

    done = {
        "status": "PHASE1_DONE",
        "elapsed_s": round(time.time() - t0, 1),
        "poc2": poc2,
    }
    (out / "phase1_done.json").write_text(json.dumps(done, indent=2))
    print(f"\n=== PHASE 1 COMPLETE in {done['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
