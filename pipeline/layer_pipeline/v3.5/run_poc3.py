#!/usr/bin/env python3
"""POC 3: Background speech & overlapping speakers on 2m09s and clip3 (shared models, 1 load)."""
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

W = Path("/workspace/layer_test_v35")
sys.path.insert(0, str(W))
import layer_dub_v35 as v35


def make_args(**kw):
    defaults = dict(
        work_dir=str(W), wav=str(W / "new_clip_2m09s.wav"), dialogues=str(W / "dialogues_merged.json"),
        out_prefix="poc", source_lang="auto", target_lang="en", baseline="v3.5",
        tts_model=None, snap_mode=None, scoring_mode=None, emotion_controls=None,
        voice_lock=None, natural_pause=None, strict_name_probe=True, debias_valence=True,
        hybrid_tts=False, threads=4, section_target_s=40.0, max_tts_calls=6,
        anchor_dir=str(W / "anchors_v35_cache"), show_dataset=None, reuse_demucs_dir=None,
        discover_bg_speech=True, preserve_nonverbals=True, probe_indextts2=False,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def run_cm(prefix: str, orig_wav: str):
    out = W / "out"
    subprocess.run([
        sys.executable, "-u", str(W / "compare_metadata_v35.py"),
        "--label", prefix, "--orig-wav", orig_wav,
        "--no-vocals", str(out / f"no_vocals_{prefix}.wav"),
        "--dub-mix", str(out / f"layered_dub_{prefix}.wav"),
        "--dub-fg", str(out / f"dubbed_fg_vocals_{prefix}.wav"),
        "--report-json", str(out / f"layered_sync_report_{prefix}.json"),
        "--out-csv", str(out / f"metadata_comparison_{prefix}.csv"),
        "--out-txt", str(out / f"metadata_comparison_{prefix}.txt"),
    ], check=True)


def main():
    t0 = time.time()
    shared_models = {}
    out = W / "out"

    print("\n================ [POC 3a] 2m09s WITH BG SPEECH ================", flush=True)
    v35.run_pipeline(make_args(
        out_prefix="poc_2m09s_bg",
        reuse_demucs_dir=str(W / "demucs_poc_2m09s_n1"),
        show_dataset=str(W / "show_ds_poc_bg"),
    ), shared_models=shared_models)
    run_cm("poc_2m09s_bg", str(W / "new_clip_2m09s.wav"))

    print("\n================ [POC 3b] clip3 WITH BG SPEECH ================", flush=True)
    v35.run_pipeline(make_args(
        wav=str(W / "clip3.wav"),
        dialogues=None,
        out_prefix="poc_clip3_bg",
        show_dataset=str(W / "show_ds_poc_clip3"),
    ), shared_models=shared_models)
    run_cm("poc_clip3_bg", str(W / "clip3.wav"))

    (out / "poc3_done.json").write_text(json.dumps({"status": "POC3_DONE", "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n=== POC 3 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
