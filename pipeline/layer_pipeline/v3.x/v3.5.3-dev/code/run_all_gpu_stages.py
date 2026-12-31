#!/usr/bin/env python3
"""v3.5.2 unified GPU runner in priority order:
  Stage A: Multi-character / overlap test (party 84-116s + dash 128-150s)
  Stage B: v3.5.2 root-cause-fixed 2m09s + clip3 + full scorecards
  Stage C: Ablation ladder R0..R5 on 2m09s (identify sent_0016 culprit)
  Stage D: Detector comparison (emotion fusion + speaker embeddings)
  Stage E: ep10m K=4 multi-instance rerun (480s timeout + bottleneck profiling)
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# GPU runner script: large internal differences from the M-line copy in stage order/wiring
# (D: v3.5.3-dev stage list; M: v3.5.3 stage list per NOTES.md). Not a library module imported
# elsewhere, so lower risk, but the full delta was not fully enumerated in this pass --
# divergence reason not determined beyond "each runs its own line's stages", flagging for
# human review if further consolidation is wanted. Not merged in this pass.
# --- end divergence note ---

if __name__ == '__main__':  # safe import
    import json, os, subprocess, sys, time, traceback
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    import soundfile as sf

    os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
    W = Path("/workspace/layer_test_v35")
    WORK = Path("/tmp/v352_work")
    WORK.mkdir(parents=True, exist_ok=True)
    OUT = WORK / "out"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(W))

    import layer_dub_pipeline as v35
    import layer_dub_base as v34

    def ts():
        return time.strftime("%H:%M:%S")

    def make_args(wav, dialogues, prefix, threads=4, baseline="v3.5", reuse_demucs=None, show_ds=None, **overrides):
        d = dict(
            work_dir=str(WORK), wav=str(wav), dialogues=(str(dialogues) if dialogues else None),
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

    def rms_db(x):
        return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12) + 1e-12))

    shared_models = {}

    # ==================== STAGE A: MULTI-CHARACTER / OVERLAP ====================
    print(f"=== [{ts()}] STAGE A: Multi-character / Overlap (party + dash) ===", flush=True)
    mc_summary = {}
    mc_scenes = [
        ("party", W / "bg_party_32s.wav", W / "dialogues_bg_party_32s.json", W / "demucs_v352_bg_party"),
        ("dash",  W / "dash_22s.wav",     W / "dialogues_dash_22s.json",     W / "demucs_v352_dash"),
    ]
    for name, wav_p, dlg_p, dem_p in mc_scenes:
        prefix = f"mc352_{name}"
        print(f"\n--- [MC] {name} ---", flush=True)
        try:
            v35.run_pipeline(make_args(
                wav_p, dlg_p, prefix, threads=2, baseline="v3.5",
                reuse_demucs=(dem_p if (dem_p / "vocals.wav").exists() else None),
                discover_bg_speech=True, preserve_nonverbals=True, natural_pause=False,
            ), shared_models=shared_models)
            rep = json.loads((OUT / f"layered_sync_report_{prefix}.json").read_text())
            voc, sr = sf.read(str(OUT / f"vocals_{prefix}.wav" if (OUT / f"vocals_{prefix}.wav").exists() else (dem_p / "vocals.wav")), dtype="float32")
            if voc.ndim > 1: voc = voc.mean(axis=1)
            fg, _ = sf.read(str(OUT / f"dubbed_fg_vocals_{prefix}.wav"), dtype="float32")
            if fg.ndim > 1: fg = fg.mean(axis=1)
            rows = []
            for s in rep["segments"]:
                a, b = int(float(s["placed_start"]) * sr), int(float(s["placed_end"]) * sr)
                src_db = rms_db(voc[max(0, a):min(len(voc), b)]) if b > a else -60.0
                dub_db = rms_db(fg[max(0, a):min(len(fg), b)]) if b > a else -60.0
                rows.append({
                    "id": s["dialogue_id"], "bg": bool(s.get("is_bg_speech", False)),
                    "overlapping": bool(s.get("is_overlapping", False)),
                    "start": s["start"], "end": s["end"],
                    "placed_start": s["placed_start"], "placed_end": s["placed_end"],
                    "src_level_db": round(src_db, 1), "dub_level_db": round(dub_db, 1),
                    "level_diff_db": round(dub_db - src_db, 1),
                    "character": s["character_id"], "voice": s["locked_anchor"],
                    "src_gender": s["orig_gender"], "dub_gender": s["dub_gender"],
                    "src_age": s["orig_age_band"], "dub_age": s["dub_age_band"],
                    "internal_silence_ms": s.get("internal_silence_ms", 0.0),
                    "en_minus_ko_onset_ms": s.get("en_minus_ko_onset_ms", 0),
                    "ko_asr": s.get("ko_asr"), "english": s.get("tts_text"), "heard": s.get("heard"),
                    "gate_b": s["gate_b"], "gate_c": s["gate_c"], "pre_stack_verified": s.get("pre_stack_verified"),
                })
            placed = [(float(s["placed_start"]), float(s["placed_end"])) for s in rep["segments"]]
            bleed = []
            n = min(len(voc), len(fg))
            for t in np.arange(0, n / sr - 0.5, 0.5):
                a, b = int(t * sr), int((t + 0.5) * sr)
                covered = any(not (b / sr <= p0 or a / sr >= p1) for p0, p1 in placed)
                if not covered and rms_db(voc[a:b]) > -33 and rms_db(fg[a:b]) > -40:
                    bleed.append({"t": round(float(t), 1), "src_db": round(rms_db(voc[a:b]), 1), "dub_fg_db": round(rms_db(fg[a:b]), 1)})
            mc_summary[name] = {
                "lines": len(rows), "bg_lines": sum(r["bg"] for r in rows),
                "overlapping_lines": sum(r["overlapping"] for r in rows),
                "characters": rep.get("character_count"),
                "input_dialogues": len(json.loads(dlg_p.read_text())),
                "korean_bleed_windows": bleed, "rows": rows,
            }
        except Exception:
            mc_summary[name] = {"error": traceback.format_exc()}
        (OUT / "mc_v352_summary.json").write_text(json.dumps(mc_summary, indent=1, ensure_ascii=False))
        print("[MC]", name, json.dumps({k: v for k, v in mc_summary[name].items() if k != "rows"}, ensure_ascii=False), flush=True)
    (OUT / "STAGE_A_DONE").write_text(ts())

    # ==================== STAGE B: v3.5.2 ROOT-CAUSE FIXED 2m09s & clip3 ====================
    print(f"\n=== [{ts()}] STAGE B: v3.5.2 fixed 2m09s + clip3 ===", flush=True)
    v352_scores = {}
    clip3_dem = W / "demucs_clip3"
    if not (clip3_dem / "vocals.wav").exists():
        clip3_dem = None

    for cname, wav_p, dlg_p, dem_p in [
        ("2m09s", W / "new_clip_2m09s.wav", W / "dialogues_merged.json", W / "demucs_reuse"),
        ("clip3", W / "clip3_44k.wav",      None,                         clip3_dem),
    ]:
        prefix = f"v352_{cname}"
        print(f"\n--- [V352] {cname} ---", flush=True)
        t0 = time.time()
        try:
            v35.run_pipeline(make_args(
                wav_p, dlg_p, prefix, threads=4, baseline="v3.5",
                reuse_demucs=(dem_p if (dem_p and (dem_p / "vocals.wav").exists()) else None),
                natural_pause=False, discover_bg_speech=False, preserve_nonverbals=True,
            ), shared_models=shared_models)
            subprocess.run([
                sys.executable, str(W / "compare_timing_report.py"),
                "--report-json", str(OUT / f"layered_sync_report_{prefix}.json"),
                "--orig-wav", str(wav_p),
                "--no-vocals", str(OUT / f"no_vocals_{prefix}.wav"),
                "--dub-mix", str(OUT / f"layered_dub_{prefix}.wav"),
                "--dub-fg", str(OUT / f"dubbed_fg_vocals_{prefix}.wav"),
                "--out-csv", str(OUT / f"metadata_comparison_{prefix}.csv"),
                "--out-txt", str(OUT / f"metadata_comparison_{prefix}.txt"),
                "--out-html", str(OUT / f"metadata_comparison_{prefix}.html"),
                "--label", f"v3.5.2_{cname}",
            ], check=True)
            sc = json.loads((OUT / f"metadata_comparison_{prefix}.scorecard.json").read_text())
            sc["wall_s"] = round(time.time() - t0, 1)
            v352_scores[cname] = sc
        except Exception:
            v352_scores[cname] = {"error": traceback.format_exc()}
        (OUT / "v352_clips_summary.json").write_text(json.dumps(v352_scores, indent=1, ensure_ascii=False))
        print(f"[V352 {cname}]", json.dumps(v352_scores[cname], ensure_ascii=False)[:1500], flush=True)
    (OUT / "STAGE_B_DONE").write_text(ts())

    # ==================== STAGE C: ABLATION LADDER R0..R5 ON 2m09s ====================
    print(f"\n=== [{ts()}] STAGE C: Ablation ladder R0..R5 on 2m09s ===", flush=True)
    rungs = [
        ("R0_baseline_v32", "v3.2", dict(max_tts_calls=6, discover_bg_speech=False, preserve_nonverbals=False)),
        ("R1_plus_voice_lock", "v3.2", dict(voice_lock=True, max_tts_calls=6, discover_bg_speech=False, preserve_nonverbals=False)),
        ("R2_plus_emotion_controls", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=False, max_tts_calls=6, discover_bg_speech=False)),
        ("R3_plus_directional_debias", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=False, debias_valence=True, max_tts_calls=6, discover_bg_speech=False)),
        ("R4_plus_retry_fix", "v3.2", dict(voice_lock=True, tts_model="ChatterboxTTS", scoring_mode="v3.5", timing_rule="v3.5.1", emotion_controls=True, natural_pause=False, debias_valence=True, retry_on_late=True, max_tts_calls=6, discover_bg_speech=False)),
        ("R5_plus_syllable_calibration_v352", "v3.5", dict(natural_pause=False)),
    ]
    ladder = []
    for rname, base, ov in rungs:
        prefix = f"ladder_{rname}"
        print(f"\n--- [LADDER] {rname} ---", flush=True)
        t0 = time.time()
        try:
            v35.run_pipeline(make_args(W / "new_clip_2m09s.wav", W / "dialogues_merged.json", prefix,
                                       threads=4, baseline=base, reuse_demucs=W / "demucs_reuse", **ov), shared_models=shared_models)
            subprocess.run([
                sys.executable, str(W / "compare_timing_report.py"),
                "--report-json", str(OUT / f"layered_sync_report_{prefix}.json"),
                "--orig-wav", str(W / "new_clip_2m09s.wav"),
                "--no-vocals", str(OUT / f"no_vocals_{prefix}.wav"),
                "--dub-mix", str(OUT / f"layered_dub_{prefix}.wav"),
                "--dub-fg", str(OUT / f"dubbed_fg_vocals_{prefix}.wav"),
                "--out-csv", str(OUT / f"metadata_comparison_{prefix}.csv"),
                "--out-txt", str(OUT / f"metadata_comparison_{prefix}.txt"),
                "--out-html", str(OUT / f"metadata_comparison_{prefix}.html"),
                "--label", rname,
            ], check=False)
            sc_p = OUT / f"metadata_comparison_{prefix}.scorecard.json"
            sc = json.loads(sc_p.read_text()) if sc_p.exists() else {}
            sc["rung"] = rname
            sc["wall_s"] = round(time.time() - t0, 1)
            rep = json.loads((OUT / f"layered_sync_report_{prefix}.json").read_text())
            s16 = [s for s in rep["segments"] if s["dialogue_id"].startswith("sent_0016")]
            sc["sent_0016"] = [{k: s.get(k) for k in ("dialogue_id", "tts_text", "heard", "end_delta_ms", "trunc_s", "gate_cut", "gate_b", "meaning_gate_pass", "tts_calls", "emo_pass")} for s in s16]
            ladder.append(sc)
        except Exception:
            ladder.append({"rung": rname, "error": traceback.format_exc()[-1500:]})
        (OUT / "ladder_v352_summary.json").write_text(json.dumps(ladder, indent=1, ensure_ascii=False))
        print(f"[LADDER {rname}]", json.dumps({k: v for k, v in ladder[-1].items() if k != "lines_brief"}, ensure_ascii=False)[:1200], flush=True)
    (OUT / "STAGE_C_DONE").write_text(ts())

    # Free VRAM before subprocess stages D & E
    shared_models.clear()
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ==================== STAGE D: DETECTOR COMPARISON ====================
    print(f"\n=== [{ts()}] STAGE D: Detector comparison (poc_emotion_speaker_detectors.py) ===", flush=True)
    r_det = subprocess.run([sys.executable, "-u", str(W / "poc_emotion_speaker_detectors.py")], capture_output=False)
    print(f"[STAGE D] exit={r_det.returncode}", flush=True)
    (OUT / "STAGE_D_DONE").write_text(ts())

    # ==================== STAGE E: ep10m K=4 + BOTTLENECK PROFILE ====================
    print(f"\n=== [{ts()}] STAGE E: ep10m K=4 + GPU utilisation bottleneck profile ===", flush=True)
    # Run only ep10m K=4 via a small inline runner using poc_multi_instance_gpu_sweep
    k4_code = """
import json, time, sys
from pathlib import Path
sys.path.insert(0, '/workspace/layer_test_v35')
import poc_multi_instance_gpu_sweep as mi
mi.OUT = Path('/tmp/v352_work/out/mi_k4'); mi.OUT.mkdir(parents=True, exist_ok=True)
summary = {}
mi.run_clip('ep10m', '/workspace/layer_test_v35/out/layered_sync_report_v35_ep10m_t4.json', 8, [4], 600.0, summary)
Path('/tmp/v352_work/out/ep10m_k4_rerun.json').write_text(json.dumps(summary, indent=1))
print('[EP10M K4 DONE]', json.dumps(summary)[:2000], flush=True)
"""
    r_k4 = subprocess.run([sys.executable, "-u", "-c", k4_code], capture_output=False)
    print(f"[STAGE E] exit={r_k4.returncode}", flush=True)
    (OUT / "STAGE_E_DONE").write_text(ts())
    print(f"=== [{ts()}] ALL STAGES COMPLETE ===", flush=True)
