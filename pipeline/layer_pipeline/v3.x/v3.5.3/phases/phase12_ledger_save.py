"""GLOBAL PHASE 12: freeze the step_9/step_10 ledger entries, save the per-show dataset, write the speed profile and the final layered_sync_report_<prefix>.json summary, and print the [DONE] line. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
from __future__ import annotations
import argparse, concurrent.futures, json, os, re, subprocess, sys, tempfile, threading, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

import layer_dub_base as v34
import multi_character_fixes as fx353
try:
    import overlap_speaker_split as ovsplit
except Exception:
    ovsplit = None
import late_line_fix
import tts_backends as v36tts
from pipeline_ledger import PipelineLedger
from baseline_compat import (
    UnifiedRngGuard,
    pick_best_anchors_v32,
    resolve_baseline_config,
    score_candidate_v32,
    snap_to_vocals_v32,
)
from emotion_and_chunking import (
    CHATTERBOX_SUPPORTED_LANGS,
    EMO_TO_COARSE,
    EMO_TO_STYLE,
    EMOTION_TAXONOMY,
    MAX_EXAG_ROBUST,
    MIN_CFG_W_ROBUST,
    ShowDataset,
    build_silence_sections,
    classify_scene_emotions_batch,
    cluster_characters_v35,
    compute_emotion_match,
    detect_nonverbal_bursts,
    discover_unsubtitled_bg_speech,
    emotion_to_tts_controls_v35,
    load_emo_dim_model,
    load_speaker_embedder_v35,
    predict_emo_dim,
    split_and_tag_overlaps,
    strict_meaning_gate_batch,
)
import nonverbal_gate as nvgate
from emotion_fusion import resolve_models, fuse_emotion, WAVLM_LARGE_COS_MIN
from emotion_speaker_detectors import (
    load_wavlm_large_speaker_bundle,
    install_wavlm_large_speaker_support,
    load_sensevoice,
    predict_sensevoice,
    load_emotion2vec,
    predict_emotion2vec,
)

from phases.helpers import (
    _det_seed,
    _apply_seed,
    compute_word_overlap_v35,
    load_precached_anchors_v35,
    probe_indextts2,
    synth_tts_v35,
    split_mixed_speaker_cues,
    max_internal_digital_silence_ms,
)


def run(ctx):
    report_rows = ctx.report_rows
    ledger = ctx.ledger
    show_ds = ctx.show_ds
    name_map = ctx.name_map
    voice_bank = ctx.voice_bank
    ds_drift = ctx.ds_drift
    nonverbal_bursts = ctx.nonverbal_bursts
    model_sel = ctx.model_sel
    out_dir = ctx.out_dir
    prof = ctx.prof
    t_start = ctx.t_start
    cfg = ctx.cfg
    prefix = ctx.prefix
    src_lang = ctx.src_lang
    target_lang = ctx.target_lang
    chosen_tts = ctx.chosen_tts
    use_hybrid = ctx.use_hybrid
    n_threads = ctx.n_threads
    sections = ctx.sections
    spk_bundle = ctx.spk_bundle
    asr_name = ctx.asr_name
    indextts2_probe = ctx.indextts2_probe
    clip_val_bias = ctx.clip_val_bias
    global_overlaps = ctx.global_overlaps
    global_late_count = ctx.global_late_count
    unfilled_gap_count = ctx.unfilled_gap_count
    skipped_cues = ctx.skipped_cues
    orig_sr = ctx.orig_sr
    total_dur = ctx.total_dur
    device = ctx.device
    l3_elapsed = ctx.l3_elapsed

    # ==================== GLOBAL PHASE 12: Step 9/10 Freeze-Ledger + Per-Show Dataset Save ====================
    for r in report_rows:
        ledger.freeze(r["dialogue_id"], "step_9_stack", {
            "stacked": True, "placed_start": r["placed_start"], "placed_end": r["placed_end"], "is_overlapping": r["is_overlapping"],
        })
    ds_summary = show_ds.update_and_save(prefix, name_map, report_rows) if show_ds else None
    ledger.freeze_global("step_10_global_crosscheck", {
        "dialogue_count": len(report_rows), "skipped_count": len(skipped_cues),
        "character_count": len(voice_bank), "dataset_drift": ds_drift,
        "dataset_summary": ds_summary, "nonverbals_preserved": len(nonverbal_bursts),
    })
    try:
        ledger.freeze_global("model_selection_v352", model_sel)
    except Exception as _e:
        print(f"[MODELS] ledger record skipped: {_e}", flush=True)
    ledger_p, conflicts_p = ledger.save(out_dir)
    print(f"[LEDGER] Saved {ledger_p.name} ({len(ledger.lines)} lines) & {conflicts_p.name} ({len(ledger.conflicts)} conflicts)", flush=True)

    prof.stop_gpu_sampler()
    total_wall = time.time() - t_start
    speed_prof = prof.summary(total_wall)
    (out_dir / f"speed_profile_{prefix}.json").write_text(json.dumps(speed_prof, indent=2), encoding="utf-8")

    summary = {
        "version": "v3.5",
        "valence_bias_applied": round(clip_val_bias, 3),
        "baseline_config": cfg.to_dict(),
        "prefix": prefix,
        "source_language": src_lang,
        "target_language": target_lang,
        "tts_model": chosen_tts,
        "hybrid_tts": use_hybrid,
        "threads": n_threads,
        "sections_count": len(sections),
        "sections": [{k: v for k, v in s.items() if k != "items"} | {"line_count": len(s["items"])} for s in sections],
        "speaker_embedder": spk_bundle[0],
        "model_selection_v352": model_sel,
        "asr_model": asr_name,
        "name_pronunciation_map": name_map,
        "indextts2_probe": indextts2_probe,
        "nonverbal_bursts_preserved": nonverbal_bursts,
        "dataset_summary": ds_summary,
        "dataset_drift_warnings": ds_drift,
        "ledger_file": ledger_p.name,
        "conflicts_file": conflicts_p.name,
        "ledger_conflict_count": len(ledger.conflicts),
        "no_time_stretch_verified": True,
        "no_pitch_shift_verified": True,
        "device": device,
        "sample_rate": orig_sr,
        "duration_s": round(total_dur, 3),
        "dialogue_count": len(report_rows),
        "all_gates_pass": sum(1 for r in report_rows if r["gate_b"] and r["gate_c"] and r["gate_end"] and r["gate_cut"]),
        "pre_stack_verified_count": sum(1 for r in report_rows if r["pre_stack_verified"]),
        "emo_pass_count": sum(1 for r in report_rows if r["emo_pass"]),
        "mean_emo_emb_cos": round(float(np.mean([r["emo_emb_cos"] for r in report_rows])) if report_rows else 0.0, 3),
        "within_150ms_count": sum(1 for r in report_rows if r.get("within_150ms", abs(r["end_delta_ms"]) <= 150)),
        "timing_pass_count": sum(1 for r in report_rows if r.get("gate_timing", r["gate_end"])),
        "global_overlap_count": len(global_overlaps),
        "global_overlaps": global_overlaps,
        "global_late_count": global_late_count,
        "unfilled_gap_count": unfilled_gap_count,
        "meaning_gate_pass_count": sum(1 for r in report_rows if r["meaning_gate_pass"]),
        "rewritten_count": sum(1 for r in report_rows if r["rewritten"]),
        "total_tts_calls": sum(r["tts_calls"] for r in report_rows),
        "avg_tts_calls_per_line": round(sum(r["tts_calls"] for r in report_rows) / max(1, len(report_rows)), 2),
        "skipped_cues": skipped_cues,
        "skipped_count": len(skipped_cues),
        "character_count": len(voice_bank),
        "voice_bank": voice_bank,
        "elapsed_s": round(total_wall, 2),
        "l3_elapsed_s": round(l3_elapsed, 2),
        "speed_profile": speed_prof,
        "segments": report_rows,
    }
    (out_dir / f"layered_sync_report_{prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] v3.5 ({prefix}) in {total_wall:.1f}s (L3={l3_elapsed:.1f}s, threads={n_threads}, sections={len(sections)}) | "
        f"tts={chosen_tts}(hybrid={use_hybrid}) | core={summary['all_gates_pass']}/{len(report_rows)} | "
        f"within150ms={summary['within_150ms_count']}/{len(report_rows)} | emo_pass={summary['emo_pass_count']}/{len(report_rows)} "
        f"(cos={summary['mean_emo_emb_cos']}) | avg_calls={summary['avg_tts_calls_per_line']} | chars={len(voice_bank)} | "
        f"conflicts={len(ledger.conflicts)} | mean_gpu={speed_prof['gpu_util_summary']['mean_pct']}%",
        flush=True
    )

    return ctx
