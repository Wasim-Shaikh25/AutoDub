"""Global cross-line non-overlap/no-spillover verification (Wasim's rule) + GLOBAL PHASE 11: exact-timestamp stacking, additive overlap mixing, non-verbal restoration, per-character dub stem export (item 24 step 3-4), and the final .wav/.srt export. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    cfg = ctx.cfg
    ledger = ctx.ledger
    args = ctx.args
    no_vocals = ctx.no_vocals
    nonverbal_bursts = ctx.nonverbal_bursts
    orig_sr = ctx.orig_sr
    n_samples = ctx.n_samples
    snapped = ctx.snapped
    v353_char = ctx.v353_char
    out_dir = ctx.out_dir
    prefix = ctx.prefix
    all_placements = ctx.all_placements
    _nv_enabled = ctx._nv_enabled
    vocals_mono = ctx.vocals_mono
    prof = ctx.prof

    # ==================== GLOBAL NON-OVERLAP / NO-SPILLOVER VERIFICATION (Wasim's Rule) ====================
    global_overlaps = []
    for _gi in range(len(report_rows) - 1):
        _cur = report_rows[_gi]
        _nxt = report_rows[_gi + 1]
        if _cur.get("is_overlapping", False):
            continue
        _ov_next_placed = round((_cur["placed_end"] - _nxt["placed_start"]) * 1000.0)
        _ov_next_cue = round((_cur["placed_end"] - _nxt["snap_start"]) * 1000.0)
        if _ov_next_placed > 5 or _ov_next_cue > 5:
            _cur["crosses_next"] = True
            _cur["gate_timing"] = False
            if cfg.timing_rule == "v3.5.1":
                _cur["gate_end"] = False
            global_overlaps.append({
                "line_id": _cur["dialogue_id"], "next_id": _nxt["dialogue_id"],
                "overlap_placed_ms": _ov_next_placed, "overlap_cue_ms": _ov_next_cue,
            })
    global_late_count = sum(1 for r in report_rows if r.get("late_ms", 0) > 150)
    unfilled_gap_count = sum(1 for r in report_rows if r.get("unfilled_flag", False))
    print(f"[TIMING-CHECK] Global overlaps={len(global_overlaps)} | Late(>150ms)={global_late_count} | Red-marked UNFILLED gaps={unfilled_gap_count}/{len(report_rows)}", flush=True)

    # Issue #77: this correction pass can just have flipped gate_end/gate_timing on a line (above),
    # but pre_stack_verified was frozen per-line (step_8_metadata_check) BEFORE this pass ran, so it
    # can go stale -- never re-verified, and the discrepancy never logged as a ledger conflict, even
    # though aggregate pass/fail counts computed fresh from report_rows elsewhere stay accurate.
    if global_overlaps:
        _affected_ids = {go["line_id"] for go in global_overlaps}
        for _r in report_rows:
            if _r["dialogue_id"] not in _affected_ids:
                continue
            _new_psv = bool(
                _r["meaning_gate_pass"] and _r["gate_b"] and _r["gate_c"] and _r["gate_end"] and _r["gate_cut"]
                and _r.get("gate_no_silence", True) and _r.get("gate_no_early_onset", True)
                and (_r.get("utmos") is None or _r["utmos"] >= 3.4) and _r["emo_pass"]
            )
            if _new_psv != _r.get("pre_stack_verified"):
                ledger.check_or_log_conflict(
                    _r["dialogue_id"], "step_10_global_crosscheck", "pre_stack_verified", _new_psv,
                    evidence="global cross-line overlap correction changed gate_end/gate_timing after "
                             "pre_stack_verified was frozen in step_8_metadata_check",
                    stronger_evidence=True,
                )
                _r["pre_stack_verified"] = _new_psv

    # ==================== GLOBAL PHASE 11: Exact Timestamp Stacking + Additive Overlap Mixing + Non-verbals ====================
    with prof.track("mixing_and_export"):
        dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)
        v353_dub_stems = {}
        _char_of = {it["dialogue_id"]: it.get("character_id", "char_unknown") for it in snapped}
        for pl in all_placements:
            for cl, st in zip(pl["clips"], pl["starts"]):
                i0 = max(0, int(round(st * orig_sr)))
                max_i1 = min(n_samples, int(round(pl["hard_max_end"] * orig_sr)))
                i1 = min(max_i1, i0 + len(cl))
                if i1 > i0:
                    seg = cl[:i1 - i0]
                    dubbed_fg[i0:i1, 0] += seg
                    dubbed_fg[i0:i1, 1] += seg
                    if getattr(args, "char_stems", False) and cfg.baseline != "v3.2":
                        # v3.5.3 STEP 3: each dubbed line goes on its own character's dub stem at its exact timestamp
                        _ch = _char_of.get(pl["dialogue_id"], "char_unknown")
                        if _ch not in v353_dub_stems:
                            v353_dub_stems[_ch] = np.zeros(n_samples, dtype=np.float32)
                        v353_dub_stems[_ch][i0:i1] += seg
        for nv in nonverbal_bursts:
            i0 = max(0, int(round(nv["start"] * orig_sr)))
            i1 = min(n_samples, int(round(nv["end"] * orig_sr)))
            if i1 > i0:
                nv_seg = vocals_mono[i0:i1] * (1.0 if _nv_enabled else 0.85)
                fade = min(int(0.015 * orig_sr), (i1 - i0) // 4)
                if fade > 1:
                    nv_seg = nv_seg.copy()
                    nv_seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    nv_seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                dubbed_fg[i0:i1, 0] += nv_seg
                dubbed_fg[i0:i1, 1] += nv_seg
                if getattr(args, "char_stems", False) and cfg.baseline != "v3.2" and v353_char is not None and v353_char.get("stems"):
                    _nvs = v353_char["stems"]
                    _best = max(_nvs, key=lambda c: float(np.sum(np.asarray(_nvs[c][i0:i1], dtype=np.float64) ** 2)))
                    if _best not in v353_dub_stems:
                        v353_dub_stems[_best] = np.zeros(n_samples, dtype=np.float32)
                    _src = np.asarray(_nvs[_best][i0:i1], dtype=np.float32)
                    if len(_src) == i1 - i0:
                        v353_dub_stems[_best][i0:i1] += _src

        dubbed_fg = v34.selective_soft_limit(dubbed_fg, thresh=0.95)
        final_mix = v34.selective_soft_limit(no_vocals + dubbed_fg, thresh=0.96)

        sf.write(str(out_dir / f"no_vocals_{prefix}.wav"), no_vocals, orig_sr, subtype="PCM_16")
        sf.write(str(out_dir / f"dubbed_fg_vocals_{prefix}.wav"), dubbed_fg, orig_sr, subtype="PCM_16")
        sf.write(str(out_dir / f"layered_dub_{prefix}.wav"), final_mix, orig_sr, subtype="PCM_16")
        if getattr(args, "char_stems", False) and cfg.baseline != "v3.2" and v353_dub_stems:
            # v3.5.3 STEP 4: background stem + sum of per-character dub stems (DAW-style layering).
            # This is a best-effort export ADDED on top of the already-written main-track files
            # above (no_vocals/dubbed_fg_vocals/layered_dub .wav): if the module re-import or the
            # stem export below fails for any reason, that must never take down a run that already
            # produced its primary deliverable, so it's guarded the same way the item-24 build step
            # near GLOBAL PHASE 6/7 is. `char_stems` is very likely already in `sys.modules`
            # from that earlier step (making this import effectively a cheap no-op lookup), but this
            # path must not assume that: `v353_dub_stems` is populated independently in the loop
            # above from `all_placements`/`_char_of`, so it can be non-empty even on a run where the
            # earlier `cs353` import failed and `v353_char` ended up `None`.
            try:
                import char_stems as cs353
                _sd = out_dir / f"char_stems_{prefix}"
                _sd.mkdir(parents=True, exist_ok=True)
                for _ch, _st in v353_dub_stems.items():
                    sf.write(str(_sd / f"dub_{_ch}.wav"), _st, orig_sr, subtype="PCM_16")
                _fg2, _mix2 = cs353.stack_final_mix(no_vocals, v353_dub_stems)
                _err = float(np.max(np.abs(_fg2[:len(dubbed_fg)] - dubbed_fg[:len(_fg2), 0])))
                print(f"[CHAR-STEMS] per-character dub stems={sorted(v353_dub_stems)} | stack vs legacy fg max diff={_err:.6f}", flush=True)
            except Exception as _e:
                print(f"[CHAR-STEMS] dub-stem export skipped after error (main track already written): {_e}", flush=True)

        srt_lines = []
        for idx, r in enumerate(report_rows, 1):
            srt_lines.append(f"{idx}\n{v34.fmt_srt_ts(r['placed_start'])} --> {v34.fmt_srt_ts(r['placed_end'])}\n{r['tts_text']}\n")
        (out_dir / f"layered_dub_{prefix}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    ctx.dubbed_fg = dubbed_fg
    ctx.final_mix = final_mix
    ctx.v353_dub_stems = v353_dub_stems
    ctx.global_overlaps = global_overlaps
    ctx.global_late_count = global_late_count
    ctx.unfilled_gap_count = unfilled_gap_count
    ctx.report_rows = report_rows
    return ctx
