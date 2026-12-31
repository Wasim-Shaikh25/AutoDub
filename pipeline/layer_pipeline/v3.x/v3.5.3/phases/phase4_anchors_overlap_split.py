"""GLOBAL PHASE 4: load the pre-cached base + emotional anchors, then (v3.6 item 31) separate overlapping-speaker audio with SepFormer before any per-line analysis runs. Moved out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85); also wires the item-83 fix (shared SepFormer model + region cache with phase 6's char_stems build, instead of each loading/running its own) -- closes ISSUES.md #83."""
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
    args = ctx.args
    work_dir = ctx.work_dir
    asr_model = ctx.asr_model
    ag_proc = ctx.ag_proc
    ag_mod = ctx.ag_mod
    utmos_mod = ctx.utmos_mod
    device = ctx.device
    prof = ctx.prof
    dialogues = ctx.dialogues
    vocals_mono = ctx.vocals_mono
    orig_sr = ctx.orig_sr
    cfg = ctx.cfg

    # ==================== GLOBAL PHASE 4: Pre-cached Base + Emotional Anchors ====================
    anchor_dir = Path(args.anchor_dir) if args.anchor_dir else (work_dir / "anchors_v35_cache")
    with prof.track("anchor_load_and_analysis"):
        anchors = load_precached_anchors_v35(anchor_dir, asr_model, ag_proc, ag_mod, utmos_mod, device)

    # v3.6 item 83 (duplicate SepFormer separation): item 31 (this block) and item 24's
    # char_stems.build_character_stems() (phase 6) each used to load their own SepFormer
    # instance and separate overlapping-speaker regions independently -- wasteful, and a
    # disagreement risk when both separate the same/overlapping audio span. Load the model
    # ONCE here (whichever of the two runs first) and share it, plus a region-cache keyed by
    # (start, end), with char_stems via ctx.v353_sep_model / ctx.v353_sep_cache -- same
    # "pass an already-computed intermediate result forward through the shared context"
    # pattern this file already uses for overlap_split_audio below.
    v353_sep_model = ovsplit.load_sepformer() if ovsplit is not None else None
    v353_sep_cache: dict = {}

    # ==================== v3.6 item 31: separate overlapping-speaker audio before analysis ====================
    _ovsplit_on = bool(args.overlap_speaker_split) if args.overlap_speaker_split is not None else (cfg.baseline != "v3.2")
    overlap_split_audio: dict = {}
    if _ovsplit_on and ovsplit is not None and any(d.get("is_overlapping") for d in dialogues):
        try:
            overlap_split_audio = ovsplit.split_all_overlap_groups(
                dialogues, vocals_mono, orig_sr, model=v353_sep_model, cache=v353_sep_cache,
                log=lambda m: print(m, flush=True))
        except Exception as _e:
            print(f"[OVERLAP-SPLIT] disabled for this run due to an error: {_e}", flush=True)
            overlap_split_audio = {}
    elif _ovsplit_on and ovsplit is None:
        print("[OVERLAP-SPLIT] overlap_speaker_split module unavailable (v3.6 dir not importable) -- raw mixture kept for overlapping lines", flush=True)

    ctx.anchors = anchors
    ctx.overlap_split_audio = overlap_split_audio
    ctx.v353_sep_model = v353_sep_model
    ctx.v353_sep_cache = v353_sep_cache
    return ctx
