"""GLOBAL PHASE 7: load the TTS model(s) once (plus the optional Turbo draft model for hybrid mode and the optional IndexTTS-2.5 availability probe). Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    clone_voices = ctx.clone_voices
    shared_models = ctx.shared_models
    sm = ctx.sm
    spk_bundle = ctx.spk_bundle
    device = ctx.device
    use_hybrid = ctx.use_hybrid
    chosen_tts = ctx.chosen_tts
    prof = ctx.prof
    snapped = ctx.snapped
    anchors = ctx.anchors
    asr_model = ctx.asr_model
    utmos_mod = ctx.utmos_mod
    emo_proc = ctx.emo_proc
    emo_mod = ctx.emo_mod
    ser_fe = ctx.ser_fe
    ser_mod = ctx.ser_mod
    args = ctx.args

    # ==================== GLOBAL PHASE 7: Load TTS Model(s) ONCE ====================
    indextts2_probe = None
    if args.probe_indextts2:
        indextts2_probe = probe_indextts2(snapped[:4], anchors, asr_model, utmos_mod, emo_proc, emo_mod, ser_fe, ser_mod, device)

    spk_kind_name = spk_bundle[0]
    if clone_voices:
        # Items 41/42 need the WavLM-SV embedder again after TTS, for the bounded fingerprint identity-
        # retry gate (step_8b in process_section). Bug fixed while porting these items: this block used
        # to unconditionally drop the local reference to the embedder right here, before any line was
        # synthesized, which would have made that gate silently unable to check anything. Keep the real
        # spk_bundle (not the (kind, None, None) placeholder) whenever clone_voices is active.
        pass
    elif shared_models is None:
        # Free speaker embedder VRAM after Phase 6 (clustering is complete!) to give Hybrid TTS room on 24GB GPUs
        try:
            del spk_bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        spk_bundle = (spk_kind_name, None, None)
    else:
        spk_bundle = (spk_kind_name, None, None)

    with prof.track("load_tts"):
        turbo_model, turbo_sr = (None, None)
        if use_hybrid and torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_vram_gb < 32.0:
                print(f"[HYBRID] GPU has {total_vram_gb:.1f}GB VRAM (<32GB); disabling simultaneous Turbo+Full to prevent OOM (using single full {chosen_tts} with smart 1-call budget).", flush=True)
                use_hybrid = False
        tts_key = f"tts::{chosen_tts}"
        if tts_key in sm:
            tts_model, tts_sr = sm[tts_key]
        else:
            tts_model, tts_sr = v34.load_specific_tts(chosen_tts, device)
            if shared_models is not None:
                sm[tts_key] = (tts_model, tts_sr)
        if use_hybrid:
            if "tts::ChatterboxTurboTTS" in sm:
                turbo_model, turbo_sr = sm["tts::ChatterboxTurboTTS"]
            else:
                turbo_model, turbo_sr = v34.load_specific_tts("ChatterboxTurboTTS", device)
                if shared_models is not None:
                    sm["tts::ChatterboxTurboTTS"] = (turbo_model, turbo_sr)

    ctx.spk_bundle = spk_bundle
    ctx.turbo_model = turbo_model
    ctx.turbo_sr = turbo_sr
    ctx.tts_model = tts_model
    ctx.tts_sr = tts_sr
    ctx.use_hybrid = use_hybrid
    ctx.indextts2_probe = indextts2_probe
    return ctx
