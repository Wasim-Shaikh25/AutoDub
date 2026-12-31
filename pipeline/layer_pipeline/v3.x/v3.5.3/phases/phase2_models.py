"""GLOBAL PHASE 2: load every model exactly once (ASR, LLM, embedder, age/gender, SER, emotion dims, UTMOS, speaker embedder, optional SenseVoice/emotion2vec+ category detectors), shared across threads and batch runs via `shared_models`. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    shared_models = ctx.shared_models
    prof = ctx.prof
    device = ctx.device
    model_sel = ctx.model_sel
    cfg = ctx.cfg
    ledger = ctx.ledger

    # ==================== GLOBAL PHASE 2: Load EVERY model ONCE (shared across threads & batch runs!) ====================
    sm = shared_models if shared_models is not None else {}
    with prof.track("load_whisper"):
        if "asr" in sm:
            asr_model, asr_name = sm["asr"]
        else:
            asr_model, asr_name = v34.load_whisper()
            if shared_models is not None:
                sm["asr"] = (asr_model, asr_name)
    with prof.track("load_llm"):
        if "llm" in sm:
            llm_tok, llm_mod = sm["llm"]
        else:
            llm_tok, llm_mod = v34.load_llm_once("Qwen/Qwen2.5-7B-Instruct")
            if shared_models is not None:
                sm["llm"] = (llm_tok, llm_mod)
    with prof.track("load_embedder"):
        if "emb" in sm:
            emb_tok, emb_mod = sm["emb"]
        else:
            emb_tok, emb_mod = v34.load_embedder_once("BAAI/bge-small-en-v1.5")
            if shared_models is not None:
                sm["emb"] = (emb_tok, emb_mod)
    with prof.track("load_aux_models"):
        if "aux" in sm:
            ag_proc, ag_mod, ser_fe, ser_mod, emo_proc, emo_mod, utmos_mod = sm["aux"]
        else:
            ag_proc, ag_mod = v34.load_age_gender_model(device)
            ser_fe, ser_mod = v34.load_ser_model(device)
            emo_proc, emo_mod = load_emo_dim_model(device)
            utmos_mod = v34.load_utmos_model(device)
            if shared_models is not None:
                sm["aux"] = (ag_proc, ag_mod, ser_fe, ser_mod, emo_proc, emo_mod, utmos_mod)
        if "spk" in sm and sm["spk"] is not None:
            spk_bundle = sm["spk"]
        else:
            if model_sel["speaker_model"] == "wavlm-large":
                spk_bundle = load_wavlm_large_speaker_bundle(device)
            else:
                spk_bundle = load_speaker_embedder_v35(device)
            if shared_models is not None:
                sm["spk"] = spk_bundle
        # Issue #67: these loaders each silently downgrade quality on a broad `except Exception:`
        # with only a bare print(), never recorded in the pipeline ledger. Record every fallback
        # that actually happened, using the same freeze_global() convention already used for
        # model_selection_v352 below.
        _model_fallbacks = {}
        if ag_mod is None:
            _model_fallbacks["age_gender"] = "unavailable; using F0-only age/gender fallback"
        if ser_mod is None:
            _model_fallbacks["ser"] = "unavailable; using acoustic emotion fallback"
        if utmos_mod is None:
            _model_fallbacks["utmos"] = "unavailable; using acoustic MOS fallback"
        if isinstance(spk_bundle, tuple) and spk_bundle and spk_bundle[0] != "wavlm" and model_sel["speaker_model"] != "wavlm-large":
            _model_fallbacks["speaker_embedder"] = f"primary WavLM unavailable; degraded to '{spk_bundle[0]}'"
        if _model_fallbacks:
            try:
                ledger.freeze_global("model_loader_fallbacks", _model_fallbacks)
            except Exception as _e:
                print(f"[MODELS] fallback ledger record skipped: {_e}", flush=True)
    # v3.6 (closes item 26 "flat emotion"): load SenseVoice (category owner) and emotion2vec+
    # (tie-breaker) only when the fusion path that is actually designed to use them is active.
    # Both are optional -- if either fails to load (no GPU/network/model cache), fall back to the
    # dims/legacy-only fusion that already existed, same broad-except pattern as the other optional
    # detectors in this file (e.g. overlap_speaker_split above).
    sv_model = None
    e2v_model = None
    _detectors_on = model_sel.get("emotion_fusion") == "auto" and cfg.baseline != "v3.2"
    if _detectors_on:
        with prof.track("load_emotion_category_detectors"):
            if "sv" in sm:
                sv_model = sm["sv"]
            else:
                try:
                    sv_model = load_sensevoice(device)
                except Exception as _e:
                    print(f"[DET] SenseVoice unavailable, emotion fusion will skip the sensevoice vote: {_e}", flush=True)
                    sv_model = None
                if shared_models is not None:
                    sm["sv"] = sv_model
            if "e2v" in sm:
                e2v_model = sm["e2v"]
            else:
                try:
                    e2v_model = load_emotion2vec()
                except Exception as _e:
                    print(f"[DET] emotion2vec+ unavailable, emotion fusion will skip the emotion2vec vote: {_e}", flush=True)
                    e2v_model = None
                if shared_models is not None:
                    sm["e2v"] = e2v_model

    ctx.sm = sm
    ctx.asr_model = asr_model
    ctx.asr_name = asr_name
    ctx.llm_tok = llm_tok
    ctx.llm_mod = llm_mod
    ctx.emb_tok = emb_tok
    ctx.emb_mod = emb_mod
    ctx.ag_proc = ag_proc
    ctx.ag_mod = ag_mod
    ctx.ser_fe = ser_fe
    ctx.ser_mod = ser_mod
    ctx.emo_proc = emo_proc
    ctx.emo_mod = emo_mod
    ctx.utmos_mod = utmos_mod
    ctx.spk_bundle = spk_bundle
    ctx.sv_model = sv_model
    ctx.e2v_model = e2v_model
    return ctx
