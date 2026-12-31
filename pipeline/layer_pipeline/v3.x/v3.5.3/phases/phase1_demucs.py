"""GLOBAL PHASE 1: run Demucs once on the full mix and load the resulting stems + the original mix into memory. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    prefix = ctx.prefix
    device = ctx.device
    prof = ctx.prof

    # ==================== GLOBAL PHASE 1: Demucs ONCE on full audio ====================
    demucs_dir = Path(args.reuse_demucs_dir) if args.reuse_demucs_dir else (work_dir / f"demucs_{prefix}")
    stem_dir = demucs_dir / "htdemucs" / Path(args.wav).stem
    vocals_p = stem_dir / "vocals.wav"
    no_vocals_p = stem_dir / "no_vocals.wav"
    with prof.track("demucs_separation"):
        if not (vocals_p.exists() and no_vocals_p.exists()):
            demucs_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-d", device, "-o", str(demucs_dir), args.wav],
                check=True
            )
        else:
            print(f"[DEMUCS] Reusing separated stems from {stem_dir}", flush=True)

    orig_mix, orig_sr = sf.read(args.wav, dtype="float32")
    vocals, v_sr = sf.read(str(vocals_p), dtype="float32")
    no_vocals, nv_sr = sf.read(str(no_vocals_p), dtype="float32")
    if orig_sr != v_sr:
        print(f"[SR-FIX] Resampling orig_mix {orig_sr}Hz -> Demucs {v_sr}Hz", flush=True)
        if orig_mix.ndim == 1:
            orig_mix = v34.resample_audio(orig_mix, orig_sr, v_sr)
        else:
            orig_mix = np.stack([v34.resample_audio(orig_mix[:, ch], orig_sr, v_sr) for ch in range(orig_mix.shape[1])], axis=1)
        orig_sr = v_sr
    assert v_sr == orig_sr and nv_sr == orig_sr
    if no_vocals.ndim == 1:
        no_vocals = np.stack([no_vocals, no_vocals], axis=1)
    n_samples = no_vocals.shape[0]
    total_dur = n_samples / orig_sr
    vocals_mono = v34.to_mono(vocals)
    orig_mix_mono = v34.to_mono(orig_mix)

    ctx.demucs_dir = demucs_dir
    ctx.stem_dir = stem_dir
    ctx.vocals_p = vocals_p
    ctx.no_vocals_p = no_vocals_p
    ctx.orig_mix = orig_mix
    ctx.orig_sr = orig_sr
    ctx.vocals = vocals
    ctx.v_sr = v_sr
    ctx.no_vocals = no_vocals
    ctx.nv_sr = nv_sr
    ctx.n_samples = n_samples
    ctx.total_dur = total_dur
    ctx.vocals_mono = vocals_mono
    ctx.orig_mix_mono = orig_mix_mono
    return ctx
