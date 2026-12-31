"""GLOBAL PHASE 3: dialogue discovery (from --dialogues or from source-language ASR+VAD), mixed-speaker-cue splitting, overlap tagging, unsubtitled background-speech discovery, and non-verbal-burst detection. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    vocals_mono = ctx.vocals_mono
    orig_sr = ctx.orig_sr
    cfg = ctx.cfg
    asr_model = ctx.asr_model
    llm_tok = ctx.llm_tok
    llm_mod = ctx.llm_mod
    ag_proc = ctx.ag_proc
    ag_mod = ctx.ag_mod
    device = ctx.device
    out_dir = ctx.out_dir
    prefix = ctx.prefix
    prof = ctx.prof
    target_lang = ctx.target_lang
    spk_bundle = ctx.spk_bundle

    # ==================== GLOBAL PHASE 3: Dialogue Discovery / Overlap Split / Unsubtitled BG Speech ====================
    src_lang = args.source_lang
    nonverbal_bursts = []
    _nv_enabled = (cfg.baseline != "v3.2") and (getattr(args, "nonverbal_policy", "keep_original") != "off")
    v353_nv_bursts = []
    if args.dialogues:
        raw_dialogues = json.loads(Path(args.dialogues).read_text(encoding="utf-8"))
        # Issue #79: externally-supplied --dialogues JSON wasn't validated as start-time-sorted.
        # Several places below index neighbors by list position (dialogues[i-1]/dialogues[i+1]) to
        # get prev_e/next_s, which silently corrupts those timing calculations -- especially when
        # combined with --no-bg-speech -- if the input file's ordering doesn't match start time.
        # Sort it here and warn loudly if it wasn't already sorted, so a real ordering bug in the
        # user's input file is visible instead of being silently "fixed" with no trace.
        _unsorted_dialogues = [raw_dialogues[i]["dialogue_id"] for i in range(len(raw_dialogues) - 1)
                               if float(raw_dialogues[i]["start"]) > float(raw_dialogues[i + 1]["start"])]
        if _unsorted_dialogues:
            print(f"[WARNING] --dialogues input was not sorted by start time (out-of-order before: "
                  f"{_unsorted_dialogues[:5]}{'...' if len(_unsorted_dialogues) > 5 else ''}); "
                  f"sorting now. Check the input file -- this may indicate a real ordering bug.", flush=True)
        raw_dialogues = sorted(raw_dialogues, key=lambda d: float(d["start"]))
        dialogues = split_and_tag_overlaps(raw_dialogues, vocals_mono=vocals_mono, sr=orig_sr)
        if cfg.baseline != "v3.2":
            dialogues = split_mixed_speaker_cues(dialogues, vocals_mono, orig_sr, ag_proc, ag_mod, device)
        if src_lang == "auto":
            src_lang = "ko"
        # Optional: discover unsubtitled background speech + non-verbal vocalizations
        if args.discover_bg_speech or args.preserve_nonverbals:
            with prof.track("bg_speech_and_nonverbals"):
                if args.discover_bg_speech:
                    bg_lines = discover_unsubtitled_bg_speech(
                        vocals_mono, orig_sr, dialogues, asr_model, llm_tok, llm_mod,
                        src_lang, target_lang, v34.run_silero_vad_on_vocals, v34.is_tonal_sfx,
                        v34._is_hallucination_text, v34.rms_db, v34.resample_audio, v34.llm_chat
                    )
                    v353_bg_decisions = []
                    if bg_lines and cfg.baseline != "v3.2":
                        # v3.5.3.4: reject duplicates / garbled / unproven overlapping background lines
                        def _emb353(w, s_):
                            return v34.extract_speaker_embedding(spk_bundle, w, s_, device)
                        def _sep353(voc, s_, a_, b_):
                            return fx353.separate_two_speakers(voc, s_, a_, b_)
                        bg_lines, v353_bg_decisions = fx353.filter_bg_candidates(
                            bg_lines, dialogues, vocals_mono, orig_sr, embed_fn=_emb353, separate_fn=_sep353,
                            asr_model=asr_model, lang=src_lang)
                        for _d in v353_bg_decisions:
                            if _nv_enabled and _d.get("nonverbal_burst"):
                                v353_nv_bursts.append(_d["nonverbal_burst"])
                            print(f"[BG-FILTER] {_d['dialogue_id']} keep={_d['keep']} {_d['reason']} | {_d.get('src_asr','')} -> {_d.get('text','')}", flush=True)
                    if bg_lines:
                        dialogues.extend(bg_lines)
                        dialogues.sort(key=lambda d: d["start"])
                if args.preserve_nonverbals:
                    nonverbal_bursts = detect_nonverbal_bursts(
                        vocals_mono, orig_sr, dialogues, asr_model,
                        v34.rms_db, v34.is_tonal_sfx, v34.transcribe_16k_full
                    )
                    if _nv_enabled and v353_nv_bursts:
                        nonverbal_bursts = fx353.merge_nonverbal_bursts_v353(nonverbal_bursts, v353_nv_bursts)
                    print(f"[NONVERBAL] Detected {len(nonverbal_bursts)} zero-word non-verbal vocalizations (incl. {len(v353_nv_bursts)} v3.5.3 gate)", flush=True)
    else:
        with prof.track("source_asr_and_vad"):
            src_asr_model, _ = v34.load_source_whisper("auto")
            try:
                dialogues, src_lang = v34.discover_dialogues_from_vocals(
                    vocals_mono, orig_sr, src_asr_model, llm_tok, llm_mod,
                    source_lang_override=args.source_lang, nonverbal_guard=_nv_enabled)
            finally:
                del src_asr_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            dialogues = split_and_tag_overlaps(dialogues, vocals_mono=vocals_mono, sr=orig_sr)
            if args.preserve_nonverbals:
                nonverbal_bursts = detect_nonverbal_bursts(
                    vocals_mono, orig_sr, dialogues, asr_model,
                    v34.rms_db, v34.is_tonal_sfx, v34.transcribe_16k_full
                )
            (out_dir / f"dialogues_auto_{prefix}.json").write_text(json.dumps(dialogues, indent=2, ensure_ascii=False), encoding="utf-8")

    ctx.src_lang = src_lang
    ctx.nonverbal_bursts = nonverbal_bursts
    ctx.dialogues = dialogues
    ctx._nv_enabled = _nv_enabled
    return ctx
