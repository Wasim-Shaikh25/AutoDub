"""GLOBAL PHASE 8: build the name-pronunciation map (reusing the ShowDataset glossary across episodes), collapsing same-name spelling drift before probing pronunciation. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    show_ds = ctx.show_ds
    target_lang = ctx.target_lang
    snapped = ctx.snapped
    llm_tok = ctx.llm_tok
    llm_mod = ctx.llm_mod
    tts_model = ctx.tts_model
    chosen_tts = ctx.chosen_tts
    tts_sr = ctx.tts_sr
    asr_model = ctx.asr_model
    anchors = ctx.anchors
    cfg = ctx.cfg
    prof = ctx.prof

    # ==================== GLOBAL PHASE 8: Name Pronunciation Map (reusing ShowDataset glossary!) ====================
    probe_anch = next(iter(anchors.values()))["path"]
    with prof.track("name_pronunciation_map"):
        saved_glossary = dict(show_ds.translations.get("glossary", {})) if show_ds else {}
        if target_lang == "en":
            _ref_texts = [it["ref_text"] for it in snapped if it["has_speech"]]
            # v3.6: collapse same-name spelling drift across lines (e.g. a translation typo like
            # "Ume Hye-rin" next to the correct "Um Hye-rin") BEFORE probing pronunciation, so
            # every line probes/synthesizes one canonical spelling (HANDOFF.md item 30 & section 10 priority 2 / known
            # bug #4). fx353.build_name_map_v353 already prefers "Um" over "Ume" when both
            # spellings are seen; passing llm_fn also covers the case where the translation is
            # *consistently* mis-romanized (no "Um Hye-rin" variant ever appears to prefer), by
            # asking the already-loaded LLM for one Revised-Romanization spelling from the
            # Korean source -- that fallback existed in v353_fixes.py but was never wired to an
            # llm_fn, so it never ran.
            v353_names = fx353.build_name_map_v353(
                _ref_texts, [it.get("ko_asr", "") for it in snapped if it["has_speech"]],
                glossary=saved_glossary,
                llm_fn=lambda p: v34.llm_chat(llm_tok, llm_mod, p, max_new_tokens=40, do_sample=False),
            )
            for it in snapped:
                it["ref_text"] = fx353.apply_name_map_v353(it["ref_text"], v353_names)
            print(f"[NAME-MAP-v353] {json.dumps(v353_names['clusters'], ensure_ascii=False)}", flush=True)
            _ref_texts = [it["ref_text"] for it in snapped if it["has_speech"]]
            name_map = v34.build_name_pronunciation_map(
                _ref_texts,
                llm_tok, llm_mod, tts_model, chosen_tts, tts_sr, asr_model, probe_anch,
                strict_probe=cfg.strict_name_probe,
            )
            for k, v in v353_names["canonical"].items():
                name_map.setdefault(k, v)
            for c, r in v353_names["tts"].items():
                name_map[c] = r
            for k, v in saved_glossary.items():
                name_map[k] = v  # dataset glossary wins for cross-episode consistency!
        else:
            name_map = saved_glossary
    # v3.6: names already locked (by the v353 name-map clustering, the pronunciation probe, or a
    # previous episode's saved dataset glossary) get a looser back-ASR match -- see
    # check_proper_nouns_heard's docstring and HANDOFF.md item 30 & section 10 priority 2.
    known_names = set(name_map.keys()) | set(name_map.values())

    ctx.name_map = name_map
    ctx.known_names = known_names
    ctx.snapped = snapped
    return ctx
