"""GLOBAL PHASE 5: per-source-line voice/emotion/speaker-embedding analysis (gender, age, F0, SER, emotion dims, optional SenseVoice/emotion2vec+ votes, speaker embedding), using the item-31 SepFormer-separated stream for an overlapping line's analysis window when one was accepted. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85)."""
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
    dialogues = ctx.dialogues
    vocals_mono = ctx.vocals_mono
    orig_mix_mono = ctx.orig_mix_mono
    orig_sr = ctx.orig_sr
    total_dur = ctx.total_dur
    cfg = ctx.cfg
    ag_proc = ctx.ag_proc
    ag_mod = ctx.ag_mod
    device = ctx.device
    asr_model = ctx.asr_model
    overlap_split_audio = ctx.overlap_split_audio
    ser_fe = ctx.ser_fe
    ser_mod = ctx.ser_mod
    emo_proc = ctx.emo_proc
    emo_mod = ctx.emo_mod
    spk_bundle = ctx.spk_bundle
    sv_model = ctx.sv_model
    e2v_model = ctx.e2v_model
    src_lang = ctx.src_lang
    ledger = ctx.ledger
    prof = ctx.prof

    # ==================== GLOBAL PHASE 5: Source Line Voice + Emotion + Speaker Embedding Analysis ====================
    snapped = []
    with prof.track("voice_analysis_source"):
        prev_snap_e = 0.0
        for i, d in enumerate(dialogues):
            prev_e = prev_snap_e if cfg.snap_mode == "v3.2" else (dialogues[i - 1]["end"] if i > 0 else 0.0)
            next_s = dialogues[i + 1]["start"] if i + 1 < len(dialogues) else total_dur
            has_sp, sp_ev = v34.check_cue_speech_presence(vocals_mono, orig_sr, d["start"], d["end"], asr_model)
            if d.get("is_overlapping") or d.get("split_from_dash"):
                s0, s1 = float(d["start"]), float(d["end"])
            elif has_sp:
                if cfg.snap_mode == "v3.2":
                    s0, s1 = snap_to_vocals_v32(vocals_mono, orig_sr, d["start"], d["end"], prev_e, next_s, total_dur)
                else:
                    s0, s1 = v34.snap_to_vocals(vocals_mono, orig_sr, d["start"], d["end"], prev_e, next_s)
            else:
                s0, s1 = (d["start"], d["end"])
            seg_v = v34.slice_time(vocals_mono, orig_sr, s0, s1)
            seg_m = v34.slice_time(orig_mix_mono, orig_sr, s0, s1)
            ko_st, ko_en, ko_pauses = v34.active_speech_bounds(seg_v, orig_sr, s0, thresh_db=-36.0)
            if cfg.baseline != "v3.2" and has_sp and not d.get("is_overlapping") and ko_st > s0 + 0.05 and ko_st < s1 - 0.15:
                s0 = ko_st
                seg_v = v34.slice_time(vocals_mono, orig_sr, s0, s1)
                seg_m = v34.slice_time(orig_mix_mono, orig_sr, s0, s1)
            if not d.get("is_overlapping"):
                prev_snap_e = s1
            if d.get("analysis_window"):
                aw0, aw1 = float(d["analysis_window"][0]), float(d["analysis_window"][1])
                seg_an = v34.slice_time(vocals_mono, orig_sr, aw0, aw1)
                if seg_an.size < int(0.18 * orig_sr):
                    seg_an = seg_v
            else:
                seg_an = seg_v
            # v3.6 item 31: if this line's analysis window overlaps a sibling speaker's, swap in the
            # SepFormer-separated single-speaker stream for THIS line's analysis only (gender/age/
            # emotion/speaker-embedding below). Timing (s0/s1, ko_st/ko_en, seg_v/seg_m) is untouched --
            # the standing rule is never to change timing, only what we measure from the audio.
            ov_res = overlap_split_audio.get(d.get("dialogue_id")) if d.get("is_overlapping") else None
            if ov_res and ov_res.get("accepted") and ov_res.get("audio") is not None and ov_res["audio"].size >= int(0.18 * orig_sr):
                seg_an = ov_res["audio"]
            feat = v34.analyze_voice_features(seg_an, orig_sr) if has_sp else {}
            ag = v34.predict_age_gender(ag_proc, ag_mod, seg_an, orig_sr, device) if has_sp else {}
            ser_emo, ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, seg_an, orig_sr, device) if has_sp else ("neu", 0.0)
            emo_dim = predict_emo_dim(emo_proc, emo_mod, seg_an, orig_sr, device, v34.resample_audio) if has_sp else {"arousal": 0.5, "dominance": 0.5, "valence": 0.5, "emo_emb": None}
            spk_emb = v34.extract_speaker_embedding(spk_bundle, seg_an, orig_sr, device) if has_sp else None

            # v3.6 (closes item 26 "flat emotion"): actually invoke the sensevoice/emotion2vec category
            # detectors that fuse_emotion() is designed to combine, instead of only ever feeding it
            # dims/legacy votes. Both write their analysis segment to a short-lived temp wav because
            # predict_sensevoice/predict_emotion2vec take a file path, same as every other FunASR call
            # in this codebase; the temp file is removed right after the call either way.
            sv_vote, e2v_vote = None, None
            if has_sp and (sv_model is not None or e2v_model is not None):
                _det_tmp = None
                try:
                    _det_fd, _det_tmp = tempfile.mkstemp(suffix=".wav")
                    os.close(_det_fd)
                    sf.write(_det_tmp, seg_an, orig_sr, subtype="PCM_16")
                    if sv_model is not None:
                        try:
                            sv_vote = predict_sensevoice(sv_model, _det_tmp, lang=src_lang)
                        except Exception as _e:
                            print(f"[DET] sensevoice failed for this line, vote skipped: {_e}", flush=True)
                            sv_vote = None
                    if e2v_model is not None:
                        try:
                            e2v_vote = predict_emotion2vec(e2v_model, _det_tmp)
                        except Exception as _e:
                            print(f"[DET] emotion2vec failed for this line, vote skipped: {_e}", flush=True)
                            e2v_vote = None
                except Exception as _e:
                    print(f"[DET] sensevoice/emotion2vec analysis segment could not be written, both votes skipped: {_e}", flush=True)
                finally:
                    if _det_tmp is not None:
                        try:
                            os.remove(_det_tmp)
                        except OSError:
                            pass

            ac_g = feat.get("gender", "U")
            w2v_g = ag.get("w2v_gender", "U")
            w2v_conf = float(ag.get("w2v_gender_conf", 0.0))
            f0_m = feat.get("f0_med")
            # Issue #78: call the canonical gender_from_signals() ladder instead of duplicating it
            # inline (the two had drifted and disagreed on some inputs).
            orig_g, _orig_g_conf, _orig_g_why = fx353.gender_from_signals(f0_m, w2v_g, w2v_conf, ac_g)

            orig_age = v34.vote_age_band(feat.get("f0_med"), orig_g, ag) if has_sp else "adult"
            ko_asr_txt = d.get("src_asr", "")
            if has_sp and not ko_asr_txt:
                ko_asr_txt, _ = v34.transcribe_16k_full(asr_model, seg_v, orig_sr, need_words=False, language=(None if src_lang == "auto" else src_lang))

            snapped.append({
                "dialogue_id": d["dialogue_id"],
                "start": d["start"], "end": d["end"],
                "snap_start": round(s0, 3), "snap_end": round(s1, 3),
                "ko_active_start": round(ko_st, 3), "ko_active_end": round(ko_en, 3),
                "ko_pauses": ko_pauses,
                "ref_text": (d.get("text") or d.get("ref_text") or d.get("en_text") or ""),
                "ko_asr": ko_asr_txt,
                "sub_cues": d.get("sub_cues", [{"start": d["start"], "end": d["end"], "text": (d.get("text") or d.get("ref_text") or d.get("en_text") or "")}]),
                "has_speech": has_sp, "speech_evidence": sp_ev,
                "is_bg_speech": bool(d.get("is_bg_speech", False)),
                "is_overlapping": bool(d.get("is_overlapping", False)),
                "overlap_scene_group": d.get("overlap_scene_group"),
                "overlap_speaker_split_accepted": bool(ov_res.get("accepted")) if ov_res else False,
                "overlap_speaker_split_reason": (ov_res.get("reason") if ov_res else None),
                "orig_vocals_rms_db": round(v34.rms_db(seg_v), 2),
                "orig_mix_rms_db": round(v34.rms_db(seg_m), 2),
                "orig_gender": orig_g,
                "orig_f0_hz": feat.get("f0_med"),
                "orig_age_band": orig_age,
                "w2v_age": ag.get("age_years"),
                "w2v_child_prob": ag.get("child_prob", 0.0),
                "ko_ser_emo": ser_emo, "ko_ser_conf": ser_conf,
                "ko_acoustic_emo": feat.get("acoustic_emotion", "neutral"),
                "ko_arousal": emo_dim["arousal"],
                "ko_dominance": emo_dim["dominance"],
                "ko_valence": emo_dim["valence"],
                "ko_emo_emb": emo_dim["emo_emb"],
                "ko_f0_contour": feat.get("f0_contour", np.zeros(16, dtype=np.float32)),
                "ko_env_contour": feat.get("env_contour", np.zeros(16, dtype=np.float32)),
                "spk_emb": spk_emb,
                "sensevoice_vote": sv_vote,
                "emotion2vec_vote": e2v_vote,
            })

    # Freeze Step 1 (Speech Detect) & Step 2 (Source ASR) into Ledger
    for it in snapped:
        did = it["dialogue_id"]
        ledger.freeze(did, "step_1_speech_detect", {
            "has_speech": bool(it["has_speech"]),
            "decision": "dub" if it["has_speech"] else "skip",
            "speech_evidence": it.get("speech_evidence", {}),
        })
        ledger.freeze(did, "step_2_source_asr", {
            "ko_asr": it.get("ko_asr", ""),
            "source_lang": src_lang,
            "verified": bool(it["has_speech"]),
        })

    ctx.snapped = snapped
    return ctx
