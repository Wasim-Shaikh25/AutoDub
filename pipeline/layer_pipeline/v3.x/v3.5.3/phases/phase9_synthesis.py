"""GLOBAL PHASE 9 + 9b + 10 (kept as ONE module -- see note below): silence-based sectioning (Wasim's chunking formula), pre-TTS per-speaker syllable calibration, the per-candidate evaluation closures (eval_candidate_v35, the IndexTTS-2.5 best-of-N helper, process_section) and the N-thread section execution on one GPU, plus the directional valence-debias pass over the resulting report_rows. Moved verbatim out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85).

Deliberately NOT split further: GLOBAL PHASE 9/9b/10 in the original file are ~740 lines of closures (eval_candidate_v35, _synth_with_indextts25_or_fallback, process_section) that all close over dozens of the SAME mutable locals and model handles defined earlier in this same block (rng_guard, the six per-model threading.Lock()s, idx_by_id, online_val_bias, the indextts2.5 backend singleton, anchors/name_map/known_names, etc.) and over each other (process_section calls eval_candidate_v35 which calls _synth_with_indextts25_or_fallback). Pulling any one of them into its own module would mean passing 15-20 of those shared locks/handles/caches through an explicit parameter list on every call, for no behavior change and real risk of subtly breaking which lock guards which model call. Per this task's own guidance on genuine ambiguity: keep it bundled rather than force a split that might be wrong. The thread pool execution (old GLOBAL PHASE 10) is kept in this same module because it does nothing but call `process_section`, defined two paragraphs above it."""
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
    snapped = ctx.snapped
    vocals_mono = ctx.vocals_mono
    orig_sr = ctx.orig_sr
    total_dur = ctx.total_dur
    args = ctx.args
    cfg = ctx.cfg
    anchors = ctx.anchors
    tts_model = ctx.tts_model
    chosen_tts = ctx.chosen_tts
    tts_sr = ctx.tts_sr
    target_lang = ctx.target_lang
    device = ctx.device
    prof = ctx.prof
    llm_tok = ctx.llm_tok
    llm_mod = ctx.llm_mod
    emb_tok = ctx.emb_tok
    emb_mod = ctx.emb_mod
    asr_model = ctx.asr_model
    ag_proc = ctx.ag_proc
    ag_mod = ctx.ag_mod
    ser_fe = ctx.ser_fe
    ser_mod = ctx.ser_mod
    emo_proc = ctx.emo_proc
    emo_mod = ctx.emo_mod
    utmos_mod = ctx.utmos_mod
    spk_bundle = ctx.spk_bundle
    ledger = ctx.ledger
    known_names = ctx.known_names
    name_map = ctx.name_map
    use_hybrid = ctx.use_hybrid
    turbo_model = ctx.turbo_model
    turbo_sr = ctx.turbo_sr
    n_threads = ctx.n_threads
    clone_voices = ctx.clone_voices
    v353_char_fps = ctx.v353_char_fps
    n_samples = ctx.n_samples

    # ==================== GLOBAL PHASE 9: Silence-Based Sectioning (Wasim's Chunking Formula) ====================
    sections = build_silence_sections(
        snapped, vocals_mono, orig_sr, total_dur,
        target_section_s=args.section_target_s, min_gap_s=0.35, rms_db_fn=v34.rms_db
    )

    # ==================== GLOBAL PHASE 9b: Pre-TTS Per-Speaker Syllable Calibration ====================
    if cfg.syllable_calibration:
        _cal_phrase = "This is a quick check of my speaking pace."
        _cal_syl = max(1, v34.estimate_syllables(_cal_phrase))
        _cal_anchors = sorted({it["locked_anchor"] for it in snapped if it.get("has_speech", True) and it.get("locked_anchor") in anchors})
        with prof.track("pre_tts_syllable_calibration"):
            _cal_rng = UnifiedRngGuard()
            for _ak in _cal_anchors:
                try:
                    _ap = anchors[_ak]["path"]
                    _cw = _cal_rng.run_seeded(_det_seed(_ak, "syl_cal", 77), synth_tts_v35, tts_model, chosen_tts, _cal_phrase, _ap, target_lang, 0.42, 0.50, 0.45)
                    _cw = v34.trim_silence(_cw, tts_sr, thresh_db=-42.0, pad_s=0.020)
                    _cdur = max(0.45, _cw.size / float(tts_sr))
                    _rate = max(2.8, min(6.5, _cal_syl / _cdur))
                    anchors[_ak]["syl_rate"] = round(_rate, 3)
                    print(f"[SYL-CAL] {_ak}: {_cal_syl} syl in {_cdur:.2f}s -> {_rate:.2f} syl/s", flush=True)
                except Exception as _ce:
                    print(f"[SYL-CAL] {_ak}: fallback ({_ce})", flush=True)

    # Fine-grained per-model locks so N threads share ONE loaded copy of each model safely on ONE GPU!
    rng_guard = UnifiedRngGuard()
    tts_lock = threading.Lock()
    turbo_lock = threading.Lock()
    llm_lock = threading.Lock()
    asr_lock = threading.Lock()
    aux_lock = threading.Lock()
    emb_lock = threading.Lock()

    # Global timeline lookup for hard_max_end + cross-lingual valence prior bias
    idx_by_id = {it["dialogue_id"]: idx for idx, it in enumerate(snapped)}
    _ko_vals = [float(it["target_valence"]) for it in snapped if it.get("has_speech", True)]
    ko_val_mean = float(np.mean(_ko_vals)) if _ko_vals else 0.50
    online_val_bias = max(0.0, ko_val_mean - 0.41) if cfg.debias_valence else 0.0
    if cfg.debias_valence:
        print(f"[VALENCE-DEBIAS] ko_val_mean={ko_val_mean:.3f}, online_val_bias={online_val_bias:.3f}", flush=True)

    # v3.6 item 49: build the IndexTTS-2.5 backend once if requested. Logged
    # fallback happens at most once per run, not once per line.
    _indextts25_backend = None
    _indextts25_unavailable_reason = None
    if getattr(args, "tts_backend", "chatterbox") == "indextts25":
        _indextts25_backend = v36tts.build_backend("indextts25")
        if not _indextts25_backend.is_available():
            _indextts25_unavailable_reason = repr(getattr(_indextts25_backend, "_import_error", "unknown"))
            print(
                f"[TTS-BACKEND] --tts-backend indextts25 requested but the real IndexTTS-2.5 package "
                f"is not importable here ({_indextts25_unavailable_reason}). Every line will fall back "
                f"to {chosen_tts} (Chatterbox). Run scripts/install_indextts2.sh on a GPU box with "
                f"internet access to use the real backend.",
                flush=True,
            )

    def _synth_with_indextts25_or_fallback(tts_in, prompt_path, item, hard_max_end, det_s, temp, exag, cfg_w):
        """Best-of-N IndexTTS-2.5 synthesis with automatic Chatterbox fallback.
        Returns (wav, sample_rate, engine_used_str). Falls back on ANY failure
        -- unavailable package, or every candidate raising -- never leaves a
        line without audio."""
        if _indextts25_backend is None or not _indextts25_backend.is_available():
            with prof.track("l3_tts_synth"):
                with tts_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            return wav, tts_sr, f"{chosen_tts}(fallback_from_indextts25)"

        emo_s = max(0.0, float(item["snap_start"]))
        emo_e = max(emo_s + 0.05, float(item["ko_active_end"]))
        i0, i1 = int(emo_s * orig_sr), min(len(vocals_mono), int(emo_e * orig_sr))
        emo_ref_wav = np.asarray(vocals_mono[i0:i1], dtype=np.float32) if i1 > i0 else None

        n = max(1, int(getattr(args, "rerank_n", 3)))
        candidates: list[v36tts.CandidateMetrics] = []
        wavs: dict[str, tuple] = {}
        with prof.track("l3_tts_synth_indextts25_rerank"):
            for k in range(n):
                cid = f"k{k}"
                seed_k = _det_seed(item["dialogue_id"], "tts_indextts25", det_s + k)
                try:
                    with tts_lock:
                        wav_k, sr_k = _indextts25_backend.synthesize(
                            tts_in, prompt_path, target_lang=target_lang,
                            temperature=temp, exaggeration=exag, cfg_weight=cfg_w,
                            emo_ref_wav=emo_ref_wav, emo_ref_sr=orig_sr,
                            emo_alpha=float(getattr(args, "indextts_emo_alpha", 0.65)),
                            seed=seed_k,
                        )
                except v36tts.BackendUnavailableError as e:
                    print(f"[TTS-BACKEND] indextts25 candidate {cid} for {item['dialogue_id']} failed: {e}; "
                          f"falling back to {chosen_tts} for this line.", flush=True)
                    candidates = []
                    break
                wav_k = v34.trim_silence(wav_k, sr_k, thresh_db=-42.0, pad_s=0.020)
                wavs[cid] = (wav_k, sr_k)
                with asr_lock:
                    heard_k, _ = v34.transcribe_16k_full(asr_model, wav_k, sr_k, need_words=False, language=target_lang)
                word_ov_k = compute_word_overlap_v35(tts_in, heard_k)
                has_rep_k = v34.detect_repetition(v34.normalize_words(heard_k))
                noun_ok_k = v34.check_proper_nouns_heard(tts_in, heard_k)
                dur_k = wav_k.size / sr_k
                window_s = max(0.05, hard_max_end - item["snap_start"])
                late_ms_k = max(0.0, round((dur_k - window_s) * 1000.0))
                candidates.append(v36tts.CandidateMetrics(
                    candidate_id=cid, late_ms=late_ms_k, crosses_next=False,
                    trunc_s=0.0, word_overlap=word_ov_k, noun_ok=noun_ok_k,
                    has_repetition=has_rep_k,
                ))

        if not candidates:
            with prof.track("l3_tts_synth"):
                with tts_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            return wav, tts_sr, f"{chosen_tts}(fallback_from_indextts25)"

        winner, reason = v36tts.select_best_of_n(candidates)
        wav, sr = wavs[winner.candidate_id]
        if getattr(args, "energy_transfer", False) and emo_ref_wav is not None and emo_ref_wav.size > 0:
            emo_ref_at_sr = v34.resample_audio(emo_ref_wav, orig_sr, sr) if orig_sr != sr else emo_ref_wav
            wav = v36tts.energy_envelope_transfer(
                emo_ref_at_sr, wav, strength=float(getattr(args, "energy_transfer_strength", 0.65)),
            )
        print(f"[TTS-BACKEND] {item['dialogue_id']}: indextts25 best-of-{n} picked {winner.candidate_id} ({reason})", flush=True)
        return wav, sr, "IndexTTS-2.5"

    def eval_candidate_v35(
        cand_text: str, meaning_ok: bool, meaning_sim: float, meaning_verdict: str,
        anchor_key: str, anchor_style: str, seed: int, temp: float, exag: float, cfg_w: float,
        item: dict, hard_max_end: float, target_db: float, rw_iter: int,
        use_draft_turbo: bool = False, compute_full_emo: bool = True,
        next_boundary_s: float | None = None,
    ) -> dict:
        # Item 25 (robotic sound): enforce the exaggeration/cfg_weight safety band at this single
        # choke point -- every TTS call in this function (round-0, seed-2, rewrite rounds, the
        # late-line retry/safety-net passes, and the pre-stacking emotion boost) funnels through
        # here, so clamping here protects all of them instead of relying on each call site to
        # remember to apply MAX_EXAG_ROBUST/MIN_CFG_W_ROBUST itself.
        _req_exag, _req_cfg_w = exag, cfg_w
        exag = min(exag, MAX_EXAG_ROBUST)
        cfg_w = max(cfg_w, MIN_CFG_W_ROBUST)
        if exag != _req_exag or cfg_w != _req_cfg_w:
            print(
                f"[ROBUST-CLAMP] dialogue_id={item.get('dialogue_id')} seed={seed} "
                f"requested(exag={_req_exag:.3f}, cfg_w={_req_cfg_w:.3f}) -> "
                f"clamped(exag={exag:.3f}, cfg_w={cfg_w:.3f}); "
                f"a lower cfg_weight/higher exaggeration was requested to chase timing/emotion "
                f"but was overridden to avoid robotic-sounding output (item 25). If this call "
                f"came from the late-line retry/safety-net path, timing may suffer as a result.",
                flush=True,
            )

        anch_rec = anchors[anchor_key]
        style_paths = anch_rec.get("style_paths", {})
        prompt_path = style_paths.get(anchor_style, anch_rec["path"])
        tts_in = v34.apply_name_respelling(cand_text, name_map)

        engine_used = "ChatterboxTurboTTS" if (use_draft_turbo and turbo_model is not None) else chosen_tts
        det_s = _det_seed(item["dialogue_id"], f"tts_{engine_used}", seed)
        use_indextts25 = (getattr(args, "tts_backend", "chatterbox") == "indextts25") and not (use_draft_turbo and turbo_model is not None)
        if use_indextts25:
            wav, cur_sr, engine_used = _synth_with_indextts25_or_fallback(
                tts_in, prompt_path, item, hard_max_end, det_s, temp, exag, cfg_w,
            )
        elif engine_used == "ChatterboxTurboTTS":
            with prof.track("l3_tts_turbo_draft"):
                with turbo_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, turbo_model, "ChatterboxTurboTTS", tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            cur_sr = turbo_sr
        else:
            with prof.track("l3_tts_synth"):
                with tts_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            cur_sr = tts_sr

        wav = v34.trim_silence(wav, cur_sr, thresh_db=-42.0, pad_s=0.020)
        raw_dur = wav.size / cur_sr

        with prof.track("l3_back_asr"):
            with asr_lock:
                heard, w_words = v34.transcribe_16k_full(asr_model, wav, cur_sr, need_words=True, language=target_lang)
        word_ov = compute_word_overlap_v35(cand_text, heard)
        has_rep = v34.detect_repetition(v34.normalize_words(heard))
        noun_ok = v34.check_proper_nouns_heard(cand_text, heard, known_names=known_names)
        gate_b = (word_ov >= 0.85) and (not has_rep) and noun_ok

        with prof.track("l3_voice_feat"):
            fast_f = v34.analyze_voice_fast(wav, cur_sr)
        dub_f0 = fast_f["f0_med"]
        dub_g = fast_f["gender"] if fast_f["gender"] in ("M", "F") else item["orig_gender"]
        gate_c = (dub_g == item["orig_gender"])

        with prof.track("l3_audio_dsp"):
            wav_44 = v34.resample_audio(wav, cur_sr, orig_sr)
            wav_44 = v34.apply_clarity_eq_and_compression_fast(wav_44, orig_sr)
            wav_44 = v34.calibrate_loudness(wav_44, target_db)

        _clause_aligned, clips, starts, pl_st, pl_en, trunc_s, pauses_ms = v34.simulate_placement_with_natural_pause(
            wav_44, orig_sr, item["sub_cues"], w_words, item["ko_pauses"],
            item["snap_start"], item["ko_active_end"], hard_max_end, n_samples,
            natural_pause=bool(cfg.natural_pause), baseline_mode=str(cfg.baseline)
        )
        end_delta_ms = round((pl_en - item["ko_active_end"]) * 1000.0)
        within_150ms = abs(end_delta_ms) <= 150
        unfilled_gap_ms = max(0, round((item["ko_active_end"] - pl_en) * 1000.0))
        unfilled_flag = unfilled_gap_ms > 150
        late_ms = max(0, round((pl_en - item["ko_active_end"]) * 1000.0))
        _nb = total_dur if (next_boundary_s is None or item.get("is_overlapping", False)) else float(next_boundary_s)
        crosses_next = (not item.get("is_overlapping", False)) and (pl_en > _nb - 0.02)
        gate_cut = trunc_s <= 0.05
        gate_timing = (not crosses_next) and (late_ms <= 150) and gate_cut
        gate_end = gate_timing if cfg.timing_rule == "v3.5.1" else within_150ms

        ut = None
        emo_m = {"emo_emb_cos": 0.75, "dub_arousal": 0.5, "dub_valence": 0.5, "arousal_delta": 0.15, "valence_delta": 0.15, "f0_corr": 0.0, "env_corr": 0.0, "emo_cat_match": True, "emo_pass": True}
        dub_ser, dub_ser_conf = "neu", 0.0
        if compute_full_emo and gate_b and gate_cut:
            with prof.track("l3_utmos_and_emo"):
                with aux_lock:
                    ut = v34.predict_utmos(utmos_mod, wav, cur_sr, device)
                    dub_dim = predict_emo_dim(emo_proc, emo_mod, wav, cur_sr, device, v34.resample_audio)
                    dub_ser, dub_ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, wav, cur_sr, device)
                # Fast acoustic contour features on CPU (runs outside GPU lock!)
                dub_feat = v34.analyze_voice_features(wav, cur_sr)
                emo_m = compute_emotion_match(item, dub_dim, dub_ser, dub_feat, v34.contour_corr, val_bias=online_val_bias)
        gate_nat = (ut is None) or (ut >= 3.4)

        if cfg.scoring_mode == "v3.2":
            score = score_candidate_v32(meaning_ok, gate_b, gate_cut, trunc_s, gate_c, gate_end, word_ov, meaning_sim, end_delta_ms)
        elif cfg.timing_rule == "v3.5.1":
            score = (
                (500.0 if meaning_ok else -1000.0)
                + (250.0 if gate_b else 0.0)
                + (300.0 if gate_c else -300.0)
                + (120.0 if gate_cut else -220.0 * max(0.2, trunc_s))
                + (160.0 if gate_timing else -320.0)
                + (-400.0 if crosses_next else 0.0)
                + (20.0 if within_150ms else 0.0)
                + (90.0 if emo_m["emo_pass"] else 0.0)
                + (35.0 if emo_m.get("emo_cat_match") else 0.0)
                + emo_m["emo_emb_cos"] * 35.0
                - emo_m["arousal_delta"] * 75.0
                + max(0.0, emo_m["env_corr"]) * 20.0
                + max(0.0, emo_m["f0_corr"]) * 15.0
                + word_ov * 40.0
                + meaning_sim * 15.0
                + (80.0 if gate_nat else -120.0) + ((ut or 3.8) - 3.5) * 22.0
                - min(3000.0, late_ms) * 0.45
                - min(2000.0, unfilled_gap_ms) * 0.025
            )
        else:
            score = (
                (500.0 if meaning_ok else -1000.0)
                + (250.0 if gate_b else 0.0)
                + (300.0 if gate_c else -300.0)
                + (120.0 if gate_cut else -120.0 * trunc_s)
                + (150.0 if gate_end else 0.0)
                + (90.0 if emo_m["emo_pass"] else 0.0)
                + (35.0 if emo_m.get("emo_cat_match") else 0.0)
                + emo_m["emo_emb_cos"] * 35.0
                - emo_m["arousal_delta"] * 75.0
                + max(0.0, emo_m["env_corr"]) * 20.0
                + max(0.0, emo_m["f0_corr"]) * 15.0
                + word_ov * 40.0
                + meaning_sim * 15.0
                + (80.0 if gate_nat else -120.0) + ((ut or 3.8) - 3.5) * 22.0
                - min(3000.0, abs(end_delta_ms)) * 0.14
            )
        return {
            "tts_text": cand_text, "heard": heard, "word_ov": word_ov, "has_rep": has_rep, "noun_ok": noun_ok,
            "meaning_ok": meaning_ok, "meaning_sim": meaning_sim, "meaning_verdict": meaning_verdict,
            "gate_b": gate_b, "gate_c": gate_c, "gate_end": gate_end, "gate_cut": gate_cut, "gate_nat": gate_nat,
            "gate_emo": emo_m["emo_pass"], "emo_metrics": emo_m, "dub_ser": dub_ser, "dub_ser_conf": dub_ser_conf,
            "utmos": ut, "dub_f0": dub_f0, "dub_g": dub_g, "raw_dur": raw_dur,
            "clips": clips, "starts": starts, "placed_start": pl_st, "placed_end": pl_en,
            "end_delta_ms": end_delta_ms, "within_150ms": within_150ms,
            "unfilled_gap_ms": unfilled_gap_ms, "unfilled_flag": unfilled_flag,
            "late_ms": late_ms, "crosses_next": crosses_next, "gate_timing": gate_timing,
            "trunc_s": trunc_s, "pauses_ms": pauses_ms,
            "wav_raw": wav, "wav_sr": cur_sr, "attempts": rw_iter, "score": score,
            "temp": temp, "exag": exag, "cfg_w": cfg_w, "anchor_style": anchor_style,
            "engine_used": engine_used,
        }

    def process_section(sec: dict) -> tuple[list[dict], list[dict], list[dict]]:
        """Process all lines in one silence-bounded section (runs inside worker thread)."""
        sec_placements = []
        sec_rows = []
        sec_skipped = []

        for local_i, item in enumerate(sec["items"]):
            did = item["dialogue_id"]
            g_idx = idx_by_id[did]
            if not item.get("has_speech", True):
                ev = item.get("speech_evidence", {})
                sec_skipped.append({"dialogue_id": did, "start": item["start"], "end": item["end"], "ref_text": item["ref_text"], "evidence": ev})
                continue

            ref_text = item["ref_text"]
            ko_asr = item["ko_asr"]
            ko_en = item["ko_active_end"]
            # If overlapping with next speaker, allow full natural end; else stop 40ms before next speaker
            next_s0 = snapped[g_idx + 1]["snap_start"] if g_idx + 1 < len(snapped) else total_dur
            if cfg.timing_rule == "v3.5.1":
                if item.get("is_overlapping", False):
                    hard_max_end = min(total_dur, ko_en + 0.15)
                else:
                    hard_max_end = min(total_dur, max(item["snap_start"] + 0.25, min(ko_en + 0.15, next_s0 - 0.04)))
            elif item.get("is_overlapping", False):
                hard_max_end = min(total_dur, ko_en + 0.45)
            else:
                # item #69 (A-CRIT): min(), not max() -- must respect BOTH the +0.20s
                # floor past this line's own Korean audio AND the deadline before the
                # next line's start (next_s0 - 0.04). max() here let a take legally
                # overlap the next line's window under --timing-rule v3.2.
                hard_max_end = min(total_dur, min(ko_en + 0.20, next_s0 - 0.04))

            locked_anch = item["locked_anchor"]
            orig_v_db = item["orig_vocals_rms_db"]
            orig_m_db = item["orig_mix_rms_db"]
            if cfg.baseline == "v3.2":
                if item.get("is_bg_speech", False):
                    target_db = max(-28.0, min(-15.0, orig_v_db))
                else:
                    if orig_v_db < -40.0:
                        orig_v_db = orig_m_db - 1.5
                    target_db = orig_v_db + 1.5 if orig_v_db < -18.0 else orig_v_db
                    target_db = max(-19.5, min(-12.5, target_db))
                    target_db = min(target_db, orig_m_db + 2.8)
            else:
                # v3.5.3.2: no -19.5 dB floor; each line targets its own source level
                if orig_v_db < -40.0:
                    orig_v_db = orig_m_db - 1.5
                target_db = fx353.target_level_v353(orig_v_db, bool(item.get("is_bg_speech", False)))
                target_db = max(-40.0, min(-12.5, target_db))

            if cfg.emotion_controls:
                base_temp, base_exag, base_cfg, anch_style = emotion_to_tts_controls_v35(
                    item["target_emo_cat"], item["target_intensity"], item["target_arousal"], item["target_valence"],
                    gender=item["orig_gender"]
                )
            else:
                base_temp, base_exag, base_cfg, anch_style = (0.42, 0.50, 0.50, "neutral")
            prev_ref = (sec["items"][local_i - 1]["ref_text"] if local_i > 0 else (sec["prev_context"][-1] if sec["prev_context"] else ""))
            next_ref = (sec["items"][local_i + 1]["ref_text"] if local_i + 1 < len(sec["items"]) else (sec["next_context"][0] if sec["next_context"] else ""))

            best = None
            total_tts_calls = 0

            # Pre-TTS syllable budget: check if ref_text is close to target duration
            est_rate = anchors[locked_anch].get("syl_rate", 4.3)
            target_dur0 = max(0.35, ko_en - item["snap_start"])
            est_dur0 = v34.estimate_syllables(ref_text) / max(3.0, est_rate)
            far_off_budget = abs(est_dur0 - target_dur0) / max(0.4, target_dur0) > 0.35

            # Round 0: exact ref_text (with calibrated pace hint if enabled)
            total_tts_calls += 1
            _r0_cfg = max(0.24, base_cfg - 0.06) if (cfg.syllable_calibration and est_dur0 > target_dur0 + 0.20) else base_cfg
            cand0 = eval_candidate_v35(
                ref_text, True, 1.0, "faithful", locked_anch, anch_style, 101, base_temp, base_exag, _r0_cfg,
                item, hard_max_end, target_db, 0,
                use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
            )
            cand0["meaning_justification"] = "Exact original reference text."
            cand0["rewrite_reason"] = "exact ref"
            best = cand0

            _needs_retry = not (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"])
            _is_late_or_cut = (best["late_ms"] > 150) or (not best["gate_cut"]) or best["crosses_next"]
            _try_seed2 = _needs_retry and (abs(best["end_delta_ms"]) <= 350) and not (cfg.syllable_calibration and est_dur0 > target_dur0 + 0.35)
            if _try_seed2 and total_tts_calls < args.max_tts_calls:
                total_tts_calls += 1
                ex2 = min(MAX_EXAG_ROBUST, base_exag + 0.06)
                cand1 = eval_candidate_v35(
                    ref_text, True, 1.0, "faithful", locked_anch, anch_style, 202,
                    max(0.34, base_temp - 0.06), ex2, max(MIN_CFG_W_ROBUST, base_cfg - 0.05),
                    item, hard_max_end, target_db, 0,
                    use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                )
                cand1["meaning_justification"] = "Exact original reference text."
                cand1["rewrite_reason"] = "exact ref"
                if cand1["score"] > best["score"]:
                    best = cand1

            init_end_delta_ms = best["end_delta_ms"]
            syl_rate = max(2.5, min(6.2, v34.estimate_syllables(ref_text) / max(0.30, best["raw_dur"])))

            # Rounds 1..3: Timing rewrites ONLY if timing/back-ASR/gender/cut failed (capped by --max-tts-calls!)
            if not (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]):
                for rw_iter in range(1, 4):
                    if total_tts_calls >= args.max_tts_calls:
                        break
                    pauses_s = sum(best["pauses_ms"]) / 1000.0
                    target_speech_dur = max(0.35, (min(ko_en, hard_max_end) - best["placed_start"]) - pauses_s)
                    need_ms = round((target_speech_dur - best["raw_dur"]) * 1000.0)
                    rw_reason = f"needed {'longer' if need_ms > 0 else 'shorter'} by {abs(need_ms)}ms (init={init_end_delta_ms:+d}ms)"
                    with prof.track("l3_llm_rewrite"):
                        with llm_lock:
                            raw_cands = rng_guard.run_seeded(
                                _det_seed(did, "llm_rewrite", rw_iter),
                                v34.generate_graded_rewrites,
                                llm_tok, llm_mod, ko_asr, ref_text, best["tts_text"], best["raw_dur"], target_speech_dur, rw_iter,
                                prev_ref, next_ref
                            )
                    raw_cands.sort(key=lambda c: abs((v34.estimate_syllables(c) / syl_rate) - target_speech_dur))
                    # BATCHED meaning judge (1 LLM call for all candidates!)
                    with prof.track("l3_llm_judge_batch"):
                        with llm_lock:
                            with emb_lock:
                                verdicts = strict_meaning_gate_batch(
                                    llm_tok, llm_mod, emb_tok, emb_mod, ko_asr, ref_text, raw_cands[:4],
                                    prev_ref, next_ref, v34.check_hard_invariants, v34.embed_cosine_sim, v34.llm_chat
                                )
                    passed = [(rc, *v) for rc, v in zip(raw_cands[:4], verdicts) if v and v[0]]
                    if not passed and cfg.retry_on_late:
                        # Retry fix (Phase A.3): NEVER silently exit at calls=1 when meaning gate rejects all rewrites!
                        # 1) Ask LLM for a strict-facts concise paraphrase keeping EVERY entity, comparison target, and negation.
                        _tgt_syl = max(3, int(round(target_speech_dur * syl_rate * 0.92)))
                        _strict_prompt = (
                            f"Rewrite this English subtitle line to be concise (~{_tgt_syl} syllables, natural spoken English) "
                            f"while preserving 100% of its exact facts, proper nouns, numbers, comparison targets (e.g. 'more than X'), and negation.\n"
                            f"Korean ASR: {ko_asr}\nOriginal English: {ref_text}\n"
                            f"Return ONLY a JSON list of 3 concise faithful alternatives, nothing else."
                        )
                        try:
                            with prof.track("l3_llm_rewrite_retry"):
                                with llm_lock:
                                    _raw_txt = rng_guard.run_seeded(
                                        _det_seed(did, "llm_retry_faithful", rw_iter),
                                        v34.llm_chat, llm_tok, llm_mod, _strict_prompt, 180
                                    )
                            import re as _re
                            _m = _re.search(r"\[.*\]", _raw_txt, _re.S)
                            _retry_cands = [str(x).strip() for x in json.loads(_m.group(0)) if isinstance(x, str) and x.strip()] if _m else []
                        except Exception:
                            _retry_cands = []
                        if _retry_cands:
                            _retry_cands.sort(key=lambda c: abs((v34.estimate_syllables(c) / syl_rate) - target_speech_dur))
                            with prof.track("l3_llm_judge_retry"):
                                with llm_lock:
                                    with emb_lock:
                                        _rv = strict_meaning_gate_batch(
                                            llm_tok, llm_mod, emb_tok, emb_mod, ko_asr, ref_text, _retry_cands[:3],
                                            prev_ref, next_ref, v34.check_hard_invariants, v34.embed_cosine_sim, v34.llm_chat
                                        )
                            passed = [(rc, *v) for rc, v in zip(_retry_cands[:3], _rv) if v and v[0]]
                        if not passed and total_tts_calls < args.max_tts_calls:
                            # 2) Fallback: try faster-paced alternate seed on exact faithful text (never time-stretch!)
                            total_tts_calls += 1
                            _fast_cand = eval_candidate_v35(
                                best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                                locked_anch, anch_style, 303 + rw_iter * 31,
                                max(0.30, base_temp - 0.08), base_exag, max(0.20, base_cfg - 0.10),
                                item, hard_max_end, target_db, rw_iter,
                                use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                            )
                            _fast_cand["meaning_justification"] = best["meaning_justification"]
                            _fast_cand["rewrite_reason"] = f"faithful faster-seed retry (rw={rw_iter})"
                            if _fast_cand["score"] > best["score"]:
                                best = _fast_cand
                            if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]:
                                break
                            continue
                    if not passed:
                        continue
                    for rc, _m_ok, m_sim, m_verd, m_just in passed[:2]:
                        if total_tts_calls >= args.max_tts_calls:
                            break
                        total_tts_calls += 1
                        cw_off = -0.06 if need_ms < 0 else 0.06
                        cand = eval_candidate_v35(
                            rc, True, m_sim, m_verd, locked_anch, anch_style,
                            501 + rw_iter * 19, base_temp, base_exag, max(0.22, min(0.68, base_cfg + cw_off)),
                            item, hard_max_end, target_db, rw_iter,
                            use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                        )
                        cand["meaning_justification"] = m_just
                        cand["rewrite_reason"] = rw_reason
                        if cand["score"] > best["score"]:
                            best = cand
                        if cand["gate_b"] and cand["gate_c"] and cand["gate_end"] and cand["gate_cut"]:
                            break
                    if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]:
                        break

                # Final late-line safety net when retry_on_late is enabled
                if cfg.retry_on_late and ((best["late_ms"] > 150) or best["crosses_next"] or (not best["gate_cut"])) and total_tts_calls < args.max_tts_calls:
                    total_tts_calls += 1
                    _sn = eval_candidate_v35(
                        best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                        locked_anch, anch_style, 606, 0.32, base_exag, 0.20,
                        item, hard_max_end, target_db, 4,
                        use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                    )
                    _sn["meaning_justification"] = best["meaning_justification"]
                    _sn["rewrite_reason"] = "late-line safety faster-seed"
                    if _sn["score"] > best["score"]:
                        best = _sn

            # If Hybrid TTS was used for draft timing fit, render FINAL expressive take with FULL ChatterboxTTS!
            if use_hybrid and best["engine_used"] == "ChatterboxTurboTTS":
                total_tts_calls += 1
                full_c = eval_candidate_v35(
                    best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                    locked_anch, anch_style, 701, base_temp, base_exag, base_cfg,
                    item, hard_max_end, target_db, best["attempts"],
                    use_draft_turbo=False, compute_full_emo=True, next_boundary_s=next_s0
                )
                full_c["meaning_justification"] = best["meaning_justification"]
                full_c["rewrite_reason"] = best["rewrite_reason"]
                # Always prefer full Chatterbox if back-ASR & cut pass (it wins naturalness + emotion!)
                # v3.6: never promote a full-Chatterbox take that is itself a late-line violation.
                _hybrid_timing_ok = (full_c["gate_timing"] and full_c["late_ms"] <= 150) if cfg.timing_rule == "v3.5.1" else True
                if full_c["gate_b"] and full_c["gate_cut"] and _hybrid_timing_ok:
                    best = full_c

            # ==================== MANDATORY PRE-STACKING VERIFICATION GATE ====================
            # If emotion or naturalness failed, run 1 targeted expressive fix pass BEFORE stacking!
            if (not best["gate_emo"] or not best["gate_nat"]) and chosen_tts != "ChatterboxTurboTTS":
                if not best["gate_nat"]:
                    # Item 25 (robotic sound): the take already failed the UTMOS naturalness gate.
                    # Raising exaggeration/lowering cfg_weight to chase emotion match only pushes
                    # Chatterbox further from the reference and makes robotic output worse. Pull
                    # back toward a calmer, better-conditioned rendering instead.
                    boost_exag = max(0.40, base_exag - 0.12)
                    boost_cfg = min(0.65, base_cfg + 0.10)
                    boost_temp = max(0.35, base_temp - 0.05)
                else:
                    boost_exag = min(MAX_EXAG_ROBUST, base_exag + 0.14) if item["target_arousal"] >= 0.45 else max(0.36, base_exag - 0.12)
                    boost_cfg = max(MIN_CFG_W_ROBUST, base_cfg - 0.06) if item["target_arousal"] >= 0.45 else min(0.62, base_cfg + 0.06)
                    boost_temp = min(0.76, base_temp + 0.06)
                total_tts_calls += 1
                emo_c = eval_candidate_v35(
                    best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                    locked_anch, anch_style, 888, boost_temp, boost_exag, boost_cfg,
                    item, hard_max_end, target_db, best["attempts"],
                    use_draft_turbo=False, compute_full_emo=True, next_boundary_s=next_s0
                )
                emo_c["meaning_justification"] = best["meaning_justification"]
                emo_c["rewrite_reason"] = best["rewrite_reason"]
                emo_better = (
                    (emo_c["gate_emo"] and not best["gate_emo"])
                    or (emo_c["emo_metrics"].get("emo_cat_match") and not best["emo_metrics"].get("emo_cat_match"))
                    or (emo_c["emo_metrics"]["arousal_delta"] < best["emo_metrics"]["arousal_delta"] - 0.03)
                    or (not best["gate_nat"] and emo_c["gate_nat"])
                )
                _emo_timing_ok = (emo_c["gate_timing"] if cfg.timing_rule == "v3.5.1" else abs(emo_c["end_delta_ms"]) <= max(150, abs(best["end_delta_ms"]) + 45))
                if (emo_c["gate_b"] and emo_c["gate_cut"] and emo_c["gate_c"]
                        and _emo_timing_ok and emo_better):
                    best = emo_c

            # ==================== v3.5.3 item 42: fingerprint check, bounded retries ====================
            # Rule (HANDOFF.md item 42 / #6): at most 2 re-renders, and each re-render must still fit the
            # timing window. Only meaningful for a cloned/dataset voice (locked_anch == "clone::..."); a
            # synthetic anchor is shared on purpose and is not checked against a character fingerprint.
            if clone_voices and str(locked_anch).startswith("clone::"):
                import voice_fingerprint_gate as vfp353
                _own_fp = v353_char_fps.get(item["character_id"])
                _other_fps = {k: v for k, v in v353_char_fps.items() if k != item["character_id"]}
                if _own_fp is None:
                    # Fingerprinting failed for this character (e.g. < 0.3s of clean stem audio after
                    # concatenation in stem_fingerprint()), so the gate cannot run at all. Distinct from
                    # the "retries exhausted -> FLAG" case: that one IS recorded below. Without this
                    # branch the gate silently no-ops with zero ledger trace, which looks identical to
                    # "gate ran and passed" to anyone auditing the ledger later.
                    print(f"[VOICE-ID] {did} ({item['character_id']}): identity gate skipped, no own "
                          f"fingerprint could be computed for this character.", flush=True)
                    ledger.freeze(did, "step_8b_voice_identity_gate", {
                        "character_id": item["character_id"], "locked_anchor": locked_anch,
                        "status": "not_measured", "reason": "no_own_fingerprint",
                        "rerenders": 0, "max_retries": 2, "attempts": [],
                    })
                else:
                    _id_attempts = []
                    _id_rerenders = 0
                    _wav_emb = v34.extract_speaker_embedding(spk_bundle, best["wav_raw"], best["wav_sr"], device)
                    _chk = vfp353.line_identity_check(_wav_emb, _own_fp, _other_fps)
                    _id_attempts.append({"attempt": 0, "source": "original_tts", **_chk})
                    while _chk["verdict"] == "MISMATCH" and _id_rerenders < 2:
                        _id_rerenders += 1
                        total_tts_calls += 1
                        _rr = eval_candidate_v35(
                            best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                            locked_anch, anch_style, 940 + _id_rerenders, base_temp, base_exag, base_cfg,
                            item, hard_max_end, target_db, best["attempts"],
                            use_draft_turbo=False, compute_full_emo=True, next_boundary_s=next_s0
                        )
                        # "must still fit the timing window": never accept a re-render that is cut, crosses
                        # into the next line, or ends more than 150ms late, no matter its identity check.
                        # v3.6: the late/hard_max_end part of this is late_line_fix.identity_rerender_fits_window()
                        # (merged into main via the late-line-fix PR) -- call it directly instead of a second,
                        # separately-drifting copy of the same bound; crosses_next stays an extra, independent
                        # safety check this gate already had (identity_rerender_fits_window doesn't see the
                        # next line's start at all, so it can't check that on its own).
                        _fits_window = bool(
                            not _rr["crosses_next"]
                            and late_line_fix.identity_rerender_fits_window(
                                wav_len_samples=len(np.asarray(_rr["wav_raw"]).reshape(-1)),
                                sr=_rr["wav_sr"], placed_start=_rr["placed_start"],
                                hard_max_end=hard_max_end, ko_active_end=item["ko_active_end"],
                                timing_rule=cfg.timing_rule,
                            )
                        )
                        if not _fits_window:
                            _id_attempts.append({"attempt": _id_rerenders, "source": f"rerender_{_id_rerenders}",
                                                 "verdict": "rerender_rejected_window", "late_ms": _rr["late_ms"],
                                                 "crosses_next": _rr["crosses_next"], "trunc_s": _rr["trunc_s"]})
                            continue
                        _rr_emb = v34.extract_speaker_embedding(spk_bundle, _rr["wav_raw"], _rr["wav_sr"], device)
                        _chk = vfp353.line_identity_check(_rr_emb, _own_fp, _other_fps)
                        _id_attempts.append({"attempt": _id_rerenders, "source": f"rerender_{_id_rerenders}",
                                             "fits_window": True, **_chk})
                        if _chk["verdict"] != "MISMATCH":
                            _rr["meaning_justification"] = best.get("meaning_justification", "")
                            _rr["rewrite_reason"] = (str(best.get("rewrite_reason", "")) + " + identity rerender").strip()
                            best = _rr
                    _id_status = "PASS" if _chk["verdict"] == "PASS" else ("not_measured" if _chk["verdict"] == "not_measured" else "FLAG")
                    if _id_status == "FLAG":
                        print(f"[VOICE-ID] {did} ({item['character_id']}): identity gate FLAG after "
                              f"{_id_rerenders} rerender(s): {_chk}", flush=True)
                    ledger.freeze(did, "step_8b_voice_identity_gate", {
                        "character_id": item["character_id"], "locked_anchor": locked_anch,
                        "status": _id_status, "rerenders": _id_rerenders, "max_retries": 2,
                        "attempts": _id_attempts,
                    })

            # Full post-analysis on winning candidate
            with prof.track("l3_post_analysis"):
                win_feat = v34.analyze_voice_features(best["wav_raw"], best["wav_sr"])
                with aux_lock:
                    win_ag = v34.predict_age_gender(ag_proc, ag_mod, best["wav_raw"], best["wav_sr"], device)
                    win_ser, win_ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, best["wav_raw"], best["wav_sr"], device)
                    win_dim = predict_emo_dim(emo_proc, emo_mod, best["wav_raw"], best["wav_sr"], device, v34.resample_audio)
                    win_utmos = best["utmos"] if best["utmos"] is not None else v34.predict_utmos(utmos_mod, best["wav_raw"], best["wav_sr"], device)
                emo_m = compute_emotion_match(item, win_dim, win_ser, win_feat, v34.contour_corr)

            # Check for conflicts against frozen Step 3 decisions (NEVER silently overwrite Step 3!)
            dub_age_v = v34.vote_age_band(win_feat.get("f0_med"), best["dub_g"], win_ag)
            ledger.check_or_log_conflict(did, "step_8_metadata_check", "orig_gender", best["dub_g"],
                                         evidence=f"Dub acoustic gender={best['dub_g']} vs frozen source gender={item['orig_gender']}", stronger_evidence=False)
            ledger.check_or_log_conflict(did, "step_8_metadata_check", "orig_age_band", dub_age_v,
                                         evidence=f"Dub age={dub_age_v} vs frozen source age={item['orig_age_band']}", stronger_evidence=False)
            ledger.freeze(did, "step_6_timing_fit", {
                "tts_text": best["tts_text"], "rewritten": (best["tts_text"].strip().lower() != ref_text.strip().lower()),
                "rewrite_reason": best["rewrite_reason"], "meaning_justification": best["meaning_justification"],
                "placed_start": round(best["placed_start"], 3), "placed_end": round(best["placed_end"], 3),
                "end_delta_ms": best["end_delta_ms"],
            })
            ledger.freeze(did, "step_7_tts_select", {
                "engine_used": best["engine_used"], "anchor_style": best["anchor_style"],
                "word_overlap": round(best["word_ov"], 3), "utmos": win_utmos, "tts_calls": total_tts_calls,
            })
            internal_silence_ms = max_internal_digital_silence_ms(best["clips"], best["starts"], orig_sr)
            gate_no_silence = (internal_silence_ms < 80.0)
            en_minus_ko_onset_ms = round((best["placed_start"] - item["ko_active_start"]) * 1000.0)
            en_minus_sub_onset_ms = round((best["placed_start"] - item["start"]) * 1000.0)
            gate_no_early_onset = (en_minus_ko_onset_ms >= -50)
            gate_gender_match = bool(best["gate_c"] and (best["dub_g"] == item["orig_gender"]))
            _pg = fx353.pitch_distance_gate(item.get("orig_f0_hz"), win_feat.get("f0_med") if isinstance(win_feat, dict) else None)
            item["v353_pitch_gate"] = _pg
            pre_stack_verified = bool(
                best["meaning_ok"] and best["gate_b"] and gate_gender_match and best["gate_end"]
                and best["gate_cut"] and gate_no_silence and gate_no_early_onset
                and (win_utmos is None or win_utmos >= 3.4) and emo_m["emo_pass"]
            )
            ledger.freeze(did, "step_8_metadata_check", {
                "pre_stack_verified": pre_stack_verified, "dub_gender": best["dub_g"], "dub_age_band": dub_age_v,
                "internal_silence_ms": internal_silence_ms, "gate_no_silence": gate_no_silence,
                "en_minus_ko_onset_ms": en_minus_ko_onset_ms, "en_minus_sub_onset_ms": en_minus_sub_onset_ms,
                "gate_no_early_onset": gate_no_early_onset, "gate_gender_match": gate_gender_match,
                "pitch_semitones_dub_vs_src": (item.get("v353_pitch_gate") or {}).get("semitones"),
                "gate_pitch": (item.get("v353_pitch_gate") or {}).get("gate_pitch"),
                "emo_emb_cos": emo_m["emo_emb_cos"], "arousal_delta": emo_m["arousal_delta"], "emo_pass": emo_m["emo_pass"],
            })
            sec_placements.append({
                "dialogue_id": did,
                "clips": best["clips"],
                "starts": best["starts"],
                "hard_max_end": hard_max_end,
                "is_overlapping": item.get("is_overlapping", False),
            })
            sec_rows.append({
                "dialogue_id": did,
                "character_id": item["character_id"],
                "locked_anchor": locked_anch,
                "anchor_style": best["anchor_style"],
                "engine_used": best["engine_used"],
                "section_id": sec["section_id"],
                "is_bg_speech": item.get("is_bg_speech", False),
                "is_overlapping": item.get("is_overlapping", False),
                "start": item["start"], "end": item["end"],
                "snap_start": item["snap_start"], "snap_end": item["snap_end"],
                "ko_active_start": item["ko_active_start"], "ko_active_end": item["ko_active_end"],
                "placed_start": round(best["placed_start"], 3), "placed_end": round(best["placed_end"], 3),
                "end_delta_ms": best["end_delta_ms"],
                "within_150ms": best["within_150ms"],
                "unfilled_gap_ms": best["unfilled_gap_ms"],
                "unfilled_flag": best["unfilled_flag"],
                "late_ms": best["late_ms"],
                "crosses_next": best["crosses_next"],
                "gate_timing": best["gate_timing"],
                "trunc_s": round(best["trunc_s"], 3),
                "pauses_ms": best["pauses_ms"],
                "ko_asr": ko_asr, "ref_text": ref_text, "tts_text": best["tts_text"], "heard": best["heard"],
                "rewritten": (best["tts_text"].strip().lower() != ref_text.strip().lower()),
                "rewrite_reason": best["rewrite_reason"],
                "meaning_gate_pass": best["meaning_ok"],
                "meaning_verdict": best["meaning_verdict"],
                "meaning_sim": round(best["meaning_sim"], 3),
                "meaning_justification": best["meaning_justification"],
                "word_overlap": round(best["word_ov"], 3),
                "orig_gender": item["orig_gender"], "dub_gender": best["dub_g"],
                "orig_f0_hz": item["orig_f0_hz"], "dub_f0_hz": win_feat.get("f0_med"),
                "orig_age_band": item["orig_age_band"],
                "dub_age_band": dub_age_v,
                "target_emo_cat": item["target_emo_cat"],
                "target_intensity": item["target_intensity"],
                "ko_ser_emo": item["ko_ser_emo"], "dub_ser_emo": win_ser,
                "ko_arousal": item["target_arousal"], "dub_arousal": emo_m["dub_arousal"], "arousal_delta": emo_m["arousal_delta"],
                "ko_valence": item["target_valence"], "dub_valence": emo_m["dub_valence"], "valence_delta": emo_m["valence_delta"],
                "emo_emb_cos": emo_m["emo_emb_cos"], "emo_cat_match": emo_m["emo_cat_match"], "emo_intensity_match": emo_m.get("emo_intensity_match", True), "emo_pass": emo_m["emo_pass"],
                "f0_contour_corr": emo_m["f0_corr"], "env_contour_corr": emo_m["env_corr"],
                "utmos": win_utmos, "mos_acoustic": win_feat.get("mos_acoustic"),
                "en_jitter_pct": win_feat.get("jitter_pct"), "en_flatness": win_feat.get("flatness"),
                "internal_silence_ms": internal_silence_ms, "gate_no_silence": gate_no_silence,
                "en_minus_ko_onset_ms": en_minus_ko_onset_ms, "en_minus_sub_onset_ms": en_minus_sub_onset_ms,
                "gate_no_early_onset": gate_no_early_onset,
                "emotion_fusion": item.get("emotion_fusion"),
                "gate_b": best["gate_b"], "gate_c": gate_gender_match, "gate_end": best["gate_end"], "gate_cut": best["gate_cut"],
                "pre_stack_verified": pre_stack_verified,
                "tts_calls": total_tts_calls,
                "tts_params": {"temp": best["temp"], "exag": best["exag"], "cfg_w": best["cfg_w"]},
            })
            print(
                f"[L3-S{sec['section_id']}] {did:10s} {item['character_id']:12s} emo={item['target_emo_cat']:10s}({item['target_intensity']:.2f}) "
                f"cos={emo_m['emo_emb_cos']:.2f} dAro={emo_m['arousal_delta']:.2f} end={best['end_delta_ms']:+4d}ms "
                f"ut={win_utmos} calls={total_tts_calls} eng={best['engine_used'][:11]} ok={pre_stack_verified}",
                flush=True
            )
        return sec_placements, sec_rows, sec_skipped

    # ==================== GLOBAL PHASE 10: Run Sections with N Threads on ONE GPU ====================
    t3 = time.time()
    all_placements, report_rows, skipped_cues = [], [], []
    if n_threads <= 1 or len(sections) <= 1:
        for sec in sections:
            pl, rw, sk = process_section(sec)
            all_placements.extend(pl)
            report_rows.extend(rw)
            skipped_cues.extend(sk)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(process_section, sec) for sec in sections]
            for fut in futs:
                pl, rw, sk = fut.result()
                all_placements.extend(pl)
                report_rows.extend(rw)
                skipped_cues.extend(sk)
    l3_elapsed = time.time() - t3

    report_rows.sort(key=lambda r: r["start"])
    all_placements.sort(key=lambda p: idx_by_id[p["dialogue_id"]])

    clip_val_bias = 0.0
    if cfg.debias_valence and report_rows:
        _kv = [float(r["ko_valence"]) for r in report_rows if r.get("ko_valence") is not None]
        _dv = [float(r["dub_valence"]) for r in report_rows if r.get("dub_valence") is not None]
        if _kv and _dv:
            clip_val_bias = max(0.0, float(np.mean(_kv) - np.mean(_dv)))
            for r in report_rows:
                kv_f = float(r["ko_valence"])
                dv_f = float(r["dub_valence"])
                # Directional debias: ONLY apply when ko_val > dub_val (never worsen lines where ko_val <= dub_val)
                adj_kv = float(np.clip(kv_f - clip_val_bias, 0.0, 1.0)) if kv_f > dv_f else kv_f
                vd = round(abs(adj_kv - dv_f), 3)
                ad = float(r["arousal_delta"])
                im = (ad <= 0.20) and (vd <= 0.28)
                ep = im and (bool(r["emo_cat_match"]) or (ad <= 0.14 and vd <= 0.20) or float(r["emo_emb_cos"]) >= 0.65)
                r["valence_delta"] = vd
                r["emo_intensity_match"] = bool(im)
                r["emo_pass"] = bool(ep)
                r["pre_stack_verified"] = bool(
                    r["meaning_gate_pass"] and r["gate_b"] and r["gate_c"] and r["gate_end"]
                    and r["gate_cut"] and (r.get("utmos") is None or r["utmos"] >= 3.4) and ep
                )
            print(f"[VALENCE-DEBIAS] Directional clip_val_bias={clip_val_bias:.3f} -> emo_pass={sum(1 for r in report_rows if r['emo_pass'])}/{len(report_rows)}", flush=True)

    ctx.sections = sections
    ctx.all_placements = all_placements
    ctx.report_rows = report_rows
    ctx.skipped_cues = skipped_cues
    ctx.l3_elapsed = l3_elapsed
    ctx.clip_val_bias = clip_val_bias
    return ctx
