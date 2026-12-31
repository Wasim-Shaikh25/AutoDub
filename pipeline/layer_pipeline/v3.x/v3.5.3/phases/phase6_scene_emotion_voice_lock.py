"""GLOBAL PHASE 6: batched scene-context emotion fusion, WavLM voice-lock clustering + per-show dataset, drop_bg_same_character, per-character source stems (item 24), and the item-41/42 voice-order + bounded fingerprint-gated voice resolution. Moved out of run_pipeline() (restructure/split-pipeline-entrypoint, closes ISSUES.md #85). The item-24 per-character-stems block was moved to run BEFORE the voice-order block (it used to run after) so item 84's fingerprinting fix below can use it; closes ISSUES.md #84. Also wires the item-83 shared SepFormer model/cache from phase 4 into the per-character-stems build; closes ISSUES.md #83."""
from __future__ import annotations
import argparse, concurrent.futures, json, os, re, subprocess, sys, tempfile, threading, time
from pathlib import Path
import random as _random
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
    llm_tok = ctx.llm_tok
    llm_mod = ctx.llm_mod
    model_sel = ctx.model_sel
    cfg = ctx.cfg
    src_lang = ctx.src_lang
    anchors = ctx.anchors
    spk_bundle = ctx.spk_bundle
    args = ctx.args
    device = ctx.device
    vocals_mono = ctx.vocals_mono
    orig_sr = ctx.orig_sr
    no_vocals = ctx.no_vocals
    nonverbal_bursts = ctx.nonverbal_bursts
    out_dir = ctx.out_dir
    prefix = ctx.prefix
    ledger = ctx.ledger
    prof = ctx.prof
    v353_char_fps = ctx.v353_char_fps
    dialogues = ctx.dialogues
    ag_proc = ctx.ag_proc
    ag_mod = ctx.ag_mod
    clone_voices = ctx.clone_voices
    v353_sep_model = ctx.v353_sep_model
    target_lang = ctx.target_lang
    voice_source = ctx.voice_source
    asr_model = ctx.asr_model
    v353_sep_cache = ctx.v353_sep_cache

    # ==================== GLOBAL PHASE 6: Batched Scene-Context Emotion + WavLM Voice Lock + Show Dataset ====================
    with prof.track("scene_emotion_batch"):
        classify_scene_emotions_batch(snapped, llm_tok, llm_mod, v34.llm_chat)
        if model_sel.get("emotion_fusion") == "auto" and cfg.baseline != "v3.2":
            _aros = np.array([float(it.get("ko_arousal", 0.5)) for it in snapped if it.get("has_speech", True)], dtype=np.float32)
            _doms = np.array([float(it.get("ko_dominance", 0.5)) for it in snapped if it.get("has_speech", True)], dtype=np.float32)
            _vals = np.array([float(it.get("ko_valence", 0.5)) for it in snapped if it.get("has_speech", True)], dtype=np.float32)
            _am, _as = (float(_aros.mean()), float(_aros.std() + 1e-6)) if len(_aros) >= 3 else (0.5, 0.15)
            _dm, _ds = (float(_doms.mean()), float(_doms.std() + 1e-6)) if len(_doms) >= 3 else (0.5, 0.15)
            _vm, _vs = (float(_vals.mean()), float(_vals.std() + 1e-6)) if len(_vals) >= 3 else (0.5, 0.15)
            for it in snapped:
                if not it.get("has_speech", True):
                    continue
                _votes = {
                    "dims": {
                        "arousal": float(it.get("ko_arousal", 0.5)), "dominance": float(it.get("ko_dominance", 0.5)), "valence": float(it.get("ko_valence", 0.5)),
                        "aro_z": (float(it.get("ko_arousal", 0.5)) - _am) / _as,
                        "dom_z": (float(it.get("ko_dominance", 0.5)) - _dm) / _ds,
                        "val_z": (float(it.get("ko_valence", 0.5)) - _vm) / _vs,
                    },
                    "scene_text": {"cat": it.get("target_emo_cat")},
                    "legacy": {"cat": it.get("ko_ser_emo")},
                }
                if it.get("sensevoice_vote"):
                    _votes["sensevoice"] = it["sensevoice_vote"]
                if it.get("emotion2vec_vote"):
                    _votes["emotion2vec"] = it["emotion2vec_vote"]
                _fused = fuse_emotion(_votes, lang=src_lang)
                it["emotion_votes"] = _votes
                it["emotion_fusion"] = _fused
                if _fused.get("final_emotion") and _fused["final_emotion"] not in ("unknown", "other"):
                    it["target_emo_cat"] = _fused["final_emotion"]
                if _fused.get("final_intensity") is not None:
                    it["target_intensity"] = float(_fused["final_intensity"])
        # v3.6 (item 43): unconditional text-polarity/topic override, independent of SenseVoice/char-stems
        # availability -- a sad or death-topic line must never be synthesized as "happy", regardless of
        # what the dims/legacy fusion above decided from (possibly Demucs-degraded) acoustic features alone.
        if cfg.baseline != "v3.2":
            import v353_emotion as em353
            for it in snapped:
                if not it.get("has_speech", True):
                    continue
                did = it["dialogue_id"]
                sv = {"cat_raw": "unknown", "cat": "unknown"}
                dims = {
                    "arousal": float(it.get("ko_arousal", 0.5)),
                    "valence": float(it.get("ko_valence", 0.5)),
                    "dominance": float(it.get("ko_dominance", 0.5)),
                }
                neighbors = []
                for other in snapped:
                    if other is it or other.get("is_bg_speech"):
                        continue
                    gap = max(float(other["start"]) - float(it["end"]), float(it["start"]) - float(other["end"]), 0.0)
                    if gap <= 5.0:
                        neighbors.append({"dialogue_id": other["dialogue_id"], "text": other.get("ref_text", ""),
                                          "source_text": other.get("ko_asr", "")})
                dec = em353.pipeline_emotion(sv, dims, it.get("ref_text", ""), it.get("ko_asr", ""), neighbors)
                previous = it.get("target_emo_cat")
                if dec["emotion"] != previous:
                    print(f"[EMO-v353] {did} {previous} -> {dec['emotion']} | {dec['ledger_emotion_reason']}", flush=True)
                it["target_emo_cat"] = dec["emotion"]
                it["is_emotional"] = dec["emotion"] != "neutral" or float(it.get("target_intensity") or 0) >= 0.48
                fused = dict(it.get("emotion_fusion") or {})
                fused.update({
                    "final_emotion": dec["emotion"],
                    "category_owner": dec["owner"],
                    "v353_emotion": {
                        "previous_pipeline_emotion": previous,
                        "text_polarity": dec["text_polarity"],
                        "topic_death_violence_accusation": dec["topic_death_violence_accusation"],
                        "reason": dec["ledger_emotion_reason"],
                    },
                })
                it["emotion_fusion"] = fused

    show_ds = ShowDataset(Path(args.show_dataset)) if args.show_dataset else None
    with prof.track("speaker_clustering"):
        _, voice_bank, ds_drift = cluster_characters_v35(
            snapped, anchors, spk_kind=('wavlm' if spk_bundle[0] == 'wavlm_large' else spk_bundle[0]), cos_min=(WAVLM_LARGE_COS_MIN if spk_bundle[0] == 'wavlm_large' else 0.82), max_f0_diff_hz=40.0, show_dataset=show_ds
        )
    # v3.6: never stack a background-chatter line on a foreground line of the same character --
    # drop_bg_same_character() was fully written but never actually called anywhere in the real
    # pipeline. character_id is only known after cluster_characters_v35 above, which is exactly
    # the "after voice lock" point its own docstring calls for.
    with prof.track("drop_bg_same_character"):
        _, _bg_same_char_dropped = fx353.drop_bg_same_character(snapped)
        if _bg_same_char_dropped:
            _dropped_ids = {d["dialogue_id"] for d in _bg_same_char_dropped}
            for it in snapped:
                if it["dialogue_id"] in _dropped_ids:
                    # Same convention as every other skip decision in this loop: leave the item
                    # in `snapped` (ledger/step bookkeeping already expects one entry per
                    # dialogue_id) but mark it as not having speech to dub, so every downstream
                    # "if not it.get('has_speech', True): continue" guard skips it.
                    it["has_speech"] = False
                    it["bg_same_character_dropped"] = True
            for _d in _bg_same_char_dropped:
                print(f"[BG-SAME-CHAR] {_d['dialogue_id']} dropped: {_d['reason']}", flush=True)
                try:
                    ledger.freeze(_d["dialogue_id"], "step_1b_bg_same_character_drop", {
                        "dropped": True, "reason": _d["reason"],
                    })
                except Exception as _e:
                    print(f"[BG-SAME-CHAR] ledger write skipped for {_d['dialogue_id']}: {_e}", flush=True)
    if not cfg.voice_lock:
        for it in snapped:
            if it.get("has_speech", True):
                it["locked_anchor"] = pick_best_anchors_v32(anchors, it["orig_gender"], it.get("orig_f0_hz"))[0]

    import voice_reference_resolver as vr353

    # ==================== v3.5.3 STEP 1: per-character source stems (item 24) ====================
    # Runs AFTER dialogue discovery / overlap split / unsubtitled bg-speech discovery / non-verbal
    # detection (Phase 3) and AFTER scene-emotion fusion / WavLM voice-lock clustering /
    # drop_bg_same_character (the block directly above, still Phase 6), so `dialogues` and
    # `nonverbal_bursts` are fully finalized, and every `snapped[i]["character_id"]` is assigned,
    # before this step ever touches anything.
    #
    # restructure/split-pipeline-entrypoint (closes ISSUES.md #84): this step used to run AFTER the
    # voice-order/clone_voices block below, which is why that block's per-line identity fingerprint
    # (vfp353.stem_fingerprint) had no choice but to read the character's own clean speech off the
    # raw, un-separated `vocals_mono` -- the whole point of item 24's stems (SepFormer-separated,
    # one track per character) didn't exist yet at that point. Moved to run HERE, one block earlier,
    # specifically so the voice-order block immediately below can prefer each character's own
    # separated stem for its fingerprint when one was built. This does not change what the stems
    # build itself reads or writes -- it still only touches `dialogues`/`vocals_mono`/the aux models
    # loaded in Phase 2, none of which this reorder changes -- and it still runs on a `.copy()` of
    # `vocals_mono` and under an RNG snapshot/restore, so even a third-party model call this code
    # can't fully audit (SpeechBrain SepFormer, HF feature extractors) cannot leak a stray mutation
    # or RNG draw into the rest of the run, regardless of where in Phase 6 it sits.
    v353_char = None
    if getattr(args, "char_stems", False) and cfg.baseline != "v3.2":
        _rng_snapshot = (_random.getstate(), np.random.get_state(), torch.get_rng_state(),
                         torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        try:
            import char_stems as cs353
            with prof.track("v353_character_stems"):
                # Overlap hints: pairwise overlap windows between dash-split sub-cues that share the
                # same original cue (already computed by split_and_tag_overlaps/split_mixed_speaker_cues
                # above -- no need to re-read args.dialogues from disk or re-run the splitter).
                _groups: dict = {}
                for _d in dialogues:
                    _g = _d.get("overlap_scene_group")
                    if _g and _d.get("split_from_dash"):
                        _groups.setdefault(_g, []).append(_d)
                _hints = []
                for _members in _groups.values():
                    for _i in range(len(_members)):
                        for _j in range(_i + 1, len(_members)):
                            _a = max(float(_members[_i]["start"]), float(_members[_j]["start"]))
                            _b = min(float(_members[_i]["end"]), float(_members[_j]["end"]))
                            if _b > _a:
                                _hints.append((round(_a, 3), round(_b, 3)))
                # Line spans: every finalized dialogue/bg-speech span (bg lines are already merged into
                # `dialogues` by this point), used only to detect a speaker change inside one line.
                _spans = [(float(_d["start"]), float(_d["end"])) for _d in dialogues]
                _ds_fp = None
                if args.show_dataset and (Path(args.show_dataset) / "character_registry.json").exists():
                    try:
                        _reg = json.loads((Path(args.show_dataset) / "character_registry.json").read_text(encoding="utf-8"))
                        _ds_fp = {k: np.asarray(v["voiceprint"], dtype=np.float32) for k, v in _reg.items() if v.get("voiceprint")}
                    except Exception:
                        _ds_fp = None
                _voc_for_stems = vocals_mono.copy()
                v353_char = cs353.build_character_stems(
                    _voc_for_stems, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device),
                    lambda w, s_: v34.predict_age_gender(ag_proc, ag_mod, w, s_, device),
                    overlap_hints=_hints, line_spans=_spans, dataset_fingerprints=_ds_fp,
                    # item 83: reuse phase 4's already-loaded SepFormer instance + region cache
                    # instead of loading a second copy and re-separating a region item 31 already did.
                    sep_model_instance=v353_sep_model, sep_cache=v353_sep_cache)
                v353_char = cs353.prune_fragment_stems(
                    v353_char, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device))
                cs353.save_stems(v353_char, orig_sr, out_dir / f"char_stems_{prefix}", prefix)
                print(f"[CHAR-STEMS] {len(v353_char['stems'])} character stems: {sorted(v353_char['stems'])}", flush=True)
        except Exception as _e:
            print(f"[CHAR-STEMS] disabled after error: {_e}", flush=True)
            v353_char = None
        finally:
            # Restore RNG state exactly as it was before this step, regardless of success/failure, so
            # every draw downstream (TTS sampling, etc.) is bit-identical to a --char-stems=0 run.
            _random.setstate(_rng_snapshot[0])
            np.random.set_state(_rng_snapshot[1])
            torch.set_rng_state(_rng_snapshot[2])
            if _rng_snapshot[3] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(_rng_snapshot[3])


    if clone_voices:
        with prof.track("v353_voice_order"):
            import voice_fingerprint_gate as vfp353

            def _embed_fn(w, s_):
                return v34.extract_speaker_embedding(spk_bundle, w, s_, device)

            _needed = sorted(voice_bank)
            _res, _analysis = vr353.build_line_level_res(snapped, voice_bank, vocals_mono)
            _show_ds_dir = show_ds.ds_dir if show_ds is not None else Path(args.show_dataset)
            _v353_refs = vr353.resolve_voice_references(
                _res, _analysis, orig_sr, _show_ds_dir,
                background=v34.to_mono(no_vocals), nonverbal=nonverbal_bursts, embed_fn=_embed_fn,
                scene=prefix, characters=_needed, episode=None, shared_lookup=True)
            if show_ds is not None:
                # Keep the in-memory dataset in sync so a later save cannot overwrite registered voices.
                show_ds.characters = vr353._registry(show_ds.ds_dir)
            (out_dir / f"voice_refs_{prefix}.json").write_text(
                json.dumps(_v353_refs, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
            _clone_anchors = vr353.anchor_records(_v353_refs)
            anchors.update(_clone_anchors)
            for cid in _needed:
                _r = _v353_refs.get(cid, {})
                if _r.get("usable"):
                    _key = f"clone::{_r['dataset_character']}"
                    for it in snapped:
                        if it.get("character_id") == cid and it.get("has_speech", True):
                            it["locked_anchor"] = _key
                    voice_bank[cid]["locked_anchor"] = _key
                    voice_bank[cid]["anchor_voice"] = _key
                    voice_bank[cid]["voice_source"] = voice_source
                    voice_bank[cid]["reference_status"] = _r.get("status")
                    print(f"[VOICE-ORDER] {cid} -> {_key}: {_r['status']} duration={_r.get('duration_s', 0)}s", flush=True)
                else:
                    # No usable dataset/clone reference could be built for this character (too little
                    # clean single-speaker audio, music bleed, or a detected child voice). Divergence from
                    # the dev monolith, which blocks the character entirely in this case: dropping every
                    # line of a character outright is a bigger behavior change than this port should make
                    # without a GPU listen, so this run keeps that character's existing synthetic anchor
                    # and flags it clearly for review instead of silently losing lines.
                    print(f"[VOICE-ORDER] {cid}: no usable dataset/clone reference "
                          f"({_r.get('status')}: {_r.get('flag', '')}); keeping the synthetic anchor "
                          f"{voice_bank[cid]['locked_anchor']} for this run.", flush=True)

            # Per-line fingerprint lookup + voice-order branch (item 41), frozen into the ledger for audit,
            # mirroring the v3.5.3-dev step_3b decision record.
            _reg_before = vr353._registry(_show_ds_dir)
            _reg_fps = vfp353.registry_voiceprints(_reg_before)
            for cid in _needed:
                _fp = vfp353.stem_fingerprint(vocals_mono, orig_sr, _res["segments"].get(cid, []), _embed_fn)
                # v3.6 item 84 (char-stems-aware fingerprinting): when --char-stems built a cleaner
                # per-character separated stem for this scene (v353_char, now built earlier in this
                # same phase -- see the item-24 block above -- specifically so it is available here),
                # prefer that character's own separated-stem audio over the raw, un-separated
                # vocals_mono fingerprint just computed above. Match this pipeline's voice_bank
                # character_id (cid) to char_stems' independently-clustered char_XX id by cosine
                # similarity between the two fingerprints (same embed_fn, same
                # max-cosine-candidate style char_stems.py itself uses for its own
                # dataset_fingerprints matching); keep the raw-vocals fingerprint whenever no
                # confident match is found or the matched stem has no usable audio at this
                # character's own segment timestamps, so a bad match can never make this gate worse
                # than the pre-item-84 behavior.
                if v353_char is not None and v353_char.get("stems") and _fp is not None:
                    _char_stem_fps = v353_char.get("fingerprints") or {}
                    _best_stem_key, _best_stem_sim = None, -1.0
                    for _sk, _sfp in _char_stem_fps.items():
                        _sim = vfp353.cos(_fp, _sfp)
                        if _sim is not None and _sim > _best_stem_sim:
                            _best_stem_key, _best_stem_sim = _sk, _sim
                    if _best_stem_key is not None and _best_stem_sim >= 0.45:
                        _stem_fp = vfp353.stem_fingerprint(
                            v353_char["stems"][_best_stem_key], orig_sr, _res["segments"].get(cid, []), _embed_fn)
                        if _stem_fp is not None:
                            print(f"[FINGERPRINT] {cid}: using char-stems stem {_best_stem_key} "
                                  f"(match cos={_best_stem_sim:.3f}) instead of raw vocals_mono for "
                                  f"the identity fingerprint (item 84)", flush=True)
                            _fp = _stem_fp
                if _fp is None:
                    _r = _v353_refs.get(cid, {})
                    if _r.get("usable") and _r.get("path"):
                        try:
                            _wav, _wsr = sf.read(_r["path"], dtype="float32")
                            _fp = vfp353.unit(_embed_fn(v34.to_mono(_wav), _wsr))
                        except Exception:
                            _fp = None
                if _fp is not None:
                    v353_char_fps[cid] = _fp
                _g_ch = voice_bank[cid]["gender"]
                _lk = vfp353.lookup_dataset_fingerprint(_fp, _reg_fps, _g_ch)
                print(f"[FINGERPRINT] {cid} gender={_g_ch} found={_lk['fingerprint_found']} "
                      f"dataset={_lk['dataset_character']} cos={_lk['similarity']}", flush=True)
                for it in snapped:
                    if it.get("character_id") != cid:
                        continue
                    did = it["dialogue_id"]
                    _src_txt = it.get("ko_asr") or it.get("ref_text", "")
                    _nv = fx353.classify_nonverbal_v353(_src_txt, subtitle=it.get("ref_text", ""))
                    # v3.6 (Finding D): nonverbal_gate.py's classify()/split_mixed() implement item
                    # 40's own documented "split a segment that mixes real words with a laugh" case,
                    # but were previously reachable only from preflight_check.py's import-sanity
                    # check and their own test file -- never from a real line decision. Run the
                    # richer classifier here too (same inputs as the v353 one above) so a line that
                    # mixes words and a vocalisation is actually detected as such by the real
                    # pipeline, and compute the word/vocalisation split for the record.
                    _nv_gate = nvgate.classify(
                        {"dialogue_id": did, "start": it["start"], "end": it["end"],
                         "src_asr": _src_txt, "ref_text": it.get("ref_text", "")},
                        sv_events=(it.get("sensevoice_vote") or {}).get("events"),
                        prior_nonverbal=bool(_nv["nonverbal"]), prior_reason=_nv.get("reason", ""),
                        policy=getattr(args, "nonverbal_policy", "keep_original"),
                    )
                    it["nonverbal_gate"] = _nv_gate
                    if _nv_gate.get("mixed_words_and_vocalisation"):
                        _mix_a = float(it.get("snap_start", it["start"]))
                        _mix_b = float(it.get("snap_end", it["end"]))
                        _word_spans = None
                        try:
                            _mix_seg = v34.slice_time(vocals_mono, orig_sr, _mix_a, _mix_b)
                            _, _mix_words = v34.transcribe_16k_full(
                                asr_model, _mix_seg, orig_sr, need_words=True,
                                language=(None if src_lang == "auto" else src_lang))
                            _word_spans = [(_mix_a + w["start"], _mix_a + w["end"]) for w in (_mix_words or [])]
                        except Exception as _e:
                            print(f"[NONVERBAL-GATE] {did}: could not get word timestamps for the mixed "
                                  f"words+vocalisation split, split_mixed will note 'no timestamps': {_e}", flush=True)
                        it["mixed_nonverbal_split"] = nvgate.split_mixed(
                            {"start": _mix_a, "end": _mix_b}, vocals_mono, orig_sr, word_spans=_word_spans)
                        print(f"[NONVERBAL-GATE] {did}: mixed words+{_nv_gate.get('evidence')} detected; "
                              f"vocalisation_spans={it['mixed_nonverbal_split'].get('vocalisation_spans')}", flush=True)
                    _has_words = bool(it.get("has_speech", True)) and bool((it.get("ref_text") or "").strip()) and not _nv["nonverbal"]
                    _br = vfp353.decide_line_voice(lookup=_lk, has_words=_has_words, nonverbal=bool(_nv["nonverbal"]),
                                                   nonverbal_reason=_nv.get("reason", ""),
                                                   policy=getattr(args, "nonverbal_policy", "keep_original"))
                    it["v353_voice_branch"] = _br["branch"]
                    # Enforce the decision, don't just log it (this used to be the critical gap: the
                    # branch was computed and frozen to the ledger, but nothing downstream read it, so a
                    # line classified "keep original" still went through full TTS synthesis, violating
                    # HANDOFF.md standing rule 11). Reuses the same mechanism --preserve-nonverbals /
                    # detect_nonverbal_bursts already uses (splice into `nonverbal_bursts` so GLOBAL PHASE
                    # 11 restores vocals_mono[start:end], and flip has_speech so process_section's existing
                    # has_speech-gated skip path never sends it through TTS) rather than inventing a new,
                    # parallel "keep original" path.
                    nonverbal_bursts, _enforced = fx353.enforce_keep_original_decision_v353(
                        it, _br, nonverbal_bursts, vocals_mono, orig_sr)
                    try:
                        ledger.freeze(did, "step_3b_voice_branch", {
                            "character": cid, "fingerprint_found": _br["fingerprint_found"],
                            "fingerprint_similarity": _br["fingerprint_similarity"],
                            "dataset_character": _br["dataset_character"], "has_words": _has_words,
                            "voice_branch": _br["branch"], "voice": _br["voice"], "reason": _br["reason"],
                            "nonverbal": bool(_nv["nonverbal"]), "nonverbal_reason": _nv.get("reason", ""),
                            "keep_original_enforced": _enforced,
                            "mixed_words_and_vocalisation": bool(_nv_gate.get("mixed_words_and_vocalisation")),
                        })
                    except Exception as _e:
                        print(f"[VOICE-ORDER] ledger write skipped for {did}: {_e}", flush=True)

    (out_dir / f"voice_bank_{prefix}.json").write_text(json.dumps(voice_bank, indent=2), encoding="utf-8")
    for it in snapped:
        if not it.get("has_speech", True):
            continue
        did = it["dialogue_id"]
        ledger.freeze(did, "step_3_voice_lock", {
            "character_id": it["character_id"],
            "orig_gender": it["orig_gender"],
            "orig_age_band": it["orig_age_band"],
            "locked_anchor": it["locked_anchor"],
            "orig_f0_hz": it.get("orig_f0_hz"),
        })
        ledger.freeze(did, "step_4_emotion_target", {
            "target_emo_cat": it["target_emo_cat"],
            "target_intensity": it["target_intensity"],
            "target_arousal": it["target_arousal"],
            "target_valence": it["target_valence"],
            "ko_ser_emo": it["ko_ser_emo"],
            "emotion_fusion": it.get("emotion_fusion"),
        })
        ledger.freeze(did, "step_5_translate_meaning", {
            "ref_text": it["ref_text"],
            "target_lang": target_lang,
        })

    ctx.show_ds = show_ds
    ctx.voice_bank = voice_bank
    ctx.ds_drift = ds_drift
    ctx.v353_char = v353_char
    ctx.snapped = snapped
    ctx.anchors = anchors
    ctx.nonverbal_bursts = nonverbal_bursts
    ctx.v353_char_fps = v353_char_fps
    return ctx
