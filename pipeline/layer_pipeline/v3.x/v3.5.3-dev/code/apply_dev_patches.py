#!/usr/bin/env python3
"""Apply v3.5.3-dev wiring to the copied v3.5.2 sources (idempotent)."""

if __name__ == '__main__':  # safe import
    from pathlib import Path
    HERE = Path(__file__).resolve().parent

    def patch(fname, pairs):
        p = HERE / fname
        s = p.read_text(encoding="utf-8")
        for old, new, tag in pairs:
            if new in s:
                print(f"[{fname}] {tag}: already applied")
                continue
            n = s.count(old)
            if n != 1:
                raise SystemExit(f"[{fname}] {tag}: expected 1 match, found {n}")
            s = s.replace(old, new)
            print(f"[{fname}] {tag}: patched")
        p.write_text(s, encoding="utf-8")

    # ---------------- layer_dub_pipeline.py ----------------
    L = []
    L.append((
    """    strict_meaning_gate_batch,
)
""",
    """    strict_meaning_gate_batch,
)
import multi_character_fixes as fx353
""", "import"))

    L.append((
    """        if args.discover_bg_speech or args.preserve_nonverbals:
            with prof.track("bg_speech_and_nonverbals"):
                if args.discover_bg_speech:
                    bg_lines = discover_unsubtitled_bg_speech(""",
    """        v353_bg_decisions = []
        if args.discover_bg_speech or args.preserve_nonverbals:
            with prof.track("bg_speech_and_nonverbals"):
                if args.discover_bg_speech:
                    bg_lines = discover_unsubtitled_bg_speech(""", "bg-init"))

    L.append((
    """                    if bg_lines:
                        dialogues.extend(bg_lines)
                        dialogues.sort(key=lambda d: d["start"])""",
    """                    if bg_lines:
                        # v3.5.3: reject duplicates / garbled / unproven overlapping background lines
                        def _emb353(w, s_):
                            return v34.extract_speaker_embedding(spk_bundle, w, s_, device)
                        def _sep353(voc, s_, a_, b_):
                            return fx353.separate_two_speakers(voc, s_, a_, b_)
                        bg_lines, v353_bg_decisions = fx353.filter_bg_candidates(
                            bg_lines, dialogues, vocals_mono, orig_sr, embed_fn=_emb353, separate_fn=_sep353)
                        for _d in v353_bg_decisions:
                            print(f"[BG-FILTER] {_d['dialogue_id']} keep={_d['keep']} {_d['reason']} | {_d['src_asr']} -> {_d['text']}", flush=True)
                    if bg_lines:
                        dialogues.extend(bg_lines)
                        dialogues.sort(key=lambda d: d["start"])""", "bg-filter"))

    L.append((
    """            has_sp, sp_ev = v34.check_cue_speech_presence(vocals_mono, orig_sr, d["start"], d["end"], asr_model)
""",
    """            has_sp, sp_ev = v34.check_cue_speech_presence(vocals_mono, orig_sr, d["start"], d["end"], asr_model)
            if not has_sp and d.get("is_bg_speech"):
                has_sp, sp_ev = fx353.bg_speech_presence_v353(
                    vocals_mono, orig_sr, d["start"], d["end"], asr_model, v34.check_cue_speech_presence)
""", "bg-presence"))

    # overlap-aware analysis window
    L.append((
    """    snapped = []
    with prof.track("voice_analysis_source"):
""",
    """    snapped = []
    v353_win_plan = fx353.plan_clean_windows([
        {"dialogue_id": d["dialogue_id"],
         "start": float((d.get("analysis_window") or [d["start"]])[0]),
         "end": float((d.get("analysis_window") or [0, d["end"]])[1])}
        for d in dialogues])
    with prof.track("voice_analysis_source"):
""", "win-plan"))

    L.append((
    """            feat = v34.analyze_voice_features(seg_an, orig_sr) if has_sp else {}
""",
    """            # v3.5.3: never measure gender / F0 / speaker identity on mixed overlap windows.
            _wp = v353_win_plan.get(d["dialogue_id"], {})
            v353_an_mode = _wp.get("mode", "clean")
            v353_mixed = False
            if has_sp and _wp.get("overlapped"):
                if v353_an_mode == "clean_portion":
                    seg_an = np.concatenate([v34.slice_time(vocals_mono, orig_sr, a_, b_) for a_, b_ in _wp["clean_parts"]])
                else:
                    _sep = None
                    try:
                        _sep = fx353.separate_two_speakers(vocals_mono, orig_sr, float(_wp["span"][0]), float(_wp["span"][1]))
                    except Exception:
                        _sep = None
                    if _sep:
                        # pick the separated stream that best matches this line's own span edges
                        _best_k, _best_e = 0, -1.0
                        for _k, _st in enumerate(_sep):
                            _e = float(np.mean(np.square(_st[:len(seg_an)]))) if len(_st) else 0.0
                            if _e > _best_e:
                                _best_k, _best_e = _k, _e
                        seg_an = _sep[_best_k][:max(len(seg_an), int(0.3 * orig_sr))]
                        v353_an_mode = "separated"
                    else:
                        v353_mixed = True
                        v353_an_mode = "mixed_fallback"
            feat = v34.analyze_voice_features(seg_an, orig_sr) if has_sp else {}
            if has_sp and feat.get("f0_med"):
                _f0w = fx353.median_f0(seg_an, orig_sr)
                if _f0w:
                    feat["f0_med_wide"] = round(_f0w, 1)
""", "clean-window"))

    L.append((
    """                "spk_emb": spk_emb,
            })
""",
    """                "spk_emb": spk_emb,
                "v353_analysis_mode": v353_an_mode,
                "v353_mixed_window": v353_mixed,
                "w2v_gender": w2v_g, "w2v_gender_conf": w2v_conf,
            })
""", "record-mode"))

    L.append((
    """    # ==================== GLOBAL PHASE 6: Batched Scene-Context Emotion""",
    """    # v3.5.3 gender gate: a low-confidence gender from a mixed window inherits the character's clean segments.
    for it in snapped:
        if not it.get("has_speech", True):
            continue
        if it.get("v353_mixed_window") and float(it.get("w2v_gender_conf") or 0.0) < fx353.LOW_GENDER_CONF:
            clean_same = [o for o in snapped if o is not it and o.get("has_speech", True) and not o.get("v353_mixed_window")
                          and o.get("spk_emb") is not None and it.get("spk_emb") is not None]
            if clean_same:
                best_o = max(clean_same, key=lambda o: float(np.dot(o["spk_emb"], it["spk_emb"])))
                if float(np.dot(best_o["spk_emb"], it["spk_emb"])) >= 0.70 and best_o["orig_gender"] in ("M", "F"):
                    print(f"[GENDER-INHERIT] {it['dialogue_id']} {it['orig_gender']} -> {best_o['orig_gender']} from clean {best_o['dialogue_id']}", flush=True)
                    it["orig_gender"] = best_o["orig_gender"]
                    it["v353_gender_inherited_from"] = best_o["dialogue_id"]

    # ==================== GLOBAL PHASE 6: Batched Scene-Context Emotion""", "gender-inherit"))

    # SenseVoice votes
    L.append((
    """    with prof.track("scene_emotion_batch"):
        classify_scene_emotions_batch(snapped, llm_tok, llm_mod, v34.llm_chat)
""",
    """    v353_sv_votes = {}
    with prof.track("scene_emotion_batch"):
        classify_scene_emotions_batch(snapped, llm_tok, llm_mod, v34.llm_chat)
        if model_sel.get("emotion_fusion") == "auto" and cfg.baseline != "v3.2" and model_sel.get("sensevoice_native_language"):
            # v3.5.3: SenseVoice was never loaded in the pipeline (wiring bug) -> votes were null on every line.
            try:
                from emotion_speaker_detectors import load_sensevoice, predict_sensevoice
                import tempfile as _tf
                _sv = sm.get("sensevoice") if isinstance(sm, dict) else None
                if _sv is None:
                    _sv = load_sensevoice(device)
                    if isinstance(sm, dict):
                        sm["sensevoice"] = _sv
                for it in snapped:
                    if not it.get("has_speech", True):
                        continue
                    _seg = v34.slice_time(vocals_mono, orig_sr, it["snap_start"], it["snap_end"])
                    _w16 = v34.resample_audio(_seg, orig_sr, 16000) if orig_sr != 16000 else _seg
                    with _tf.NamedTemporaryFile(suffix=".wav", delete=False) as _fh:
                        sf.write(_fh.name, _w16, 16000)
                        _p = _fh.name
                    try:
                        v353_sv_votes[it["dialogue_id"]] = predict_sensevoice(_sv, _p, src_lang)
                    finally:
                        os.unlink(_p)
                print(f"[SENSEVOICE] votes for {len(v353_sv_votes)} lines", flush=True)
            except Exception as _e:
                print(f"[SENSEVOICE] unavailable ({_e}); fusion falls back to legacy/emotion2vec", flush=True)
""", "sensevoice"))

    L.append((
    """                    "legacy": {"cat": it.get("ko_ser_emo")},
                }
""",
    """                    "legacy": {"cat": it.get("ko_ser_emo")},
                }
                _svv = v353_sv_votes.get(it["dialogue_id"])
                if _svv:
                    _votes["sensevoice"] = {"cat": _svv.get("cat"), "conf": _svv.get("conf", 1.0), "events": _svv.get("events", [])}
""", "sensevoice-vote"))

    # anchor pitch matching after clustering
    L.append((
    """    if not cfg.voice_lock:
        for it in snapped:
            if it.get("has_speech", True):
                it["locked_anchor"] = pick_best_anchors_v32(anchors, it["orig_gender"], it.get("orig_f0_hz"))[0]
""",
    """    if not cfg.voice_lock:
        for it in snapped:
            if it.get("has_speech", True):
                it["locked_anchor"] = pick_best_anchors_v32(anchors, it["orig_gender"], it.get("orig_f0_hz"))[0]
    if cfg.baseline != "v3.2":
        # v3.5.3: anchor = closest median F0 within gender (and age band); > 4 semitones is flagged.
        for _cid, _vb in voice_bank.items():
            _members = [it for it in snapped if it.get("character_id") == _cid and it.get("has_speech", True)]
            _f0s = [it.get("orig_f0_hz") for it in _members if it.get("orig_f0_hz")]
            if not _f0s:
                continue
            _pick = fx353.pick_anchor_by_pitch(
                anchors, _vb["gender"], float(np.median(_f0s)), _vb.get("age_band", "adult"),
                dataset_anchor=(_vb["locked_anchor"] if _vb.get("matched_from_dataset") else None))
            if _pick["anchor"] != _vb["locked_anchor"]:
                print(f"[ANCHOR-PITCH] {_cid} {_vb['locked_anchor']} -> {_pick['anchor']} (src {np.median(_f0s):.1f} Hz, {_pick['semitones']} st)", flush=True)
            _vb["locked_anchor"] = _pick["anchor"]
            _vb["anchor_voice"] = anchors[_pick["anchor"]]["voice"]
            _vb["anchor_f0_hz"] = anchors[_pick["anchor"]]["f0_hz"]
            _vb["anchor_pitch_semitones"] = _pick["semitones"]
            _vb["anchor_pick_source"] = _pick["source"]
            for it in _members:
                it["locked_anchor"] = _pick["anchor"]
        snapped[:], _dropped_bg = fx353.drop_bg_same_character(snapped)
        for _d in _dropped_bg:
            print(f"[BG-FILTER] post-lock drop {_d}", flush=True)
""", "anchor-pitch"))

    # names
    L.append((
    """            for k, v in saved_glossary.items():
                name_map[k] = v  # dataset glossary wins for cross-episode consistency!
""",
    """            for k, v in saved_glossary.items():
                name_map[k] = v  # dataset glossary wins for cross-episode consistency!
            # v3.5.3: one canonical spelling per name + one fixed TTS respelling, applied to every line.
            v353_names = fx353.build_name_map_v353(
                [it["ref_text"] for it in snapped], [it.get("ko_asr", "") for it in snapped], glossary=saved_glossary)
            for it in snapped:
                it["ref_text"] = fx353.apply_name_map_v353(it["ref_text"], v353_names)
            for _c, _r in v353_names["tts"].items():
                name_map[_c] = _r
            print(f"[NAME-MAP-v353] {json.dumps(v353_names['clusters'], ensure_ascii=False)}", flush=True)
""", "names"))

    # level
    L.append((
    """            if item.get("is_bg_speech", False):
                # Background speech keeps its own original quieter RMS level!
                target_db = max(-28.0, min(-15.0, orig_v_db))
            else:
                if orig_v_db < -40.0:
                    orig_v_db = orig_m_db - 1.5
                target_db = orig_v_db + 1.5 if orig_v_db < -18.0 else orig_v_db
                target_db = max(-19.5, min(-12.5, target_db))
                target_db = min(target_db, orig_m_db + 2.8)
""",
    """            # v3.5.3: no -19.5 dB floor. Each line targets its own source level; the scene-relative
            # balance against the background stem is preserved because the stem is the original one.
            if orig_v_db < -40.0:
                orig_v_db = orig_m_db - 1.5
            target_db = fx353.target_level_v353(orig_v_db, bool(item.get("is_bg_speech", False)))
            target_db = max(-40.0, min(-12.5, target_db))
""", "level"))

    # pitch gate in report rows
    L.append((
    """            gate_gender_match = bool(best["gate_c"] and (best["dub_g"] == item["orig_gender"]))
""",
    """            gate_gender_match = bool(best["gate_c"] and (best["dub_g"] == item["orig_gender"]))
            _pg = fx353.pitch_distance_gate(item.get("orig_f0_hz"), win_feat.get("f0_med") if isinstance(win_feat, dict) else None)
            item["v353_pitch_gate"] = _pg
""", "pitch-gate"))

    L.append((
    """"gate_gender_match": gate_gender_match,""",
    """"gate_gender_match": gate_gender_match,
                "pitch_semitones_dub_vs_src": (item.get("v353_pitch_gate") or {}).get("semitones"),
                "gate_pitch": (item.get("v353_pitch_gate") or {}).get("gate_pitch"),
                "v353_analysis_mode": item.get("v353_analysis_mode"),
""", "pitch-report"))
    patch("layer_dub_pipeline.py", L)

    # ---------------- emotion_and_chunking.py: meaning gate ----------------
    patch("emotion_and_chunking.py", [(
    """        sim = embed_cosine_sim_fn(emb_tok, emb_mod, ref_text, c)
""",
    """        try:
            import multi_character_fixes as _fx
            _ok353, _why353 = _fx.meaning_gate_v353(ref_text, c, src_asr)
            if not _ok353:
                results[i] = (False, 0.0, f"fail:{_why353}", f"Rejected by v3.5.3 fact gate: {_why353}")
                continue
        except ImportError:
            pass
        sim = embed_cosine_sim_fn(emb_tok, emb_mod, ref_text, c)
""", "meaning")])

    # ---------------- emotion_fusion.py ----------------
    F = []
    F.append((
    """    if sv_native and sv.get("cat") is not None:
        cat, conf, owner = canon(sv["cat"]), float(sv.get("conf", 1.0)), "sensevoice"
        if cat in ("unknown", "other"):
            reasons.append("sensevoice_unknown")
            conf = 0.0
""",
    """    if sv_native and sv.get("cat") is not None:
        cat, conf, owner = canon(sv["cat"]), float(sv.get("conf", 1.0)), "sensevoice"
        if cat in ("unknown", "other"):
            # v3.5.3: SenseVoice 'unknown' is treated as neutral (it heard speech but no clear emotion)
            reasons.append("sensevoice_unknown_as_neutral")
            cat, conf = "neutral", 0.0
""", "sv-unknown"))
    F.append((
    """        if dp != "neu" and cp != "neu" and dp != cp:
            new_cat = closest_category(dp, float(dm.get("val_z", 0.0)), float(dm.get("aro_z", 0.0)))
            reasons.append(f"dims_polarity_override:{cat}({cp})->{new_cat}({dp})")
            cat = new_cat
""",
    """        if dp != "neu" and cp != "neu" and dp != cp:
            new_cat = closest_category(dp, float(dm.get("val_z", 0.0)), float(dm.get("aro_z", 0.0)))
            _inten_proxy = 0.5 + (0.7 * float(dm.get("aro_z", 0.0)) + 0.3 * float(dm.get("dom_z", 0.0))) / 4.0
            if dp == "pos" and (cat in ("angry", "fearful", "disgusted") or _inten_proxy >= 0.75):
                # v3.5.3: the dims override may never turn an angry / shouting / high-arousal negative line into happy
                reasons.append(f"dims_polarity_override_blocked:{cat}({cp})->{new_cat}({dp})")
            elif owner == "sensevoice" and conf >= low_conf:
                reasons.append(f"dims_polarity_disagree_logged:{cat}({cp}) vs dims({dp}); confident sensevoice kept")
            else:
                reasons.append(f"dims_polarity_override:{cat}({cp})->{new_cat}({dp})")
                cat = new_cat
""", "polarity-limit"))
    patch("emotion_fusion.py", F)

    # ---------------- compare_timing_report.py: pitch column ----------------
    print("compare columns:", [l.strip() for l in (HERE / "compare_timing_report.py").read_text().splitlines() if "pitch" in l.lower()][:12])
