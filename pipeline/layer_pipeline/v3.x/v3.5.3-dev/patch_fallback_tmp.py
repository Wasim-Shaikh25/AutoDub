from pathlib import Path
import shutil
H=Path(__file__).resolve().parent
B=H/"backup_pre_fallback"
B.mkdir(exist_ok=True)
for f in ["code/v353_voice_refs.py","code/layer_dub_v35.py","build_voice_refs_v353.py","voice_refs_v353.json"]:
 d=B/f; d.parent.mkdir(parents=True,exist_ok=True)
 if not d.exists(): shutil.copy2(H/f,d)
if not (B/"show_dataset_v353").exists(): shutil.copytree(H/"show_dataset_v353",B/"show_dataset_v353")

p=H/"code/v353_voice_refs.py"
s=p.read_text()
def rep(a,b):
 global s
 if a not in s: raise SystemExit("missing: "+a)
 s=s.replace(a,b,1)

rep("""        if s.get("source") != "single":
            reason = "overlapping_or_separated"
""","""        fp0 = (res.get("fingerprints") or {}).get(ch)
        if s.get("exclude_from_reference"):
            reason = "likely_misassignment_excluded"
        elif s.get("source") != "single":
            reason = "overlapping_or_separated"
""")
rep("""              and float(s.get("w2v_gender_conf") or 0) >= 0.85 and b - a >= 0.5):
            # Avoid cloning another speaker who was grouped into this stem.
            reason = "conflicting_speaker_gender"
""","""              and float(s.get("w2v_gender_conf") or 0) >= 0.85 and b - a >= 0.5):
            # A speaker-fingerprint match takes precedence over a disagreeing gender estimate.
            from v353_voice_fallback import strong_match
            strong, _ = strong_match(fx.slice_t(stem, sr, a, b), sr, ch, res, embed_fn, fp0)
            if not strong:
                reason = "conflicting_speaker_gender"
""")

rep("""def resolve_voice_references(res: dict, analysis: dict, sr: int, dataset_dir: Path, background=None,
                             nonverbal=None, embed_fn=None, scene: str = "", characters=None) -> dict:
    \"\"\"Reuse stored references for matching characters; otherwise create and register cloned references.\"\"\"
""","""def resolve_voice_references(res: dict, analysis: dict, sr: int, dataset_dir: Path, background=None,
                             nonverbal=None, embed_fn=None, scene: str = "", characters=None,
                             episode=None) -> dict:
    \"\"\"Reuse stored references for matching characters; otherwise create and register cloned references.\"\"\"
    from v353_voice_fallback import (FALLBACK_MIN_S, excluded, fallback_reference,
                                     find_misassigned, load_episode, majority_gender)
    if episode is not None:
        episode = load_episode(episode)
""")
rep("""    # Fingerprint from clean single-speaker audio when available.
    clean_fps = {}
    for ch in chars:
        parts = [fx.slice_t(mono(res["stems"][ch]), sr, s["start"], s["end"])
                 for s in res["segments"].get(ch, []) if s.get("source") == "single"]
        cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
""","""    # Flag misassigned segments without changing the caller's analysis.
    analysis = dict(analysis)
    exclusions = {}
    gender_resolved = {}
    for ch in chars:
        info = dict(analysis.get(ch) or {})
        rows = [dict(s) for s in (info.get("segments") or res["segments"].get(ch, []))]
        flags = find_misassigned(rows, info)
        exclusions[ch] = flags
        for row in rows:
            if excluded(row, flags):
                row["exclude_from_reference"] = True
        kept = [row for row in rows if not row.get("exclude_from_reference")]
        gs = {row.get("gender") for row in kept if row.get("gender") in ("M", "F")}
        if len(gs) > 1 and ch in res["stems"]:
            majority = majority_gender(kept, info.get("gender", "U"))
            from v353_voice_fallback import strong_match
            # Resolve disagreement by majority when the dissenting segment matches the speaker.
            fp0 = fps.get(ch)
            if fp0 is None:
                fp0 = None
            reference_parts = [fx.slice_t(mono(res["stems"][ch]), sr, row["start"], row["end"]) for row in kept]
            reference_audio = np.concatenate(reference_parts) if reference_parts else np.zeros(0, np.float32)
            if embed_fn is not None and len(reference_audio) >= int(0.5 * sr):
                own_fp = embed_fn(reference_audio, sr)
                local = {**res, "fingerprints": {**fps, ch: own_fp}}
                for row in kept:
                    if row.get("gender") in ("M", "F") and row.get("gender") != majority:
                        ok, sim = strong_match(fx.slice_t(mono(res["stems"][ch]), sr, row["start"], row["end"]),
                                               sr, ch, local, embed_fn, own_fp)
                        if ok:
                            gender_resolved[ch] = {"gender": majority, "speaker_cos": sim,
                                                   "reason": "gender disagreement; strong WavLM-SV match; majority across segments"}
                            break
        if flags or ch in gender_resolved:
            majority = majority_gender(kept, info.get("gender", "U"))
            info["gender"] = majority
            info["gender_segment_majority"] = majority
        if rows or info:
            info["segments"] = rows
        analysis[ch] = info

    # Clean out excluded audio from the fingerprints used to compare against other characters.
    effective_fps = dict(fps)
    clean_fps = {}
    for ch in chars:
        flags = exclusions[ch]
        parts = [fx.slice_t(mono(res["stems"][ch]), sr, s["start"], s["end"])
                 for s in res["segments"].get(ch, []) if s.get("source") == "single" and not excluded(s, flags)]
        cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
""")
rep("""        elif ch in fps and fps[ch] is not None:
            clean_fps[ch] = unit(fps[ch])
""","""        elif flags and embed_fn is not None:
            allowed = [fx.slice_t(mono(res["stems"][ch]), sr, s["start"], s["end"])
                       for s in res["segments"].get(ch, []) if not excluded(s, flags)]
            cat = np.concatenate(allowed) if allowed else np.zeros(0, np.float32)
            if len(cat) >= int(0.5 * sr):
                clean_fps[ch] = unit(embed_fn(cat, sr))
        elif ch in fps and fps[ch] is not None:
            clean_fps[ch] = unit(fps[ch])
        if flags and ch in clean_fps:
            effective_fps[ch] = clean_fps[ch]
    res = {**res, "fingerprints": effective_fps}

    def contains_excluded(ch, record):
        if record.get("reference_scene") != scene:
            return False
        for seg in record.get("reference_segments", []):
            if seg.get("source_type") == "episode_clean":
                continue
            a = float(seg.get("original_start", seg["start"]))
            b = float(seg.get("original_end", seg["end"]))
            if any(fx._overlap(a, b, f["start"], f["end"]) > 0.05 for f in exclusions.get(ch, [])):
                return True
        return False
""")

rep("""                if not (replacement and replacement["duration_s"] >= REF_MIN_S):
""","""                invalidated = contains_excluded(ch, rec)
                if not invalidated and not (replacement and replacement["duration_s"] >= REF_MIN_S):
""")
rep("""        sel = select_reference(ch, res, analysis, sr, background, nonverbal, embed_fn)
        if not sel["selected"]:
            out[ch] = {**base, "status": "blocked_no_clean_reference", "usable": False, "path": None,
                       "duration_s": 0.0, "f0_hz": None, "selected": [], "rejected": sel["rejected"],
                       "dataset_character": matched[0] if matched else None,
                       "flag": "no clean non-overlapping speech; needs another segment of this character"}
            continue

        w = build_reference_audio(res["stems"][ch], sr, sel["selected"])
""","""        sel = select_reference(ch, res, analysis, sr, background, nonverbal, embed_fn)
        sel["reference_method"] = "clean_scene_speech"
        if sel["duration_s"] < FALLBACK_MIN_S:
            fb = fallback_reference(ch, res, analysis, sr, background, nonverbal, embed_fn,
                                    episode=episode, fp=clean_fps[ch], excluded_segments=exclusions[ch],
                                    rejected=sel["rejected"], scene=scene)
            if fb["selected"] or not sel["selected"]:
                sel = {**fb, "primary_duration_s": sel["duration_s"]}
            else:
                # Preserve previously usable clean speech only as a flagged provisional reference
                # when every fallback is exhausted.
                sel["fallback_attempts"] = fb.get("fallback_attempts", [])
        if not sel["selected"]:
            out[ch] = {**base, "status": "blocked_no_clean_reference", "usable": False, "path": None,
                       "duration_s": 0.0, "f0_hz": None, "selected": [], "rejected": sel["rejected"],
                       "fallback_attempts": sel.get("fallback_attempts", []),
                       "excluded_segments": exclusions[ch],
                       "dataset_character": matched[0] if matched else None,
                       "flag": "no voice reference of at least 3 s after all fallbacks; synthetic fallback disabled"}
            continue

        source_stem = sel.get("fallback_audio", res["stems"][ch])
        source_bg = sel.get("fallback_background", background)
        w = build_reference_audio(source_stem, sr, sel["selected"])
""")
rep("""            if background is not None:
                post.append(music_bleed_check(w[offset:offset + n], fx.slice_t(mono(background), sr, c["start"], c["end"])))
            offset += n
""","""            if source_bg is not None:
                post.append(music_bleed_check(w[offset:offset + n], fx.slice_t(mono(source_bg), sr, c["start"], c["end"])))
            offset += n
""")
rep("""        if rec is not None:
            cid = matched[0]
        else:
""","""        if "fallback_audio" in sel:
            restored = []
            for c in sel["selected"]:
                c = dict(c)
                d = float(c["end"]) - float(c["start"])
                c["start"] = round(float(c.pop("original_start")), 3)
                c.pop("original_end", None)
                c["end"] = round(c["start"] + d, 3)
                restored.append(c)
            sel = {**sel, "selected": restored}

        if rec is not None:
            cid = matched[0]
        else:
""")
rep("""            "reference_scene": scene, "reference_stem": ch, "music_bleed": bleed,
            "denoised": True, "pitch_shift": False,
""","""            "reference_scene": scene, "reference_stem": ch, "music_bleed": bleed,
            "reference_method": sel.get("reference_method", "clean_scene_speech"),
            "reference_fallbacks": sel.get("fallback_attempts", []),
            "reference_exclusions": exclusions[ch],
            "gender_resolution": gender_resolved.get(ch),
            "denoised": True, "pitch_shift": False,
""")
rep("""                   "selected": sel["selected"], "rejected": sel["rejected"], "source_scene": scene,
                   "music_bleed": bleed,
""","""                   "selected": sel["selected"], "rejected": sel["rejected"], "source_scene": scene,
                   "music_bleed": bleed, "reference_method": entry["reference_method"],
                   "fallback_attempts": entry["reference_fallbacks"],
                   "excluded_segments": exclusions[ch], "gender_resolution": gender_resolved.get(ch),
""")
rep("""                               "source_scene": rec.get("reference_scene"),
                               "music_bleed": rec.get("music_bleed"),
""","""                               "source_scene": rec.get("reference_scene"),
                               "music_bleed": rec.get("music_bleed"),
                               "reference_method": rec.get("reference_method", "clean_scene_speech"),
                               "stored_gender": rec.get("gender"),
                               "fallback_attempts": rec.get("reference_fallbacks", []),
                               "excluded_segments": exclusions[ch],
                               "gender_resolution": rec.get("gender_resolution"),
""")
s=s.replace("    # Fingerprint from clean single-speaker audio when available.\n    # Flag", "    # Flag")
s=s.replace("            reference_audio = np.concatenate(reference_parts) if reference_parts else np.zeros(0, np.float32)","            reference_audio = np.concatenate(reference_parts) if reference_parts else np.zeros(0, np.float32)")
s=s.replace("""            from v353_voice_fallback import strong_match
            # Resolve disagreement by majority when the dissenting segment matches the speaker.
            fp0 = fps.get(ch)
            if fp0 is None:
                fp0 = None
""","""            from v353_voice_fallback import strong_match
            # Resolve disagreement by majority when the dissenting segment matches the speaker.
""")
p.write_text(s)

p=H/"code/layer_dub_v35.py"
s=p.read_text()
rep("""            v353_voice_refs = vr353.resolve_voice_references(
                v353_char, _vr_analysis, orig_sr, show_ds.ds_dir,
                background=v34.to_mono(no_vocals), nonverbal=nonverbal_bursts,
                embed_fn=_vr_embed, scene=prefix, characters=_needed)""",
"""            from v353_voice_fallback import load_episode
            if getattr(args, "episode_vocals", None):
                if not getattr(args, "episode_background", None):
                    raise RuntimeError("--episode-vocals requires the aligned --episode-background for the bleed check.")
                _episode = load_episode([{"name": "episode", "vocals": args.episode_vocals,
                                          "background": args.episode_background}])
            else:
                # Without a separate full-episode file, search the vocal track processed by this run.
                _episode = load_episode([{"name": "pipeline_vocals", "vocals": vocals_mono,
                                          "background": v34.to_mono(no_vocals), "sr": orig_sr}])
            v353_voice_refs = vr353.resolve_voice_references(
                v353_char, _vr_analysis, orig_sr, show_ds.ds_dir,
                background=v34.to_mono(no_vocals), nonverbal=nonverbal_bursts,
                embed_fn=_vr_embed, scene=prefix, characters=_needed, episode=_episode)""")
rep("""    ap.add_argument("--show-dataset", default=None, help="Per-show persistent dataset directory")""",
"""    ap.add_argument("--show-dataset", default=None, help="Per-show persistent dataset directory")
    ap.add_argument("--episode-vocals", default=None, help="Full-episode separated vocal WAV for voice-reference fallback")
    ap.add_argument("--episode-background", default=None, help="Aligned full-episode background WAV")""")
p.write_text(s)
print("patched")
