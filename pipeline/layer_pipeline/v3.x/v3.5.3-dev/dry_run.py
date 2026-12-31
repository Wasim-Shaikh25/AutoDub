#!/usr/bin/env python3
"""v3.5.3-dev CPU dry run of the non-TTS analysis path on the party and dash scenes.

Runs, on CPU only:
  overlap split -> v3.5.2 BG discovery (recorded) -> v3.5.3 BG filter -> speech presence
  -> overlap-aware gender/F0/speaker analysis -> anchor pitch matching -> SenseVoice + fusion
  -> name map -> level prototype on the existing v3.5.2 dub stems -> meaning gate checks.
No TTS, no GPU.
"""
from __future__ import annotations
import json, os, sys, time, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))
# Modules shared byte-for-byte with the v3.5.3 (M) line live in v3.x/_shared/ (see
# pipeline/layer_pipeline/v3.x/_shared/README.md).
sys.path.insert(0, str(ROOT / "_shared"))
OUT = HERE
DEV = "cpu"

import layer_dub_base as v34
import emotion_and_chunking as ec
import multi_character_fixes as fx
from emotion_fusion import fuse_emotion
from emotion_speaker_detectors import load_sensevoice, predict_sensevoice

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

def load(p):
    y, sr = sf.read(str(p), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr

SCENES = {
    "party": {"dlg": ROOT / "bg_search/dialogues_bg_party_32s.json", "voc": ROOT / "out/v352/demucs_party/vocals.wav",
              "dub": ROOT / "out/v352/dubbed_fg_vocals_mc352_party.wav", "bg": ROOT / "out/v352/no_vocals_mc352_party.wav",
              "rep": ROOT / "out/v352/layered_sync_report_mc352_party.json"},
    "dash": {"dlg": ROOT / "bg_search/dialogues_dash_22s.json", "voc": ROOT / "out/v352/demucs_dash/vocals.wav",
             "dub": ROOT / "out/v352/dubbed_fg_vocals_mc352_dash.wav", "bg": ROOT / "out/v352/no_vocals_mc352_dash.wav",
             "rep": ROOT / "out/v352/layered_sync_report_mc352_dash.json"},
}

log("loading models (CPU)")
from faster_whisper import WhisperModel

def main():
    """Runs the analysis. Guarded so importing this module (e.g. from preflight) never executes it."""
    asr = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    ag_proc, ag_mod = v34.load_age_gender_model(DEV)
    spk = ec.load_speaker_embedder_v35(DEV)
    sv = load_sensevoice("cpu")
    log("models loaded")

    def embed(w, sr):
        return v34.extract_speaker_embedding(spk, w, sr, DEV)

    # ---------- anchors: existing pool + new adult female candidates ----------
    import glob
    anchors = {}
    man = json.loads((ROOT / "anchors_v35_cache/anchors_box_manifest.json").read_text())
    for k, info in man.items():
        p = ROOT / "anchors_v35_cache" / info["styles"]["neutral"]
        w, sr = sf.read(str(p), dtype="float32")
        f = v34.analyze_voice_features(v34.to_mono(w), sr)
        anchors[k] = {"gender": info["gender"], "age_band": info["hint_age"], "f0_hz": float(f["f0_med"] or 0), "voice": info["voice"], "new": False}
    cand_dir = OUT / "anchor_candidates"
    for p in sorted(glob.glob(str(cand_dir / "*.wav"))):
        k = Path(p).stem
        if "__" in k:
            continue
        w, sr = sf.read(p, dtype="float32")
        f = v34.analyze_voice_features(v34.to_mono(w), sr)
        ag = v34.predict_age_gender(ag_proc, ag_mod, v34.to_mono(w), sr, DEV)
        anchors[k] = {"gender": "F", "age_band": "adult", "f0_hz": float(f["f0_med"] or 0), "voice": k, "new": True,
                      "w2v_age": ag.get("age_years"), "child_prob": ag.get("child_prob"), "w2v_gender": ag.get("w2v_gender")}
    # existing anchors age check too
    for k in list(man):
        p = ROOT / "anchors_v35_cache" / man[k]["styles"]["neutral"]
        w, sr = sf.read(str(p), dtype="float32")
        ag = v34.predict_age_gender(ag_proc, ag_mod, v34.to_mono(w), sr, DEV)
        anchors[k].update({"w2v_age": ag.get("age_years"), "child_prob": ag.get("child_prob"), "w2v_gender": ag.get("w2v_gender")})
    (OUT / "anchor_pool_v353.json").write_text(json.dumps(anchors, indent=1))
    log("anchors:", {k: v["f0_hz"] for k, v in anchors.items() if v["gender"] == "F"})

    results = {}
    for scene, P in SCENES.items():
        log("=====", scene)
        voc, sr = load(P["voc"])
        raw = json.loads(P["dlg"].read_text())
        rep = json.loads(P["rep"].read_text())
        dialogues = ec.split_and_tag_overlaps(raw, vocals_mono=voc, sr=sr)
        fg_dialogues = [dict(d) for d in dialogues]
        fg_source_by_id = {s["dialogue_id"]: s.get("ko_asr", "") for s in rep["segments"]}
        fg_check = [{**d, "src_asr": d.get("src_asr") or fg_source_by_id.get(d["dialogue_id"], "")} for d in fg_dialogues]
        _fg_kept, fg_nv_decisions, fg_nv_bursts = fx.filter_nonverbal_lines_v353(fg_check, voc, sr)
        _fg_drop = {d["dialogue_id"] for d in fg_nv_decisions if not d["keep"]}
        fg_dialogues = [d for d in fg_dialogues if d["dialogue_id"] not in _fg_drop]

        # ---- BG discovery exactly as v3.5.2 ran it: reuse the recorded discovered lines (same code, same inputs) ----
        recorded = []
        for s in rep["segments"]:
            if s.get("is_bg_speech"):
                recorded.append({"dialogue_id": s["dialogue_id"], "start": s["start"], "end": s["end"], "text": s["ref_text"],
                                 "src_asr": s.get("ko_asr", ""), "is_bg_speech": True})
        for s in rep.get("skipped_cues", []):
            if str(s["dialogue_id"]).startswith("bg_"):
                recorded.append({"dialogue_id": s["dialogue_id"], "start": s["start"], "end": s["end"], "text": s["ref_text"],
                                 "src_asr": "", "is_bg_speech": True, "v352_skipped": s.get("evidence", {}).get("reason")})
        # re-transcribe each candidate to get src text + confidence (v3.5.2 discovery settings: beam 2, no vad)
        for c in recorded:
            # v3.5.3: robust re-transcription (16 kHz mono float32, padded short clips, thresholds off, retry)
            rt = fx.retranscribe_bg_v353(asr, fx.slice_t(voc, sr, c["start"], c["end"]), sr, "ko")
            c["src_asr_v352_report"] = c["src_asr"]
            if rt["text"]:
                c["src_asr"] = rt["text"]
            c["avg_logprob"] = rt["avg_logprob"] if rt["avg_logprob"] is not None else -9.0
            c["no_speech_prob"] = rt["no_speech_prob"] if rt["no_speech_prob"] is not None else 1.0
            c["compression_ratio"] = rt["compression_ratio"]
            c["retranscribe"] = rt
            log("  BG re-ASR", c["dialogue_id"], f"{c['start']:.2f}-{c['end']:.2f}", repr(rt["text"]), "lp", c["avg_logprob"],
                "ns", c["no_speech_prob"], "cr", rt["compression_ratio"], "pass", rt["pass"])
        _fixture = HERE / "recorded_bg_asr_v353.json"
        if _fixture.exists():
            _previous = json.loads(_fixture.read_text()).get("scenes", {}).get(scene, [])
            for c in recorded:
                c["source_asr_alternatives"] = [
                    p["src_asr"] for p in _previous
                    if p["dialogue_id"] == c["dialogue_id"] and abs(float(p["start"]) - float(c["start"])) < 0.02
                    and abs(float(p["end"]) - float(c["end"])) < 0.02]
        kept, decisions = fx.filter_bg_candidates(recorded, fg_dialogues, voc, sr, embed_fn=embed,
                                                  separate_fn=fx.separate_two_speakers, asr_model=asr)
        for d in decisions:
            log("  BG", d["dialogue_id"], "KEEP" if d["keep"] else "DROP", d["reason"], "|", d["src_asr"], "->", d["text"])

        # speech presence for kept BG (v3.5.3 re-check)
        bg_presence = {}
        for c in kept:
            ok, ev = fx.bg_speech_presence_v353(voc, sr, c["start"], c["end"], asr, v34.check_cue_speech_presence)
            bg_presence[c["dialogue_id"]] = {"has_speech": bool(ok), **{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in ev.items()}}
        log("  BG presence:", bg_presence)

        lines = fg_dialogues + [dict(c) for c in kept]
        lines.sort(key=lambda d: d["start"])

        # ---- overlap-aware analysis ----
        plan = fx.plan_clean_windows([{"dialogue_id": d["dialogue_id"], "start": float((d.get("analysis_window") or [d["start"]])[0]),
                                       "end": float((d.get("analysis_window") or [0, d["end"]])[1])} for d in lines])
        rows = []
        for d in lines:
            did = d["dialogue_id"]
            wp = plan[did]
            full = v34.slice_time(voc, sr, wp["span"][0], wp["span"][1])
            mode = wp["mode"]
            seg = full
            if wp["overlapped"]:
                if mode == "clean_portion":
                    seg = np.concatenate([v34.slice_time(voc, sr, a, b) for a, b in wp["clean_parts"]])
                else:
                    sep = fx.separate_two_speakers(voc, sr, wp["span"][0], wp["span"][1])
                    if sep:
                        # choose stream whose clean neighbours... use higher correlation with the line span edges
                        mode = "separated"
                        seg = max(sep, key=lambda s_: float(np.mean(s_ ** 2)))
                    else:
                        mode = "mixed_fallback"
            feat_mixed = v34.analyze_voice_features(full, sr)
            ag_mixed = v34.predict_age_gender(ag_proc, ag_mod, full, sr, DEV)
            feat = v34.analyze_voice_features(seg, sr)
            ag = v34.predict_age_gender(ag_proc, ag_mod, seg, sr, DEV)
            f0 = fx.median_f0(seg, sr)
            f0_mixed = fx.median_f0(full, sr)
            g, gconf, gwhy = fx.gender_from_signals(f0, ag.get("w2v_gender", "U"), float(ag.get("w2v_gender_conf", 0)), feat.get("gender", "U"))
            gm, gmconf, _ = fx.gender_from_signals(f0_mixed, ag_mixed.get("w2v_gender", "U"), float(ag_mixed.get("w2v_gender_conf", 0)), feat_mixed.get("gender", "U"))
            emb = embed(seg, sr)
            # SenseVoice on the analysis audio
            w16 = v34.resample_audio(seg, sr, 16000)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                sf.write(fh.name, w16, 16000)
                svr = predict_sensevoice(sv, fh.name, "ko")
            os.unlink(fh.name)
            rows.append({"dialogue_id": did, "is_bg": bool(d.get("is_bg_speech")), "start": d["start"], "end": d["end"],
                         "ref_text": d.get("text") or d.get("ref_text"), "analysis_mode": mode, "plan": wp,
                         "f0_mixed_window": None if f0_mixed is None else round(f0_mixed, 1),
                         "f0_clean": None if f0 is None else round(f0, 1),
                         "gender_mixed_window": gm, "gender_mixed_conf": gmconf,
                         "gender_clean": g, "gender_conf": round(float(gconf), 3), "gender_why": gwhy,
                         "w2v_clean": {k: ag.get(k) for k in ("w2v_gender", "w2v_gender_conf", "female_prob", "male_prob", "child_prob", "age_years")},
                         "w2v_mixed": {k: ag_mixed.get(k) for k in ("w2v_gender", "w2v_gender_conf", "female_prob", "male_prob")},
                         "emb": emb, "sensevoice": svr})
        # gender gate: low confidence on a mixed window inherits from nearest clean line by embedding
        for r in rows:
            if r["analysis_mode"] in ("mixed_fallback",) and r["gender_conf"] < fx.LOW_GENDER_CONF:
                clean = [o for o in rows if o is not r and o["analysis_mode"] != "mixed_fallback"]
                if clean:
                    b = max(clean, key=lambda o: fx.cosine(o["emb"], r["emb"]) or -1)
                    r["gender_inherited_from"] = b["dialogue_id"]
                    r["gender_clean"] = b["gender_clean"]

        # ---- clustering-free character grouping by embedding + gender (small scenes), then anchor by pitch ----
        chars = []
        for r in rows:
            placed = False
            for c in chars:
                if c["gender"] == r["gender_clean"] and (fx.cosine(c["emb"], r["emb"]) or 0) >= 0.82:
                    c["members"].append(r)
                    placed = True
                    break
            if not placed:
                chars.append({"gender": r["gender_clean"], "emb": r["emb"], "members": [r]})
        for i, c in enumerate(chars):
            f0s = [m["f0_clean"] for m in c["members"] if m["f0_clean"]]
            med = float(np.median(f0s)) if f0s else None
            pick = fx.pick_anchor_by_pitch(anchors, c["gender"] if c["gender"] in ("M", "F") else "F", med, "adult")
            # adult pool excluding teen? age band adult: allow adult only
            c.update({"character_id": f"char_{i+1:02d}_{c['gender']}", "median_f0": med, "pick": pick})
            for m in c["members"]:
                m["character_id"] = c["character_id"]
                m["anchor_v353"] = pick["anchor"]
                m["anchor_f0"] = pick["anchor_f0"]
                m["anchor_semitones"] = None if med is None else round(fx.semitones(pick["anchor_f0"], m["f0_clean"]) if m["f0_clean"] else 0, 2)
                m["line_pitch_gate"] = None if (m["f0_clean"] is None) else ("PASS" if abs(fx.semitones(pick["anchor_f0"], m["f0_clean"])) <= fx.PITCH_FAIL_SEMITONES else "FAIL")
        # never stack BG on same character foreground
        kept_lines, dropped_same = fx.drop_bg_same_character([{**{"dialogue_id": r["dialogue_id"], "start": r["start"], "end": r["end"],
                                                               "is_bg_speech": r["is_bg"], "character_id": r.get("character_id")}} for r in rows])
        log("  same-character BG drops:", dropped_same)

        # ---- emotion fusion with SenseVoice vote, old vs new ----
        seg_by_id = {s["dialogue_id"]: s for s in rep["segments"]}
        for r in rows:
            s = seg_by_id.get(r["dialogue_id"])
            old = (s or {}).get("emotion_fusion") or {}
            votes_old = old.get("raw_votes") or {}
            base = {k: v for k, v in votes_old.items() if v and k != "sensevoice"}
            r["emotion_v352"] = old.get("final_emotion")
            r["emotion_v352_reason"] = old.get("fusion_reason")
            if base:
                new_votes = dict(base)
                new_votes["sensevoice"] = {"cat": r["sensevoice"]["cat"], "conf": r["sensevoice"]["conf"]}
                fused = fuse_emotion(new_votes, lang="ko")
                r["emotion_v353"] = fused["final_emotion"]
                r["emotion_v353_reason"] = fused["fusion_reason"]
                r["emotion_owner"] = fused["category_owner"]
            else:
                r["emotion_v353"] = None
        for r in rows:
            r.pop("emb", None)
        nv_bursts = fx.merge_nonverbal_bursts_v353(
            [b for b in rep.get("nonverbal_bursts_preserved", [])],
            fg_nv_bursts + [d["nonverbal_burst"] for d in decisions if d.get("nonverbal_burst")])
        results[scene] = {"bg_candidates_v352": recorded, "bg_decisions_v353": decisions, "bg_kept": [c["dialogue_id"] for c in kept],
                          "bg_presence": bg_presence, "bg_same_character_drops": dropped_same, "lines": rows,
                          "foreground_nonverbal_decisions": fg_nv_decisions, "nonverbal_bursts_v353": nv_bursts,
                          "characters": [{k: v for k, v in c.items() if k not in ("emb", "members")} | {"lines": [m["dialogue_id"] for m in c["members"]]} for c in chars]}

    # ---------- names ----------
    dash_texts = [d["text"] for d in json.loads(SCENES["dash"]["dlg"].read_text())]
    nm = fx.build_name_map_v353(dash_texts + ["Is she the daughter of Um Hye-rin, the renowned actress?"], [])
    results["name_map"] = nm
    results["name_apply_examples"] = {t: {"display": fx.apply_name_map_v353(t, nm), "tts": fx.apply_name_map_v353(t, nm, for_tts=True)}
                                      for t in ["Is she the daughter of Ume Hye-rin?", "What's the relationship with Ume Hye-rin?",
                                                "Did Ume Hye-rin kill herself?", "Is she the daughter of Um Hye-rin?"]}

    # ---------- meaning gate ----------
    mg = []
    cases = [
        ("Is she the daughter of Ume Hye-rin?", "Is she the daughter of Ume Hye-rin, the renowned actress?", "", []),
        ("What's the relationship with Ume Hye-rin?", "What's the relationship with Ume Hye-rin?", "", ["Који је узрок Ум Хје Ринине смрти?"]),
        ("What's the relationship with Ume Hye-rin?", "What is the cause of Um Hye-rin's death?", "", ["Који је узрок Ум Хје Ринине смрти?"]),
        ("What happened?", "What happened?", "", []),
        ("Champagne for everybody!", "Champagne for everyone!", "", []),
    ]
    for ref, cand, ko, aux in cases:
        ok, why = fx.meaning_gate_v353(ref, cand, ko, aux)
        mg.append({"ref": ref, "cand": cand, "aux_source": aux, "pass": ok, "reason": why})
    results["meaning_gate"] = mg

    # ---------- levels: prototype on existing v3.5.2 dub stems ----------
    levels = {}
    for scene, P in SCENES.items():
        voc, sr = load(P["voc"])
        dub, _ = load(P["dub"])
        bg, _ = load(P["bg"])
        rep = json.loads(P["rep"].read_text())
        L = [{"dialogue_id": s["dialogue_id"], "start": s["ko_active_start"], "end": s["ko_active_end"],
              "src_start": s["ko_active_start"], "src_end": s["ko_active_end"],
              "dub_start": s["placed_start"], "dub_end": s["placed_end"], "is_bg": bool(s.get("is_bg_speech"))} for s in rep["segments"]]
        before = fx.measure_line_levels(L, voc, dub, bg, sr)
        # v3.5.3 keeps only BG lines that survived the filter; dropped BG lines are removed (gain -> silence)
        keep_bg = set(results[scene]["bg_kept"]) - {d["dialogue_id"] for d in results[scene]["bg_same_character_drops"]}
        gains = {}
        for b, l in zip(before, L):
            _nv_drop = {d["dialogue_id"] for d in results[scene]["foreground_nonverbal_decisions"] if not d["keep"]}
            if (l["is_bg"] and l["dialogue_id"] not in keep_bg) or l["dialogue_id"] in _nv_drop:
                gains[l["dialogue_id"]] = -120.0
            else:
                gains[l["dialogue_id"]] = round(b["src_lufs"] - b["dub_lufs"], 2)
        # overlapping placed windows share samples in the mixed dub stem: mark them
        for l in L:
            c, e = l["dub_start"], l["dub_end"]
            l["shares_window_with"] = [o["dialogue_id"] for o in L if o is not l and fx._overlap(c, e, o["dub_start"], o["dub_end"]) > 0.05]
        dub2 = fx.apply_line_gains(dub, sr, L, gains)
        after = fx.measure_line_levels(L, voc, dub2, bg, sr)
        rows = []
        for b, a, l in zip(before, after, L):
            shared = bool(l["shares_window_with"])
            rows.append({"dialogue_id": l["dialogue_id"], "is_bg": l["is_bg"], "src_lufs": b["src_lufs"],
                         "shares_window_with": l["shares_window_with"],
                         "expected_delta_after_db": None if (l["is_bg"] and l["dialogue_id"] not in keep_bg) else round(b["delta_db"] + gains[l["dialogue_id"]], 2),
                         "after_measurable_on_mixed_stem": not shared,
                         "dub_lufs_before": b["dub_lufs"], "delta_before_db": b["delta_db"], "gain_db": gains[l["dialogue_id"]],
                         "dub_lufs_after": None if (l["is_bg"] and l["dialogue_id"] not in keep_bg) else a["dub_lufs"],
                         "delta_after_db": None if (l["is_bg"] and l["dialogue_id"] not in keep_bg) else a["delta_db"],
                         "bg_lufs": b.get("bg_lufs"), "src_minus_bg_db": b.get("src_minus_bg_db"),
                         "dub_minus_bg_before_db": b.get("dub_minus_bg_db"),
                         "dub_minus_bg_after_db": None if (l["is_bg"] and l["dialogue_id"] not in keep_bg) else a.get("dub_minus_bg_db"),
                         "removed_by_bg_filter": bool(l["is_bg"] and l["dialogue_id"] not in keep_bg)})
        sf.write(str(OUT / f"{scene}_dub_fg_v353_levelproto.wav"), dub2, sr, subtype="PCM_16")
        mix = bg + dub2 if bg.ndim == dub2.ndim else bg
        sf.write(str(OUT / f"{scene}_mix_v353_levelproto.wav"), np.clip(mix, -1, 1), sr, subtype="PCM_16")
        levels[scene] = rows
    results["levels"] = levels

    (OUT / "dry_run_v353.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("DONE")


if __name__ == "__main__":
    main()
