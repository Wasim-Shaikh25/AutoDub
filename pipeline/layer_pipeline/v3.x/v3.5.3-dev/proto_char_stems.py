#!/usr/bin/env python3
"""CPU prototype of per-character stem steps 1-2 on the party and dash scenes, plus a dry run of the
stacking logic (steps 3-4) using the existing v3.5.2 dub lines as stand-ins."""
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
OUT = HERE / "char_stems"
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cpu"
import layer_dub_base as v34
import emotion_and_chunking as ec
import multi_character_fixes as fx
import char_stems as cs
from emotion_fusion import fuse_emotion
from emotion_speaker_detectors import load_sensevoice, predict_sensevoice

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

def load(p):
    y, sr = sf.read(str(p), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr


def main():
    """Runs the analysis. Guarded so importing this module (e.g. from preflight) never executes it."""
    log("loading models")
    from faster_whisper import WhisperModel
    asr = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    ag_proc, ag_mod = v34.load_age_gender_model(DEV)
    spk = ec.load_speaker_embedder_v35(DEV)
    sv = load_sensevoice("cpu")
    emo = None
    try:
        emo_proc, emo_mod = ec.load_emo_dim_model(DEV)
        emo = (emo_proc, emo_mod)
    except Exception as e:
        log("dims model unavailable:", e)
    log("models loaded; dims:", emo is not None)

    def embed(w, sr):
        return v34.extract_speaker_embedding(spk, w, sr, DEV)
    def ga(w, sr):
        return v34.predict_age_gender(ag_proc, ag_mod, w, sr, DEV)
    def sv_fn(w, sr):
        w16 = v34.resample_audio(w, sr, 16000) if sr != 16000 else w
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            sf.write(fh.name, w16, 16000)
            p = fh.name
        try:
            r = predict_sensevoice(sv, p, "ko")
        finally:
            os.unlink(p)
        return {"cat": r["cat"], "conf": r["conf"], "raw": r["raw"]}
    def dims_fn(w, sr):
        if emo is None:
            return None
        d = ec.predict_emo_dim(emo[0], emo[1], w, sr, DEV, v34.resample_audio)
        return {k: round(float(d[k]), 3) for k in ("arousal", "dominance", "valence")}
    def asr_fn(w, sr):
        import librosa
        w16 = librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w
        segs, _ = asr.transcribe(w16, language="ko", beam_size=2, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()

    SCENES = {
        "party": {"voc": ROOT / "out/v352/demucs_party/vocals.wav", "bg": ROOT / "out/v352/no_vocals_mc352_party.wav",
                  "rep": ROOT / "out/v352/layered_sync_report_mc352_party.json", "dub": ROOT / "out/v352/dubbed_fg_vocals_mc352_party.wav",
                  "hints": [], "dlg": ROOT / "bg_search/dialogues_bg_party_32s.json"},
        "dash": {"voc": ROOT / "out/v352/demucs_dash/vocals.wav", "bg": ROOT / "out/v352/no_vocals_mc352_dash.wav",
                 "rep": ROOT / "out/v352/layered_sync_report_mc352_dash.json", "dub": ROOT / "out/v352/dubbed_fg_vocals_mc352_dash.wav",
                 "hints": [(9.131, 10.551), (12.523, 12.962)], "dlg": ROOT / "bg_search/dialogues_dash_22s.json"},
    }
    summary = {}
    for scene, P in SCENES.items():
        log("=====", scene)
        voc, sr = load(P["voc"])
        raw = json.loads(P["dlg"].read_text())
        spans = [(float(d["start"]), float(d["end"])) for d in raw]
        res = cs.build_character_stems(voc, sr, embed, ga, overlap_hints=P["hints"], line_spans=spans, log=log)
        res = cs.prune_fragment_stems(res, sr, embed, log=log)
        paths = cs.save_stems(res, sr, OUT, scene)
        # reconstruction check: sum of stems vs vocals
        tot = np.sum([s for s in res["stems"].values()], axis=0)
        err = fx.rms_db(voc - tot) - fx.rms_db(voc)
        analysis = cs.analyse_character_stems(res, sr, ga, sv_fn, dims_fn, asr_fn)
        # fusion per segment
        allrows = [r for ch in analysis.values() for r in ch["segments"] if r.get("wavlm_dims")]
        if allrows:
            A = np.array([r["wavlm_dims"]["arousal"] for r in allrows]); D = np.array([r["wavlm_dims"]["dominance"] for r in allrows]); V = np.array([r["wavlm_dims"]["valence"] for r in allrows])
        for ch in analysis.values():
            for r in ch["segments"]:
                if r.get("wavlm_dims") and len(allrows) >= 3:
                    dm = r["wavlm_dims"]
                    votes = {"sensevoice": r.get("sensevoice"),
                             "dims": {**dm, "aro_z": float((dm["arousal"] - A.mean()) / (A.std() + 1e-6)),
                                      "dom_z": float((dm["dominance"] - D.mean()) / (D.std() + 1e-6)),
                                      "val_z": float((dm["valence"] - V.mean()) / (V.std() + 1e-6))}}
                    f = fuse_emotion(votes, lang="ko")
                    r["fused_emotion"] = f["final_emotion"]; r["fusion_reason"] = f["fusion_reason"]
        for ch, a_ in analysis.items():
            votes = {}
            for r in a_["segments"]:
                if r["gender"] in ("M", "F") and r["f0_hz"]:
                    votes[r["gender"]] = votes.get(r["gender"], 0.0) + (r["end"] - r["start"]) * max(r["gender_conf"], 0.3)
            a_["gender_segment_majority"] = a_["gender"]
            a_["gender"] = max(votes, key=votes.get) if votes else "U"
            a_["gender_votes_s"] = {k: round(v, 2) for k, v in votes.items()}
        # mixed-window comparison for each v3.5.2 line
        rep = json.loads(P["rep"].read_text())
        cmp_rows = []
        for s in rep["segments"]:
            a, b = float(s["ko_active_start"]), float(s["ko_active_end"])
            mixed = fx.slice_t(voc, sr, a, b)
            mg = ga(mixed, sr)
            mf0 = fx.median_f0(mixed, sr)
            # character stem with most energy in this window
            best, be = None, -1
            for ch, stem in res["stems"].items():
                e = float(np.sum(fx.slice_t(stem, sr, a, b) ** 2))
                if e > be:
                    best, be = ch, e
            per_char = {}
            for ch, stem in res["stems"].items():
                seg = fx.slice_t(stem, sr, a, b)
                if fx.rms_db(seg) > fx.rms_db(mixed) - 15 and len(seg) > int(0.15 * sr):
                    g = ga(seg, sr)
                    f0 = fx.median_f0(seg, sr)
                    gg, gc, _ = fx.gender_from_signals(f0, g.get("w2v_gender", "U"), float(g.get("w2v_gender_conf", 0)))
                    per_char[ch] = {"gender": gg, "male_prob": g.get("male_prob"), "female_prob": g.get("female_prob"),
                                    "f0": None if f0 is None else round(f0, 1), "lufs": round(fx.lufs(seg, sr), 1)}
            cmp_rows.append({"line": s["dialogue_id"], "text": s.get("tts_text"), "v352_gender": s["orig_gender"],
                             "mixed_window_f0": None if mf0 is None else round(mf0, 1),
                             "mixed_window_male_prob": mg.get("male_prob"), "mixed_window_female_prob": mg.get("female_prob"),
                             "dominant_char_stem": best, "per_char_stems": per_char})
        summary[scene] = {"stem_paths": paths, "n_characters": len(res["stems"]), "n_window_clusters": res["n_window_clusters"],
                          "fragment_log": res.get("fragment_log"), "merges": res.get("merges"),
                          "overlaps": res["overlaps"], "reconstruction_err_db_rel": round(err, 1),
                          "characters": analysis, "line_compare": cmp_rows,
                          "segments": res["segments"]}
        log(scene, "characters:", len(res["stems"]), "recon err dB rel", round(err, 1))

    # ---------- steps 3-4 dry run: stand-in dub lines from v3.5.2, split onto character dub stems ----------
    stack = {}
    for scene, P in SCENES.items():
        rep = json.loads(P["rep"].read_text())
        dub, sr = load(P["dub"])
        bg, _ = sf.read(str(P["bg"]), dtype="float32")
        if bg.ndim == 1:
            bg = np.stack([bg, bg], 1)
        voc, _ = load(P["voc"])
        res_stems = {ch: load(p)[0] for ch, p in summary[scene]["stem_paths"].items()}
        lines = []
        dropped = []
        for s in rep["segments"]:
            a, b = float(s["placed_start"]), float(s["placed_end"])
            # stand-in: cut the v3.5.2 dub track at the placed window (contains stacked duplicates, acceptable as stand-in)
            w = fx.slice_t(dub, sr, a, b).copy()
            # which character stem dominates the source window
            sa, sb = float(s["ko_active_start"]), float(s["ko_active_end"])
            ch = max(res_stems, key=lambda c: float(np.sum(fx.slice_t(res_stems[c], sr, sa, sb) ** 2)))
            src_lvl = fx.lufs(fx.slice_t(res_stems[ch], sr, sa, sb), sr)
            dub_lvl = fx.lufs(w, sr)
            lines.append({"dialogue_id": s["dialogue_id"], "character": ch, "placed_start": a, "wav": w,
                          "gain_db": round(src_lvl - dub_lvl, 2), "src_stem_lufs": round(src_lvl, 2), "dub_lufs": round(dub_lvl, 2),
                          "is_bg": bool(s.get("is_bg_speech"))})
        dstems = cs.build_character_dub_stems(lines, sr, bg.shape[0])
        fg, mix = cs.stack_final_mix(bg, dstems)
        for ch, st in dstems.items():
            sf.write(str(OUT / f"{scene}_dub_{ch}_standin.wav"), st, sr, subtype="PCM_16")
        sf.write(str(OUT / f"{scene}_final_mix_standin.wav"), np.clip(mix, -1, 1), sr, subtype="PCM_16")
        # additivity check: fg == sum of character dub stems
        chk = float(np.max(np.abs(fg - np.sum(list(dstems.values()), axis=0)))) if dstems else 0.0
        stack[scene] = {"lines": [{k: v for k, v in ln.items() if k != "wav"} | {"placed_start": ln["placed_start"]} for ln in lines],
                        "dub_stems": sorted(dstems), "max_abs_additivity_error": chk}
    summary["stacking_dry_run"] = stack
    (HERE / "char_stems_proto.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("DONE")


if __name__ == "__main__":
    main()
