#!/usr/bin/env python3
"""AutoDub v3.5.2 detector POC: WavLM-Large dims (primary, language-agnostic), SenseVoice, emotion2vec+, fusion,
and speaker embeddings WavLM-Large vs microsoft/wavlm-base-plus-sv."""
import gc, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import soundfile as sf

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("MODELSCOPE_CACHE", "/workspace/ms_cache")
W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "detectors_v352"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(W))
from emotion_speaker_detectors import (load_wavlm_large_dim, predict_wavlm_large_dim, load_sensevoice, predict_sensevoice,
                            load_emotion2vec, predict_emotion2vec, load_speaker, embed_speaker)
from emotion_fusion import fuse_emotion, canon, polarity_of, dims_polarity

def load_mono_16k(p):
    x, sr = sf.read(str(p), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(16000, sr)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x

DS = {
    "2m09s": dict(rep=W / "out/layered_sync_report_v351_2m09s_n4.json",
                  voc=W / "demucs_reuse/htdemucs/new_clip_2m09s/vocals.wav",
                  fg=W / "out/dubbed_fg_vocals_v351_2m09s_n4.wav"),
    "clip3": dict(rep=W / "out/layered_sync_report_v351_clip3_n4.json",
                  voc=W / "demucs_reuse/htdemocs/clip3_44k/vocals.wav".replace("htdemocs", "htdemucs"),
                  fg=W / "out/dubbed_fg_vocals_v351_clip3_n4.wav"),
    "ep10m": dict(rep=W / "out/layered_sync_report_v35_ep10m_t4.json",
                  voc=W / "demucs_reuse/htdemucs/ep10m/vocals.wav",
                  fg=W / "out/dubbed_fg_vocals_v35_ep10m_t4.wav"),
}

def cut(y, a, b, sr=16000):
    s = y[max(0, int(a * sr)):min(len(y), int(b * sr))]
    if len(s) < 1600:
        s = np.pad(s, (0, 1600 - len(s)))
    return s

data = {}
for name, d in DS.items():
    rep = json.loads(d["rep"].read_text())
    voc = load_mono_16k(d["voc"])
    fg = load_mono_16k(d["fg"]) if d["fg"].exists() else None
    rows = []
    cdir = OUT / f"clips_{name}"; cdir.mkdir(exist_ok=True)
    for s in rep["segments"]:
        did = s["dialogue_id"]
        k = cut(voc, float(s["ko_active_start"]), float(s["ko_active_end"]))
        kp = cdir / f"{did}_ko.wav"; sf.write(str(kp), k, 16000)
        row = {"id": did, "ko": k, "ko_wav": str(kp), "seg": s}
        if fg is not None and name != "ep10m":
            e = cut(fg, float(s["placed_start"]), float(s["placed_end"]))
            ep = cdir / f"{did}_en.wav"; sf.write(str(ep), e, 16000)
            row["en"] = e; row["en_wav"] = str(ep)
        rows.append(row)
    data[name] = rows
    print(f"[DATA] {name}: {len(rows)} lines", flush=True)

results = {"emotion": {}, "speaker": {}, "models": {}}

# ---------------- emotion detectors ----------------
votes = {n: {r["id"]: {"ko": {}, "en": {}} for r in rows} for n, rows in data.items()}
try:
    t0 = time.time(); dim = load_wavlm_large_dim("cuda")
    results["models"]["wavlm-large-dim"] = {"load_s": round(time.time() - t0, 1)}
    for n, rows in data.items():
        for r in rows:
            for side in ("ko", "en"):
                if side in r:
                    votes[n][r["id"]][side]["dims_raw"] = predict_wavlm_large_dim(dim, r[side])
    del dim; gc.collect()
    import torch; torch.cuda.empty_cache()
except Exception:
    results["models"]["wavlm-large-dim"] = {"error": traceback.format_exc()}
    print(traceback.format_exc(), flush=True)

try:
    t0 = time.time(); sv = load_sensevoice("cuda")
    results["models"]["sensevoice"] = {"load_s": round(time.time() - t0, 1)}
    for n, rows in data.items():
        for r in rows:
            votes[n][r["id"]]["ko"]["sensevoice"] = predict_sensevoice(sv, r["ko_wav"], "ko")
            if "en_wav" in r:
                votes[n][r["id"]]["en"]["sensevoice"] = predict_sensevoice(sv, r["en_wav"], "en")
    del sv; gc.collect()
except Exception:
    results["models"]["sensevoice"] = {"error": traceback.format_exc()}
    print(traceback.format_exc(), flush=True)

try:
    t0 = time.time(); e2 = load_emotion2vec()
    results["models"]["emotion2vec"] = {"load_s": round(time.time() - t0, 1)}
    for n, rows in data.items():
        for r in rows:
            votes[n][r["id"]]["ko"]["emotion2vec"] = predict_emotion2vec(e2, r["ko_wav"])
            if "en_wav" in r:
                votes[n][r["id"]]["en"]["emotion2vec"] = predict_emotion2vec(e2, r["en_wav"])
    del e2; gc.collect()
except Exception:
    results["models"]["emotion2vec"] = {"error": traceback.format_exc()}
    print(traceback.format_exc(), flush=True)

def z(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean()) / (a.std() + 1e-6)

def pol3(p):
    return p

for n, rows in data.items():
    if n == "ep10m":
        continue
    ids = [r["id"] for r in rows if "en" in r]
    V = votes[n]
    # per-show (per-clip) z-score calibration per language side, per dimension
    Z = {}
    for side in ("ko", "en"):
        for dkey in ("arousal", "valence", "dominance"):
            vals = [V[i][side].get("dims_raw", {}).get(dkey, 0.5) for i in ids]
            Z[(side, dkey)] = dict(zip(ids, z(vals)))
    per_line = []
    cnt = {k: 0 for k in ["current_cat_exact", "current_emo_pass", "sv_exact", "sv_pol", "e2v_exact", "e2v_pol",
                          "dim_pol_exact", "dim_intensity_pass", "fused_exact", "fused_pol", "fused_intensity_pass",
                          "single_sv_exact", "single_sv_pol"]}
    for r in rows:
        i = r["id"]
        if i not in ids:
            continue
        s = r["seg"]
        cnt["current_cat_exact"] += int(bool(s.get("emo_cat_match", False)))
        cnt["current_emo_pass"] += int(bool(s.get("emo_pass", False)))
        side_votes = {}
        for side in ("ko", "en"):
            dm = V[i][side].get("dims_raw")
            dv = None
            if dm:
                dv = {"arousal": round(dm["arousal"], 3), "valence": round(dm["valence"], 3), "dominance": round(dm["dominance"], 3),
                      "aro_z": round(float(Z[(side, "arousal")][i]), 3), "val_z": round(float(Z[(side, "valence")][i]), 3),
                      "dom_z": round(float(Z[(side, "dominance")][i]), 3)}
            sv_v = V[i][side].get("sensevoice")
            e2_v = V[i][side].get("emotion2vec")
            lang = "ko" if side == "ko" else "en"
            fv = {"sensevoice": ({"cat": sv_v["cat"], "conf": sv_v["conf"]} if sv_v else None),
                  "emotion2vec": ({"cat": e2_v["cat"], "conf": e2_v["conf"], "top2": e2_v["top2"]} if e2_v else None),
                  "dims": dv,
                  "scene_text": ({"cat": s.get("target_emo_cat")} if side == "ko" else None),
                  "legacy": {"cat": s.get("ko_ser_emo") if side == "ko" else s.get("dub_ser_emo")}}
            fused = fuse_emotion(fv, lang=lang)
            side_votes[side] = {"votes": fv, "fused": fused}
        ko, en = side_votes["ko"], side_votes["en"]
        svk = canon((ko["votes"]["sensevoice"] or {}).get("cat")); sve = canon((en["votes"]["sensevoice"] or {}).get("cat"))
        e2k = canon((ko["votes"]["emotion2vec"] or {}).get("cat")); e2e = canon((en["votes"]["emotion2vec"] or {}).get("cat"))
        fk, fe = ko["fused"]["final_emotion"], en["fused"]["final_emotion"]
        cnt["sv_exact"] += int(svk == sve); cnt["sv_pol"] += int(polarity_of(svk) == polarity_of(sve))
        cnt["single_sv_exact"] += int(svk == sve); cnt["single_sv_pol"] += int(polarity_of(svk) == polarity_of(sve))
        cnt["e2v_exact"] += int(e2k == e2e); cnt["e2v_pol"] += int(polarity_of(e2k) == polarity_of(e2e))
        dk, de = ko["votes"]["dims"], en["votes"]["dims"]
        if dk and de:
            dpk = dims_polarity(dk["val_z"]); dpe = dims_polarity(de["val_z"])
            cnt["dim_pol_exact"] += int(dpk == dpe)
            inten_ok = abs(dk["aro_z"] - de["aro_z"]) <= 0.85 or abs(dk["arousal"] - de["arousal"]) <= 0.20
            cnt["dim_intensity_pass"] += int(inten_ok)
            cnt["fused_intensity_pass"] += int(inten_ok)
        cnt["fused_exact"] += int(fk == fe); cnt["fused_pol"] += int(polarity_of(fk) == polarity_of(fe))
        per_line.append({"id": i, "current": {"ko": s.get("ko_ser_emo"), "en": s.get("dub_ser_emo"), "emo_pass": s.get("emo_pass")},
                         "sensevoice": {"ko": svk, "en": sve}, "emotion2vec": {"ko": e2k, "en": e2e},
                         "dims": {"ko": dk, "en": de},
                         "fused_ko": {k: ko["fused"][k] for k in ("final_emotion", "final_intensity", "fusion_reason", "category_owner")},
                         "fused_en": {"final_emotion": fe, "reason": en["fused"]["fusion_reason"]},
                         "scene_text": s.get("target_emo_cat")})
    results["emotion"][n] = {"n": len(ids), **cnt, "lines": per_line}
    print(f"[EMO {n}]", json.dumps({k: v for k, v in results["emotion"][n].items() if k != "lines"}), flush=True)

(OUT / "detectors_v352_partial.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")

# ---------------- speaker embeddings ----------------
def agglomerative(E, genders, thr):
    n = len(E)
    clusters = [[i] for i in range(n)]
    def cent(c):
        v = E[c].mean(0); return v / (np.linalg.norm(v) + 1e-9)
    while len(clusters) > 1:
        best, bp = -1e9, None
        cents = [cent(c) for c in clusters]
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                ga = {genders[i] for i in clusters[a]}; gb = {genders[i] for i in clusters[b]}
                if len(ga) == 1 and len(gb) == 1 and ga != gb:
                    continue
                c = float(np.dot(cents[a], cents[b]))
                if c >= thr and c > best:
                    best, bp = c, (a, b)
        if bp is None:
            break
        a, b = bp
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)
    lab = np.zeros(n, dtype=int)
    for ci, c in enumerate(clusters):
        for i in c:
            lab[i] = ci
    return lab

def ari(a, b):
    from itertools import combinations
    a = np.asarray(a); b = np.asarray(b)
    n = len(a)
    if n < 2:
        return 1.0
    # contingency
    from collections import Counter
    cont = Counter(zip(a.tolist(), b.tolist()))
    ra = Counter(a.tolist()); rb = Counter(b.tolist())
    c2 = lambda x: x * (x - 1) / 2
    sij = sum(c2(v) for v in cont.values())
    sa = sum(c2(v) for v in ra.values()); sb = sum(c2(v) for v in rb.values())
    tot = c2(n)
    exp = sa * sb / tot if tot else 0
    mx = 0.5 * (sa + sb)
    return float((sij - exp) / (mx - exp)) if mx != exp else 1.0

emb_store = {}
for kind in ("wavlm-base-plus-sv", "wavlm-large"):
    try:
        t0 = time.time()
        b = load_speaker(kind, "cuda")
        results["models"][kind] = {"load_s": round(time.time() - t0, 1)}
        for n, rows in data.items():
            for r in rows:
                e = embed_speaker(b, r["ko"])
                for k, v in e.items():
                    emb_store.setdefault((n, kind if kind != "wavlm-large" else f"wavlm-large:{k}"), []).append(v)
        del b; gc.collect()
    except Exception:
        results["models"][kind] = {"error": traceback.format_exc()}
        print(traceback.format_exc(), flush=True)

for n, rows in data.items():
    ref_lab = [r["seg"]["character_id"] for r in rows]
    secs = [r["seg"].get("section_id", 0) for r in rows]
    genders = [r["seg"].get("orig_gender", "U") for r in rows]
    res_n = {"n_lines": len(rows), "pipeline_characters": len(set(ref_lab)),
             "pipeline_singletons": sum(1 for c in set(ref_lab) if ref_lab.count(c) == 1), "models": {}}
    keys = [k for (nn_, k) in emb_store if nn_ == n]
    for k in sorted(set(keys)):
        E = np.stack(emb_store[(n, k)])
        # cosine stats
        S = E @ E.T
        same, diff = [], []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                (same if ref_lab[i] == ref_lab[j] else diff).append(S[i, j])
        sweep = []
        for thr in np.round(np.arange(0.30, 0.991, 0.02), 3):
            lab = agglomerative(E, genders, float(thr))
            sweep.append({"thr": float(thr), "clusters": int(len(set(lab.tolist()))), "ari_vs_pipeline": round(ari(ref_lab, lab), 3),
                          "singletons": int(sum(1 for c in set(lab.tolist()) if list(lab).count(c) == 1))})
        best = max(sweep, key=lambda x: x["ari_vs_pipeline"])
        # separation: same-character mean cos minus different-character mean cos, and EER-like threshold
        res_n["models"][k] = {
            "same_char_cos_mean": round(float(np.mean(same)), 3) if same else None,
            "diff_char_cos_mean": round(float(np.mean(diff)), 3) if diff else None,
            "separation": round(float(np.mean(same) - np.mean(diff)), 3) if same and diff else None,
            "best_threshold": best["thr"], "best_ari_vs_pipeline": best["ari_vs_pipeline"],
            "clusters_at_best": best["clusters"], "singletons_at_best": best["singletons"],
            "sweep": sweep,
        }
        print(f"[SPK {n}] {k}: sep={res_n['models'][k]['separation']} best_thr={best['thr']} ARI={best['ari_vs_pipeline']} clusters={best['clusters']} (pipeline chars={res_n['pipeline_characters']})", flush=True)
    results["speaker"][n] = res_n

(OUT / "detectors_v352_summary.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
np.savez(OUT / "speaker_embeddings.npz", **{f"{n}|{k}": np.stack(v) for (n, k), v in emb_store.items()})
print("[DETECTORS DONE]", flush=True)
