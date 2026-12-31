#!/usr/bin/env python3
"""CPU: re-check within-scene fingerprint collisions of 2m09s/clip3 on separated character stems."""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code")); os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
import layer_dub_base as v34, emotion_and_chunking as ec, multi_character_fixes as fx, voice_fingerprint_gate as vfp
spk = ec.load_speaker_embedder_v35("cpu")
def load(p):
    y, sr = sf.read(str(p), dtype="float32"); return (y.mean(1) if y.ndim > 1 else y), sr
def emb(w, sr): return vfp.unit(v34.extract_speaker_embedding(spk, w, sr, "cpu"))
a = json.loads((HERE / "analysis_v353b.json").read_text())
out = {}
for sc in ("2m09s", "clip3"):
    meta = json.loads((HERE / "char_stems" / f"{sc}_segments.json").read_text())
    stems = {}
    for ch in meta["segments"]:
        stems[ch] = load(HERE / "char_stems" / f"{sc}_{ch}.wav")
    fps = {}
    for ch, (st, sr) in stems.items():
        parts = [fx.slice_t(st, sr, s["start"], s["end"]) for s in meta["segments"][ch]]
        cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        f0 = fx.median_f0(cat, sr) if len(cat) else None
        fps[ch] = {"fp": emb(cat, sr) if len(cat) > int(0.3 * sr) else None,
                   "f0": None if f0 is None else round(float(f0), 1),
                   "speech_s": round(sum(s["end"] - s["start"] for s in meta["segments"][ch]), 2)}
    lines = []
    groups = {}
    for l in a["scenes"][sc]["lines"]:
        e = {ch: float(np.sum(fx.slice_t(st, sr, l["start"], l["end"]).astype(np.float64) ** 2)) for ch, (st, sr) in stems.items()}
        tot = sum(e.values()) or 1.0
        best = max(e, key=e.get)
        st, sr = stems[best]
        seg = fx.slice_t(st, sr, l["start"], l["end"])
        le = emb(seg, sr) if len(seg) > int(0.3 * sr) else None
        f0 = fx.median_f0(seg, sr)
        row = {"line": l["dialogue_id"], "start": l["start"], "end": l["end"], "v352_character": l.get("character_v352"),
               "stem": best, "stem_energy_share": round(e[best] / tot, 3),
               "energy_shares": {k: round(v / tot, 3) for k, v in e.items()},
               "line_f0": None if f0 is None else round(float(f0), 1),
               "cos_line_vs_stems": {ch: vfp.cos(le, f["fp"]) for ch, f in fps.items()} if le is not None else None}
        lines.append(row)
        groups.setdefault(l.get("character_v352"), []).append(row)
    # v3.5.2 character -> stem mapping and clean fingerprint = mean of that character's line embeddings on its dominant stem
    v352 = {}
    for c, rows in groups.items():
        votes = {}
        for r in rows:
            votes[r["stem"]] = votes.get(r["stem"], 0) + 1
        embs = []
        for r in rows:
            st, sr = stems[r["stem"]]
            seg = fx.slice_t(st, sr, r["start"], r["end"])
            if len(seg) > int(0.3 * sr):
                embs.append(emb(seg, sr))
        f0s = [r["line_f0"] for r in rows if r["line_f0"]]
        v352[c] = {"stem_votes": votes, "lines": [r["line"] for r in rows],
                   "clean_fp": vfp.unit(np.mean(embs, axis=0)) if embs else None,
                   "median_line_f0": round(float(np.median(f0s)), 1) if f0s else None}
    pairs = []
    cs = sorted(v352)
    for i, x in enumerate(cs):
        for y in cs[i + 1:]:
            pairs.append({"a": x, "b": y, "cos_clean": vfp.cos(v352[x]["clean_fp"], v352[y]["clean_fp"]),
                          "f0_a": v352[x]["median_line_f0"], "f0_b": v352[y]["median_line_f0"],
                          "stems_a": v352[x]["stem_votes"], "stems_b": v352[y]["stem_votes"]})
    stem_pairs = []
    ks = sorted(fps)
    for i, x in enumerate(ks):
        for y in ks[i + 1:]:
            stem_pairs.append({"a": x, "b": y, "cos": vfp.cos(fps[x]["fp"], fps[y]["fp"])})
    out[sc] = {"stems": {ch: {k: v for k, v in f.items() if k != "fp"} for ch, f in fps.items()},
               "stem_pairs": stem_pairs, "lines": lines,
               "v352_characters": {c: {k: v for k, v in d.items() if k != "clean_fp"} for c, d in v352.items()},
               "v352_pairs_clean": pairs}
    print("=====", sc)
    print("stems", out[sc]["stems"])
    print("stem pairs", stem_pairs)
    for r in lines:
        print(" ", r["line"], r["v352_character"], "->", r["stem"], r["stem_energy_share"], "f0", r["line_f0"], r["cos_line_vs_stems"])
    for c, d in out[sc]["v352_characters"].items():
        print("  v352", c, d)
    for p in pairs:
        print("  pair", p)
(HERE / "collision_recheck.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
