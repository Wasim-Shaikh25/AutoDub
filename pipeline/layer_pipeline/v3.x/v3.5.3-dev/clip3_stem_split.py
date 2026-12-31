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
meta = json.loads((HERE / "char_stems/clip3_segments.json").read_text())
segs = {}
for ch in ("char_01", "char_02"):
    st, sr = load(HERE / "char_stems" / f"clip3_{ch}.wav")
    rows = []
    for s in meta["segments"][ch]:
        w = fx.slice_t(st, sr, s["start"], s["end"])
        if len(w) < int(0.6 * sr) or fx.rms_db(w) < -45:
            continue
        f0 = fx.median_f0(w, sr)
        rows.append({"stem": ch, "start": round(s["start"], 2), "end": round(s["end"], 2), "dur": round(s["end"] - s["start"], 2),
                     "f0": None if f0 is None else round(float(f0), 1), "emb": emb(w, sr)})
    segs[ch] = rows
    f0s = [r["f0"] for r in rows if r["f0"]]
    print(ch, "segments>=0.6s", len(rows), "median seg f0", None if not f0s else round(float(np.median(f0s)), 1),
          "f0 list", sorted(f0s))
A, B = segs["char_01"], segs["char_02"]
cross = [vfp.cos(a["emb"], b["emb"]) for a in A for b in B]
within_a = [vfp.cos(A[i]["emb"], A[j]["emb"]) for i in range(len(A)) for j in range(i + 1, len(A))]
within_b = [vfp.cos(B[i]["emb"], B[j]["emb"]) for i in range(len(B)) for j in range(i + 1, len(B))]
f = lambda v: None if not v else (round(float(np.median(v)), 3), round(float(np.min(v)), 3), round(float(np.max(v)), 3), len(v))
print("cross char_01 x char_02 segment cos (median,min,max,n)", f(cross))
print("within char_01", f(within_a))
print("within char_02", f(within_b))
print("cross >= 0.82:", sum(1 for c in cross if c >= 0.82), "of", len(cross))
# overlap in time between the two stems' segments (same time = separated co-speakers => cannot be same speaker)
ov = 0.0
for a in meta["segments"]["char_01"]:
    for b in meta["segments"]["char_02"]:
        ov += max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
print("time overlap char_01 & char_02 segments (s)", round(ov, 2))
json.dump({"cross": f(cross), "within_01": f(within_a), "within_02": f(within_b), "overlap_s": round(ov, 2),
           "segments": {k: [{kk: vv for kk, vv in r.items() if kk != "emb"} for r in v] for k, v in segs.items()}},
          open(HERE / "clip3_stem_split.json", "w"), indent=1)
