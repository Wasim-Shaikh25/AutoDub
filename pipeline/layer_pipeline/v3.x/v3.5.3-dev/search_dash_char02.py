import json, os, sys, pickle
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code")); os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
import layer_dub_base as v34, emotion_and_chunking as ec, multi_character_fixes as fx, voice_fingerprint_gate as vfp
spk = ec.load_speaker_embedder_v35("cpu")
def load(p):
    y, sr = sf.read(str(p), dtype="float32"); return (y.mean(1) if y.ndim > 1 else y), sr
def emb(w, sr): return vfp.unit(v34.extract_speaker_embedding(spk, w, sr, "cpu"))
stem, sr = load(HERE / "char_stems/dash_char_02.wav")
own = emb(fx.slice_t(stem, sr, 9.03, 10.65), sr)
idx = pickle.load(open(HERE / "episode_voice_index_v353.pkl", "rb"))
print("signature", idx["signature"])
srcs = {}
offs = {"party": 84.0, "dash": 128.0, "ep10m": 600.0, "clip3_44k": 487.7, "new_clip_2m09s": 2131.02}
rows = []
for w in idx["index"]:
    path = idx["signature"][w["si"]][0]
    if path not in srcs:
        srcs[path] = load(path)
    y, s = srcs[path]
    seg = fx.slice_t(y, s, w["start"], w["end"])
    c = vfp.cos(vfp.unit(w["emb"]), own)
    c2 = vfp.cos(emb(seg, s), own) if len(seg) > int(0.3 * s) else None
    f0 = fx.median_f0(seg, s)
    name = Path(path).parent.name
    rows.append({"src": name, "start": round(w["start"], 2), "end": round(w["end"], 2), "dur": round(w["end"] - w["start"], 2),
                 "cos_index": c, "cos_recomputed": c2, "f0": None if f0 is None else round(float(f0), 1)})
rows.sort(key=lambda r: -(r["cos_recomputed"] or -1))
for r in rows[:40]:
    print(r)
json.dump(rows, open(HERE / "dash_char02_episode_search.json", "w"), indent=1)
