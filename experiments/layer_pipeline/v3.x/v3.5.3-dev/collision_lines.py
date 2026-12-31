import json, os, sys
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
a = json.loads((HERE / "analysis_v353b.json").read_text())
VOC = {"2m09s": ROOT / "demucs_reuse/htdemucs/new_clip_2m09s/vocals.wav", "clip3": ROOT / "demucs_reuse/htdemucs/clip3_44k/vocals.wav"}
want = {"2m09s": ["char_01_M", "char_04_F", "char_02_M"],
        "clip3": ["char_01_M", "char_03_M", "char_04_F", "char_07_F", "char_06_M", "char_12_M", "char_02_F"]}
res = {}
for sc, cs in want.items():
    meta = json.loads((HERE / "char_stems" / f"{sc}_segments.json").read_text())
    stems = {ch: load(HERE / "char_stems" / f"{sc}_{ch}.wav") for ch in meta["segments"]}
    mix = load(VOC[sc])
    rows = []
    for l in a["scenes"][sc]["lines"]:
        if l.get("character_v352") not in cs:
            continue
        e = {ch: float(np.sum(fx.slice_t(st, sr, l["start"], l["end"]).astype(np.float64) ** 2)) for ch, (st, sr) in stems.items()}
        best = max(e, key=e.get)
        st, sr = stems[best]
        seg = fx.slice_t(st, sr, l["start"], l["end"])
        mseg = fx.slice_t(mix[0], mix[1], l["start"], l["end"])
        rows.append({"line": l["dialogue_id"], "char": l["character_v352"], "dur": round(l["end"] - l["start"], 2), "stem": best,
                     "stem_emb": emb(seg, sr), "mix_emb": emb(mseg, mix[1]),
                     "f0_stem": fx.median_f0(seg, sr), "f0_mix": fx.median_f0(mseg, mix[1]),
                     "rms_stem": round(fx.rms_db(seg), 1), "rms_mix": round(fx.rms_db(mseg), 1)})
    print("=====", sc)
    for r in rows:
        f = lambda x: None if x is None else round(float(x), 1)
        print(f"  {r['line']:12s} {r['char']:10s} dur {r['dur']:5.2f} stem {r['stem']} f0 stem {f(r['f0_stem'])} mix {f(r['f0_mix'])} rms stem {r['rms_stem']} mix {r['rms_mix']}")
    print("  pairwise stem-line cosine (rows x cols):")
    ids = [r["line"] for r in rows]
    print("        " + " ".join(f"{i[-4:]:>6s}" for i in ids))
    for r in rows:
        print(f"  {r['line'][-4:]:>5s} " + " ".join(f"{vfp.cos(r['stem_emb'], q['stem_emb']):6.3f}" for q in rows))
    print("  pairwise mixed-line cosine:")
    for r in rows:
        print(f"  {r['line'][-4:]:>5s} " + " ".join(f"{vfp.cos(r['mix_emb'], q['mix_emb']):6.3f}" for q in rows))
