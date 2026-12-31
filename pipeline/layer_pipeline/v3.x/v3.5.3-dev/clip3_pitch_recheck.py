#!/usr/bin/env python3
"""CPU: re-measure pitch for clip3 char_01_M vs char_03_M on separated stems (fmin 65, fmax 600) with octave check,
and gather evidence on clip3 stems char_01 vs char_02 (cos 0.872)."""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code")); os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
import layer_dub_base as v34, emotion_and_chunking as ec, multi_character_fixes as fx, voice_fingerprint_gate as vfp
spk = ec.load_speaker_embedder_v35("cpu")
def load(p):
    y, sr = sf.read(str(p), dtype="float32"); return (y.mean(1) if y.ndim > 1 else y), sr
def emb(w, sr): return vfp.unit(v34.extract_speaker_embedding(spk, w, sr, "cpu"))

def pitch_detail(w, sr):
    if len(w) < int(0.1 * sr):
        return None
    y = v34.resample_audio(w, sr, 16000) if sr != 16000 else w
    f0, voiced, prob = librosa.pyin(y, fmin=65.0, fmax=600.0, sr=16000, frame_length=1024, hop_length=160)
    v = f0[voiced & ~np.isnan(f0)]
    if v.size == 0:
        return {"voiced_frames": 0}
    # octave check: compare pyin median with autocorrelation peak estimate (librosa.yin) and look for bimodal octave clusters
    yin = librosa.yin(y, fmin=65.0, fmax=600.0, sr=16000, frame_length=1024, hop_length=160)
    yin = yin[np.isfinite(yin)]
    med = float(np.median(v))
    low = v[v < med / 1.5]; high = v[v >= med / 1.5]
    hist_ratio = float(np.mean(v > 2 * np.percentile(v, 10))) if v.size else None
    return {"voiced_frames": int(v.size), "pyin_median": round(med, 1),
            "pyin_p10": round(float(np.percentile(v, 10)), 1), "pyin_p90": round(float(np.percentile(v, 90)), 1),
            "yin_median": round(float(np.median(yin)), 1) if yin.size else None,
            "octave_note": ("possible octave error" if yin.size and abs(12 * np.log2(float(np.median(yin)) / med)) > 6 else "no octave disagreement")}

a = json.loads((HERE / "analysis_v353b.json").read_text())
meta = json.loads((HERE / "char_stems/clip3_segments.json").read_text())
stems = {ch: load(HERE / "char_stems" / f"clip3_{ch}.wav") for ch in meta["segments"]}
out = {"lines": [], "stems": {}}
for ch, (st, sr) in stems.items():
    parts = [fx.slice_t(st, sr, s["start"], s["end"]) for s in meta["segments"][ch]]
    cat = np.concatenate(parts)
    out["stems"][ch] = {"speech_s": round(sum(s["end"] - s["start"] for s in meta["segments"][ch]), 2),
                        "pitch": pitch_detail(cat, sr), "fp": emb(cat, sr)}
for l in a["scenes"]["clip3"]["lines"]:
    e = {ch: float(np.sum(fx.slice_t(st, sr, l["start"], l["end"]).astype(np.float64) ** 2)) for ch, (st, sr) in stems.items()}
    best = max(e, key=e.get)
    st, sr = stems[best]
    seg = fx.slice_t(st, sr, l["start"], l["end"])
    row = {"line": l["dialogue_id"], "v352_character": l.get("character_v352"), "stem": best,
           "dur": round(l["end"] - l["start"], 2), "pitch": pitch_detail(seg, sr),
           "cos_vs_stems": {ch: vfp.cos(emb(seg, sr), f["fp"]) for ch, f in out["stems"].items()} if len(seg) > int(0.3 * sr) else None,
           "subtitle": l.get("subtitle")}
    out["lines"].append(row)
    print(row["line"], row["v352_character"], "stem", best, row["dur"], row["pitch"], row["cos_vs_stems"], "|", (row["subtitle"] or "")[:40])
for ch, f in out["stems"].items():
    print("stem", ch, f["speech_s"], f["pitch"])
ks = sorted(out["stems"])
for i, x in enumerate(ks):
    for y in ks[i + 1:]:
        print("stem pair", x, y, vfp.cos(out["stems"][x]["fp"], out["stems"][y]["fp"]))
for f in out["stems"].values():
    f.pop("fp")
(HERE / "clip3_pitch_recheck.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
