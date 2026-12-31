#!/usr/bin/env python3
"""CPU re-check of party bg_0004 (15.256-21.064 s): is it a wordless scream or real words?"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))
# Modules shared byte-for-byte with the v3.5.3 (M) line live in v3.x/_shared/ (see
# pipeline/layer_pipeline/v3.x/_shared/README.md).
sys.path.insert(0, str(ROOT / "_shared"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
import layer_dub_base as v34
import multi_character_fixes as fx
from faster_whisper import WhisperModel
from emotion_speaker_detectors import load_sensevoice, predict_sensevoice

def load(p):
    y, sr = sf.read(str(p), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr

A, B = 15.256, 21.064
srcs = {"mixed_vocals": ROOT / "out/v352/demucs_party/vocals.wav"}
for ch in ("char_01", "char_02", "char_03"):
    srcs[f"stem_{ch}"] = HERE / "char_stems" / f"party_{ch}.wav"
small = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
medium = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=8)
sv = load_sensevoice("cpu")

def asr(model, w, sr, lang="ko"):
    w16 = v34.resample_audio(w, sr, 16000)
    segs, info = model.transcribe(w16, language=lang, beam_size=5, vad_filter=False, word_timestamps=True)
    segs = list(segs)
    words = [(x.word.strip(), round(x.start, 2), round(x.end, 2), round(x.probability, 2)) for s in segs for x in (s.words or [])]
    return {"text": " ".join(s.text.strip() for s in segs), "avg_logprob": round(float(np.mean([s.avg_logprob for s in segs])), 3) if segs else None,
            "no_speech_prob": round(float(np.mean([s.no_speech_prob for s in segs])), 3) if segs else None, "words": words}

out = {"window": [A, B], "sources": {}}
for name, p in srcs.items():
    y, sr = load(p)
    w = fx.slice_t(y, sr, A, B)
    rec = {"rms_db": round(fx.rms_db(w), 2)}
    # energy / voicing profile in 0.5 s frames
    hop = int(0.5 * sr)
    prof = []
    for i in range(0, len(w), hop):
        fr = w[i:i + hop]
        if len(fr) < hop // 2:
            break
        f0 = fx.median_f0(fr, sr)
        prof.append({"t": round(A + i / sr, 2), "rms_db": round(fx.rms_db(fr), 1), "f0": None if f0 is None else round(float(f0), 1)})
    rec["profile_0p5s"] = prof
    rec["voiced_frames"] = sum(1 for x in prof if x["f0"])
    rec["frames"] = len(prof)
    w16 = v34.resample_audio(w, sr, 16000)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        sf.write(fh.name, w16, 16000); tp = fh.name
    r = predict_sensevoice(sv, tp, "ko")
    os.unlink(tp)
    rec["sensevoice"] = {"raw": r.get("raw"), "events": r.get("events"), "emotion": r.get("emotion")}
    rec["whisper_small_ko"] = asr(small, w, sr)
    rec["whisper_medium_ko"] = asr(medium, w, sr)
    rec["whisper_small_translate"] = None
    # 2 s subwindows
    subs = []
    t = A
    while t < B - 0.3:
        e = min(B, t + 2.0)
        sw = fx.slice_t(y, sr, t, e)
        subs.append({"start": t, "end": round(e, 3), "small": asr(small, sw, sr)["text"], "medium": asr(medium, sw, sr)["text"]})
        t = e
    rec["subwindows_2s"] = subs
    out["sources"][name] = rec
    print(name, json.dumps({k: v for k, v in rec.items() if k != "profile_0p5s"}, ensure_ascii=False))
    print("   profile", [(x["t"], x["rms_db"], x["f0"]) for x in prof])
(HERE / "bg0004_recheck.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
