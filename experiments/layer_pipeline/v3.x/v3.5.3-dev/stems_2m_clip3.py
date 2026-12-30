#!/usr/bin/env python3
"""CPU: build per-character stems for 2m09s and clip3 with the same v3.5.3 stem builder used for party/dash."""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code")); os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
import layer_dub_v34 as v34, v35_emotion_and_chunking as ec, v353_char_stems as cs
spk = ec.load_speaker_embedder_v35("cpu")
def embed(w, sr): return v34.extract_speaker_embedding(spk, w, sr, "cpu")
VOC = {"2m09s": ROOT / "demucs_reuse/htdemucs/new_clip_2m09s/vocals.wav",
       "clip3": ROOT / "demucs_reuse/htdemucs/clip3_44k/vocals.wav"}
REP = {"2m09s": "v352_2m09s", "clip3": "v352_clip3"}
a = json.loads((HERE / "analysis_v353b.json").read_text())
out = HERE / "char_stems"
for sc, p in VOC.items():
    y, sr = sf.read(str(p), dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    spans = [(l["start"], l["end"]) for l in a["scenes"][sc]["lines"]]
    res = cs.build_character_stems(y, sr, embed, lambda w, s: {"w2v_gender": "U"},
                                   line_spans=spans, log=print)
    res = cs.prune_fragment_stems(res, sr, embed, log=print)
    for ch, stem in res["stems"].items():
        sf.write(str(out / f"{sc}_{ch}.wav"), stem, sr, subtype="PCM_16")
    meta = {"segments": {ch: [{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in s.items()
                               if isinstance(v, (str, int, float, bool, np.floating, np.integer)) or v is None} for s in segs]
                         for ch, segs in res["segments"].items()},
            "merges": res.get("merges"), "fragment_log": res.get("fragment_log"),
            "overlaps": [{k: v for k, v in o.items() if k not in ("streams_audio",)} for o in res.get("overlaps", [])]}
    (out / f"{sc}_segments.json").write_text(json.dumps(meta, indent=1, default=str))
    print(sc, "stems", {ch: round(sum(s["end"] - s["start"] for s in segs), 2) for ch, segs in res["segments"].items()})
