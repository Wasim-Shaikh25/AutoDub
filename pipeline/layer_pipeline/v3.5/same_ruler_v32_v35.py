#!/usr/bin/env python3
"""Same-ruler evaluation of v3.2, v3.5_seq (N=1), and v3.5_t4 (N=4) under all 3 scorers."""
import json, os, sys, subprocess, tempfile
from pathlib import Path
import numpy as np

BASE = Path("/workspace/autodub-k2/user_5min/layer_test")
V32_DIR = BASE / "runpod_layer_v32"
V35_DIR = BASE / "runpod_layer_v35"
V4_DIR = BASE / "runpod_layer_v4"
OUT_DIR = V35_DIR / "out" / "same_ruler"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORIG_WAV = BASE / "new_clip_2m09s.wav"
DIALOGUES = json.loads((BASE / "runpod_layer_v3/dialogues_merged.json").read_text())

def adapt_v35_report_for_v4(v35_rep_path: Path, dst_path: Path):
    rep = json.loads(v35_rep_path.read_text())
    segs = []
    for s in rep["segments"]:
        p_dur = round(float(s["placed_end"]) - float(s["placed_start"]), 4)
        trunc_s = float(s.get("trunc_s", 0.0) or 0.0)
        segs.append({
            "dialogue_id": s["dialogue_id"],
            "source_ids": [s["dialogue_id"]],
            "cue_start": float(s["start"]),
            "cue_end": float(s["end"]),
            "snap_start": float(s["snap_start"]),
            "snap_end": float(s["snap_end"]),
            "placed_start": float(s["placed_start"]),
            "placed_end": float(s["placed_end"]),
            "placed_dur": p_dur,
            "raw_dur": round(p_dur + trunc_s, 4),
            "truncated_s": trunc_s,
            "stretch_factor": 1.0,
            "pitch_shift_semitones": 0.0,
            "ref_text": s["ref_text"],
            "tts_text": s["tts_text"],
            "orig_f0_hz": s.get("orig_f0_hz"),
            "orig_gender": s.get("orig_gender", "U"),
            "anchor_used": s.get("locked_anchor", ""),
            "attempts": int(s.get("tts_calls", 1)),
            "rewritten": bool(s.get("rewritten", False)),
        })
    out = dict(rep)
    out["segments"] = segs
    out["uncovered_segments"] = []
    dst_path.write_text(json.dumps(out, indent=2))

# 1) Run compare_layers_v4.py on v3.2, v3.5_seq, v3.5_t4
v4_runs = [
    ("v32", V32_DIR / "out/layered_dub_v32.wav", V32_DIR / "out/dubbed_fg_vocals_v32.wav",
     V32_DIR / "out/no_vocals.wav", V32_DIR / "out/layered_sync_report_v32.json"),
    ("v35_seq", V35_DIR / "out/layered_dub_v35_2m09s_seq.wav", V35_DIR / "out/dubbed_fg_vocals_v35_2m09s_seq.wav",
     V35_DIR / "out/no_vocals_v35_2m09s_seq.wav", None),
    ("v35_t4", V35_DIR / "out/layered_dub_v35_2m09s_t4.wav", V35_DIR / "out/dubbed_fg_vocals_v35_2m09s_t4.wav",
     V35_DIR / "out/no_vocals_v35_2m09s_t4.wav", None),
]

for name, dub_wav, fg_wav, nv_wav, rep_p in v4_runs:
    if rep_p is None:
        src_rep = V35_DIR / f"out/layered_sync_report_v35_2m09s_{'seq' if name=='v35_seq' else 't4'}.json"
        rep_p = OUT_DIR / f"adapted_v4_{name}.json"
        adapt_v35_report_for_v4(src_rep, rep_p)
    od = OUT_DIR / f"v4_{name}"
    od.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(V4_DIR / "compare_layers_v4.py"),
        "--orig-wav", str(ORIG_WAV),
        "--dub-wav", str(dub_wav),
        "--dub-fg-wav", str(fg_wav),
                "--sync-report", str(rep_p),
        "--out-dir", str(od),
    ]
    print(f"=== Running v4 comparator on {name} ===", flush=True)
    subprocess.run(cmd, check=True)

# 2) Run v3.2's compare_metadata.py evaluate_version on v3.2, v3.5_seq, v3.5_t4
sys.path.insert(0, str(V32_DIR))
import compare_metadata as cm32
from faster_whisper import WhisperModel

orig, sr = cm32.load_mono(ORIG_WAV)
nv3, _ = cm32.load_mono(BASE / "runpod_layer_v3/out/no_vocals.wav")
v3_fg, _ = cm32.load_mono(BASE / "runpod_layer_v3/out/dubbed_fg_vocals_v3.wav")
orig_voc = orig[:min(len(orig), len(nv3))] - nv3[:min(len(orig), len(nv3))]
ko_model = WhisperModel("small", device="cpu", compute_type="int8")
all_ko = cm32.discover_all_ko_lines(orig_voc, sr, DIALOGUES, ko_model)

cm32_specs = {
    "v32": (V32_DIR / "out/no_vocals.wav", V32_DIR / "out/layered_dub_v32.wav", V32_DIR / "out/dubbed_fg_vocals_v32.wav",
            V32_DIR / "out/layered_sync_report_v32.json"),
    "v35_seq": (V35_DIR / "out/no_vocals_v35_2m09s_seq.wav", V35_DIR / "out/layered_dub_v35_2m09s_seq.wav", V35_DIR / "out/dubbed_fg_vocals_v35_2m09s_seq.wav",
                OUT_DIR / "adapted_v4_v35_seq.json"),
    "v35_t4": (V35_DIR / "out/no_vocals_v35_2m09s_t4.wav", V35_DIR / "out/layered_dub_v35_2m09s_t4.wav", V35_DIR / "out/dubbed_fg_vocals_v35_2m09s_t4.wav",
               OUT_DIR / "adapted_v4_v35_t4.json"),
}

cm32_summary = {}
for ver, (nv_p, mix_p, fg_p, sr_p) in cm32_specs.items():
    print(f"=== Running v3.2 compare_metadata on {ver} ===", flush=True)
    res = cm32.evaluate_version(
        ver, ORIG_WAV, nv_p, mix_p, fg_p, sr_p, DIALOGUES, all_ko, ko_model, ko_model,
        OUT_DIR / f"cm32_{ver}.csv", OUT_DIR / f"cm32_{ver}.txt", ref_v3_fg=v3_fg
    )
    cm32_summary[ver] = res

(OUT_DIR / "cm32_summary.json").write_text(json.dumps(cm32_summary, indent=2))
print("DONE same_ruler_v32_v35.py")
