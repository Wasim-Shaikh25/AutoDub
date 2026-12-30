#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path
import numpy as np
import soundfile as sf

BASE = Path("/workspace/autodub-k2/user_5min/layer_test")
V35 = BASE / "runpod_layer_v35"
V4 = BASE / "runpod_layer_v4"
POC = V35 / "out" / "poc"
ORIG_WAV = BASE / "new_clip_2m09s.wav"

r1 = json.loads((POC / "layered_sync_report_poc_2m09s_n1.json").read_text(encoding="utf-8"))
r4 = json.loads((POC / "layered_sync_report_poc_2m09s_n4.json").read_text(encoding="utf-8"))
s1 = {s["dialogue_id"]: s for s in r1["segments"]}
s4 = {s["dialogue_id"]: s for s in r4["segments"]}
ids = sorted(s1.keys())

# 1. POC 2 exact match
tm = sum(s1[i]["tts_text"] == s4[i]["tts_text"] for i in ids)
cm = sum(s1[i]["character_id"] == s4[i]["character_id"] and s1[i]["locked_anchor"] == s4[i]["locked_anchor"] for i in ids)
em = sum(s1[i]["target_emo_cat"] == s4[i]["target_emo_cat"] for i in ids)
gm = sum(s1[i]["dub_gender"] == s4[i]["dub_gender"] for i in ids)
ed = max(abs(int(s1[i]["end_delta_ms"]) - int(s4[i]["end_delta_ms"])) for i in ids)
w1, _ = sf.read(str(POC / "dubbed_fg_vocals_poc_2m09s_n1.wav"), dtype="float32")
w4, _ = sf.read(str(POC / "dubbed_fg_vocals_poc_2m09s_n4.wav"), dtype="float32")
n = min(len(w1), len(w4))
w1m = w1[:n].mean(axis=1) if w1.ndim > 1 else w1[:n]
w4m = w4[:n].mean(axis=1) if w4.ndim > 1 else w4[:n]
max_abs = float(np.max(np.abs(w1m - w4m)))
corr = float(np.corrcoef(w1m, w4m)[0, 1])
poc2 = dict(total=len(ids), text_exact=tm, char_voice=cm, emo=em, gender=gm, max_end_diff_ms=ed, audio_corr=round(corr, 6), audio_max_abs=round(max_abs, 6))
(POC / "poc2_determinism_report.json").write_text(json.dumps(poc2, indent=2), encoding="utf-8")
print("=== POC 2: N=1 vs N=4 ===")
print(json.dumps(poc2, indent=2))
for i in ids:
    if s1[i]["tts_text"] != s4[i]["tts_text"] or abs(s1[i]["end_delta_ms"] - s4[i]["end_delta_ms"]) > 5:
        print(f"  DIFF {i}: N1='{s1[i]['tts_text']}' ({s1[i]['end_delta_ms']}ms) vs N4='{s4[i]['tts_text']}' ({s4[i]['end_delta_ms']}ms)")

# 2. Meaning & Name Map check
print("\n=== NAME MAP ===", r4.get("name_pronunciation_map"))
print("=== VALENCE BIAS APPLIED ===", r4.get("valence_bias_applied"))
print("=== KEY LINES (sent_0017, sent_0022, sent_0012, sent_0024) ===")
for i in ["sent_0017", "sent_0022", "sent_0012", "sent_0024"]:
    s = s4[i]
    print(f"  {i}: REF='{s['ref_text']}' | TTS='{s['tts_text']}' | HEARD='{s['heard']}' | end={s['end_delta_ms']:+d}ms | ov={s['word_overlap']} | calls={s['tts_calls']}")

# 3. Failing lines breakdown for POC 4
print("\n=== POC 4 FAILING LINES BREAKDOWN (N=4) ===")
for i in ids:
    s = s4[i]
    fails = []
    if not s["gate_end"]: fails.append(f"TIMING({s['end_delta_ms']:+d}ms)")
    if not s["emo_pass"]: fails.append(f"EMO(dAro={s['arousal_delta']},dVal={s['valence_delta']},cos={s['emo_emb_cos']},cat={s['emo_cat_match']})")
    if s.get("utmos") is not None and s["utmos"] < 3.4: fails.append(f"ROBOTIC(ut={s['utmos']})")
    if fails:
        print(f"  {i} ({s['ko_active_start']:.2f}-{s['ko_active_end']:.2f}s, dur={s['ko_active_end']-s['ko_active_start']:.2f}s): {', '.join(fails)} | calls={s['tts_calls']} | rw={s['rewritten']} | TTS='{s['tts_text']}'")

# 4. Run v4 same-ruler comparator on poc_2m09s_n1 and poc_2m09s_n4
for name in ("poc_2m09s_n1", "poc_2m09s_n4"):
    rep = json.loads((POC / f"layered_sync_report_{name}.json").read_text(encoding="utf-8"))
    segs = []
    for s in rep["segments"]:
        p_dur = round(float(s["placed_end"]) - float(s["placed_start"]), 4)
        trunc_s = float(s.get("trunc_s", 0.0) or 0.0)
        segs.append({
            "dialogue_id": s["dialogue_id"], "source_ids": [s["dialogue_id"]],
            "cue_start": float(s["start"]), "cue_end": float(s["end"]),
            "snap_start": float(s["snap_start"]), "snap_end": float(s["snap_end"]),
            "placed_start": float(s["placed_start"]), "placed_end": float(s["placed_end"]),
            "placed_dur": p_dur, "raw_dur": round(p_dur + trunc_s, 4), "truncated_s": trunc_s,
            "stretch_factor": 1.0, "pitch_shift_semitones": 0.0,
            "ref_text": s["ref_text"], "tts_text": s["tts_text"],
            "orig_f0_hz": s.get("orig_f0_hz"), "orig_gender": s.get("orig_gender", "U"),
            "anchor_used": s.get("locked_anchor", ""), "attempts": int(s.get("tts_calls", 1)),
            "rewritten": bool(s.get("rewritten", False)),
        })
    out_rep = dict(rep, segments=segs, uncovered_segments=[])
    ad_p = POC / f"adapted_v4_{name}.json"
    ad_p.write_text(json.dumps(out_rep, indent=2), encoding="utf-8")
    od = POC / f"v4_{name}"
    od.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, str(V4 / "compare_layers_v4.py"),
        "--orig-wav", str(ORIG_WAV),
        "--dub-wav", str(POC / f"layered_dub_{name}.wav"),
        "--dub-fg-wav", str(POC / f"dubbed_fg_vocals_{name}.wav"),
        "--sync-report", str(ad_p),
        "--out-dir", str(od),
    ], check=True, stdout=subprocess.DEVNULL)
    txt = (od / "comparison_report_v4.txt").read_text(encoding="utf-8")
    print(f"\n=== V4 RULER: {name} ===")
    print("\n".join(txt.splitlines()[:10]))
