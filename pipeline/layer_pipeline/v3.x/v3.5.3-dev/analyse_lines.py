#!/usr/bin/env python3
"""CPU: per-line stem/character assignment and per-line emotion votes for party and dash (v3.5.3-dev)."""
import json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))
# Modules shared byte-for-byte with the v3.5.3 (M) line live in v3.x/_shared/ (see
# pipeline/layer_pipeline/v3.x/_shared/README.md).
sys.path.insert(0, str(ROOT / "_shared"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import layer_dub_base as v34
import multi_character_fixes as fx
import line_assignment as la
import emotion_text_override as em
from emotion_speaker_detectors import load_sensevoice, predict_sensevoice

CORRECTED_TEXT = {"dash_0001_s2": "What is the cause of Um Hye-rin's death?",
                  "dash_0001_s1": "Is she the daughter of Um Hye-rin?"}

def load(p):
    y, sr = sf.read(str(p), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr

sv = load_sensevoice("cpu")
dims_model = None
try:
    import emotion_and_chunking as ec
    dims_model = ec.load_emo_dim_model("cpu")
except Exception as e:
    print("dims unavailable", e)

out = {}
for scene in ("party", "dash"):
    meta = json.loads((HERE / "char_stems" / f"{scene}_segments.json").read_text())
    stems = {ch: load(HERE / "char_stems" / f"{scene}_{ch}.wav")[0] for ch in meta["segments"]}
    sr = load(HERE / "char_stems" / f"{scene}_char_01.wav")[1]
    rep = json.loads((ROOT / f"out/v352/layered_sync_report_mc352_{scene}.json").read_text())
    dry = json.loads((HERE / "dry_run_v353.json").read_text())
    lines, seen = [], set()
    for s in rep["segments"]:
        lines.append({"dialogue_id": s["dialogue_id"], "start": float(s["ko_active_start"]), "end": float(s["ko_active_end"]),
                      "text": s.get("tts_text") or ""})
        seen.add(s["dialogue_id"])
    for l in dry[scene]["lines"] + dry[scene]["bg_candidates_v352"]:
        if l["dialogue_id"] not in seen:
            lines.append({"dialogue_id": l["dialogue_id"], "start": float(l["start"]), "end": float(l["end"]),
                          "text": l.get("ref_text") or l.get("text") or ""})
            seen.add(l["dialogue_id"])
    asg = la.assign_lines(lines, stems, sr)
    # Fingerprint identity correction (analysis_v353b): a line whose own-stem embedding barely matches its
    # assigned stem but is far closer to another character's fingerprint moves to that character.
    _b = HERE / "analysis_v353b.json"
    if _b.exists():
        for c in json.loads(_b.read_text()).get("assignment_corrections", []):
            if c["scene"] == scene and c["line"] in asg:
                r_ = asg[c["line"]]
                r_["character_before_fingerprint_check"] = r_["character"]
                r_["character"] = c["to"]
                r_["rule"] = "fingerprint_identity_correction"
                r_["fingerprint_check"] = {k: c[k] for k in ("cos_own", "best_other", "cos_best_other")}
                r_["source_f0_hz"] = la.stem_window_stats({c["to"]: stems[c["to"]]}, sr, r_["start"], r_["end"])[c["to"]]["f0_hz"]
    text = {l["dialogue_id"]: l["text"] for l in lines}
    for lid, r in asg.items():
        ch = r["character"]
        stem = stems[ch]
        svr = em.sensevoice_on_stem(sv, predict_sensevoice, stem, sr, r["start"], r["end"], v34.resample_audio)
        w, _, _ = em.context_window(stem, sr, r["start"], r["end"])
        dims = None
        if dims_model is not None:
            d = ec.predict_emo_dim(dims_model[0], dims_model[1], w, sr, "cpu", v34.resample_audio)
            dims = {k: round(float(d[k]), 3) for k in ("arousal", "dominance", "valence")}
        dec = em.decide(svr, dims, text[lid])
        corrected = CORRECTED_TEXT.get(lid)
        dec = em.apply_text_override(dec, corrected or text[lid], "")
        if corrected:
            dec["ledger_emotion_reason"] += f"; text used: meaning-gate correction '{corrected}'"
        r["text"] = text[lid]
        r["emotion"] = {"ledger_emotion_decision": dec["emotion"], "ledger_emotion_reason": dec["ledger_emotion_reason"],
                        "text_polarity": dec["text_polarity"], "topic": dec["topic_death_violence_accusation"],
                        "dims_polarity": dec["dims_polarity"], "intensity_arousal": dec["intensity"],
                        "sensevoice_raw": svr.get("cat_raw"), "sensevoice_ban_emo_unk": svr.get("cat"),
                        "sensevoice_input": svr["input"], "dims": dims, "text_scene": dec["votes"]["text_scene"],
                        "final": dec["emotion"], "owner": dec["owner"], "reason": dec["reason"]}
        print(f"{scene}/{lid}: {ch} ({r['rule']}) f0={r['source_f0_hz']} | SV raw={svr.get('cat_raw')} forced={svr.get('cat')} "
              f"ctx={svr['input']['context_s']}s dims={dims} text={dec['votes']['text_scene']} -> {dec['emotion']} | {dec['ledger_emotion_reason']}", flush=True)
    chars = {}
    for lid, r in asg.items():
        if r["character"]:
            chars.setdefault(r["character"], []).append(r["source_f0_hz"])
    out[scene] = {"lines": asg, "characters": {ch: {"lines": sorted(l for l, r in asg.items() if r["character"] == ch),
                                                   "median_source_f0_hz": round(float(np.median([f for f in fs if f])), 1) if any(fs) else None}
                                              for ch, fs in chars.items()},
                  "stems": sorted(stems)}
(HERE / "line_assignment_v353.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("DONE")
