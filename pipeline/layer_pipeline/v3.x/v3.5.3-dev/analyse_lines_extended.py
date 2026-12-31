#!/usr/bin/env python3
"""CPU: non-verbal gate, fingerprint checks, per-line voice branch and emotion votes for
party, dash, 2m09s and clip3 (v3.5.3-dev)."""
import json, os, sys, tempfile, argparse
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
import emotion_and_chunking as ec
import multi_character_fixes as fx
import nonverbal_gate as nvg
import voice_fingerprint_gate as vfp
import emotion_text_override as em
from emotion_speaker_detectors import load_sensevoice, predict_sensevoice

ap = argparse.ArgumentParser()
ap.add_argument("--nonverbal-policy", choices=nvg.POLICIES, default=nvg.DEFAULT_POLICY)
args = ap.parse_args()

def load(p):
    y, sr = sf.read(str(p), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr

spk = ec.load_speaker_embedder_v35("cpu")
def emb(w, sr):
    return vfp.unit(v34.extract_speaker_embedding(spk, w, sr, "cpu"))
sv = load_sensevoice("cpu")
def svp(w, sr):
    w16 = v34.resample_audio(w, sr, 16000) if sr != 16000 else w
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        sf.write(fh.name, w16, 16000); p = fh.name
    try:
        return predict_sensevoice(sv, p, "ko")
    finally:
        os.unlink(p)

VOC = {"party": ROOT / "out/v352/demucs_party/vocals.wav", "dash": ROOT / "out/v352/demucs_dash/vocals.wav",
       "2m09s": ROOT / "demucs_reuse/htdemucs/new_clip_2m09s/vocals.wav",
       "clip3": ROOT / "demucs_reuse/htdemucs/clip3_44k/vocals.wav"}
REP = {"party": "mc352_party", "dash": "mc352_dash", "2m09s": "v352_2m09s", "clip3": "v352_clip3"}
dry = json.loads((HERE / "dry_run_v353.json").read_text())
la = json.loads((HERE / "line_assignment_v353.json").read_text())
vr = json.loads((HERE / "voice_refs_v353.json").read_text())
reg = json.loads((HERE / "show_dataset_v353/character_registry.json").read_text())

# ---------------- lines ----------------
scenes = {}
for sc in VOC:
    voc, sr = load(VOC[sc])
    led = json.loads((ROOT / f"out/v352/ledger_{REP[sc]}.json").read_text())["lines"]
    rep = json.loads((ROOT / f"out/v352/layered_sync_report_{REP[sc]}.json").read_text())
    lines = []
    for s in rep["segments"]:
        lines.append({"dialogue_id": s["dialogue_id"], "start": float(s["start"]), "end": float(s["end"]),
                      "subtitle": s.get("ref_text") or "", "tts_text": s.get("tts_text") or "",
                      "bg": bool(s.get("is_bg_speech")), "character_v352": s.get("character_id"),
                      "anchor_v352": s.get("locked_anchor"), "in_v352_output": True})
    ids = {l["dialogue_id"] for l in lines}
    for s in rep.get("skipped_cues", []):
        if s.get("dialogue_id") not in ids:
            lines.append({"dialogue_id": s["dialogue_id"], "start": float(s["start"]), "end": float(s["end"]),
                          "subtitle": s.get("ref_text") or "", "bg": True, "in_v352_output": False})
            ids.add(s["dialogue_id"])
    if sc in dry:
        for c in dry[sc]["bg_candidates_v352"]:
            if c["dialogue_id"] not in ids:
                lines.append({"dialogue_id": c["dialogue_id"], "start": float(c["start"]), "end": float(c["end"]),
                              "subtitle": c.get("text") or "", "bg": True, "in_v352_output": False})
                ids.add(c["dialogue_id"])
    prior = {}
    if sc in dry:
        for d in dry[sc]["bg_decisions_v353"] + dry[sc]["foreground_nonverbal_decisions"]:
            if d.get("nonverbal") or str(d.get("reason", "")).startswith("nonverbal"):
                prior[d["dialogue_id"]] = d.get("reason", "")
        for l in dry[sc]["lines"]:
            for x in lines:
                if x["dialogue_id"] == l["dialogue_id"] and l.get("src_asr"):
                    x["src_asr_dry"] = l["src_asr"]
    bgc = {c["dialogue_id"]: c for c in dry.get(sc, {}).get("bg_candidates_v352", [])}
    for x in lines:
        ko = ((led.get(x["dialogue_id"], {}).get("steps", {}).get("step_2_source_asr", {}) or {}).get("data", {}) or {}).get("ko_asr")
        x["src_asr"] = (ko or "").strip() or (bgc.get(x["dialogue_id"], {}).get("src_asr") or "").strip()
        w = fx.slice_t(voc, sr, x["start"], x["end"])
        r = svp(w, sr)
        x["sv_events"] = r.get("events") or []
        x["sv_text"] = r.get("raw")
        x["emb"] = emb(w, sr).tolist() if len(w) > int(0.3 * sr) else None
        dec = nvg.classify(x, sv_events=x["sv_events"], prior_nonverbal=x["dialogue_id"] in prior,
                           prior_reason=prior.get(x["dialogue_id"], ""), policy=args.nonverbal_policy)
        x["nonverbal_gate"] = nvg.apply_recheck_override(dec, x["dialogue_id"])
    scenes[sc] = {"lines": sorted(lines, key=lambda l: (l["start"], l["dialogue_id"]))}

# ---------------- characters and fingerprints ----------------
chars = {}   # key scene/char
def stem_fp(stem, sr, segs):
    parts = [fx.slice_t(stem, sr, float(s["start"]), float(s["end"])) for s in segs]
    cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return (emb(cat, sr) if len(cat) > int(0.3 * sr) else None), len(cat) / sr

for sc in ("party", "dash"):
    meta = json.loads((HERE / "char_stems" / f"{sc}_segments.json").read_text())
    for ch in meta["segments"]:
        stem, sr = load(HERE / "char_stems" / f"{sc}_{ch}.wav")
        fp, secs = stem_fp(stem, sr, meta["segments"][ch])
        chars[f"{sc}/{ch}"] = {"fp": fp, "speech_s": round(secs, 2), "stem": stem, "sr": sr, "segments": meta["segments"][ch]}

# line -> character for party/dash: energy/pair assignment, corrected by fingerprint identity
line_char = {}
corrections = []
for sc in ("party", "dash"):
    for lid, r in la[sc]["lines"].items():
        ch = r["character"]
        line = next((l for l in scenes[sc]["lines"] if l["dialogue_id"] == lid), None)
        if line is None or line["emb"] is None:
            line_char[(sc, lid)] = ch; continue
        stem = chars[f"{sc}/{ch}"]["stem"]; sr = chars[f"{sc}/{ch}"]["sr"]
        le = emb(fx.slice_t(stem, sr, r["start"], r["end"]), sr)
        others = {c.split("/")[1]: chars[c]["fp"] for c in chars if c.startswith(sc + "/") and c != f"{sc}/{ch}"}
        chk = vfp.line_identity_check(le, chars[f"{sc}/{ch}"]["fp"], others)
        # also a clear mismatch when the line barely matches its own stem but is far closer to another
        clear = (chk["cos_own"] is not None and chk["cos_best_other"] is not None and chk["cos_own"] < 0.60
                 and chk["cos_best_other"] - chk["cos_own"] >= 0.25)
        if clear and chk["verdict"] != "MISMATCH":
            chk["verdict"] = "MISMATCH"
            chk["rule"] += "; or own < 0.60 and other closer by >= 0.25"
        if chk["verdict"] == "MISMATCH" and not r.get("pair"):
            corrections.append({"scene": sc, "line": lid, "from": ch, "to": chk["best_other"], **chk})
            ch = chk["best_other"]
        line_char[(sc, lid)] = ch
        line["identity_check"] = chk

# 2m09s / clip3: characters from the v3.5.2 voice lock; fingerprint = mean embedding of the character's lines
for sc in ("2m09s", "clip3"):
    groups = {}
    for l in scenes[sc]["lines"]:
        c = l.get("character_v352") or "unassigned"
        line_char[(sc, l["dialogue_id"])] = c
        if l["emb"] is not None:
            groups.setdefault(c, []).append(np.asarray(l["emb"]))
    for c, es in groups.items():
        chars[f"{sc}/{c}"] = {"fp": vfp.unit(np.mean(es, axis=0)), "speech_s": None, "lines_used": len(es)}

# references
refs = {}
for sc, d in vr["scenes"].items():
    for ch, r in d["references"].items():
        if r.get("path") and Path(r["path"]).is_file():
            w, sr = load(r["path"])
            refs[f"{sc}/{ch}"] = {"emb": emb(w, sr), "path": r["path"], "method": r.get("reference_method"),
                                  "f0": r.get("f0_hz"), "duration_s": r.get("duration_s")}
old004 = HERE / "show_dataset_v353/voice_refs/show_char_004_F.wav"
old004_emb = emb(*load(old004)) if old004.is_file() else None
ds = {k: vfp.unit(v["voiceprint"]) for k, v in reg.items() if v.get("voiceprint")}

char_gender = {}
proto = json.loads((HERE / "char_stems_proto.json").read_text())
for sc in ("party", "dash"):
    for ch, info in proto[sc]["characters"].items():
        char_gender[f"{sc}/{ch}"] = info.get("gender")
for sc in ("2m09s", "clip3"):
    for l in scenes[sc]["lines"]:
        c = l.get("character_v352") or ""
        if c[-1:] in ("M", "F"):
            char_gender[f"{sc}/{c}"] = c[-1]
# dataset fingerprint per character: registry entry whose stored voiceprint matches the character
char_ds = {}
for key, c in chars.items():
    if c["fp"] is None:
        continue
    sims = {k: vfp.cos(c["fp"], v) for k, v in ds.items()}
    # shared lookup (same function as the pipeline ledger): segment-majority gender, same-gender registry match
    if key.split("/")[0] in ("party", "dash"):
        g = vfp.character_gender(proto[key.split("/")[0]]["characters"].get(key.split("/")[1]))
    else:
        g = vfp.character_gender(None, key.split("/")[1])
    char_gender[key] = g
    lk = vfp.lookup_dataset_fingerprint(c["fp"], ds, g)
    char_ds[key] = {"dataset_character": lk["dataset_character"], "cos": lk["similarity"], "all": lk["similarities"],
                    "lookup": lk, "gender": g}

# reference checks
ref_rows = []
for key, c in chars.items():
    sc = key.split("/")[0]
    others = {k: chars[k]["fp"] for k in chars if k != key and chars[k]["fp"] is not None and k.split("/")[0] == sc}
    row = {"character": key, "gender": char_gender.get(key), "stem_speech_s": c.get("speech_s")}
    if key in refs:
        rc = vfp.reference_check(refs[key]["emb"], c["fp"], others)
        row.update({"reference": Path(refs[key]["path"]).name, "reference_method": refs[key]["method"],
                    "reference_f0": refs[key]["f0"], "reference_duration_s": refs[key]["duration_s"], **rc})
    elif sc in ("party", "dash"):
        row.update({"reference": None, "verdict": "no reference"})
    else:
        row.update({"reference": "v3.5.2 ready-made anchor " + str(next((l.get("anchor_v352") for l in scenes[sc]["lines"]
                    if f"{sc}/{l.get('character_v352')}" == key), "")), "verdict": "no cloned reference yet"})
    d = char_ds.get(key, {})
    row["dataset_character"] = d.get("dataset_character")
    row["cos_stem_vs_dataset"] = d.get("cos")
    row["dataset_similarities"] = d.get("all")
    if key in refs and d.get("dataset_character"):
        row["cos_reference_vs_dataset"] = vfp.cos(refs[key]["emb"], ds[d["dataset_character"]])
    ref_rows.append(row)
if old004_emb is not None and "dash/char_02" in chars:
    others = {k: chars[k]["fp"] for k in chars if k != "dash/char_02" and k.startswith("dash/")}
    ref_rows.append({"character": "dash/char_02", "reference": "show_char_004_F.wav (rejected 222.5 Hz episode match)",
                     **vfp.reference_check(old004_emb, chars["dash/char_02"]["fp"], others),
                     "cos_vs_party_char_01": vfp.cos(old004_emb, chars["party/char_01"]["fp"])})

coll = vfp.collisions({k: c["fp"] for k, c in chars.items() if c["fp"] is not None})
pair_rows = []
keys = sorted(k for k in chars if chars[k]["fp"] is not None)
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        pair_rows.append({"a": a, "b": b, "cos": vfp.cos(chars[a]["fp"], chars[b]["fp"])})

# ---------------- per-line branch ----------------
branch_rows = []
for sc in VOC:
    for l in scenes[sc]["lines"]:
        ch = line_char.get((sc, l["dialogue_id"]))
        key = f"{sc}/{ch}" if ch else None
        g = l["nonverbal_gate"]
        has_words = g["has_words"]
        d = char_ds.get(key, {}) if key else {}
        lk = d.get("lookup") or {"fingerprint_found": False, "dataset_character": None, "similarity": None}
        br = vfp.decide_line_voice(lookup=lk, has_words=has_words, nonverbal=bool(g["nonverbal"]),
                                   nonverbal_reason=g.get("ledger_reason", ""), policy=g.get("policy", "keep_original"))
        found = br["fingerprint_found"]
        sim = lk.get("similarity")
        if br["branch"].startswith("3") and key in refs:
            br["clone_reference"] = Path(refs[key]["path"]).name
        elif br["branch"].startswith("3"):
            br["clone_reference"] = "to be cloned from own clean lines at render"
        line_sim = (vfp.cos(l["emb"], ds[lk["dataset_character"]])
                    if lk.get("dataset_character") and l.get("emb") is not None else None)
        l["voice_branch"] = br
        branch_rows.append({"scene": sc, "line": l["dialogue_id"], "character": key, "fingerprint_found": found,
                            "dataset_character": lk.get("dataset_character") or lk.get("best_candidate"),
                            "similarity": sim, "line_similarity": line_sim, "gender": lk.get("gender"),
                            "has_words": has_words, "branch": br["branch"], "voice": br["voice"],
                            "v352_anchor": l.get("anchor_v352")})

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if k not in ("stem", "fp", "emb")}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o

out = {"nonverbal_policy": args.nonverbal_policy, "scenes": clean(scenes), "references": ref_rows,
       "collisions": coll, "character_pairs": pair_rows, "assignment_corrections": corrections,
       "voice_branch": branch_rows, "threshold": vfp.MATCH_COS}
(HERE / "analysis_v353b.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
print("corrections", json.dumps(corrections))
for r in ref_rows:
    print("REF", json.dumps(clean(r), ensure_ascii=False))
print("collisions", coll)
for b in branch_rows:
    print("BR", json.dumps(b, ensure_ascii=False))
for sc in VOC:
    for l in scenes[sc]["lines"]:
        g = l["nonverbal_gate"]
        print("NV", sc, l["dialogue_id"], "bg" if l["bg"] else "fg", "| ko:", l["src_asr"], "| sub:", l["subtitle"],
              "| ev:", l["sv_events"], "| nonverbal" if g["nonverbal"] else "", g["ledger_reason"], g["evidence"])
print("DONE")
