import csv, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
NA = "—"

def load(name, default=None):
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

def v(x):
    return NA if x is None or x == "" else x

COLLISIONS = [
 {"pair": "2m09s char_01_M vs char_04_F", "mixed cosine": 0.822, "separated cosine": 0.67,
  "gender": "M / F", "F0": "142.6 Hz vs 158.2 Hz", "decision": "keep separate",
  "note": "Not a real collision once measured on separated stems. char_04_F is a single 1.75 s line (sent_0015, 70.5-72.25 s), right after char_01_M; its mixed window had -14.3 dB vs -16.7 dB on the stem. Averaging many noisy short-line embeddings raises the apparent similarity. A male/female pair cannot be merged; the earlier match is a measurement issue."},
 {"pair": "clip3 char_01_M vs char_03_M", "mixed cosine": 0.85, "separated cosine": 0.849,
  "gender": "M / M", "F0": "char_01_M 78.2, 207.6, 314.6, 197.0 Hz; char_03_M 86.5, 108.4 Hz", "decision": "keep separate",
  "note": "pyin re-measure on separated stems (fmin 65, fmax 600) checked against YIN: char_03_M sent_0002 86.5 Hz (YIN 87.1), sent_0003 108.4 Hz; char_01_M sent_0005 207.6 Hz (YIN 206.5), sent_0013 197.0 Hz (YIN 193.4). char_01_M sent_0001 (78.2 Hz, only 14 voiced frames) and sent_0010 (314.6 Hz) show possible octave errors. Individual cross-line cosines are only 0.553-0.780, below 0.82; the averaged centroids sit above it. char_01_M itself varies widely in pitch."},
 {"pair": "clip3 char_04_F vs char_07_F", "mixed cosine": 0.821, "separated cosine": 0.69,
  "gender": "F / F", "F0": "329.2 Hz vs 343.1 Hz", "decision": "keep separate",
  "note": "Separated-stem cosine falls below 0.82. sent_0014 vs sent_0011 is 0.862, but char_04_F's other line sent_0019 (subtitle credits) vs sent_0011 is 0.287. The lines are on different stems (char_02/char_01 vs char_03)."},
 {"pair": "clip3 char_06_M vs char_12_M", "mixed cosine": 0.861, "separated cosine": 0.689,
  "gender": "M / M", "F0": "no voiced pitch in either", "decision": "keep separate",
  "note": "Both are single short lines: sent_0006 'Wow...' (0.84 s) and sent_0020 (subtitle credits, 1.38 s). The mixed-audio similarity did not hold on the separated stems (0.689)."},
]
SPLIT = {"pair": "clip3 stem char_01 vs clip3 stem char_02", "cosine": 0.872, "decision": "keep separate",
 "note": "Possible one-speaker split, but not merged: the two stems overlap in time for 21.58 s. Across segments >= 0.6 s the median cross-stem cosine is 0.504 and only 5 of 336 pairs reach 0.82 (within-stem medians 0.605 and 0.589). Stem median F0 is similar (264.5 vs 280.3 Hz). High per-line cosine is missing, so merging is not justified."}

def fp_rows(b, scenes):
    out = []
    for r in b["references"]:
        if r["character"].split("/")[0] not in scenes:
            continue
        sims = r.get("dataset_similarities") or {}
        best = max(sims, key=lambda k: sims[k] if sims[k] is not None else -1) if sims else None
        out.append({
            "character": r["character"], "gender": v(r.get("gender")), "reference": v(r.get("reference")),
            "ref vs own stem/lines": v(r.get("cos_own_stem")),
            "ref closest other (same scene)": (f"{r['best_other']} ({r['cos_best_other']})" if r.get("best_other") else NA),
            "dataset fingerprint": v(r.get("dataset_character")),
            "character vs dataset": v(r.get("cos_stem_vs_dataset")),
            "ref vs dataset": v(r.get("cos_reference_vs_dataset")),
            "all dataset similarities": ", ".join(f"{k} {c}" for k, c in sims.items()) or (NA if not best else best),
            "verdict": v(r.get("verdict")),
        })
    return out

def branch_rows(b, scenes):
    out = []
    lines = {(sc, l["dialogue_id"]): l for sc, sd in b["scenes"].items() for l in sd["lines"]}
    for r in b["voice_branch"]:
        if r["scene"] not in scenes:
            continue
        l = lines[(r["scene"], r["line"])]
        out.append({
            "line": f"{r['scene']}/{r['line']}", "character": v(r["character"]),
            "fingerprint found": (f"Y {r['dataset_character']} ({r['similarity']})" if r["fingerprint_found"]
                                  else f"N (best {v(r.get('dataset_character'))}, {v(r.get('similarity'))})"),
            "line vs stored fingerprint": v(r.get("line_similarity")),
            "has words": "Y" if r["has_words"] else "N",
            "branch": r["branch"], "voice": v(r.get("voice")),
            "non-verbal": nv(l),
        })
    return out

def nv(l):
    g = l.get("nonverbal_gate") or {}
    if g.get("nonverbal"):
        return f"{g['ledger_reason']}: kept original; scorecard PASS (preserved)"
    if g.get("mixed_words_and_vocalisation"):
        return "mixed: dub words only, keep vocalisation original"
    return "verbal (dub)"

def main_extra_rows(b, columns):
    out = []
    br = {r["line"]: r for r in branch_rows(b, ("2m09s", "clip3"))}
    refs = {r["character"]: r for r in b["references"]}
    cr = load("collision_recheck.json", {})
    pitch = {(sc, r["line"]): r for sc, d in cr.items() for r in d.get("lines", [])}
    for sc in ("2m09s", "clip3"):
        bidx = {r["line"]: r for r in b["voice_branch"] if r["scene"] == sc}
        for l in b["scenes"][sc]["lines"]:
            q = bidx[l["dialogue_id"]]
            k = f"{sc}/{l['dialogue_id']}"
            row = {c: NA for c in columns}
            row["line"] = k
            ref = refs.get(q["character"], {})
            row["stem/character"] = f"{v(q['character'])} [v3.5.2 character]"
            row["BG kept or dropped, with the reason"] = "background" if l.get("bg") else "n/a (foreground)"
            g = ref.get("gender")
            row["gender v3.5.2 → v3.5.3"] = f"{v(g)} (v3.5.2 label)"
            p = pitch.get((sc, l["dialogue_id"]))
            if p and p.get("line_f0"):
                row["source F0 vs reference F0 (semitones)"] = f"{p['line_f0']} Hz on separated {p['stem']}"
            row["v3.5.2 level delta vs the v3.5.3 target"] = f"v3.5.2 ready-made anchor {v(l.get('anchor_v352'))}; v3.5.3 must not use ready-made voices"
            row["non-verbal"] = nv(l)
            row["voice branch"] = f"fingerprint {br[k]['fingerprint found']}; words {br[k]['has words']}; {q['branch']}"
            out.append(row)
    return out

def sections(b):
    s = [
      ("Fingerprint similarity: 2m09s and clip3", fp_rows(b, ("2m09s", "clip3"))),
      ("Voice branch per line: 2m09s", branch_rows(b, ("2m09s",))),
      ("Voice branch per line: clip3", branch_rows(b, ("clip3",))),
      ("Fingerprint similarity: party and dash", fp_rows(b, ("party", "dash"))),
      ("Voice branch per line: party and dash", branch_rows(b, ("party", "dash"))),
      ("Within-scene fingerprint collisions", COLLISIONS),
      ("clip3 stems char_01 and char_02", [SPLIT]),
    ]
    current = load("cpu_pipeline_check/branch_comparison_branch.json")
    if current:
        data = []
        for r in current:
            data.append({
                "line": f"{r['scene']}/{r['line']}",
                "analysis branch": v(r["analysis_branch"]),
                "pipeline branch": v(r["pipeline_branch"]),
                "pipeline stem": v(r["pipeline_stem"]),
                "actual voice": r["actual_voice"],
                "reference F0": v(r["reference_f0_hz"]),
                "reference duration (s)": v(r["reference_duration_s"]),
                "emotion": v((r.get("emotion_ledger") or {}).get("target_emo_cat")),
                "equal": "yes" if r["equal"] else "NO",
            })
        s.insert(0, ("Latest CPU pipeline check vs analysis", data))
    comp = load("branch_comparison_v353.json")
    if comp:
        s.append(("Pipeline ledger vs analysis voice branch", comp["rows"]))
    return [x for x in s if x[1]]

def append(rows, md, table):
    b = load("analysis_v353b.json")
    secs = sections(b)
    md += ["## Notes on fingerprint tables", "",
           "Match threshold: WavLM-SV cosine >= 0.82 with the same gender. Fingerprint found is decided per character. "
           "The 2m09s and clip3 character fingerprints used for the lookup are means of the v3.5.2 characters' line embeddings; "
           "the collision re-check uses separated stems.", ""]
    for title, data in secs:
        md += [f"## {title}", "", table(data), ""]
    # Keep the existing CSV's columns; additional sections follow after a blank line, each with its own header.
    with (HERE / "before_after_v353.csv").open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for title, data in secs:
            f.write(chr(10))
            w.writerow([f"# {title}"])
            cols = list(data[0])
            w.writerow(cols)
            for r in data:
                w.writerow([r[c] for c in cols])
    (HERE / "collision_decisions_v353.json").write_text(json.dumps(
        {"collisions": COLLISIONS, "clip3_stem_split": SPLIT}, indent=2, ensure_ascii=False), encoding="utf-8")
