#!/usr/bin/env python3
"""Build the v3.5.2 -> v3.5.3 CPU comparison for the party and dash scenes."""
import csv, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def load(p):
    return json.loads((HERE / p).read_text(encoding="utf-8"))

def overlap(a, b, c, d):
    return max(0.0, min(float(b), float(d)) - max(float(a), float(c)))

NA = "—"

def build():
    dry = load("dry_run_v353.json")
    proto = load("char_stems_proto.json")
    refs = load("voice_refs_v353.json")
    rows = []
    for sc in ("party", "dash"):
        old = load(f"../v352/layered_sync_report_mc352_{sc}.json")
        d, p = dry[sc], proto[sc]
        idx = lambda xs, key="dialogue_id": {x[key]: x for x in xs}
        before = idx(old["segments"])
        lines = idx(d["lines"])
        bgs = idx(d["bg_decisions_v353"])
        cand = idx(d["bg_candidates_v352"])
        levels = idx(dry["levels"][sc])
        comp = idx(p["line_compare"], "line")
        nv = idx(d["foreground_nonverbal_decisions"])
        skipped = {x.get("dialogue_id"): x for x in old.get("skipped_cues", []) if isinstance(x, dict)}
        ids = list(dict.fromkeys(list(before) + list(lines) + list(bgs)))

        def timing(i):
            x = lines.get(i) or before.get(i) or bgs.get(i) or cand[i]
            return float(x["start"]), float(x["end"])

        for i in sorted(ids, key=lambda k: (timing(k), k)):
            a, b = timing(i)
            o, l, bg, lv, c = before.get(i, {}), lines.get(i, {}), bgs.get(i), levels.get(i), comp.get(i, {})
            is_bg = bool(bg) or i.startswith("bg_")
            dropped = bool(bg and not bg["keep"])

            # Character IDs in the dry run, the baseline and the stems are independent.
            # Use the stem prototype's own assignment, or time overlap for remaining lines.
            segs = {}
            for ch, info in p["characters"].items():
                matched = [(overlap(a, b, s["start"], s["end"]), s) for s in info["segments"]]
                matched = [(w, s) for w, s in matched if w > 0]
                if matched:
                    segs[ch] = matched
            ch = c.get("dominant_char_stem")
            if not ch and segs:
                ch = max(segs, key=lambda k: sum(w for w, _ in segs[k]))
            ref = refs["scenes"][sc]["references"].get(ch, {}) if ch else {}
            best = max(segs[ch], key=lambda x: x[0])[1] if ch in segs else {}
            st = c.get("per_char_stems", {}).get(ch, {})

            stem = ch or "unassigned"
            if ref.get("dataset_character"):
                stem += f" ({ref['dataset_character']})"

            if bg:
                state = "kept" if bg["keep"] else "dropped"
                bgcol = f"{state}: {bg['reason']}"
                if bg.get("preserve_original"):
                    bgcol += "; original sound preserved"
            else:
                n = nv.get(i, {})
                bgcol = "n/a (foreground)"
                if n and not n.get("keep", True):
                    bgcol = f"dropped (foreground): {n.get('reason', '')}"

            old_g = o.get("dub_gender") or o.get("orig_gender") or c.get("v352_gender") or "not dubbed"
            new_g = st.get("gender") or l.get("gender_clean") or best.get("gender") or NA
            gender = f"{old_g} → {new_g}"
            if dropped:
                gender += " (line dropped)"
            if ref.get("gender") and ref.get("gender") != new_g and new_g != NA:
                gender += f"; reference {ref['gender']}"

            f0 = st.get("f0") or l.get("f0_clean") or best.get("f0_hz") or o.get("orig_f0_hz")
            rf = ref.get("f0_hz") if ref.get("usable") else None
            if f0 and rf:
                semi = 12 * math.log2(rf / f0)
                pitch = f"{f0:.1f} → {rf:.1f} Hz; {semi:+.2f} st"
                if abs(semi) > 4:
                    pitch += " (>4 st)"
            elif f0:
                pitch = f"{f0:.1f} Hz; no reference"
            else:
                pitch = NA

            if dropped:
                level = "n/a (dropped)"
                if lv and lv.get("delta_before_db") is not None:
                    level = f"{lv['delta_before_db']:+.2f} dB → dropped"
            elif lv and lv.get("delta_before_db") is not None:
                level = (f"{lv['delta_before_db']:+.2f} dB → 0 dB "
                         f"(target {lv['src_lufs']:.2f} LUFS; gain {lv['gain_db']:+.2f} dB)")
            elif best.get("lufs") is not None:
                level = f"not dubbed in v3.5.2 → 0 dB (stem {best['lufs']:.2f} LUFS)"
            else:
                level = NA

            sv = l.get("sensevoice") or best.get("sensevoice") or {}
            fused = l.get("emotion_v353") or best.get("fused_emotion")
            sense = sv.get("cat") or NA
            if sense != NA and str(sv.get("cat_raw", "")).lower() == "emo_unknown":
                sense += " [raw unknown]"
            emotion = f"SenseVoice {sense}; fused {fused or NA}"

            text = l.get("ref_text") or o.get("ref_text") or (bg or {}).get("text") or ""
            names = []
            for cl in dry["name_map"]["clusters"]:
                for v in dict.fromkeys(cl["variants"]):
                    # Avoid matching a variant inside a longer variant.
                    if v in text and not any(v in other and other != v and other in text for other in cl["variants"]):
                        names.append(f"{v} → {cl['canonical']} (TTS: {cl['tts']})")
            name = "; ".join(names) or NA

            checks = [m for m in dry["meaning_gate"] if m["ref"] in (text, o.get("ref_text"))]
            gate = "; ".join(
                f"{'PASS' if m['pass'] else 'BLOCK'}: \"{m['cand']}\"" + ("" if m["pass"] else f" ({m['reason']})")
                for m in checks
            ) or "not tested in v3.5.3"

            rows.append({
                "line": f"{sc}/{i}" if is_bg else i,
                "stem/character": stem,
                "BG kept or dropped, with the reason": bgcol,
                "gender v3.5.2 → v3.5.3": gender,
                "source F0 vs reference F0 (semitones)": pitch,
                "v3.5.2 level delta vs the v3.5.3 target": level,
                "emotion (SenseVoice, fused)": emotion,
                "name map": name,
                "meaning gate": gate,
            })

    with (HERE / "before_after_v353.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sources = {
        "clean_scene_speech": "own clean",
        "a_episode_wavlm_sv": "episode search",
        "b_denoised_separated": "separated stream",
        "b_denoised_separated_combined": "concatenated",
        "c_concatenated_clean": "concatenated",
        "c_concatenated_clean_and_separated": "concatenated",
    }
    ref_rows = []
    for sc in ("party", "dash"):
        for ch, r in sorted(refs["scenes"][sc]["references"].items()):
            method = r.get("reference_method")
            source = sources.get(method, method or "none") if r.get("usable") else "none"
            note = []
            if r.get("status") == "reused_dataset":
                note.append(f"reused dataset voice from {r.get('source_scene')}")
            if r.get("flag"):
                note.append(r["flag"])
            ref_rows.append({
                "scene": sc,
                "character": ch,
                "duration": f"{r.get('duration_s') or 0:.3f} s",
                "F0": f"{r['f0_hz']:.1f} Hz" if r.get("f0_hz") else NA,
                "source": source,
                "dataset character": r.get("dataset_character") or NA,
                "notes": "; ".join(note) or NA,
            })

    def table(data):
        cols = list(data[0])
        esc = lambda x: str(x).replace("|", "\\|").replace("\n", " ")
        return "\n".join([
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
            *["| " + " | ".join(esc(r[c]) for c in cols) + " |" for r in data],
        ])

    md = [
        "# AutoDub v3.5.3-dev: before and after (CPU only)",
        "",
        "No v3.5.3 cloned speech has been rendered. References come from the latest voice_refs_v353.json; "
        "the earlier dry run still contains synthetic anchors, which are not used here.",
        "",
        "Stems are assigned from the character-stem prototype (dominant stem, or time overlap when the line is absent there). "
        "F0 is the dominant stem measurement, falling back to dry-run or baseline analysis; semitones = 12 × log2(reference F0 / source F0). "
        "The earlier dry run assigns some lines differently: party_0001 to char_02_F, party_0002 to char_03_F, "
        "and dash_0001_s2, dash_0002_s1 and dash_0002_s2 to char_02_F, char_03_F and char_04_F. "
        "Level deltas are dub minus source. Shared windows can make the recorded level measurements unreliable.",
        "",
        table(rows),
        "",
        "## Voice references",
        "",
        table(ref_rows),
        "",
    ]
    (HERE / "before_after_v353.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

if __name__ == "__main__":
    build()
