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

def nv_col(sc, i):
    g = NV.get((sc, i))
    if not g:
        return NA
    if g["nonverbal"]:
        return f"{g['ledger_reason']}: kept original ({g['policy']}), no TTS words; scorecard PASS (preserved); evidence {', '.join(g['evidence'])}"
    if g.get("mixed_words_and_vocalisation"):
        return "mixed words + vocalisation: dub words only, keep vocalisation original"
    return "verbal (dub)"

def br_col(sc, i):
    r = BR.get((sc, i))
    if not r:
        return NA
    fp = "Y" if r["fingerprint_found"] else "N"
    sim = r["similarity"] if r["similarity"] is not None else NA
    return f"fingerprint {fp} ({r['dataset_character'] or NA}, cos {sim}); words {'Y' if r['has_words'] else 'N'}; {r['branch']}"

NV, BR = {}, {}

def build():
    global NV, BR
    dry = load("dry_run_v353.json")
    proto = load("char_stems_proto.json")
    refs = load("voice_refs_v353.json")
    la = load("line_assignment_v353.json")
    b = load("analysis_v353b.json")
    for sc_, sd in b["scenes"].items():
        for l_ in sd["lines"]:
            NV[(sc_, l_["dialogue_id"])] = l_["nonverbal_gate"]
    for r_ in b["voice_branch"]:
        BR[(r_["scene"], r_["line"])] = r_
    nv_idx = {}
    br_idx = {}
    for sc_, sd in b["scenes"].items():
        for l_ in sd["lines"]:
            nv_idx[(sc_, l_["dialogue_id"])] = l_["nonverbal_gate"]
    for r_ in b["voice_branch"]:
        br_idx[(r_["scene"], r_["line"])] = r_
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

            # v3.5.3 assignment: the separated stem whose energy dominates the line window; overlapped
            # s1/s2 pairs go to different streams when those differ by >= 3 st (line_assignment_v353.json).
            asg = la[sc]["lines"].get(i, {})
            segs = {}
            for ch, info in p["characters"].items():
                matched = [(overlap(a, b, s["start"], s["end"]), s) for s in info["segments"]]
                matched = [(w, s) for w, s in matched if w > 0]
                if matched:
                    segs[ch] = matched
            ch = asg.get("character") or c.get("dominant_char_stem")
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

            f0 = asg.get("source_f0_hz") or st.get("f0") or l.get("f0_clean") or best.get("f0_hz") or o.get("orig_f0_hz")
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

            ev = asg.get("emotion") or {}
            if ev:
                dm = ev.get("dims") or {}
                emotion = (f"SV raw {ev.get('sensevoice_raw')}; SV ban_emo_unk {ev.get('sensevoice_ban_emo_unk')}; "
                           f"dims aro {dm.get('arousal')} val {dm.get('valence')}; text polarity {ev.get('text_polarity')}; "
                           f"final {ev.get('final')}; ledger: {ev.get('ledger_emotion_reason')}")
            elif False:
                dm = ev.get("dims") or {}
                emotion = (f"SV raw {ev.get('sensevoice_raw')}; SV ban_emo_unk {ev.get('sensevoice_ban_emo_unk')}; "
                           f"dims aro {dm.get('arousal')} val {dm.get('valence')} dom {dm.get('dominance')}; "
                           f"text {ev.get('text_scene') or NA}; final {ev.get('final')} ({ev.get('owner')})")
            else:
                emotion = NA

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

            # Prefer the actual voice reference selected by the latest CPU pipeline run.
            cp = HERE / "cpu_pipeline_check/branch_comparison_branch.json"
            actual = next((r for r in json.loads(cp.read_text(encoding="utf-8"))
                           if r["scene"] == sc and r["line"] == i), None) if cp.exists() else None
            if actual:
                if actual.get("pipeline_stem"):
                    ch = actual["pipeline_stem"]
                    suffix = stem[stem.index(" ("):] if " (" in stem else ""
                    vp = HERE / f"cpu_pipeline_check/out/voice_refs_cpu_{sc}.json"
                    pref = json.loads(vp.read_text(encoding="utf-8")).get(ch, {})
                    stem = ch + (f" ({pref['dataset_character']})" if pref.get("dataset_character") else "")
                if actual.get("actual_voice") == "original_audio":
                    pitch = f"{f0:.1f} Hz; original audio kept" if f0 else "original audio kept"
                elif actual.get("reference_f0_hz") and f0:
                    rf = float(actual["reference_f0_hz"])
                    semi = 12 * math.log2(rf / f0)
                    pitch = f"{f0:.1f} → {rf:.1f} Hz; {semi:+.2f} st" + (" (>4 st)" if abs(semi) > 4 else "")
                elif actual.get("dropped") and f0:
                    pitch = f"{f0:.1f} Hz; no reference used (line dropped)"
                lp = HERE / f"cpu_pipeline_check/ledger_branch_{sc}.json"
                steps = json.loads(lp.read_text(encoding="utf-8"))["lines"].get(i, {}).get("steps", {})
                pe = steps.get("step_4_emotion_target", {}).get("data", {})
                detail = (pe.get("emotion_fusion") or {}).get("v353_emotion")
                if detail:
                    dm = detail["dims"]
                    emotion = (f"SV raw {detail['sensevoice_raw']}; SV ban_emo_unk {detail['sensevoice_forced']}; "
                               f"dims aro {dm['arousal']} val {dm['valence']}; text polarity {detail['text_polarity']}; "
                               f"final {pe['target_emo_cat']}; pipeline ledger: {detail['reason']}")
                elif actual.get("dropped"):
                    emotion = "n/a (line dropped)"
                elif actual.get("actual_voice") == "original_audio":
                    emotion = "n/a (original vocalisation kept)"
                actual_voice = actual["actual_voice"]
            else:
                actual_voice = NA

            rows.append({
                "line": f"{sc}/{i}" if is_bg else i,
                "actual pipeline voice": actual_voice,
                "stem/character": stem + (f" [{asg['rule']}]" if asg.get("rule") else ""),
                "BG kept or dropped, with the reason": bgcol,
                "gender v3.5.2 → v3.5.3": gender,
                "source F0 vs reference F0 (semitones)": pitch,
                "v3.5.2 level delta vs the v3.5.3 target": level,
                "emotion (SenseVoice, fused)": emotion,
                "non-verbal": nv_col(sc, i),
                "voice branch": br_col(sc, i),
                "name map": name,
                "meaning gate": gate,
            })

    with (HERE / "before_after_v353.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        import v353_report_extra
        w.writerows(v353_report_extra.main_extra_rows(v353_report_extra.load("analysis_v353b.json"), list(rows[0])))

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
            if r.get("reference_pitch_check"):
                note.append("pitch check: " + r["reference_pitch_check"])
            if r.get("lines_median_source_f0_hz"):
                note.append(f"lines median source F0 {r['lines_median_source_f0_hz']} Hz; lines {', '.join(r.get('assigned_lines') or [])}")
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
        "No v3.5.3 cloned speech has been rendered. The pipeline voice and emotion columns come from the latest CPU "
        "pipeline check, which stopped before TTS. Full-run timing must be checked on the GPU. The voice reference table "
        "below describes the earlier offline reference selection in voice_refs_v353.json.",
        "",
        "Each line is assigned to the separated character stem whose energy dominates its window (line_assignment_v353.json). "
        "Overlapped s1/s2 lines go to different streams when the separated streams differ by 3 st or more: s1 keeps the stem "
        "of its solo part, s2 takes the other stream. Source F0 is measured on the assigned stem; "
        "semitones = 12 × log2(reference F0 / source F0). Level deltas are dub minus source.",
        "",
        "Emotion: SenseVoice runs on the line's own character stem, 16 kHz mono, extended to at least 2 s with the same "
        "stem's surrounding audio, with ban_emo_unk=True. When the unconstrained SenseVoice answer is emo_unknown, the forced "
        "label is ignored and the category comes from the dimensional model (arousal/valence/dominance) plus text/scene context; "
        "high arousal with negative valence is angry or fearful, never happy. The dimensional model is "
        "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (the arousal/valence model used in this pipeline).",
        "",
        table(rows),
        "",
        "## Voice references",
        "",
        table(ref_rows),
        "",
    ]
    v353_report_extra.append(rows, md, table)
    (HERE / "before_after_v353.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

if __name__ == "__main__":
    build()
