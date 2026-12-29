"""Per-line original-vs-dub metadata comparator and scorecard."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, to_mono
from autodub.layering.meaning import extract_proper_nouns
from autodub.layering.dsp import (
    age_band_from_f0,
    analyze_voice_features,
    count_syllables,
    emotion_from_features,
    gender_from_f0,
    internal_pauses,
    rms_db,
    slice_time,
    speech_bounds,
    word_overlap,
)
from autodub.layering.mix import residual_leak


def compare_episode(
    *,
    orig_wav: Path,
    no_vocals_wav: Path,
    dub_mix_wav: Path,
    dub_fg_wav: Path,
    sync_report: Path | dict,
    source_lang: str,
    target_lang: str,
    out_dir: Path,
    back_asr: dict[str, str] | None = None,
    show_dataset=None,
) -> dict:
    orig, sr = load_wav(orig_wav)
    nv, _ = load_wav(no_vocals_wav)
    mix, _ = load_wav(dub_mix_wav)
    fg, _ = load_wav(dub_fg_wav)
    orig_m, nv_m, mix_m, fg_m = to_mono(orig), to_mono(nv), to_mono(mix), to_mono(fg)
    n = min(len(orig_m), len(nv_m), len(mix_m), len(fg_m))
    orig_m, nv_m, mix_m, fg_m = orig_m[:n], nv_m[:n], mix_m[:n], fg_m[:n]
    orig_voc = orig_m - nv_m
    report = sync_report if isinstance(sync_report, dict) else json.loads(Path(sync_report).read_text(encoding="utf-8"))
    segments = list(report.get("segments") or [])
    leak = residual_leak(mix_m, fg_m, nv_m)

    rows = []
    taxonomy: dict[str, int] = {}
    for seg in segments:
        lid = str(seg.get("dialogue_id") or seg.get("segment_id") or seg.get("id") or "")
        c0 = float(seg.get("cue_start", seg.get("original_start", seg.get("start", 0.0))) or 0.0)
        c1 = float(seg.get("cue_end", seg.get("original_end", seg.get("end", c0))) or c0)
        p0 = float(seg.get("placed_start", c0) or c0)
        p1 = float(seg.get("placed_end", c1) or c1)
        src_text = str(seg.get("original_text") or seg.get("source_text") or seg.get("ref_text") or "")
        tgt_text = str(seg.get("rewritten_text") or seg.get("tts_text") or seg.get("translated") or "")
        heard = (back_asr or {}).get(lid) or str(seg.get("asr_text") or "")

        ko_seg = slice_time(orig_voc, sr, c0, c1)
        en_seg = slice_time(fg_m, sr, p0, p1)
        ko_st, ko_en = speech_bounds(ko_seg, sr, c0)
        en_st, en_en = speech_bounds(en_seg, sr, p0)
        ko_feat = analyze_voice_features(ko_seg, sr)
        en_feat = analyze_voice_features(en_seg, sr)
        ko_f0 = ko_feat.get("f0_med")
        en_f0 = en_feat.get("f0_med")
        ko_g = gender_from_f0(ko_f0)
        en_g = gender_from_f0(en_f0)
        ko_rms = rms_db(ko_seg)
        en_rms = rms_db(en_seg)
        ko_pauses = internal_pauses(ko_seg, sr, c0)
        en_pauses = internal_pauses(en_seg, sr, p0)
        stretch = float(seg.get("stretch_factor", 1.0) or 1.0)
        pitch = float(seg.get("pitch_shift_semitones", 0.0) or 0.0)
        fails = []
        if en_en - en_st < 0.08:
            fails.append("dropped_line")
        if (en_en - ko_en) * 1000.0 < -150:
            fails.append("early_end")
        elif (en_en - ko_en) * 1000.0 > 150:
            fails.append("late_end")
        if ko_g in {"M", "F"} and en_g in {"M", "F"} and ko_g != en_g:
            fails.append("gender_mismatch")
        ko_age = age_band_from_f0(ko_f0, ko_g)
        en_age = age_band_from_f0(en_f0, en_g)
        if ko_age != "unknown" and en_age != "unknown" and ko_age != en_age:
            fails.append("age_mismatch")
        if abs(en_rms - ko_rms) > 6.0:
            fails.append("intensity_mismatch")
        rw_note = seg.get("rewrite_note") or {}
        has_valid_note = rw_note.get("verdict") in {"faithful", "context-equivalent"} and bool(
            rw_note.get("judge_justification") or rw_note.get("justification")
        )
        if tgt_text and heard and word_overlap(tgt_text, heard) < 0.78 and not has_valid_note:
            fails.append("meaning_drift")
        low_hyp = (heard or "").lower()
        for noun in extract_proper_nouns(tgt_text):
            token = re.sub(r"[-\s]+", " ", noun.lower())
            if token and token not in re.sub(r"[-\s]+", " ", low_hyp) and heard:
                fails.append("mispronounced_name")
                break
        if abs(stretch - 1.0) > 1e-6:
            fails.append("time_stretch")
        if abs(pitch) > 1e-6:
            fails.append("pitch_shift")
        if ko_pauses and not en_pauses:
            fails.append("missing_pause")
        if float(seg.get("truncated_s") or 0.0) > 0.05:
            fails.append("hard_cut")
        if show_dataset is not None:
            from autodub.layering.show_dataset import crosscheck_against_archive, glossary_consistency_flags

            fails.extend(
                glossary_consistency_flags(src_text, tgt_text, heard, show_dataset.load_glossary())
            )
            fails.extend(
                crosscheck_against_archive(
                    character_id=str(seg.get("character_id") or seg.get("speaker") or ""),
                    anchor_voice=str(seg.get("anchor_voice") or ""),
                    dub_f0=en_f0,
                    registry=show_dataset.load_characters(),
                    prior_lines=show_dataset.read_jsonl("lines.jsonl"),
                )
            )
            # Keep fail labels unique while preserving order.
            seen = set()
            fails = [f for f in fails if not (f in seen or seen.add(f))]
        for item in fails:
            taxonomy[item] = taxonomy.get(item, 0) + 1
        rows.append(
            {
                "line_id": lid,
                "src_start": ko_st,
                "src_end": ko_en,
                "dub_start": en_st,
                "dub_end": en_en,
                "start_delta_ms": round((en_st - ko_st) * 1000.0),
                "end_delta_ms": round((en_en - ko_en) * 1000.0),
                "src_f0": ko_f0,
                "dub_f0": en_f0,
                "src_gender": ko_g,
                "dub_gender": en_g,
                "src_age": ko_age,
                "dub_age": en_age,
                "src_rms_db": round(ko_rms, 2),
                "dub_rms_db": round(en_rms, 2),
                "src_syllables": count_syllables(src_text),
                "dub_syllables": count_syllables(tgt_text),
                "src_pauses": len(ko_pauses),
                "dub_pauses": len(en_pauses),
                "src_emotion": emotion_from_features(ko_rms, float(ko_feat.get("f0_p75") or 0) - float(ko_feat.get("f0_p25") or 0)),
                "dub_emotion": emotion_from_features(en_rms, float(en_feat.get("f0_p75") or 0) - float(en_feat.get("f0_p25") or 0)),
                "src_text": src_text,
                "dub_text": tgt_text,
                "back_asr": heard,
                "stretch_factor": stretch,
                "pitch_shift_semitones": pitch,
                "pass_all": not fails,
                "fails": fails,
            }
        )

    if leak["leak_detected"]:
        taxonomy["source_leak"] = taxonomy.get("source_leak", 0) + 1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "metadata_comparison.csv"
    txt_path = out_dir / "metadata_comparison.txt"
    json_path = out_dir / "scorecard.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                payload = dict(row)
                payload["fails"] = ";".join(row["fails"])
                writer.writerow(payload)
    passed = sum(1 for r in rows if r["pass_all"])
    lines = [
        f"=== SIDE-BY-SIDE {source_lang.upper()} vs {target_lang.upper()} METADATA REPORT ===",
        f"Total lines: {len(rows)}",
        f"All-column PASS: {passed}/{len(rows)}",
        f"Residual leak: {leak['residual_rms_db']} dB ({'LEAK' if leak['leak_detected'] else 'clean'})",
        f"No time-stretch: {all(abs(r['stretch_factor'] - 1.0) < 1e-9 for r in rows)}",
        f"No pitch-shift: {all(abs(r['pitch_shift_semitones']) < 1e-9 for r in rows)}",
        "",
        "--- ISSUE TAXONOMY ---",
    ]
    for key, count in sorted(taxonomy.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {key:24s}: {count}")
    lines.append("")
    lines.append(f"{'ID':12s} {'Src':13s} {'Dub':13s} {'EndMs':7s} {'F0':13s} {'G':5s} {'RMS':15s} | Fails")
    for row in rows:
        lines.append(
            f"{row['line_id']:12s} {row['src_start']:5.2f}-{row['src_end']:5.2f} "
            f"{row['dub_start']:5.2f}-{row['dub_end']:5.2f} {row['end_delta_ms']:+6d} "
            f"{(row['src_f0'] or 0):5.0f}->{(row['dub_f0'] or 0):<5.0f} "
            f"{row['src_gender']}>{row['dub_gender']} "
            f"{row['src_rms_db']:6.1f}->{row['dub_rms_db']:<6.1f} | {','.join(row['fails']) or 'PASS'}"
        )
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    scorecard = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "total_lines": len(rows),
        "pass_all": passed,
        "taxonomy": taxonomy,
        "residual": leak,
        "no_time_stretch": all(abs(r["stretch_factor"] - 1.0) < 1e-9 for r in rows) if rows else True,
        "no_pitch_shift": all(abs(r["pitch_shift_semitones"]) < 1e-9 for r in rows) if rows else True,
        "rows": rows,
        "csv": str(csv_path),
        "txt": str(txt_path),
    }
    json_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8")
    scorecard["json"] = str(json_path)
    return scorecard
