#!/usr/bin/env python3
"""AutoDub v3.5.1 Side-by-Side Source vs Target Metadata Comparison.

Implements Wasim's timing rule:
- Running late (>150ms past Korean end) or overlapping/crossing into the next line or scene is a HARD FAIL.
- Ending early (English shorter than Korean window) PASSES timing (remaining time stays background-only;
  nothing after shifts) and is RED-MARKED with its UNFILLED gap in ms in both TXT and HTML reports.
- Keeps the original +/-150ms column (within_150ms) for reference.
"""
from __future__ import annotations
import argparse, csv, html, json, math
from pathlib import Path
import numpy as np
import soundfile as sf


def to_mono(x):
    return x if x.ndim == 1 else x.mean(axis=1)


def rms_db(x):
    return float(20.0 * np.log10(np.sqrt(float(np.mean(x ** 2))) + 1e-12))


def evaluate(args):
    rep = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
    segs = rep["segments"]
    orig, sr_orig = sf.read(args.orig_wav, dtype="float32")
    nv, sr = sf.read(args.no_vocals, dtype="float32")
    dm, _ = sf.read(args.dub_mix, dtype="float32")
    fg, _ = sf.read(args.dub_fg, dtype="float32")
    orig_m, nv_m, dm_m, fg_m = to_mono(orig), to_mono(nv), to_mono(dm), to_mono(fg)
    if sr_orig != sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr), int(sr_orig))
        orig_m = resample_poly(orig_m, int(sr) // g, int(sr_orig) // g).astype(np.float32)
    n = min(len(orig_m), len(nv_m), len(dm_m), len(fg_m))
    orig_m, nv_m, dm_m, fg_m = orig_m[:n], nv_m[:n], dm_m[:n], fg_m[:n]

    # 1s-sweep leak & silence checks (ignore soft-limiter peak clipping during active English speech)
    orig_voc_m = orig_m - nv_m
    leak_windows, silence_windows = [], []
    for sec in range(0, n // sr):
        a, b = sec * sr, (sec + 1) * sr
        ov_db = rms_db(orig_voc_m[a:b])
        df_db = rms_db(fg_m[a:b])
        res_db = rms_db(dm_m[a:b] - nv_m[a:b] - fg_m[a:b])
        if ov_db > -28.0 and df_db < -40.0 and res_db > -30.0:
            leak_windows.append(sec)
        if ov_db > -30.0 and df_db < -40.0:
            silence_windows.append(sec)

    # Global non-overlap / no-spillover check across sorted non-overlapping lines
    sorted_segs = sorted(segs, key=lambda x: float(x["placed_start"]))
    global_overlaps = []
    crosses_by_id = {}
    for i in range(len(sorted_segs) - 1):
        cur, nxt = sorted_segs[i], sorted_segs[i + 1]
        if cur.get("is_overlapping", False):
            continue
        ov_placed = round((float(cur["placed_end"]) - float(nxt["placed_start"])) * 1000.0)
        ov_cue = round((float(cur["placed_end"]) - float(nxt.get("snap_start", nxt["ko_active_start"]))) * 1000.0)
        if ov_placed > 5 or ov_cue > 5:
            crosses_by_id[cur["dialogue_id"]] = True
            global_overlaps.append(f"{cur['dialogue_id']}->{nxt['dialogue_id']}(+{max(ov_placed, ov_cue)}ms)")

    rows = []
    issues = []
    for s in segs:
        did = s["dialogue_id"]
        end_delta_ms = int(s["end_delta_ms"])
        late_ms = max(0, end_delta_ms)
        unfilled_gap_ms = max(0, -end_delta_ms)
        unfilled_flag = unfilled_gap_ms > 150
        within_150ms = abs(end_delta_ms) <= 150
        crosses_next = bool(s.get("crosses_next", False)) or bool(crosses_by_id.get(did, False))
        # v3.5.2 Wasim timing rule applied to the +/-150 ms column:
        # an EARLY end is a PASS when the start is within +/-150 ms, the end is not late,
        # the line does not overlap/cross the next line, and the meaning is complete (not truncated).
        # The early gap stays red-marked UNFILLED. The old strict +/-150 ms value is kept alongside.
        start_delta_ms = round((float(s["placed_start"]) - float(s.get("snap_start", s["ko_active_start"]))) * 1000.0)
        start_ok = abs(start_delta_ms) <= 150
        meaning_complete = bool(s["meaning_gate_pass"]) and bool(s["gate_b"]) and bool(s["gate_cut"])
        early_pass = (end_delta_ms < -150) and start_ok and (late_ms <= 150) and (not crosses_next) and meaning_complete
        within_150ms_wasim = bool(within_150ms or early_pass)
        gate_timing = (not crosses_next) and (late_ms <= 150) and bool(s["gate_cut"])

        fails = []
        if not s["meaning_gate_pass"]: fails.append("MEANING")
        if not s["gate_b"]: fails.append("BACK_ASR")
        if not s["gate_c"]: fails.append("GENDER")
        if not s["gate_cut"]: fails.append("TRUNC")
        if crosses_next: fails.append("OVERLAP")
        if late_ms > 150: fails.append("TIMING_LATE")
        if s.get("utmos") is not None and s["utmos"] < 3.4: fails.append("ROBOTIC")
        if s["orig_age_band"] != s["dub_age_band"] and not ({s["orig_age_band"], s["dub_age_band"]} == {"adult", "teen"}):
            fails.append("AGE")
        if not s.get("emo_pass", True): fails.append("EMOTION")
        # v3.5.3: pitch-distance gate. Dub median F0 more than 4 semitones from the source = FAIL.
        _kf, _ef = s.get("orig_f0_hz") or 0.0, s.get("dub_f0_hz") or 0.0
        pitch_st = round(12.0 * math.log2(_ef / _kf), 2) if (_kf > 0 and _ef > 0) else None
        gate_pitch = None if pitch_st is None else (abs(pitch_st) <= 4.0)
        if gate_pitch is False: fails.append("PITCH_DISTANCE")
        en_minus_ko_onset_ms = int(s.get("en_minus_ko_onset_ms", round((float(s["placed_start"]) - float(s["ko_active_start"])) * 1000.0)))
        en_minus_sub_onset_ms = int(s.get("en_minus_sub_onset_ms", round((float(s["placed_start"]) - float(s.get("start", s["ko_active_start"]))) * 1000.0)))
        internal_silence_ms = float(s.get("internal_silence_ms", 0.0))
        if en_minus_ko_onset_ms < -50: fails.append("EARLY_ONSET")
        if internal_silence_ms >= 80.0: fails.append("INTERNAL_SILENCE")

        kf0 = s.get("orig_f0_hz") or 0.0
        ef0 = s.get("dub_f0_hz") or 0.0
        df0 = round(((ef0 - kf0) / kf0) * 100.0, 1) if kf0 > 0 and ef0 > 0 else 0.0
        for f in fails:
            issues.append({"type": f, "ts": f"{s['ko_active_start']:.1f}s({did})"})

        rows.append({
            "line_id": did,
            "char_id": s["character_id"],
            "ko_start": s["ko_active_start"], "ko_end": s["ko_active_end"],
            "en_start": s["placed_start"], "en_end": s["placed_end"],
            "end_delta_ms": end_delta_ms,
            "within_150ms": within_150ms,
            "within_150ms_strict": within_150ms,
            "within_150ms_wasim": within_150ms_wasim,
            "start_delta_ms": start_delta_ms,
            "en_minus_ko_onset_ms": en_minus_ko_onset_ms,
            "en_minus_sub_onset_ms": en_minus_sub_onset_ms,
            "internal_silence_ms": internal_silence_ms,
            "early_pass_wasim": bool(early_pass),
            "late_ms": late_ms,
            "crosses_next": crosses_next,
            "gate_timing": gate_timing,
            "unfilled_flag": unfilled_flag,
            "unfilled_gap_ms": unfilled_gap_ms,
            "ko_f0_med": kf0, "en_f0_med": ef0, "f0_diff_pct": df0,
            "pitch_semitones": pitch_st, "gate_pitch": gate_pitch,
            "ko_gender": s["orig_gender"], "en_gender": s["dub_gender"],
            "ko_age": s["orig_age_band"], "en_age": s["dub_age_band"],
            "emo_target": s.get("target_emo_cat", "neutral"),
            "emo_intensity": s.get("target_intensity", 0.5),
            "ko_ser_emo": s.get("ko_ser_emo", "neu"), "en_ser_emo": s.get("dub_ser_emo", "neu"),
            "emo_cat_match": s.get("emo_cat_match", False),
            "ko_arousal": s.get("ko_arousal", 0.5), "en_arousal": s.get("dub_arousal", 0.5),
            "arousal_delta": s.get("arousal_delta", 0.0),
            "ko_valence": s.get("ko_valence", 0.5), "en_valence": s.get("dub_valence", 0.5),
            "valence_delta": s.get("valence_delta", 0.0),
            "emo_emb_cos": s.get("emo_emb_cos", 0.0),
            "f0_corr": s.get("f0_contour_corr", 0.0), "env_corr": s.get("env_contour_corr", 0.0),
            "emo_pass": s.get("emo_pass", False),
            "utmos": s["utmos"] if s.get("utmos") is not None else "",
            "mos_acoustic": s.get("mos_acoustic") or 0.0,
            "en_jitter_pct": s.get("en_jitter_pct") or 0.0,
            "word_overlap": s["word_overlap"],
            "tts_calls": s.get("tts_calls", 0),
            "engine": s.get("engine_used", ""),
            "pre_stack_verified": s.get("pre_stack_verified", False),
            "fails": ",".join(fails) if fails else "PASS",
        })

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # v3.5.3: preserved non-verbal lines (wordless vocalisations kept as the original audio) count as
    # PASS (preserved), not as missing dubs. Source: layered report 'nonverbal_bursts_preserved'.
    preserved_nv = []
    _dubbed_ids = {r["line_id"] for r in rows}
    for b in rep.get("nonverbal_bursts_preserved", []) or []:
        if b.get("preserve_original", True) is False:
            continue
        _lid = b.get("dialogue_id") or f"nonverbal_{len(preserved_nv) + 1}"
        if _lid in _dubbed_ids or any(x["line_id"] == _lid for x in preserved_nv):
            continue
        preserved_nv.append({"line_id": _lid, "start": b.get("start"), "end": b.get("end"),
                             "reason": b.get("reason", "nonverbal"), "scorecard": "PASS (preserved)"})

    all_pass = sum(1 for r in rows if r["fails"] == "PASS")
    core_pass = sum(1 for r in rows if not any(x in r["fails"] for x in ("MEANING", "BACK_ASR", "GENDER", "TRUNC", "OVERLAP", "TIMING_LATE", "EARLY_ONSET", "INTERNAL_SILENCE")))
    timing_pass = sum(1 for r in rows if r["gate_timing"])
    within150 = sum(1 for r in rows if r["within_150ms"])
    within150_wasim = sum(1 for r in rows if r["within_150ms_wasim"])
    # Remaining failing cells per column (what blocks 100%)
    col_fail = {
        "MEANING": [r["line_id"] for r in rows if "MEANING" in r["fails"]],
        "BACK_ASR": [r["line_id"] for r in rows if "BACK_ASR" in r["fails"]],
        "GENDER": [r["line_id"] for r in rows if "GENDER" in r["fails"]],
        "TRUNC": [r["line_id"] for r in rows if "TRUNC" in r["fails"]],
        "OVERLAP": [r["line_id"] for r in rows if "OVERLAP" in r["fails"]],
        "TIMING_LATE": [r["line_id"] for r in rows if "TIMING_LATE" in r["fails"]],
        "PM150_WASIM": [r["line_id"] for r in rows if not r["within_150ms_wasim"]],
        "PM150_STRICT": [r["line_id"] for r in rows if not r["within_150ms_strict"]],
        "EMOTION": [r["line_id"] for r in rows if "EMOTION" in r["fails"]],
        "ROBOTIC": [r["line_id"] for r in rows if "ROBOTIC" in r["fails"]],
        "AGE": [r["line_id"] for r in rows if "AGE" in r["fails"]],
        "EARLY_ONSET": [r["line_id"] for r in rows if "EARLY_ONSET" in r["fails"]],
        "INTERNAL_SILENCE": [r["line_id"] for r in rows if "INTERNAL_SILENCE" in r["fails"]],
        "PITCH_DISTANCE": [r["line_id"] for r in rows if "PITCH_DISTANCE" in r["fails"]],
    }
    unfilled_cnt = sum(1 for r in rows if r["unfilled_flag"])
    late_cnt = sum(1 for r in rows if r["late_ms"] > 150)
    emo_ok = sum(1 for r in rows if r["emo_pass"])
    ser_ok = sum(1 for r in rows if r["emo_cat_match"])
    inten_ok = sum(1 for r in rows if r["arousal_delta"] <= 0.20 and r["valence_delta"] <= 0.28)
    med_end = int(np.median([r["end_delta_ms"] for r in rows])) if rows else 0
    mean_cos = float(np.mean([r["emo_emb_cos"] for r in rows])) if rows else 0.0
    mean_aro = float(np.mean([r["arousal_delta"] for r in rows])) if rows else 0.0

    lines_out = [
        f"=== SIDE-BY-SIDE SOURCE vs TARGET METADATA REPORT ({args.label}) ===",
        f"Total lines: {len(rows)} | All-Column PASS (Wasim Timing Rule): {all_pass}/{len(rows)} | Core PASS: {core_pass}/{len(rows)} | Timing PASS (No Late/Overlap): {timing_pass}/{len(rows)}",
        f"+/-150ms (Wasim rule: early end = PASS): {within150_wasim}/{len(rows)} | Reference strict +/-150ms: {within150}/{len(rows)} | Late (>150ms): {late_cnt} | Global Overlaps: {len(global_overlaps)} | [RED] UNFILLED Gaps (>150ms early): {unfilled_cnt}/{len(rows)} | Median End Delta: {med_end:+d} ms",
        f"Emotion PASS: {emo_ok}/{len(rows)} | Emotion Cat Match: {ser_ok}/{len(rows)} | Intensity Match: {inten_ok}/{len(rows)} | Mean EmoCos: {mean_cos:.3f} | Mean dArousal: {mean_aro:.3f}",
        f"1s-Sweep Source Leaks: {len(leak_windows)} | 1s-Sweep Silence Windows: {len(silence_windows)} | Characters: {rep.get('character_count')} | Elapsed: {rep.get('elapsed_s')}s (L3={rep.get('l3_elapsed_s')}s)",
        "",
        "--- ISSUE TAXONOMY ---",
    ]
    by_t = {}
    for it in issues:
        by_t.setdefault(it["type"], []).append(it["ts"])
    if not by_t:
        lines_out.append("  NONE (100% CLEAN!)")
    else:
        for k, v in sorted(by_t.items()):
            lines_out.append(f"  {k:12s} ({len(v):2d}): {', '.join(v[:12])}")
    if global_overlaps:
        lines_out.append(f"  GLOBAL_OVERLAPS: {', '.join(global_overlaps)}")
    lines_out.append("")
    lines_out.append("--- REMAINING FAILING CELLS PER COLUMN ---")
    for k, v in col_fail.items():
        lines_out.append(f"  {k:13s} fail {len(v):2d}/{len(rows)}: {', '.join(v) if v else '-'}")
    lines_out.append("")
    lines_out.append("--- PER-LINE TABLE ---")
    lines_out.append(f"{'ID':10s} {'Char':12s} {'EndMs':>6s} {'GapFlag':22s} {'Ko->EnF0':>13s} {'G':>3s} {'TargetEmo':10s} {'SER':7s} {'dAro':>5s} {'Cos':>5s} {'UTMOS':>5s} {'Calls':>5s} {'Fails'}")
    for r in rows:
        gap_str = f"[RED:UNFILLED -{r['unfilled_gap_ms']}ms]" if r["unfilled_flag"] else ("LATE!" if r["late_ms"] > 150 else "OK")
        lines_out.append(
            f"{r['line_id']:10s} {r['char_id']:12s} {r['end_delta_ms']:+6d} {gap_str:22s} "
            f"{r['ko_f0_med']:5.0f}->{r['en_f0_med']:5.0f}Hz {r['ko_gender']}>{r['en_gender']} "
            f"{r['emo_target']:10s} {r['ko_ser_emo']}>{r['en_ser_emo']:3s} "
            f"{r['arousal_delta']:5.2f} {r['emo_emb_cos']:5.2f} {str(r['utmos']):>5s} {r['tts_calls']:5d} {r['fails']}"
        )

    out_txt = Path(args.out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    for x in preserved_nv:
        lines_out.append(f"{x['line_id']:10s} {'nonverbal':12s} PASS (preserved): original audio kept ({x['reason']})")
    if preserved_nv:
        lines_out.append(f"Preserved non-verbal lines counted as PASS: {len(preserved_nv)}")
    out_txt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    summ = {
        "label": args.label, "n": len(rows), "all_col_pass": all_pass, "core_pass": core_pass,
        "timing_pass_no_late_overlap": timing_pass, "within_150ms_wasim": within150_wasim,
        "within_150ms_strict": within150, "late_gt_150ms": late_cnt, "global_overlaps": len(global_overlaps),
        "unfilled_red_gaps": unfilled_cnt, "emo_pass": emo_ok, "leaks": len(leak_windows),
        "characters": rep.get("character_count"), "failing_cells": col_fail,
        "nonverbal_preserved": len(preserved_nv),
        "nonverbal_preserved_lines": preserved_nv,
        "pass_including_preserved_nonverbal": all_pass + len(preserved_nv),
        "lines_including_preserved_nonverbal": len(rows) + len(preserved_nv),
    }
    out_txt.with_suffix(".scorecard.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")

    # HTML report with explicit RED styling for UNFILLED gaps and hard-FAIL badges
    out_html = Path(args.out_html) if getattr(args, "out_html", None) else out_txt.with_suffix(".html")
    html_rows = []
    for r in rows:
        if r["unfilled_flag"]:
            gap_td = f'<span style="color:#d32f2f;font-weight:bold;background:#ffebee;padding:2px 6px;border-radius:4px;">UNFILLED (-{r["unfilled_gap_ms"]}ms)</span>'
        elif r["late_ms"] > 150 or r["crosses_next"]:
            gap_td = f'<span style="color:#fff;font-weight:bold;background:#b71c1c;padding:2px 6px;border-radius:4px;">LATE/OVERLAP (+{r["late_ms"]}ms)</span>'
        else:
            gap_td = '<span style="color:#2e7d32;">OK (&plusmn;150ms)</span>'
        fail_td = '<span style="color:#2e7d32;font-weight:bold;">PASS</span>' if r["fails"] == "PASS" else f'<span style="color:#c62828;font-weight:bold;">{html.escape(r["fails"])}</span>'
        html_rows.append(
            f"<tr><td>{html.escape(r['line_id'])}</td><td>{html.escape(r['char_id'])}</td>"
            f"<td>{r['ko_start']:.2f}-{r['ko_end']:.2f}s</td><td>{r['en_start']:.2f}-{r['en_end']:.2f}s</td>"
            f"<td>{r['end_delta_ms']:+d}ms</td><td>{gap_td}</td>"
            f"<td>{r['ko_f0_med']:.0f}&rarr;{r['en_f0_med']:.0f}Hz</td><td>{r['ko_gender']}&gt;{r['en_gender']}</td>"
            f"<td>{html.escape(r['emo_target'])}</td><td>{r['ko_ser_emo']}&gt;{r['en_ser_emo']}</td>"
            f"<td>{r['arousal_delta']:.2f}</td><td>{r['valence_delta']:.2f}</td><td>{r['emo_emb_cos']:.2f}</td>"
            f"<td>{r['utmos']}</td><td>{r['tts_calls']}</td><td>{fail_td}</td></tr>"
        )
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>AutoDub v3.5.1 Report - {html.escape(args.label)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;}} table{{border-collapse:collapse;width:100%;font-size:13px;}} th,td{{border:1px solid #ddd;padding:5px 8px;text-align:left;}} th{{background:#f5f5f5;}}</style>
</head><body>
<h2>AutoDub v3.5.1 Metadata Report ({html.escape(args.label)})</h2>
<p><b>All-Column PASS:</b> {all_pass}/{len(rows)} | <b>Core PASS:</b> {core_pass}/{len(rows)} | <b>Timing PASS (No Late/Overlap):</b> {timing_pass}/{len(rows)} | <b>&plusmn;150ms (Wasim rule, early = PASS):</b> {within150_wasim}/{len(rows)} | <b>Strict &plusmn;150ms:</b> {within150}/{len(rows)} | <b>Global Overlaps:</b> {len(global_overlaps)} | <b>Late (&gt;150ms):</b> {late_cnt} | <span style="color:#d32f2f;font-weight:bold;">UNFILLED Gaps (red-marked): {unfilled_cnt}/{len(rows)}</span> | <b>Emotion PASS:</b> {emo_ok}/{len(rows)} | <b>Leaks:</b> {len(leak_windows)}</p>
<table><thead><tr><th>Line</th><th>Char</th><th>Ko Window</th><th>En Placed</th><th>End &Delta;</th><th>Gap / Timing</th><th>F0</th><th>G</th><th>Emo Target</th><th>SER</th><th>dAro</th><th>dVal</th><th>EmoCos</th><th>UTMOS</th><th>Calls</th><th>Status</th></tr></thead>
<tbody>{''.join(html_rows)}</tbody></table></body></html>"""
    out_html.write_text(html_doc, encoding="utf-8")
    print("\n".join(lines_out[:12]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-json", required=True)
    ap.add_argument("--orig-wav", required=True)
    ap.add_argument("--no-vocals", required=True)
    ap.add_argument("--dub-mix", required=True)
    ap.add_argument("--dub-fg", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-txt", required=True)
    ap.add_argument("--out-html", default=None)
    ap.add_argument("--label", default="v3.5.1")
    evaluate(ap.parse_args())
