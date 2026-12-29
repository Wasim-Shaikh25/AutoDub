#!/usr/bin/env python3
"""AutoDub v3.5 Side-by-Side Source vs Target Metadata Comparison (with Emotion Columns + Leak/Silence Sweeps)."""
from __future__ import annotations
import argparse, csv, json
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

    # 1s-sweep leak & silence checks (matching v3.2/v3.4: ignore soft-limiter peak clipping during active English speech!)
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

    rows = []
    issues = []
    for s in segs:
        fails = []
        if not s["meaning_gate_pass"]: fails.append("MEANING")
        if not s["gate_b"]: fails.append("BACK_ASR")
        if not s["gate_c"]: fails.append("GENDER")
        if not s["gate_cut"]: fails.append("TRUNC")
        if not s["gate_end"]: fails.append("TIMING")
        if s.get("utmos") is not None and s["utmos"] < 3.4: fails.append("ROBOTIC")
        if s["orig_age_band"] != s["dub_age_band"] and not ({s["orig_age_band"], s["dub_age_band"]} == {"adult", "teen"}):
            fails.append("AGE")
        if not s.get("emo_pass", True): fails.append("EMOTION")

        kf0 = s.get("orig_f0_hz") or 0.0
        ef0 = s.get("dub_f0_hz") or 0.0
        df0 = round(((ef0 - kf0) / kf0) * 100.0, 1) if kf0 > 0 and ef0 > 0 else 0.0
        for f in fails:
            issues.append({"type": f, "ts": f"{s['ko_active_start']:.1f}s({s['dialogue_id']})"})

        rows.append({
            "line_id": s["dialogue_id"],
            "char_id": s["character_id"],
            "ko_start": s["ko_active_start"], "ko_end": s["ko_active_end"],
            "en_start": s["placed_start"], "en_end": s["placed_end"],
            "end_delta_ms": s["end_delta_ms"],
            "ko_f0_med": kf0, "en_f0_med": ef0, "f0_diff_pct": df0,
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

    all_pass = sum(1 for r in rows if r["fails"] == "PASS")
    core_pass = sum(1 for r in rows if not any(x in r["fails"] for x in ("MEANING", "BACK_ASR", "GENDER", "TRUNC")))
    within150 = sum(1 for r in rows if abs(r["end_delta_ms"]) <= 150)
    emo_ok = sum(1 for r in rows if r["emo_pass"])
    ser_ok = sum(1 for r in rows if r["emo_cat_match"])
    inten_ok = sum(1 for r in rows if r["arousal_delta"] <= 0.20 and r["valence_delta"] <= 0.28)
    med_end = int(np.median([r["end_delta_ms"] for r in rows])) if rows else 0
    mean_cos = float(np.mean([r["emo_emb_cos"] for r in rows])) if rows else 0.0
    mean_aro = float(np.mean([r["arousal_delta"] for r in rows])) if rows else 0.0

    lines_out = [
        f"=== SIDE-BY-SIDE SOURCE vs TARGET METADATA REPORT ({args.label}) ===",
        f"Total lines: {len(rows)} | Strict All-Column PASS: {all_pass}/{len(rows)} | Core PASS: {core_pass}/{len(rows)} | Within +/-150ms: {within150}/{len(rows)} | Median End Delta: {med_end:+d} ms",
        f"Emotion PASS: {emo_ok}/{len(rows)} | Emotion Cat Match: {ser_ok}/{len(rows)} | Intensity Match: {inten_ok}/{len(rows)} | Mean EmoCos: {mean_cos:.3f} | Mean dArousal: {mean_aro:.3f}",
        f"1s-Sweep Source Leaks: {len(leak_windows)} | 1s-Sweep Silence Windows: {len(silence_windows)} | Characters: {rep.get('character_count')} | Elapsed: {rep.get('elapsed_s')}s (L3={rep.get('l3_elapsed_s')}s)",
        "",
        "--- ISSUE TAXONOMY ---",
    ]
    by_t = {}
    for it in issues:
        by_t.setdefault(it["type"], []).append(it["ts"])
    for k, v in sorted(by_t.items(), key=lambda kv: -len(kv[1])):
        lines_out.append(f"  {k:16s}: {len(v):2d} | {', '.join(v[:8])}" + (f" (+{len(v)-8} more)" if len(v) > 8 else ""))
    if not by_t:
        lines_out.append("  (none)")
    lines_out.append("")
    lines_out.append("ID         Char         Ko(s)       EnMs  G   Age(K->E)     EmoTarget   SER(K->E)  Cos   dAro  UTMOS OV   | Fails")
    lines_out.append("-" * 124)
    for r in rows:
        ut_s = f"{r['utmos']:4.2f}" if r["utmos"] != "" else " n/a"
        lines_out.append(
            f"{r['line_id']:10s} {r['char_id']:12s} {r['ko_start']:5.1f}-{r['ko_end']:5.1f} {r['end_delta_ms']:+5d} "
            f"{r['ko_gender']}>{r['en_gender']} {r['ko_age']:6s}->{r['en_age']:<6s} "
            f"{r['emo_target']:11s} {r['ko_ser_emo']:3s}->{r['en_ser_emo']:<3s}   "
            f"{r['emo_emb_cos']:4.2f}  {r['arousal_delta']:4.2f}  {ut_s}  {r['word_overlap']:4.2f} | {r['fails']}"
        )
    out_txt = Path(args.out_txt)
    out_txt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print("\n".join(lines_out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--orig-wav", required=True)
    ap.add_argument("--no-vocals", required=True)
    ap.add_argument("--dub-mix", required=True)
    ap.add_argument("--dub-fg", required=True)
    ap.add_argument("--report-json", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-txt", required=True)
    evaluate(ap.parse_args())
