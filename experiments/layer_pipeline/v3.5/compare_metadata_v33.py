#!/usr/bin/env python3
"""
AutoDub v3.3 Generic Side-by-Side Source vs Dub Metadata Comparator.
- Language-agnostic (no hardcoded show/proper-noun strings)
- Evaluates timing (-36dB active bounds), words/syllables, pauses, F0, gender, voted age,
  RMS, emotion (SER + acoustic + pitch/energy contour correlation), meaning/back-ASR,
  UTMOS + acoustic MOS + flatness + jitter, 1s leak & silence sweeps.
"""
import argparse, csv, json, math, re, sys
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

_STOP_CAPS = {
    "I", "The", "A", "An", "You", "We", "They", "He", "She", "It", "This", "That", "These", "Those",
    "In", "On", "At", "To", "For", "Of", "With", "From", "By", "And", "But", "Or", "So", "If", "No",
    "Yes", "Not", "My", "Your", "His", "Her", "Our", "Their", "What", "When", "Where", "Why", "How",
    "Who", "Which", "Hello", "Just", "Even", "Really", "Actually", "Because", "However", "Instead",
    "Here", "There", "Now", "Then", "After", "Before", "Since", "While", "Although", "Though",
    "Can", "Could", "Would", "Should", "Will", "Do", "Does", "Did", "Have", "Has", "Had", "Is", "Are",
    "Was", "Were", "Be", "Been", "Nobody", "Everyone", "Someone", "Anyone", "Nothing", "Everything",
    "Far", "More", "Less", "All", "Some", "Many", "Much", "Very", "Too", "Also", "Still", "Only",
}

def extract_proper_nouns(ref_text: str) -> list[str]:
    found = []
    for m in re.finditer(r"\b([A-Z][a-z]+(?:-[a-zA-Z][a-z]+|\s[A-Z][a-z]+)+)\b", ref_text):
        p = m.group(1)
        if p.split()[0] not in _STOP_CAPS:
            found.append(p)
    for m in re.finditer(r"(?<=[a-z0-9,;]\s)([A-Z][a-z]{2,}(?:-[a-z]+)?)\b", ref_text):
        w = m.group(1)
        if w not in _STOP_CAPS and not any(w in p for p in found):
            found.append(w)
    return list(dict.fromkeys(found))

def load_mono(path: Path):
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x, sr

def rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(r, 1e-6))

def active_rms_db(x: np.ndarray, sr: int, thresh_db: float = -38.0) -> float:
    hop = max(1, int(0.02 * sr))
    n = len(x) // hop
    if n == 0:
        return rms_db(x)
    act = [x[i*hop:(i+1)*hop] for i in range(n) if rms_db(x[i*hop:(i+1)*hop]) > thresh_db]
    return rms_db(np.concatenate(act)) if act else rms_db(x)

def speech_bounds_and_pauses(x: np.ndarray, sr: int, t0: float, thresh_db: float = -36.0, min_pause_ms: float = 180.0):
    hop = max(1, int(0.02 * sr))
    n = len(x) // hop
    if n == 0:
        return t0, t0, 0, []
    dbs = [rms_db(x[i*hop:(i+1)*hop]) for i in range(n)]
    act = [i for i, d in enumerate(dbs) if d > thresh_db]
    if not act:
        return t0, t0, 0, []
    st = t0 + act[0] * 0.02
    en = t0 + (act[-1] + 1) * 0.02
    pauses = []
    in_p = False
    p0 = 0
    for i in range(act[0], act[-1] + 1):
        if dbs[i] <= thresh_db and not in_p:
            p0, in_p = i, True
        elif dbs[i] > thresh_db and in_p:
            if (i - p0) * 20.0 >= min_pause_ms:
                pauses.append(round(t0 + p0 * 0.02, 2))
            in_p = False
    return round(st, 3), round(en, 3), len(pauses), pauses

def f0_and_artifacts(x: np.ndarray, sr: int):
    if len(x) < int(0.08 * sr) or rms_db(x) < -45.0:
        return dict(f0_med=0.0, f0_range=0.0, gender="unknown", flatness=1.0, jitter_pct=0.0, hnr_db=0.0, mos=1.0)
    y = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x.astype(np.float32)
    f0, _, _ = librosa.pyin(y, fmin=65.0, fmax=450.0, sr=16000, frame_length=1024, hop_length=256)
    valid = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 400.0)]
    if len(valid) >= 3:
        f0_med = float(np.median(valid))
        f0_range = max(0.0, float(np.percentile(valid, 90) - np.percentile(valid, 10)))
        periods = 1.0 / valid
        jitter_pct = float(100.0 * np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9))
    else:
        f0_med, f0_range, jitter_pct = 0.0, 0.0, 0.0
    gender = "F" if f0_med >= 170.0 else ("M" if f0_med > 0 else "U")
    sf_vals = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    rms_vals = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    act = rms_vals > (np.max(rms_vals) * 0.15 + 1e-6)
    flatness = float(np.median(sf_vals[act])) if np.any(act) else float(np.median(sf_vals))
    y_harm, y_perc = librosa.effects.hpss(y)
    hnr_db = float(10.0 * math.log10((float(np.mean(y_harm**2)) + 1e-12) / (float(np.mean(y_perc**2)) + 1e-12)))
    mos = 4.35 - max(0.0, (flatness - 0.015) * 28.0) - max(0.0, (jitter_pct - 2.2) * 0.18) - max(0.0, (4.0 - hnr_db) * 0.14)
    if f0_med == 0.0:
        mos = 1.5
    return dict(f0_med=round(f0_med, 1), f0_range=round(f0_range, 1), gender=gender,
                flatness=round(flatness, 5), jitter_pct=round(jitter_pct, 2), hnr_db=round(hnr_db, 1),
                mos=round(float(max(1.0, min(5.0, mos))), 2))

def word_overlap(ref: str, hyp: str) -> float:
    r = re.findall(r"[a-z0-9']+", ref.lower())
    h = re.findall(r"[a-z0-9']+", hyp.lower())
    if not r:
        return 1.0
    hc = {}
    for w in h:
        hc[w] = hc.get(w, 0) + 1
    hit = 0
    for w in r:
        if hc.get(w, 0) > 0:
            hit += 1
            hc[w] -= 1
    return round(hit / len(r), 2)

def evaluate(args):
    orig_mix, orig_sr_in = load_mono(Path(args.orig_wav))
    no_voc, sr = load_mono(Path(args.no_vocals))
    dub_mix, dm_sr = load_mono(Path(args.dub_mix))
    dub_fg, df_sr = load_mono(Path(args.dub_fg))
    if orig_sr_in != sr:
        orig_mix = librosa.resample(orig_mix, orig_sr=orig_sr_in, target_sr=sr)
    if dm_sr != sr:
        dub_mix = librosa.resample(dub_mix, orig_sr=dm_sr, target_sr=sr)
    if df_sr != sr:
        dub_fg = librosa.resample(dub_fg, orig_sr=df_sr, target_sr=sr)
    n = min(len(orig_mix), len(no_voc), len(dub_mix), len(dub_fg))
    orig_mix, no_voc, dub_mix, dub_fg = orig_mix[:n], no_voc[:n], dub_mix[:n], dub_fg[:n]
    orig_voc = orig_mix - no_voc
    dur_s = n / sr

    rep_data = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
    segs = rep_data.get("segments", [])
    en_asr = WhisperModel("small", device="cpu", compute_type="int8")

    rows = []
    issues = []
    def add_issue(itype, ts, detail):
        issues.append({"type": itype, "ts": ts, "detail": detail})

    for seg in segs:
        lid = seg["dialogue_id"]
        t0, t1 = float(seg["snap_start"]), float(seg["snap_end"])
        ts_lbl = f"{t0:.2f}-{t1:.2f}s ({lid})"
        i0 = max(0, int(round(max(0.0, t0 - 0.15) * sr)))
        i1 = min(n, int(round(min(dur_s, t1 + 0.60) * sr)))
        win_t0 = i0 / sr
        ko_seg = orig_voc[i0:i1]
        en_seg = dub_fg[i0:i1]

        ko_st, ko_en, ko_p, _ = speech_bounds_and_pauses(ko_seg, sr, win_t0)
        en_st, en_en, en_p, _ = speech_bounds_and_pauses(en_seg, sr, win_t0)
        st_delta = round((en_st - ko_st) * 1000)
        en_delta = round((en_en - ko_en) * 1000)
        ko_rms = round(active_rms_db(ko_seg, sr), 1)
        en_rms = round(active_rms_db(en_seg, sr), 1)
        ko_f = f0_and_artifacts(ko_seg, sr)
        en_f = f0_and_artifacts(en_seg, sr)

        # Back-ASR on placed dub_fg
        w16 = librosa.resample(en_seg, orig_sr=sr, target_sr=16000) if sr != 16000 else en_seg
        as_segs, _ = en_asr.transcribe(w16, language="en", beam_size=1, vad_filter=False)
        back_asr = " ".join(s.text.strip() for s in as_segs).strip()
        en_text = seg.get("tts_text", "")
        ov = word_overlap(en_text, back_asr)

        ko_g = seg.get("orig_gender", ko_f["gender"])
        en_g = seg.get("dub_gender", en_f["gender"])
        ko_age = seg.get("orig_age_band", "adult")
        en_age = seg.get("dub_age_band", "adult")
        utmos = seg.get("utmos")
        mos_eff = utmos if utmos is not None else en_f["mos"]
        f0_pct = round(100.0 * (en_f["f0_med"] - ko_f["f0_med"]) / ko_f["f0_med"], 1) if (ko_f["f0_med"] > 0 and en_f["f0_med"] > 0) else 0.0

        line_fails = []
        if en_rms < -45.0:
            line_fails.append("dropped_line"); add_issue("dropped_line", ts_lbl, "silent dub")
        if en_delta < -150:
            line_fails.append("early_end"); add_issue("early_end", ts_lbl, f"{en_delta:+d}ms")
        elif en_delta > 150:
            line_fails.append("late_end"); add_issue("late_end", ts_lbl, f"{en_delta:+d}ms")
        if ko_g in ("M", "F") and en_g in ("M", "F") and ko_g != en_g:
            line_fails.append("gender_mismatch"); add_issue("gender_mismatch", ts_lbl, f"{ko_g}->{en_g}")
        if ko_age != en_age:
            line_fails.append("age_mismatch"); add_issue("age_mismatch", ts_lbl, f"{ko_age}->{en_age}")
        if mos_eff < 3.4 or en_f["flatness"] > 0.04 or en_f["jitter_pct"] > 5.0:
            line_fails.append("robotic_voice"); add_issue("robotic_voice", ts_lbl, f"MOS={mos_eff} flat={en_f['flatness']} jit={en_f['jitter_pct']}%")
        if ov < 0.70:
            line_fails.append("low_back_asr"); add_issue("low_back_asr", ts_lbl, f"ov={ov}")
        # Generic proper noun check
        for pn in extract_proper_nouns(en_text):
            toks = [t for t in re.split(r"[-\s]+", pn.lower()) if len(t) >= 3]
            h_low = re.sub(r"[^a-z0-9\s]", " ", back_asr.lower())
            if toks and not any((t in h_low or (len(t) >= 4 and t[:4] in h_low)) for t in toks):
                line_fails.append("mispronounced_name"); add_issue("mispronounced_name", ts_lbl, f"{pn!r} -> {back_asr!r}")
        if re.search(r"[\uac00-\ud7a3\u4e00-\u9fff]", en_text):
            line_fails.append("mixed_script"); add_issue("mixed_script", ts_lbl, en_text)

        rows.append({
            "line_id": lid, "char_id": seg.get("character_id", ""), "anchor": seg.get("locked_anchor", ""),
            "ko_start": ko_st, "ko_end": ko_en, "en_start": en_st, "en_end": en_en,
            "start_delta_ms": st_delta, "end_delta_ms": en_delta,
            "ko_pauses": ko_p, "en_pauses": en_p,
            "ko_f0_med": ko_f["f0_med"], "en_f0_med": en_f["f0_med"], "f0_diff_pct": f0_pct,
            "ko_gender": ko_g, "en_gender": en_g, "ko_age": ko_age, "en_age": en_age,
            "ko_rms_db": ko_rms, "en_rms_db": en_rms,
            "ko_ser_emo": seg.get("ko_ser_emo", "neu"), "en_ser_emo": seg.get("en_ser_emo", "neu"),
            "ser_match": seg.get("ser_match", False),
            "pitch_corr": seg.get("pitch_corr", 0.0), "energy_corr": seg.get("energy_corr", 0.0),
            "utmos": utmos if utmos is not None else "", "mos_acoustic": en_f["mos"],
            "en_flatness": en_f["flatness"], "en_jitter_pct": en_f["jitter_pct"],
            "word_overlap": ov, "meaning_verdict": seg.get("meaning_verdict", "faithful"),
            "en_text": en_text, "back_asr_en": back_asr,
            "fails": ";".join(line_fails) if line_fails else "PASS",
        })

    # 1s-step leak & silence sweeps
    # Leak residual: dub_mix - no_voc - dub_fg (should be ~0 everywhere except soft-limiter peaks)
    residual = dub_mix - no_voc - dub_fg
    leak_windows = []
    silence_windows = []
    for sec in range(int(dur_s)):
        a, b = sec * sr, min(n, (sec + 1) * sr)
        ov_db = rms_db(orig_voc[a:b])
        df_db = rms_db(dub_fg[a:b])
        res_db = rms_db(residual[a:b])
        if ov_db > -28.0 and df_db < -40.0 and res_db > -30.0:
            leak_windows.append((sec, round(ov_db, 1), round(res_db, 1)))
        if ov_db > -30.0 and df_db < -40.0:
            silence_windows.append((sec, round(ov_db, 1), round(df_db, 1)))

    out_csv = Path(args.out_csv)
    out_txt = Path(args.out_txt)
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    within_150 = sum(1 for r in rows if abs(r["end_delta_ms"]) <= 150)
    strict_pass = sum(1 for r in rows if r["fails"] == "PASS")
    med_end = int(np.median([r["end_delta_ms"] for r in rows])) if rows else 0
    ser_ok = sum(1 for r in rows if r["ser_match"])
    lines_out = [
        f"=== SIDE-BY-SIDE SOURCE vs ENGLISH METADATA REPORT ({args.label}) ===",
        f"Total lines: {len(rows)} | Strict All-Column PASS: {strict_pass}/{len(rows)} | Within +/-150ms: {within_150}/{len(rows)} | Median End Delta: {med_end:+d} ms",
        f"SER Emotion Match: {ser_ok}/{len(rows)} | 1s-Sweep Source Leaks: {len(leak_windows)} | 1s-Sweep Silence Windows: {len(silence_windows)}",
        "",
        "--- ISSUE TAXONOMY ---",
    ]
    by_t = {}
    for it in issues:
        by_t.setdefault(it["type"], []).append(it["ts"])
    for k, v in sorted(by_t.items(), key=lambda kv: -len(kv[1])):
        lines_out.append(f"  {k:22s}: {len(v):2d} | {', '.join(v[:8])}" + (f" (+{len(v)-8} more)" if len(v) > 8 else ""))
    if not by_t:
        lines_out.append("  (none)")
    lines_out.append("")
    lines_out.append("ID        Char        Ko(s)       En(s)       EnMs  F0(K->E)   dF0%  G   Age(K->E)     Emo(K->E)  UTMOS MOS  Jit%  OV  | Fails")
    lines_out.append("-" * 135)
    for r in rows:
        ut_s = f"{r['utmos']:4.2f}" if r["utmos"] != "" else " n/a"
        lines_out.append(
            f"{r['line_id']:9s} {r['char_id']:11s} {r['ko_start']:5.1f}-{r['ko_end']:5.1f} {r['en_start']:5.1f}-{r['en_end']:5.1f} "
            f"{r['end_delta_ms']:+5d} {r['ko_f0_med']:5.0f}->{r['en_f0_med']:<4.0f} {r['f0_diff_pct']:+5.1f}% "
            f"{r['ko_gender']}>{r['en_gender']} {r['ko_age']:6s}->{r['en_age']:<6s} {r['ko_ser_emo']:3s}->{r['en_ser_emo']:<3s} "
            f"{ut_s}  {r['mos_acoustic']:4.2f} {r['en_jitter_pct']:4.2f} {r['word_overlap']:4.2f} | {r['fails']}"
        )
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
