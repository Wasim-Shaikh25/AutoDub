#!/usr/bin/env python3
"""Independent v4 comparator with TRUE faster-whisper small Back-ASR + v3 side-by-side scorecard."""
import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import wave
from collections import Counter
from pathlib import Path

import numpy as np

PASS_START_DRIFT_MS = 250.0
PASS_END_DRIFT_MS = 350.0
PASS_DUR_RATIO = (0.70, 1.35)
PASS_INTENSITY_DB = 4.0
SILENT_DB = -50.0
F0_GENDER_SPLIT_HZ = 165.0
BG_RMS_TOL_DB = 1.5
BG_CORR_MIN = 0.90
ASR_OVERLAP_MIN = 0.75

NUM_WORDS = {"24": "twenty four", "30": "thirty", "10": "ten", "20": "twenty"}


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return x.reshape(-1, ch).mean(axis=1), sr


def rms_db(x):
    if x.size == 0:
        return -120.0
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12))


def slice_time(x, sr, a, b):
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    return x[i0:i1] if i1 > i0 else x[0:0]


def f0_median(x, sr, fmin=70.0, fmax=400.0):
    if x.size < int(0.08 * sr):
        return None
    step = max(1, int(round(sr / 8000)))
    y = x[::step].astype(np.float64)
    fs = sr / step
    frame = int(0.040 * fs)
    hop = int(0.020 * fs)
    if frame < 32 or y.size < frame:
        return None
    lag_min = max(1, int(fs / fmax))
    lag_max = min(frame - 1, int(fs / fmin))
    nfft = 1 << int(np.ceil(np.log2(2 * frame)))
    win = np.hanning(frame)
    f0s = []
    for start in range(0, y.size - frame + 1, hop):
        fr = y[start:start + frame]
        fr = fr - fr.mean()
        if math.sqrt(float(np.mean(fr * fr))) < 0.005:
            continue
        spec = np.fft.rfft(fr * win, nfft)
        ac = np.fft.irfft(spec * np.conj(spec), nfft)[:frame]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min:lag_max + 1]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        if float(seg[k]) < 0.45:
            continue
        lag = lag_min + k
        if 1 <= lag < frame - 1:
            a0, b0, c0 = ac[lag - 1], ac[lag], ac[lag + 1]
            denom = a0 - 2 * b0 + c0
            if denom != 0:
                lag = lag + 0.5 * (a0 - c0) / denom
        if lag > 0:
            f0s.append(fs / lag)
    return float(np.median(f0s)) if f0s else None


def gender_of(f0):
    if f0 is None:
        return "U"
    return "M" if f0 < F0_GENDER_SPLIT_HZ else "F"


def normalize_words(text):
    t = text.lower()
    t = re.sub(r"park\s+[gk]?wang[\s\-]*y[eoau]+[lr]?['’]?s?", "park wangyul", t)
    t = re.sub(r"park\s+one[\s\-]*y[eoau]+[lr]?['’]?s?", "park wangyul", t)
    t = t.replace("-", " ")
    t = re.sub(r"[^a-z0-9'\s]", " ", t)
    words = []
    for w in t.split():
        w = w.strip("'")
        if not w:
            continue
        if w in NUM_WORDS:
            words.extend(NUM_WORDS[w].split())
        else:
            words.append(w)
    return words


def detect_repetition(words):
    if len(words) < 3:
        return False
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    if len(words) >= 6:
        bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
        if (1.0 - len(set(bigrams)) / len(bigrams)) > 0.40:
            return True
    return False


def word_overlap(ref_text, hyp_text):
    rw = normalize_words(ref_text)
    hw = normalize_words(hyp_text)
    if not rw:
        return 1.0
    if not hw:
        return 0.0
    rc, hc = Counter(rw), Counter(hw)
    common = sum((rc & hc).values())
    r = common / len(rw)
    p = common / len(hw)
    return round(2.0 * r * p / (r + p), 4) if (r + p) > 0 else 0.0


def resample_wav_16k(in_wav_path, out_wav_path):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", in_wav_path, "-ar", "16000", "-ac", "1", out_wav_path],
        check=True
    )


def bg_intactness(orig, dub, sr, intervals):
    n = min(len(orig), len(dub))
    orig, dub = orig[:n], dub[:n]
    mask = np.ones(n, dtype=bool)
    pad = int(0.15 * sr)
    for a, b in intervals:
        i0 = max(0, int(round(a * sr)) - pad)
        i1 = min(n, int(round(b * sr)) + pad)
        mask[i0:i1] = False
    o_bg, d_bg = orig[mask], dub[mask]
    bg_sec = len(o_bg) / sr
    o_db, d_db = rms_db(o_bg), rms_db(d_bg)
    rms_diff = d_db - o_db

    frame = int(0.050 * sr)
    nf = len(o_bg) // frame
    if nf >= 4:
        oe = np.sqrt(np.mean(o_bg[:nf * frame].reshape(nf, frame) ** 2, axis=1))
        de = np.sqrt(np.mean(d_bg[:nf * frame].reshape(nf, frame) ** 2, axis=1))
        env_corr = float(np.corrcoef(oe, de)[0, 1]) if np.std(oe) > 0 and np.std(de) > 0 else 0.0
    else:
        env_corr = 0.0

    samp_corr = float(np.corrcoef(o_bg, d_bg)[0, 1]) if np.std(o_bg) > 0 and np.std(d_bg) > 0 else 0.0
    return {
        "bg_seconds": round(bg_sec, 2),
        "orig_bg_rms_db": round(o_db, 2),
        "dub_bg_rms_db": round(d_db, 2),
        "bg_rms_diff_db": round(rms_diff, 2),
        "bg_env_corr": round(env_corr, 3),
        "bg_sample_corr": round(samp_corr, 3),
        "bg_rms_pass": abs(rms_diff) <= BG_RMS_TOL_DB,
        "bg_corr_pass": env_corr >= BG_CORR_MIN,
    }


def check_korean_leakage(asr, dub16, sr16, all_dubbed_intervals):
    """Run Korean ASR over non-dubbed regions of final mix to verify zero Korean speech leakage."""
    masked = dub16.copy()
    pad = int(0.15 * sr16)
    for a, b in all_dubbed_intervals:
        i0 = max(0, int(round(a * sr16)) - pad)
        i1 = min(len(masked), int(round(b * sr16)) + pad)
        masked[i0:i1] = 0.0
    segs, _ = asr.transcribe(masked, language="ko", beam_size=2, vad_filter=True)
    leaks = []
    for s in segs:
        txt = s.text.strip()
        nsp = float(getattr(s, "no_speech_prob", 0.0) or 0.0)
        alp = float(getattr(s, "avg_logprob", -0.5) or -0.5)
        # Count Hangul characters
        hangul = re.findall(r"[\uac00-\ud7a3]", txt)
        if len(hangul) >= 3 and nsp < 0.50 and alp > -0.85:
            leaks.append({
                "start": round(float(s.start), 2),
                "end": round(float(s.end), 2),
                "text": txt,
                "no_speech_prob": round(nsp, 3),
                "avg_logprob": round(alp, 3),
            })
    return leaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-wav", required=True)
    ap.add_argument("--dub-wav", required=True)
    ap.add_argument("--dub-fg-wav", required=True)
    ap.add_argument("--sync-report", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_x, sr = read_wav(args.orig_wav)
    dub_x, dsr = read_wav(args.dub_wav)
    fg_x, fsr = read_wav(args.dub_fg_wav)
    assert sr == dsr == fsr

    sync = json.loads(Path(args.sync_report).read_text(encoding="utf-8"))
    segs = sync["segments"]
    uncov_segs = sync.get("uncovered_segments") or []

    from faster_whisper import WhisperModel
    asr = WhisperModel("small", device="cpu", compute_type="int8")

    with tempfile.TemporaryDirectory() as td:
        fg16_path = os.path.join(td, "fg16.wav")
        dub16_path = os.path.join(td, "dub16.wav")
        resample_wav_16k(args.dub_fg_wav, fg16_path)
        resample_wav_16k(args.dub_wav, dub16_path)
        fg16, sr16 = read_wav(fg16_path)
        dub16, _ = read_wav(dub16_path)

        rows = []
        fail_counts = Counter()
        for seg in segs:
            did = seg["dialogue_id"]
            s0, s1 = seg["snap_start"], seg["snap_end"]
            p_end = seg["placed_end"]
            cue_s0, cue_s1 = seg["cue_start"], seg["cue_end"]

            clip16 = slice_time(fg16, sr16, s0, p_end)
            res_segs, _ = asr.transcribe(clip16, language="en", beam_size=2, vad_filter=False)
            heard = " ".join(x.text.strip() for x in res_segs).strip()

            ov_ref = word_overlap(seg["ref_text"], heard)
            ov_tts = word_overlap(seg["tts_text"], heard)
            ov = max(ov_ref, ov_tts)
            has_rep = detect_repetition(normalize_words(heard))
            asr_pass = (bool(heard) and ov >= ASR_OVERLAP_MIN and not has_rep)

            raw_dur = seg["raw_dur"]
            placed_dur = seg["placed_dur"]
            trunc_s = seg.get("truncated_s", 0.0)
            runaway_hard_cut = (raw_dur > 1.7 * max(placed_dur, 0.25)) or (trunc_s > 0.05)

            fg_seg = slice_time(fg_x, sr, s0, p_end)
            dub_seg = slice_time(dub_x, sr, s0, p_end)
            orig_seg = slice_time(orig_x, sr, s0, s1)
            fg_db = rms_db(fg_seg)
            dub_db = rms_db(dub_seg)
            orig_db = rms_db(orig_seg)

            silent_dropout = fg_db < SILENT_DB
            start_drift_ms = round((s0 - cue_s0) * 1000.0, 1)
            end_drift_ms = round((p_end - cue_s1) * 1000.0, 1)
            dur_ratio = round(placed_dur / max(0.1, cue_s1 - cue_s0), 3)

            target_db = seg.get("target_rms_db", orig_db)
            intensity_diff_vs_target = round(fg_db - target_db, 2)
            intensity_diff_vs_orig = round(dub_db - orig_db, 2)
            intensity_pass = (abs(intensity_diff_vs_target) <= PASS_INTENSITY_DB) and (abs(intensity_diff_vs_orig) <= 5.0)

            dub_f0 = f0_median(fg_seg, sr)
            dub_g = gender_of(dub_f0)
            orig_f0 = seg["orig_f0_hz"]
            orig_g = seg["orig_gender"]
            borderline = (orig_f0 is not None and 155.0 <= orig_f0 <= 175.0)
            gender_pass = (orig_g == "U" or dub_g == "U" or orig_g == dub_g or borderline)

            fails = []
            if silent_dropout: fails.append("silent_dropout")
            if not asr_pass: fails.append("asr_fail")
            if has_rep: fails.append("repetition_loop")
            if runaway_hard_cut: fails.append("runaway_hard_cut")
            if abs(start_drift_ms) > PASS_START_DRIFT_MS: fails.append("start_drift")
            if abs(end_drift_ms) > PASS_END_DRIFT_MS: fails.append("end_drift")
            if not (PASS_DUR_RATIO[0] <= dur_ratio <= PASS_DUR_RATIO[1]): fails.append("dur_ratio")
            if not intensity_pass: fails.append("intensity")
            if not gender_pass: fails.append("gender")

            core_fails = [f for f in fails if f not in ("end_drift", "dur_ratio")]
            for f in fails:
                fail_counts[f] += 1

            rows.append({
                "dialogue_id": did,
                "is_split_turn": seg.get("is_split_turn", False),
                "source_ids": seg["source_ids"],
                "ref_text": seg["ref_text"],
                "tts_text": seg["tts_text"],
                "rewritten": seg.get("rewritten", False),
                "heard_small": heard,
                "asr_word_overlap": ov,
                "has_repetition": has_rep,
                "asr_pass": asr_pass,
                "runaway_hard_cut": runaway_hard_cut,
                "silent_dropout": silent_dropout,
                "snap_start": s0,
                "placed_end": p_end,
                "cue_start": cue_s0,
                "cue_end": cue_s1,
                "raw_dur": raw_dur,
                "placed_dur": placed_dur,
                "stretch_factor": seg["stretch_factor"],
                "pitch_shift_semitones": seg.get("pitch_shift_semitones", 0.0),
                "truncated_s": trunc_s,
                "start_drift_ms": start_drift_ms,
                "end_drift_ms": end_drift_ms,
                "dur_ratio": dur_ratio,
                "orig_mix_rms_db": round(orig_db, 2),
                "dub_mix_rms_db": round(dub_db, 2),
                "dub_fg_rms_db": round(fg_db, 2),
                "target_rms_db": target_db,
                "orig_f0_hz": orig_f0,
                "orig_gender": orig_g,
                "dub_f0_hz": None if dub_f0 is None else round(dub_f0, 1),
                "dub_gender": dub_g,
                "anchor_used": seg["anchor_used"],
                "attempts": seg["attempts"],
                "fails": fails,
                "core_pass": len(core_fails) == 0,
                "strict_pass": len(fails) == 0,
            })

        # Evaluate uncovered-speech lines independently too
        uncov_rows = []
        for u in uncov_segs:
            ua, ub = u["placed_start"], u["placed_end"]
            clip16 = slice_time(fg16, sr16, ua, ub)
            res_segs, _ = asr.transcribe(clip16, language="en", beam_size=2, vad_filter=False)
            heard = " ".join(x.text.strip() for x in res_segs).strip()
            ov = word_overlap(u["tts_text"], heard)
            fg_seg = slice_time(fg_x, sr, ua, ub)
            uncov_rows.append({
                "dialogue_id": u["dialogue_id"],
                "placed_start": ua,
                "placed_end": ub,
                "src_lang": u.get("src_lang"),
                "src_text": u.get("src_text"),
                "tts_text": u["tts_text"],
                "heard_small": heard,
                "asr_word_overlap": ov,
                "stretch_factor": u.get("stretch_factor", 1.0),
                "orig_vocals_rms_db": u.get("orig_vocals_rms_db"),
                "dub_fg_rms_db": round(rms_db(fg_seg), 2),
                "orig_f0_hz": u.get("orig_f0_hz"),
                "dub_f0_hz": None if f0_median(fg_seg, sr) is None else round(f0_median(fg_seg, sr), 1),
            })

        primary_intervals = [(min(r["cue_start"], r["snap_start"]), max(r["cue_end"], r["placed_end"])) for r in rows]
        all_intervals = primary_intervals + [(u["placed_start"], u["placed_end"]) for u in uncov_rows]
        bg_primary_mask = bg_intactness(orig_x, dub_x, sr, primary_intervals)
        bg_all_mask = bg_intactness(orig_x, dub_x, sr, all_intervals)
        korean_leaks = check_korean_leakage(asr, dub16, sr16, all_intervals)

    strict_pass_n = sum(1 for r in rows if r["strict_pass"])
    core_pass_n = sum(1 for r in rows if r["core_pass"])
    asr_pass_n = sum(1 for r in rows if r["asr_pass"])
    no_stretch = all(r["stretch_factor"] == 1.0 for r in rows) and all(u["stretch_factor"] == 1.0 for u in uncov_rows)
    med_end_ms = round(float(np.median([r["end_drift_ms"] for r in rows])), 1)
    med_fg_db = round(float(np.median([r["dub_fg_rms_db"] for r in rows])), 1)

    female_rows = [r for r in rows if r["orig_gender"] == "F"]
    female_summary = []
    for fr in female_rows:
        pct = None
        if fr["orig_f0_hz"] and fr["dub_f0_hz"]:
            pct = round((fr["dub_f0_hz"] - fr["orig_f0_hz"]) / fr["orig_f0_hz"] * 100.0, 1)
        female_summary.append({
            "dialogue_id": fr["dialogue_id"],
            "time": f"{fr['cue_start']:.2f}-{fr['cue_end']:.2f}",
            "orig_f0_hz": fr["orig_f0_hz"],
            "dub_f0_hz": fr["dub_f0_hz"],
            "pct_diff": pct,
            "pitch_shift_semitones": fr["pitch_shift_semitones"],
        })

    report = {
        "version": "v4",
        "total_sentences": len(rows),
        "strict_pass": strict_pass_n,
        "strict_fail": len(rows) - strict_pass_n,
        "core_pass": core_pass_n,
        "core_fail": len(rows) - core_pass_n,
        "asr_pass": asr_pass_n,
        "asr_fail": len(rows) - asr_pass_n,
        "median_end_drift_ms": med_end_ms,
        "median_fg_rms_db": med_fg_db,
        "no_time_stretch_confirmed": no_stretch,
        "fail_breakdown": dict(fail_counts),
        "female_f0_summary": female_summary,
        "bg_intactness_all_dubbed_mask": bg_all_mask,
        "bg_intactness_v3_primary_mask": bg_primary_mask,
        "korean_leakage_count": len(korean_leaks),
        "korean_leakages": korean_leaks,
        "timings_s": sync.get("timings_s"),
        "projection_64m07s": sync.get("projection_64m07s"),
        "rows": rows,
        "uncovered_rows": uncov_rows,
        "split_turn_rows": [r for r in rows if r["is_split_turn"]],
    }
    (out_dir / "comparison_report_v4.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "=== LAYERED DUB v4 COMPARISON REPORT (Independent faster-whisper small Back-ASR) ===",
        f"Sentences: {len(rows)} | Strict PASS/FAIL: {strict_pass_n}/{len(rows)-strict_pass_n} | "
        f"Core Quality PASS/FAIL: {core_pass_n}/{len(rows)-core_pass_n}",
        f"Back-ASR PASS: {asr_pass_n}/{len(rows)} | Median end drift: {med_end_ms:+.1f} ms | Median FgDB: {med_fg_db} dBFS | No time-stretch: {no_stretch}",
        f"Loops: {fail_counts['repetition_loop']} | Hard-cuts: {fail_counts['runaway_hard_cut']} | Dropouts: {fail_counts['silent_dropout']} | Korean leaks: {len(korean_leaks)}",
        f"Fail breakdown: {dict(fail_counts)}",
        f"Background (all-dubbed mask, {bg_all_mask['bg_seconds']}s): RMS diff {bg_all_mask['bg_rms_diff_db']:+.2f} dB | Env corr: {bg_all_mask['bg_env_corr']:.3f} | Sample corr: {bg_all_mask['bg_sample_corr']:.3f}",
        f"Background (v3-primary mask, {bg_primary_mask['bg_seconds']}s): RMS diff {bg_primary_mask['bg_rms_diff_db']:+.2f} dB | Env corr: {bg_primary_mask['bg_env_corr']:.3f} | Sample corr: {bg_primary_mask['bg_sample_corr']:.3f}",
        "",
        "Female F0 Summary:",
        *[f"  {f['dialogue_id']} ({f['time']}s): orig={f['orig_f0_hz']}Hz -> dub={f['dub_f0_hz']}Hz ({f['pct_diff']:+.1f}%, shift={f['pitch_shift_semitones']:+.2f}st)" if f['pct_diff'] is not None else f"  {f['dialogue_id']}: N/A" for f in female_summary],
        "",
        f"{'ID':10s} {'Time':13s} {'OV':5s} {'Att':3s} {'Raw->Pl':11s} {'StMs':6s} {'EnMs':7s} {'FgDB':6s} {'G(O->D)':7s} {'F0(O->D)':11s} {'Status':8s} | Fails",
        "-" * 120,
    ]
    for r in rows:
        st = "PASS" if r["strict_pass"] else ("CORE_OK" if r["core_pass"] else "FAIL")
        f0s = f"{r['orig_f0_hz'] or 0:.0f}->{r['dub_f0_hz'] or 0:.0f}"
        lines.append(
            f"{r['dialogue_id']:10s} {r['snap_start']:5.2f}-{r['placed_end']:5.2f}  "
            f"{r['asr_word_overlap']:4.2f}  {r['attempts']:2d}  {r['raw_dur']:4.2f}->{r['placed_dur']:4.2f}s "
            f"{r['start_drift_ms']:+5.0f}  {r['end_drift_ms']:+6.0f}  {r['dub_fg_rms_db']:5.1f}  "
            f"{r['orig_gender']}->{r['dub_gender']:4s} {f0s:11s} {st:8s} | {','.join(r['fails']) or '-'}"
        )
        lines.append(f"   REF : {r['ref_text']}")
        if r["rewritten"]:
            lines.append(f"   TTS*: {r['tts_text']}")
        lines.append(f"   HEARD: {r['heard_small']}")

    if uncov_rows:
        lines.extend(["", f"=== UNCOVERED SPEECH LINES ({len(uncov_rows)}) ==="])
        for u in uncov_rows:
            lines.append(
                f"{u['dialogue_id']:10s} {u['placed_start']:5.2f}-{u['placed_end']:5.2f} ov={u['asr_word_overlap']:.2f} "
                f"db={u['dub_fg_rms_db']:.1f}(orig={u['orig_vocals_rms_db']}) f0={u['orig_f0_hz']}->{u['dub_f0_hz']} | "
                f"SRC({u['src_lang']}): {u['src_text']} -> TTS: {u['tts_text']} | HEARD: {u['heard_small']}"
            )

    txt = "\n".join(lines) + "\n"
    (out_dir / "comparison_report_v4.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
