#!/usr/bin/env python3
"""
Side-by-side Korean-vs-English metadata comparator & diagnostic tool (v3, v4, v3.1).
Covers every Korean line (subtitle lines + VAD/ASR uncovered Korean speech in original vocals),
1s-step full-clip Korean leak & silence sweeps, acoustic naturalness MOS + spectral flatness + jitter,
full issue taxonomy, and exports CSV + readable TXT next to the target MP4.
"""
import argparse, csv, json, math, re, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from faster_whisper import WhisperModel

HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
WORD_RE = re.compile(r"[a-z0-9']+")
PROPER_NOUNS = [("park", "wang"), ("burning", "sun"), ("korea",)]


def load_mono(path: Path):
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -90.0
    r = float(np.sqrt(np.mean(x * x) + 1e-12))
    return 20.0 * math.log10(r)


def peak_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -90.0
    p = float(np.max(np.abs(x)) + 1e-12)
    return 20.0 * math.log10(p)


def active_frames_mask(x: np.ndarray, sr: int, hop_ms: float = 20.0, thresh_db: float = -36.0):
    hop = max(1, int(sr * hop_ms / 1000.0))
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float32)
    frames = x[: n * hop].reshape(n, hop)
    e = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(e)
    return db > thresh_db, db


def active_rms_db(x: np.ndarray, sr: int, thresh_db: float = -38.0) -> float:
    mask, db = active_frames_mask(x, sr, 20.0, thresh_db)
    if not np.any(mask):
        return rms_db(x)
    hop = max(1, int(sr * 0.02))
    idx = np.where(mask)[0]
    chunks = [x[i * hop : (i + 1) * hop] for i in idx]
    cat = np.concatenate(chunks)
    return rms_db(cat)


def speech_bounds_and_pauses(x: np.ndarray, sr: int, t0: float, thresh_db: float = -36.0, min_pause_ms: float = 180.0):
    mask, db = active_frames_mask(x, sr, 20.0, thresh_db)
    if len(mask) == 0 or not np.any(mask):
        return t0, t0, 0, []
    idx = np.where(mask)[0]
    s_idx, e_idx = int(idx[0]), int(idx[-1])
    st = t0 + s_idx * 0.02
    en = t0 + (e_idx + 1) * 0.02
    # Internal pauses >= min_pause_ms between first and last active frame
    min_frames = int(round(min_pause_ms / 20.0))
    pauses = []
    run = 0
    run_start = 0
    for i in range(s_idx, e_idx + 1):
        if not mask[i]:
            if run == 0:
                run_start = i
            run += 1
        else:
            if run >= min_frames:
                pauses.append(round(t0 + (run_start + run / 2.0) * 0.02, 2))
            run = 0
    return round(st, 3), round(en, 3), len(pauses), pauses


def f0_and_artifacts(x: np.ndarray, sr: int):
    if len(x) < int(0.08 * sr) or rms_db(x) < -45.0:
        return dict(f0_med=0.0, f0_range=0.0, gender="unknown", age_band="unknown",
                    flatness=1.0, jitter_pct=0.0, hnr_db=0.0, mos=1.0,
                    f0_contour=np.zeros(0, dtype=np.float32), env_contour=np.zeros(0, dtype=np.float32),
                    emotion="neutral")
    # Downsample to 16k for fast, consistent librosa analysis
    y = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
    y = y.astype(np.float32)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=65.0, fmax=450.0, sr=16000, frame_length=1024, hop_length=256
    )
    valid = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 400.0)]
    if len(valid) >= 3:
        f0_med = float(np.median(valid))
        f0_p10, f0_p90 = float(np.percentile(valid, 10)), float(np.percentile(valid, 90))
        f0_range = max(0.0, f0_p90 - f0_p10)
        # Cycle-to-cycle relative jitter (%)
        periods = 1.0 / valid
        diffs = np.abs(np.diff(periods))
        jitter_pct = float(100.0 * np.mean(diffs) / (np.mean(periods) + 1e-9))
    else:
        f0_med, f0_range, jitter_pct = 0.0, 0.0, 0.0

    gender = "female" if f0_med >= 165.0 else ("male" if f0_med > 0 else "unknown")
    # Age band heuristic from F0 + spectral centroid
    cent = float(np.median(librosa.feature.spectral_centroid(y=y, sr=16000)))
    if gender == "female":
        age_band = "young" if f0_med >= 225.0 else ("adult" if f0_med >= 180.0 else "older")
    elif gender == "male":
        age_band = "young" if f0_med >= 145.0 else ("adult" if f0_med >= 115.0 else "older")
    else:
        age_band = "unknown"

    # Spectral flatness on active voiced speech
    sf_vals = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    rms_vals = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    act = rms_vals > (np.max(rms_vals) * 0.15 + 1e-6)
    flatness = float(np.median(sf_vals[act])) if np.any(act) else float(np.median(sf_vals))

    # Harmonic-to-Noise Ratio proxy via HPSS
    y_harm, y_perc = librosa.effects.hpss(y)
    e_h = float(np.mean(y_harm ** 2) + 1e-12)
    e_p = float(np.mean(y_perc ** 2) + 1e-12)
    hnr_db = float(10.0 * math.log10(e_h / e_p))

    # Naturalness MOS proxy (1.0 - 5.0): penalizes high spectral flatness, high jitter, low HNR
    # Calibrated so clean studio/Chatterbox speech scores ~3.8-4.4 and rubberband/robotic drops <3.2
    mos = 4.35
    mos -= max(0.0, (flatness - 0.015) * 28.0)          # phase-vocoder / buzz penalty
    mos -= max(0.0, (jitter_pct - 2.2) * 0.18)          # pitch instability / metallic warble penalty
    mos -= max(0.0, (4.0 - hnr_db) * 0.14)              # noise/hoarseness penalty
    if f0_med == 0.0:
        mos = 1.5
    mos = float(max(1.0, min(5.0, mos)))

    # Emotion tag from F0 range + energy
    act_db = active_rms_db(y, 16000)
    if act_db > -13.0 and f0_range > 80.0:
        emo = "excited/shout"
    elif f0_range > 75.0:
        emo = "expressive"
    elif act_db < -24.0:
        emo = "soft/calm"
    else:
        emo = "neutral"

    f0_clean = np.nan_to_num(f0, nan=f0_med if f0_med > 0 else 0.0).astype(np.float32)
    return dict(
        f0_med=round(f0_med, 1), f0_range=round(f0_range, 1), gender=gender, age_band=age_band,
        flatness=round(flatness, 5), jitter_pct=round(jitter_pct, 2), hnr_db=round(hnr_db, 1),
        mos=round(mos, 2), f0_contour=f0_clean, env_contour=rms_vals.astype(np.float32), emotion=emo
    )


def contour_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    n = 32
    a_r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
    b_r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)
    if np.std(a_r) < 1e-6 or np.std(b_r) < 1e-6:
        return 0.0
    return round(float(np.corrcoef(a_r, b_r)[0, 1]), 3)


def count_ko_syllables(text: str) -> int:
    return len(HANGUL_RE.findall(text or ""))


def count_en_syllables(text: str) -> int:
    words = WORD_RE.findall((text or "").lower())
    total = 0
    for w in words:
        groups = re.findall(r"[aeiouy]+", w)
        s = max(1, len(groups))
        if w.endswith("e") and s > 1:
            s -= 1
        total += s
    return total


def word_overlap(ref: str, hyp: str) -> float:
    rw = WORD_RE.findall((ref or "").lower())
    hw = WORD_RE.findall((hyp or "").lower())
    if not rw:
        return 1.0
    rset, hset = set(rw), set(hw)
    return round(len(rset & hset) / len(rset), 3)


def has_loop(text: str) -> bool:
    ws = WORD_RE.findall((text or "").lower())
    for n in (2, 3, 4):
        for i in range(len(ws) - 2 * n + 1):
            if ws[i : i + n] == ws[i + n : i + 2 * n]:
                return True
    return False


def discover_all_ko_lines(orig_vocals: np.ndarray, sr: int, dialogues: list, ko_model: WhisperModel):
    """Returns all 24 subtitle lines PLUS any uncovered Korean speech regions found in orig_vocals."""
    lines = []
    covered = []
    for i, d in enumerate(dialogues, 1):
        did = d.get("id") or f"sent_{i:04d}"
        s, e = float(d["start"]), float(d["end"])
        covered.append((s, e))
        lines.append({
            "line_id": did,
            "kind": "subtitle",
            "cue_start": s,
            "cue_end": e,
            "sub_en": d.get("text", ""),
        })

    # Discover uncovered speech windows in orig_vocals (> -32 dBFS for >= 0.45s outside covered windows)
    mask, db = active_frames_mask(orig_vocals, sr, 20.0, -32.0)
    uncovered = []
    in_run = False
    rs = 0
    for idx, act in enumerate(mask):
        t = idx * 0.02
        is_cov = any((cs - 0.15) <= t <= (ce + 0.15) for cs, ce in covered)
        if act and not is_cov:
            if not in_run:
                rs = idx; in_run = True
        else:
            if in_run:
                dur = (idx - rs) * 0.02
                if dur >= 0.45:
                    uncovered.append((rs * 0.02, idx * 0.02))
                in_run = False
    # Merge close uncovered windows (<0.4s apart)
    merged = []
    for s, e in uncovered:
        if merged and s - merged[-1][1] < 0.40:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Transcribe each uncovered region with Whisper ko; keep those with actual Korean speech
    u_idx = 0
    for s, e in merged:
        seg = orig_vocals[int(s * sr) : int(e * sr)]
        seg16 = librosa.resample(seg, orig_sr=sr, target_sr=16000).astype(np.float32)
        # Reject narrowband tonal SFX (e.g. phone ringback tone) and Whisper hallucinations
        flat_u = float(np.median(librosa.feature.spectral_flatness(y=seg16, n_fft=1024, hop_length=256)[0]))
        S_u = np.abs(librosa.stft(seg16, n_fft=1024, hop_length=256)) ** 2
        fr_u = librosa.fft_frequencies(sr=16000, n_fft=1024)
        sub550 = float(np.sum(S_u[fr_u <= 550.0, :])) / (float(np.sum(S_u)) + 1e-12)
        if sub550 > 0.85 and flat_u < 0.002:
            continue
        segs, info = ko_model.transcribe(seg16, language="ko", beam_size=5, vad_filter=True, condition_on_previous_text=False)
        HALLUC = ("구독", "좋아요", "알람", "시청해주셔서", "감사합니다", "mbc 뉴스", "이덕영")
        valid_parts = [x.text.strip() for x in segs if x.text.strip() and x.no_speech_prob <= 0.45 and x.avg_logprob >= -0.75 and not any(h in x.text.lower() for h in HALLUC)]
        txt = " ".join(valid_parts).strip()
        if HANGUL_RE.search(txt) and len(txt) >= 2:
            u_idx += 1
            lines.append({
                "line_id": f"uncov_{u_idx:03d}",
                "kind": "uncovered_ko",
                "cue_start": round(s, 3),
                "cue_end": round(e, 3),
                "sub_en": "",
                "ko_asr_pre": txt,
            })
    lines.sort(key=lambda r: r["cue_start"])
    return lines


def evaluate_version(ver: str, orig_wav_p: Path, no_vocals_p: Path, dub_mix_p: Path, dub_fg_p: Path,
                     sync_report_p: Path, dialogues: list, all_ko_lines: list,
                     ko_model: WhisperModel, en_model: WhisperModel, out_csv: Path, out_txt: Path,
                     ref_v3_fg: np.ndarray = None):
    orig, sr = load_mono(orig_wav_p)
    nv, _ = load_mono(no_vocals_p)
    dub_mix, _ = load_mono(dub_mix_p)
    dub_fg, _ = load_mono(dub_fg_p)
    n_min = min(len(orig), len(nv), len(dub_mix), len(dub_fg))
    orig, nv, dub_mix, dub_fg = orig[:n_min], nv[:n_min], dub_mix[:n_min], dub_fg[:n_min]
    orig_voc = orig - nv
    dur = n_min / sr

    sr_data = json.loads(sync_report_p.read_text()) if sync_report_p.exists() else {}
    seg_by_id = {s.get("dialogue_id"): s for s in sr_data.get("segments", [])}
    uncov_segs = sr_data.get("uncovered_segments", [])

    # Pre-resample 16k for ASR
    orig_voc_16 = librosa.resample(orig_voc, orig_sr=sr, target_sr=16000).astype(np.float32)
    dub_mix_16 = librosa.resample(dub_mix, orig_sr=sr, target_sr=16000).astype(np.float32)
    dub_fg_16 = librosa.resample(dub_fg, orig_sr=sr, target_sr=16000).astype(np.float32)

    rows = []
    taxonomy = {}
    def add_issue(itype: str, ts: str, detail: str):
        taxonomy.setdefault(itype, []).append({"ts": ts, "detail": detail})

    for ln in all_ko_lines:
        lid = ln["line_id"]
        c0, c1 = ln["cue_start"], ln["cue_end"]
        s0, s1 = int(c0 * sr), int(min(dur, c1) * sr)

        # Find corresponding report entry
        rep = seg_by_id.get(lid)
        if rep is None and ln["kind"] == "uncovered_ko":
            for u in uncov_segs:
                us = float(u.get("start", u.get("placed_start", -1)))
                ue = float(u.get("end", u.get("placed_end", -1)))
                if min(ue, c1) - max(us, c0) > 0.25:
                    rep = u; break

        # Exclude no_speech_skip cues (on-screen text with no spoken audio) from silence/coverage failures, but list them
        if rep and (rep.get("status") == "no_speech_skip" or rep.get("no_speech_skip")):
            rows.append({
                "version": ver, "line_id": lid, "kind": "no_speech_skip", "attempts": 0,
                "ko_start": round(c0, 3), "ko_end": round(c1, 3), "ko_dur": round(c1 - c0, 3),
                "en_start": round(c0, 3), "en_end": round(c0, 3), "en_dur": 0.0,
                "start_delta_ms": 0, "end_delta_ms": 0, "dur_ratio": 1.0,
                "ko_words": 0, "en_words": 0, "ko_sylls": 0, "en_sylls": 0, "ko_wps": 0.0, "en_wps": 0.0,
                "ko_pauses": 0, "ko_pause_pos": "", "en_pauses": 0, "en_pause_pos": "",
                "ko_f0_med": 0.0, "en_f0_med": 0.0, "ko_f0_range": 0.0, "en_f0_range": 0.0,
                "ko_gender": "none", "en_gender": "none", "ko_age": "none", "en_age": "none",
                "ko_rms_db": rep.get("orig_rms_db", -90.0), "en_rms_db": -90.0, "ko_peak_db": -90.0, "en_peak_db": -90.0,
                "ko_emotion": "none", "en_emotion": "none", "pitch_corr": 0.0, "energy_corr": 0.0,
                "src_asr_ko": rep.get("ko_asr", ""), "en_text": f"[NO_SPEECH_SKIP] {ln.get('sub_en', '')}",
                "back_asr_en": "", "semantic_sim": 1.0, "rewrite_verdict": "no_speech_skip", "rewrite_note": "No spoken audio in vocals stem", "ko_mos": 0.0, "en_mos": 0.0,
                "en_flatness": 0.0, "en_jitter_pct": 0.0, "pitch_shift_st": 0.0,
                "dub_coverage_pct": 100.0, "ko_leak_in_window": False, "pass_all": True, "fails": "no_speech_skip",
            })
            continue

        # Korean acoustic bounds & features from orig_voc
        ko_seg = orig_voc[s0:s1]
        ko_st, ko_en, ko_p_cnt, ko_p_pos = speech_bounds_and_pauses(ko_seg, sr, c0, -34.0)
        ko_dur = round(max(0.0, ko_en - ko_st), 3) if ko_en > ko_st else round(c1 - c0, 3)
        ko_feat = f0_and_artifacts(ko_seg, sr)
        ko_rms = round(active_rms_db(ko_seg, sr), 1)
        ko_peak = round(peak_db(ko_seg), 1)

        # Korean source ASR
        ko_16 = orig_voc_16[int(c0 * 16000) : int(min(dur, c1) * 16000)]
        if ln.get("ko_asr_pre"):
            ko_asr = ln["ko_asr_pre"]
        else:
            ks, _ = ko_model.transcribe(ko_16, language="ko", beam_size=1, vad_filter=False, condition_on_previous_text=False)
            ko_asr = " ".join(x.text.strip() for x in ks).strip()
        ko_words = len(ko_asr.split()) if ko_asr else 0
        ko_sylls = count_ko_syllables(ko_asr)
        ko_wps = round(ko_words / max(0.2, ko_dur), 2)

        # English dubbed speech window (use report placement if present, else cue window +/- 0.5s)
        if rep is not None:
            p0 = float(rep.get("placed_start", rep.get("snap_start", rep.get("start", c0))))
            p1 = float(rep.get("placed_end", rep.get("end", c1)))
            en_text = rep.get("tts_text") or rep.get("en_text") or rep.get("ref_text") or ln["sub_en"]
            pitch_st = float(rep.get("pitch_shift_semitones", 0.0) or 0.0)
            trunc_s = float(rep.get("truncated_s", 0.0) or 0.0)
            att = int(rep.get("attempts", 1) or 1)
        else:
            p0, p1 = c0, c1
            en_text = ""
            pitch_st, trunc_s, att = 0.0, 0.0, 0

        es0, es1 = int(max(0, p0) * sr), int(min(dur, p1) * sr)
        en_seg = dub_fg[es0:es1]
        en_st, en_en, en_p_cnt, en_p_pos = speech_bounds_and_pauses(en_seg, sr, max(0.0, p0), -36.0)
        en_dur = round(max(0.0, en_en - en_st), 3)
        en_feat = f0_and_artifacts(en_seg, sr)
        en_rms = round(active_rms_db(en_seg, sr), 1)
        en_peak = round(peak_db(en_seg), 1)

        # Coverage % of Korean active speech frames that have dubbed speech > -38 dBFS
        ko_mask, _ = active_frames_mask(ko_seg, sr, 20.0, -34.0)
        en_in_ko_mask, _ = active_frames_mask(dub_fg[s0:s1], sr, 20.0, -38.0)
        n_m = min(len(ko_mask), len(en_in_ko_mask))
        if n_m > 0 and np.any(ko_mask[:n_m]):
            cov_pct = round(100.0 * float(np.sum(ko_mask[:n_m] & en_in_ko_mask[:n_m])) / float(np.sum(ko_mask[:n_m])), 1)
        else:
            cov_pct = 100.0 if en_dur > 0.1 else 0.0

        # English Back-ASR on dubbed foreground clip
        if en_dur >= 0.12:
            e16 = dub_fg_16[int(max(0, p0) * 16000) : int(min(dur, p1) * 16000)]
            esegs, _ = en_model.transcribe(e16, language="en", beam_size=1, vad_filter=False, condition_on_previous_text=False)
            back_asr = " ".join(x.text.strip() for x in esegs).strip()
        else:
            back_asr = ""

        en_words = len(WORD_RE.findall(en_text.lower()))
        en_sylls = count_en_syllables(en_text)
        en_wps = round(en_words / max(0.2, en_dur), 2) if en_dur > 0.1 else 0.0
        sem_sim = word_overlap(en_text, back_asr) if en_text else (0.0 if ln["kind"] == "uncovered_ko" else 1.0)

        # Check Korean leak inside the FINAL MIX in this window
        m16 = dub_mix_16[int(c0 * 16000) : int(min(dur, c1) * 16000)]
        msegs, minfo = ko_model.transcribe(m16, beam_size=1, vad_filter=False, condition_on_previous_text=False)
        m_txt = " ".join(x.text.strip() for x in msegs).strip()
        ko_leak = m_txt if (minfo.language == "ko" and minfo.language_probability >= 0.45 and HANGUL_RE.search(m_txt)) else ""

        # Deltas & contour correlations
        st_delta_ms = round((en_st - ko_st) * 1000.0) if en_dur > 0.05 else -9999
        en_delta_ms = round((en_en - ko_en) * 1000.0) if en_dur > 0.05 else -9999
        dur_ratio = round(en_dur / max(0.15, ko_dur), 2)
        p_corr = contour_corr(ko_feat["f0_contour"], en_feat["f0_contour"])
        e_corr = contour_corr(ko_feat["env_contour"], en_feat["env_contour"])

        # Per-line pass/fail flags (strict 100% target)
        line_fails = []
        ts_lbl = f"{c0:.2f}-{c1:.2f}s ({lid})"
        if en_dur < 0.08 or cov_pct < 20.0:
            line_fails.append("dropped_line")
            add_issue("dropped_line", ts_lbl, f"cov={cov_pct}% en_dur={en_dur}s")
        else:
            if cov_pct < 55.0:
                line_fails.append("silence_gap")
                add_issue("silence_gap", ts_lbl, f"dub_cov={cov_pct}%")
            if en_delta_ms < -150:
                line_fails.append("early_end")
                add_issue("early_end", ts_lbl, f"end_delta={en_delta_ms:+d}ms")
            elif en_delta_ms > 150:
                line_fails.append("late_end")
                add_issue("late_end", ts_lbl, f"end_delta={en_delta_ms:+d}ms")
            if ko_feat["gender"] in ("male", "female") and en_feat["gender"] != ko_feat["gender"]:
                line_fails.append("gender_mismatch")
                add_issue("gender_mismatch", ts_lbl, f"{ko_feat['gender']}->{en_feat['gender']} ({ko_feat['f0_med']}->{en_feat['f0_med']}Hz)")
            if ko_feat["age_band"] != "unknown" and en_feat["age_band"] != ko_feat["age_band"]:
                line_fails.append("age_mismatch")
                add_issue("age_mismatch", ts_lbl, f"{ko_feat['age_band']}->{en_feat['age_band']}")
            if en_feat["mos"] < 3.4 or en_feat["flatness"] > 0.045 or en_feat["jitter_pct"] > 5.0 or abs(pitch_st) >= 1.5:
                line_fails.append("robotic_voice")
                add_issue("robotic_voice", ts_lbl, f"MOS={en_feat['mos']} flat={en_feat['flatness']} jit={en_feat['jitter_pct']}% shift={pitch_st:+.1f}st")
            if abs(en_rms - max(-18.0, ko_rms)) > 4.5:
                line_fails.append("intensity_mismatch")
                add_issue("intensity_mismatch", ts_lbl, f"ko={ko_rms}dB en={en_rms}dB")
            rw_note = (rep or {}).get("rewrite_note") or {}
            has_valid_note = rw_note.get("verdict") in ("faithful", "context-equivalent") and bool(rw_note.get("judge_justification"))
            if sem_sim < 0.78 and not has_valid_note:
                line_fails.append("meaning_drift")
                add_issue("meaning_drift", ts_lbl, f"ov={sem_sim} ref={en_text!r} heard={back_asr!r}")
            if trunc_s > 0.05:
                line_fails.append("hard_cut")
                add_issue("hard_cut", ts_lbl, f"trunc={trunc_s:.2f}s")
            if ko_p_cnt >= 1 and en_p_cnt == 0:
                line_fails.append("missing_pause")
                add_issue("missing_pause", ts_lbl, f"ko_pauses={ko_p_cnt}({ko_p_pos}) en_pauses=0")
            if has_loop(back_asr):
                line_fails.append("loop")
                add_issue("loop", ts_lbl, f"heard={back_asr!r}")
            # Proper noun check
            low_ref, low_hyp = en_text.lower(), back_asr.lower()
            if "burning sun" in low_ref and "burning sun" not in low_hyp:
                line_fails.append("mispronounced_name")
                add_issue("mispronounced_name", ts_lbl, f"'Burning Sun' -> {back_asr!r}")
        if ko_leak:
            line_fails.append("korean_leak")
            add_issue("korean_leak", ts_lbl, f"mix_ko={ko_leak!r}")

        rows.append({
            "version": ver, "line_id": lid, "kind": ln["kind"], "attempts": att,
            "ko_start": ko_st, "ko_end": ko_en, "ko_dur": ko_dur,
            "en_start": en_st, "en_end": en_en, "en_dur": en_dur,
            "start_delta_ms": st_delta_ms, "end_delta_ms": en_delta_ms, "dur_ratio": dur_ratio,
            "ko_words": ko_words, "en_words": en_words, "ko_sylls": ko_sylls, "en_sylls": en_sylls,
            "ko_wps": ko_wps, "en_wps": en_wps,
            "ko_pauses": ko_p_cnt, "ko_pause_pos": str(ko_p_pos), "en_pauses": en_p_cnt, "en_pause_pos": str(en_p_pos),
            "ko_f0_med": ko_feat["f0_med"], "en_f0_med": en_feat["f0_med"],
            "ko_f0_range": ko_feat["f0_range"], "en_f0_range": en_feat["f0_range"],
            "ko_gender": ko_feat["gender"], "en_gender": en_feat["gender"],
            "ko_age": ko_feat["age_band"], "en_age": en_feat["age_band"],
            "ko_rms_db": ko_rms, "en_rms_db": en_rms, "ko_peak_db": ko_peak, "en_peak_db": en_peak,
            "ko_emotion": ko_feat["emotion"], "en_emotion": en_feat["emotion"],
            "pitch_corr": p_corr, "energy_corr": e_corr,
            "src_asr_ko": ko_asr, "en_text": en_text, "back_asr_en": back_asr, "semantic_sim": sem_sim,
            "rewrite_verdict": ((rep or {}).get("rewrite_note") or {}).get("verdict", "faithful"),
            "rewrite_note": ((rep or {}).get("rewrite_note") or {}).get("judge_justification", ""),
            "ko_mos": ko_feat["mos"], "en_mos": en_feat["mos"],
            "en_flatness": en_feat["flatness"], "en_jitter_pct": en_feat["jitter_pct"], "pitch_shift_st": pitch_st,
            "dub_coverage_pct": cov_pct, "ko_leak_in_window": ko_leak,
            "pass_all": len(line_fails) == 0, "fails": ";".join(line_fails),
        })

    # === 1s-STEP FULL-CLIP WINDOW SWEEP (Korean leaks + Silences) ===
    leak_windows = []
    silence_windows = []
    residual = dub_mix - dub_fg - nv  # exact leaked vocals / ambient murmur bed!
    t = 0.0
    while t < dur - 1.0:
        s0, s1 = int(t * sr), int(min(dur, t + 2.0) * sr)
        w16 = dub_mix_16[int(t * 16000) : int(min(dur, t + 2.0) * 16000)]
        # Korean leak check (auto-detect + residual check)
        if rms_db(w16) > -42.0:
            segs_a, info_a = ko_model.transcribe(w16, beam_size=1, vad_filter=False, condition_on_previous_text=False)
            txt_a = " ".join(x.text.strip() for x in segs_a).strip()
            res_db = round(rms_db(residual[s0:s1]), 1)
            fg_db = round(rms_db(dub_fg[s0:s1]), 1)
            if info_a.language == "ko" and info_a.language_probability >= 0.45 and HANGUL_RE.search(txt_a):
                src_cause = "ambient_murmur/leaked_vocals_bed" if res_db > -36.0 else ("uncovered_bg_bleed" if fg_db < -38.0 else "under_dub_bleed")
                leak_windows.append({
                    "start": round(t, 1), "end": round(min(dur, t + 2.0), 1),
                    "lang_prob": round(info_a.language_probability, 2), "ko_text": txt_a,
                    "fg_db": fg_db, "res_db": res_db, "source": src_cause,
                })
                add_issue("korean_leak_sweep", f"{t:.1f}-{min(dur,t+2.0):.1f}s", f"{src_cause} (res={res_db}dB, fg={fg_db}dB): {txt_a!r}")
        # Silence sweep in 1s step where original vocals had speech (> -30 dB) and dubbed fg is silent (< -40 dB)
        s0_1, s1_1 = int(t * sr), int(min(dur, t + 1.0) * sr)
        ov_db = round(rms_db(orig_voc[s0_1:s1_1]), 1)
        df_db = round(rms_db(dub_fg[s0_1:s1_1]), 1)
        v3_db = round(rms_db(ref_v3_fg[s0_1:s1_1]), 1) if ref_v3_fg is not None else None
        if ov_db > -30.0 and df_db < -40.0:
            silence_windows.append({
                "start": round(t, 1), "end": round(min(dur, t + 1.0), 1),
                "orig_voc_db": ov_db, "dub_fg_db": df_db, "v3_fg_db": v3_db,
            })
            if v3_db is None or v3_db > -34.0:
                add_issue("silence_sweep_vs_orig", f"{t:.1f}-{min(dur,t+1.0):.1f}s", f"orig_voc={ov_db}dB dub_fg={df_db}dB v3_fg={v3_db}dB")
        t += 1.0

    # Write CSV
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # Write readable TXT
    sub_rows = [r for r in rows if r["kind"] == "subtitle"]
    unc_rows = [r for r in rows if r["kind"] != "subtitle"]
    pass_all_cnt = sum(1 for r in rows if r["pass_all"])
    sub_pass_cnt = sum(1 for r in sub_rows if r["pass_all"])
    med_end = float(np.median([r["end_delta_ms"] for r in sub_rows if r["end_delta_ms"] > -9000])) if sub_rows else 0.0

    lines_out = []
    lines_out.append(f"=== SIDE-BY-SIDE KOREAN vs ENGLISH METADATA REPORT ({ver}) ===")
    lines_out.append(f"Total Korean lines: {len(rows)} ({len(sub_rows)} subtitle + {len(unc_rows)} uncovered Ko speech)")
    lines_out.append(f"100%-Strict All-Column PASS: {pass_all_cnt}/{len(rows)} ({100*pass_all_cnt/max(1,len(rows)):.1f}%) | Subtitle lines: {sub_pass_cnt}/{len(sub_rows)}")
    lines_out.append(f"Median End Delta (subtitles): {med_end:+.0f} ms | 1s-Sweep Korean Leaks: {len(leak_windows)} windows | 1s-Sweep Silence Gaps: {len(silence_windows)} windows")
    lines_out.append("")
    lines_out.append("--- ISSUE TAXONOMY (counts & timestamps) ---")
    for itype, items in sorted(taxonomy.items(), key=lambda kv: -len(kv[1])):
        ts_preview = ", ".join(x["ts"] for x in items[:8]) + (f" (+{len(items)-8} more)" if len(items) > 8 else "")
        lines_out.append(f"  {itype:24s}: {len(items):2d} | {ts_preview}")
    lines_out.append("")
    lines_out.append("--- 1s-STEP KOREAN LEAK SWEEP ---")
    if not leak_windows:
        lines_out.append("  (none)")
    for lw in leak_windows:
        lines_out.append(f"  {lw['start']:5.1f}-{lw['end']:5.1f}s p={lw['lang_prob']} src={lw['source']} fg={lw['fg_db']}dB res={lw['res_db']}dB | {lw['ko_text']}")
    lines_out.append("")
    lines_out.append("--- 1s-STEP SILENCE SWEEP (orig_voc > -30dB & dub_fg < -40dB) ---")
    if not silence_windows:
        lines_out.append("  (none)")
    for sw in silence_windows:
        lines_out.append(f"  {sw['start']:5.1f}-{sw['end']:5.1f}s orig_voc={sw['orig_voc_db']}dB dub_fg={sw['dub_fg_db']}dB v3_fg={sw['v3_fg_db']}dB")
    lines_out.append("")
    hdr = f"{'ID':9s} {'Ko(s)':11s} {'En(s)':11s} {'StMs':6s} {'EnMs':6s} {'DurR':4s} {'Cov%':5s} {'F0(K->E)':11s} {'G':3s} {'RMS(K->E)':11s} {'MOS':4s} {'Flat':6s} {'Jit%':5s} {'Sh':5s} {'OV':4s} {'Leak':4s} | Fails"
    lines_out.append(hdr)
    lines_out.append("-" * len(hdr))
    for r in rows:
        lines_out.append(
            f"{r['line_id']:9s} {r['ko_start']:5.1f}-{r['ko_end']:5.1f} {r['en_start']:5.1f}-{r['en_end']:5.1f} "
            f"{r['start_delta_ms']:+6d} {r['end_delta_ms']:+6d} {r['dur_ratio']:4.2f} {r['dub_coverage_pct']:5.1f} "
            f"{r['ko_f0_med']:5.0f}->{r['en_f0_med']:<4.0f} {r['ko_gender'][0].upper()}>{r['en_gender'][0].upper()} "
            f"{r['ko_rms_db']:5.1f}->{r['en_rms_db']:<5.1f} {r['en_mos']:4.2f} {r['en_flatness']:6.4f} {r['en_jitter_pct']:5.2f} "
            f"{r['pitch_shift_st']:+4.1f} {r['semantic_sim']:4.2f} {'YES' if r['ko_leak_in_window'] else '-':4s} | {r['fails'] or 'PASS'}"
        )

    out_txt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return {
        "version": ver, "total_lines": len(rows), "pass_all": pass_all_cnt,
        "sub_total": len(sub_rows), "sub_pass_all": sub_pass_cnt, "median_end_ms": med_end,
        "leak_windows": leak_windows, "silence_windows": silence_windows,
        "taxonomy_counts": {k: len(v) for k, v in taxonomy.items()},
        "out_csv": str(out_csv), "out_txt": str(out_txt),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["v3", "v4"])
    args = ap.parse_args()

    base = Path("/workspace/autodub-k2/user_5min/layer_test")
    orig_p = base / "new_clip_2m09s.wav"
    v3_dir = base / "runpod_layer_v3/out"
    v4_dir = base / "runpod_layer_v4/out"
    v31_dir = base / "runpod_layer_v31/out"
    v32_dir = base / "runpod_layer_v32/out"
    dialogues = json.loads((base / "runpod_layer_v3/dialogues_merged.json").read_text())

    orig, sr = load_mono(orig_p)
    nv3, _ = load_mono(v3_dir / "no_vocals.wav")
    v3_fg, _ = load_mono(v3_dir / "dubbed_fg_vocals_v3.wav")
    orig_voc = orig[: min(len(orig), len(nv3))] - nv3[: min(len(orig), len(nv3))]

    print("Loading faster-whisper small (CPU int8)...", flush=True)
    ko_model = WhisperModel("small", device="cpu", compute_type="int8")
    en_model = ko_model

    print("Discovering all Korean speech lines (24 subtitles + uncovered Korean speech)...", flush=True)
    all_ko = discover_all_ko_lines(orig_voc, sr, dialogues, ko_model)
    print(f"Found {len(all_ko)} Korean lines ({sum(1 for x in all_ko if x['kind']=='subtitle')} sub + {sum(1 for x in all_ko if x['kind']!='subtitle')} uncovered)", flush=True)

    specs = {
        "v3": (v3_dir / "no_vocals.wav", v3_dir / "layered_dub_v3.wav", v3_dir / "dubbed_fg_vocals_v3.wav",
               v3_dir / "layered_sync_report_v3.json", v3_dir / "metadata_comparison_v3.csv", v3_dir / "metadata_comparison_v3.txt"),
        "v4": (v4_dir / "no_vocals_v4.wav", v4_dir / "layered_dub_v4.wav", v4_dir / "dubbed_fg_vocals_v4.wav",
               v4_dir / "layered_sync_report_v4.json", v4_dir / "metadata_comparison_v4.csv", v4_dir / "metadata_comparison_v4.txt"),
        "v31": (v31_dir / "no_vocals.wav", v31_dir / "layered_dub_v31.wav", v31_dir / "dubbed_fg_vocals_v31.wav",
                v31_dir / "layered_sync_report_v31.json", v31_dir / "metadata_comparison_v31.csv", v31_dir / "metadata_comparison_v31.txt"),
        "v32": (v32_dir / "no_vocals.wav", v32_dir / "layered_dub_v32.wav", v32_dir / "dubbed_fg_vocals_v32.wav",
                v32_dir / "layered_sync_report_v32.json", v32_dir / "metadata_comparison_v32.csv", v32_dir / "metadata_comparison_v32.txt"),
    }

    for ver in args.versions:
        nv_p, mix_p, fg_p, sr_p, csv_p, txt_p = specs[ver]
        print(f"\nEvaluating {ver}...", flush=True)
        res = evaluate_version(ver, orig_p, nv_p, mix_p, fg_p, sr_p, dialogues, all_ko, ko_model, en_model, csv_p, txt_p, ref_v3_fg=v3_fg)
        print(txt_p.read_text())


if __name__ == "__main__":
    main()
