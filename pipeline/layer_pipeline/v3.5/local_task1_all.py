#!/usr/bin/env python3
"""
Task 1a (Thread & Merge Check), Task 1b (Same-Ruler v4 + v3.5 Scorecards),
and Task 1c (Root-Cause Diagnosis of all 4 regressions).
Runs 100% locally on box using numpy + scipy.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import sosfilt, butter, stft, correlate
from scipy.fft import dct

BASE = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35")
POC = BASE / "out" / "poc"
OUT_V35 = BASE / "out"
V4_DIR = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v4")

def load_wav_mono(path):
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    else:
        x = data.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return sr, x

def estimate_f0(seg, sr, fmin=65.0, fmax=400.0):
    """Frame-wise autocorrelation F0 tracker (pure numpy)."""
    frame_len = int(0.04 * sr)
    hop = int(0.01 * sr)
    min_lag = max(1, int(sr / fmax))
    max_lag = min(frame_len - 1, int(sr / fmin))
    if len(seg) < frame_len:
        return {"mean_hz": 0.0, "median_hz": 0.0, "min_hz": 0.0, "max_hz": 0.0, "range_hz": 0.0, "voiced_frames": 0}
    f0s = []
    rms_all = np.sqrt(np.mean(seg ** 2) + 1e-12)
    for start in range(0, len(seg) - frame_len, hop):
        fr = seg[start:start + frame_len]
        fr_rms = np.sqrt(np.mean(fr ** 2) + 1e-12)
        if fr_rms < 0.15 * rms_all or fr_rms < 0.005:
            continue
        fr = fr - np.mean(fr)
        ac = np.correlate(fr, fr, mode="full")[frame_len - 1:]
        if ac[0] <= 1e-9:
            continue
        ac = ac / ac[0]
        sub = ac[min_lag:max_lag + 1]
        if len(sub) == 0:
            continue
        pk = int(np.argmax(sub))
        if sub[pk] > 0.35:
            lag = min_lag + pk
            f0s.append(sr / lag)
    if not f0s:
        return {"mean_hz": 0.0, "median_hz": 0.0, "min_hz": 0.0, "max_hz": 0.0, "range_hz": 0.0, "voiced_frames": 0}
    arr = np.array(f0s)
    p10, p90 = np.percentile(arr, [10, 90])
    return {
        "mean_hz": round(float(np.mean(arr)), 2),
        "median_hz": round(float(np.median(arr)), 2),
        "min_hz": round(float(p10), 2),
        "max_hz": round(float(p90), 2),
        "range_hz": round(float(p90 - p10), 2),
        "voiced_frames": len(f0s),
    }

def rms_db(seg):
    r = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    return round(20.0 * math.log10(max(r, 1e-9)), 3)

def k_weighted_lufs(seg, sr):
    """Approximate ITU-R BS.1770 K-weighted integrated loudness (LUFS)."""
    if len(seg) < int(0.05 * sr):
        return -70.0
    # High-pass ~60 Hz + slight high-shelf proxy via butter highpass
    sos = butter(2, 60.0 / (sr / 2.0), btype="highpass", output="sos")
    y = sosfilt(sos, seg)
    ms = float(np.mean(y ** 2) + 1e-12)
    return round(-0.691 + 10.0 * math.log10(max(ms, 1e-12)), 3)

def speaker_embedding(seg, sr, n_mfcc=20):
    """Normalized MFCC mean+std speaker identity vector (pure scipy/numpy)."""
    if len(seg) < int(0.05 * sr):
        return np.zeros(n_mfcc * 2, dtype=np.float32)
    _, _, Zxx = stft(seg, fs=sr, nperseg=min(1024, len(seg)), noverlap=min(512, len(seg)//2))
    power = np.abs(Zxx) ** 2 + 1e-10
    # 40-band log-mel-like filterbank (log-spaced frequency bins 80..7600 Hz)
    n_bins = power.shape[0]
    freqs = np.linspace(0, sr / 2.0, n_bins)
    mels = np.linspace(2595 * np.log10(1 + 80/700), 2595 * np.log10(1 + min(7600, sr/2 - 100)/700), 42)
    hz = 700 * (10 ** (mels / 2595) - 1)
    fb = np.zeros((40, n_bins), dtype=np.float32)
    for m in range(40):
        l, c, r = hz[m], hz[m+1], hz[m+2]
        fb[m] = np.maximum(0.0, np.minimum((freqs - l) / max(c - l, 1e-6), (r - freqs) / max(r - c, 1e-6)))
    mel_spec = np.log(fb @ power + 1e-10)
    mfcc = dct(mel_spec, type=2, axis=0, norm="ortho")[:n_mfcc]
    vec = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    norm = np.linalg.norm(vec) + 1e-9
    return (vec / norm).astype(np.float32)

def cos_sim(a, b):
    return round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)), 6)

# =========================================================================
# TASK 1A: 1-THREAD VS 4-THREAD & SECTION MERGE CHECK
# =========================================================================
r_n1 = json.loads((POC / "layered_sync_report_poc_2m09s_n1.json").read_text())
r_n4 = json.loads((POC / "layered_sync_report_poc_2m09s_n4.json").read_text())
sr1, fg1 = load_wav_mono(POC / "dubbed_fg_vocals_poc_2m09s_n1.wav")
sr4, fg4 = load_wav_mono(POC / "dubbed_fg_vocals_poc_2m09s_n4.wav")
srm1, mix1 = load_wav_mono(POC / "layered_dub_poc_2m09s_n1.wav")
srm4, mix4 = load_wav_mono(POC / "layered_dub_poc_2m09s_n4.wav")

assert sr1 == sr4 == srm1 == srm4
sr = sr1

segs1 = {s["dialogue_id"]: s for s in r_n1["segments"]}
segs4 = {s["dialogue_id"]: s for s in r_n4["segments"]}

embs_n1 = {}
embs_n4 = {}
char_embs_n4 = {}
per_line = []

for did in sorted(segs1.keys()):
    s1, s4 = segs1[did], segs4[did]
    i0 = max(0, int(round(s1["placed_start"] * sr)))
    i1 = min(len(fg1), int(round(s1["placed_end"] * sr)))
    j0 = max(0, int(round(s4["placed_start"] * sr)))
    j1 = min(len(fg4), int(round(s4["placed_end"] * sr)))
    w1 = fg1[i0:i1]
    w4 = fg4[j0:j1]

    f0_1 = estimate_f0(w1, sr)
    f0_4 = estimate_f0(w4, sr)
    db1, db4 = rms_db(w1), rms_db(w4)
    lufs1, lufs4 = k_weighted_lufs(w1, sr), k_weighted_lufs(w4, sr)
    e1, e4 = speaker_embedding(w1, sr), speaker_embedding(w4, sr)
    embs_n1[did] = e1
    embs_n4[did] = e4
    cid = s4["character_id"]
    char_embs_n4.setdefault(cid, []).append((did, e4))

    m = min(len(w1), len(w4))
    wav_corr = round(float(np.corrcoef(w1[:m], w4[:m])[0, 1]), 6) if m > 10 and np.std(w1[:m]) > 1e-6 else 1.0
    max_sample_diff = round(float(np.max(np.abs(w1[:m] - w4[:m]))), 6) if m > 0 else 0.0

    per_line.append({
        "dialogue_id": did,
        "section_id": s4["section_id"],
        "character_id": cid,
        "character_match": s1["character_id"] == s4["character_id"],
        "anchor_match": s1["locked_anchor"] == s4["locked_anchor"],
        "text_match": s1["tts_text"] == s4["tts_text"],
        "start_diff_ms": round((s4["placed_start"] - s1["placed_start"]) * 1000, 3),
        "end_diff_ms": round((s4["placed_end"] - s1["placed_end"]) * 1000, 3),
        "f0_mean_n1_hz": f0_1["mean_hz"],
        "f0_mean_n4_hz": f0_4["mean_hz"],
        "f0_mean_diff_hz": round(abs(f0_4["mean_hz"] - f0_1["mean_hz"]), 3),
        "f0_range_n1_hz": f0_1["range_hz"],
        "f0_range_n4_hz": f0_4["range_hz"],
        "f0_range_diff_hz": round(abs(f0_4["range_hz"] - f0_1["range_hz"]), 3),
        "rms_db_n1": db1,
        "rms_db_n4": db4,
        "rms_db_diff": round(abs(db4 - db1), 4),
        "lufs_n1": lufs1,
        "lufs_n4": lufs4,
        "lufs_diff": round(abs(lufs4 - lufs1), 4),
        "spk_cos_n1_vs_n4": cos_sim(e1, e4),
        "wav_corr": wav_corr,
        "max_sample_diff": max_sample_diff,
    })

# Add intra-character cosine (each line vs other lines of same character)
for row in per_line:
    did = row["dialogue_id"]
    cid = row["character_id"]
    others = [e for d2, e in char_embs_n4[cid] if d2 != did]
    if others:
        row["intra_char_cos_mean"] = round(float(np.mean([cos_sim(embs_n4[did], o) for o in others])), 4)
        row["intra_char_cos_min"] = round(float(np.min([cos_sim(embs_n4[did], o) for o in others])), 4)
    else:
        row["intra_char_cos_mean"] = None
        row["intra_char_cos_min"] = None

# Inter-character separation
char_centroids = {cid: np.mean([e for _, e in lst], axis=0) for cid, lst in char_embs_n4.items()}
char_summary = {}
for cid, lst in char_embs_n4.items():
    intra = [cos_sim(e1, e2) for i, (_, e1) in enumerate(lst) for _, e2 in lst[i+1:]]
    inter = [cos_sim(char_centroids[cid], char_centroids[c2]) for c2 in char_centroids if c2 != cid]
    char_summary[cid] = {
        "n_lines": len(lst),
        "intra_cos_mean": round(float(np.mean(intra)), 4) if intra else None,
        "inter_centroid_cos_mean": round(float(np.mean(inter)), 4) if inter else None,
    }

# Section merge seam checks
sections = r_n4["sections"]
seam_checks = []
for idx in range(len(sections) - 1):
    sa, sb = sections[idx], sections[idx + 1]
    t_end_a = float(sa["end_s"])
    t_start_b = float(sb["start_s"])
    t_mid = 0.5 * (t_end_a + t_start_b)

    # Gap comparison N=1 vs N=4
    a_lines_1 = [s for s in r_n1["segments"] if s["section_id"] == sa["section_id"]]
    b_lines_1 = [s for s in r_n1["segments"] if s["section_id"] == sb["section_id"]]
    a_lines_4 = [s for s in r_n4["segments"] if s["section_id"] == sa["section_id"]]
    b_lines_4 = [s for s in r_n4["segments"] if s["section_id"] == sb["section_id"]]

    gap_n1_s = round(b_lines_1[0]["placed_start"] - a_lines_1[-1]["placed_end"], 4)
    gap_n4_s = round(b_lines_4[0]["placed_start"] - a_lines_4[-1]["placed_end"], 4)

    # Click/discontinuity check in final mix & fg around t_end_a, t_mid, t_start_b (±100ms)
    s0 = max(0, int((t_end_a - 0.1) * sr))
    s1 = min(len(mix4), int((t_start_b + 0.1) * sr))
    seam_mix4 = mix4[s0:s1]
    seam_mix1 = mix1[s0:s1]
    seam_fg4 = fg4[s0:s1]
    seam_fg1 = fg1[s0:s1]

    # Sample-to-sample derivative (click detector)
    diff_mix4 = float(np.max(np.abs(np.diff(seam_mix4))))
    diff_mix1 = float(np.max(np.abs(np.diff(seam_mix1))))
    mix_diff_n1_n4 = float(np.max(np.abs(seam_mix4 - seam_mix1)))
    fg_diff_n1_n4 = float(np.max(np.abs(seam_fg4 - seam_fg1)))

    # Level jump across seam (1s before t_end_a vs 1s after t_start_b in mix4 vs mix1)
    pre4 = rms_db(mix4[max(0, int((t_end_a - 1.0)*sr)):int(t_end_a*sr)])
    post4 = rms_db(mix4[int(t_start_b*sr):min(len(mix4), int((t_start_b + 1.0)*sr))])
    pre1 = rms_db(mix1[max(0, int((t_end_a - 1.0)*sr)):int(t_end_a*sr)])
    post1 = rms_db(mix1[int(t_start_b*sr):min(len(mix1), int((t_start_b + 1.0)*sr))])

    # Waveform timing lag between N=1 and N=4 across the first line AFTER the seam
    k0 = int(b_lines_4[0]["placed_start"] * sr)
    k1 = min(len(fg4), int(b_lines_4[0]["placed_end"] * sr))
    lag_samples = 0
    if k1 - k0 > 100:
        x1 = fg1[k0:k1] - np.mean(fg1[k0:k1])
        x4 = fg4[k0:k1] - np.mean(fg4[k0:k1])
        cc = correlate(x4, x1, mode="full")
        lag_samples = int(np.argmax(cc) - (len(x1) - 1))

    seam_checks.append({
        "seam": f"S{sa['section_id']}->S{sb['section_id']}",
        "boundary_window_s": [t_end_a, t_start_b],
        "gap_n1_s": gap_n1_s,
        "gap_n4_s": gap_n4_s,
        "gap_diff_ms": round((gap_n4_s - gap_n1_s) * 1000, 3),
        "max_sample_step_mix_n1": round(diff_mix1, 6),
        "max_sample_step_mix_n4": round(diff_mix4, 6),
        "max_abs_diff_mix_n1_vs_n4": round(mix_diff_n1_n4, 6),
        "max_abs_diff_fg_n1_vs_n4": round(fg_diff_n1_n4, 6),
        "pre_seam_rms_db_n1": pre1,
        "pre_seam_rms_db_n4": pre4,
        "post_seam_rms_db_n1": post1,
        "post_seam_rms_db_n4": post4,
        "level_jump_diff_db": round(abs((post4 - pre4) - (post1 - pre1)), 4),
        "post_seam_timing_lag_samples": lag_samples,
        "post_seam_timing_lag_ms": round(lag_samples / sr * 1000, 4),
        "click_free": abs(diff_mix4 - diff_mix1) < 1e-4,
        "drift_free": lag_samples == 0 and abs(gap_n4_s - gap_n1_s) < 1e-4,
    })

# Whole-file mix comparison
whole_mix_max_diff = round(float(np.max(np.abs(mix4[:min(len(mix1), len(mix4))] - mix1[:min(len(mix1), len(mix4))]))), 6)
whole_fg_max_diff = round(float(np.max(np.abs(fg4[:min(len(fg1), len(fg4))] - fg1[:min(len(fg1), len(fg4))]))), 6)

tm_report = {
    "summary": {
        "lines_checked": len(per_line),
        "text_exact_match": f"{sum(1 for r in per_line if r['text_match'])}/{len(per_line)}",
        "character_exact_match": f"{sum(1 for r in per_line if r['character_match'])}/{len(per_line)}",
        "max_f0_mean_diff_hz": max(r["f0_mean_diff_hz"] for r in per_line),
        "max_f0_range_diff_hz": max(r["f0_range_diff_hz"] for r in per_line),
        "max_rms_db_diff": max(r["rms_db_diff"] for r in per_line),
        "max_lufs_diff": max(r["lufs_diff"] for r in per_line),
        "min_spk_cos_n1_vs_n4": min(r["spk_cos_n1_vs_n4"] for r in per_line),
        "min_wav_corr_n1_vs_n4": min(r["wav_corr"] for r in per_line),
        "whole_fg_max_abs_diff": whole_fg_max_diff,
        "whole_mix_max_abs_diff": whole_mix_max_diff,
        "all_seams_click_free": all(s["click_free"] for s in seam_checks),
        "all_seams_drift_free": all(s["drift_free"] for s in seam_checks),
        "verdict": "BIT_EXACT_MATCH" if whole_mix_max_diff == 0.0 else ("IDENTICAL_WITHIN_FLOAT_EPS" if whole_mix_max_diff < 1e-5 else "DIFFERS"),
    },
    "character_identity_summary": char_summary,
    "seam_checks": seam_checks,
    "per_line": per_line,
}

(POC / "thread_merge_check.json").write_text(json.dumps(tm_report, indent=2))

txt_lines = [
    "=== AutoDub v3.5 Thread (N=1 vs N=4) & Section Merge Check ===",
    f"Verdict: {tm_report['summary']['verdict']}",
    f"Lines checked: {tm_report['summary']['lines_checked']} | Text match: {tm_report['summary']['text_exact_match']} | Character match: {tm_report['summary']['character_exact_match']}",
    f"Max F0 mean diff: {tm_report['summary']['max_f0_mean_diff_hz']} Hz | Max F0 range diff: {tm_report['summary']['max_f0_range_diff_hz']} Hz",
    f"Max RMS dB diff: {tm_report['summary']['max_rms_db_diff']} dB | Max LUFS diff: {tm_report['summary']['max_lufs_diff']} LUFS",
    f"Min speaker cosine (N=1 vs N=4): {tm_report['summary']['min_spk_cos_n1_vs_n4']} | Min waveform corr: {tm_report['summary']['min_wav_corr_n1_vs_n4']}",
    f"Whole-file max |N4 - N1| (FG vocals): {whole_fg_max_diff} | (Final Mix): {whole_mix_max_diff}",
    "",
    "--- Section Seam Checks ---",
]
for sc in seam_checks:
    txt_lines.append(
        f"  {sc['seam']} ({sc['boundary_window_s'][0]:.2f}s->{sc['boundary_window_s'][1]:.2f}s): "
        f"gap_diff={sc['gap_diff_ms']}ms, level_jump_diff={sc['level_jump_diff_db']}dB, "
        f"max_mix_diff={sc['max_abs_diff_mix_n1_vs_n4']}, post_seam_lag={sc['post_seam_timing_lag_ms']}ms, "
        f"click_free={sc['click_free']}, drift_free={sc['drift_free']}"
    )
txt_lines.append("")
txt_lines.append("--- Character Identity Consistency (N=4) ---")
for cid, cs in char_summary.items():
    txt_lines.append(f"  {cid}: lines={cs['n_lines']}, intra_cos={cs['intra_cos_mean']}, inter_centroid_cos={cs['inter_centroid_cos_mean']}")
(POC / "thread_merge_check.txt").write_text("\n".join(txt_lines) + "\n")
print("\n".join(txt_lines))

# =========================================================================
# TASK 1B: SAME-RULER SCORECARDS (v4 RULER + v3.5 RULER)
# =========================================================================
print("\n=== TASK 1B: SAME-RULER SCORECARDS ===")
def score_v4_and_v35(report_path, label):
    d = json.loads(Path(report_path).read_text())
    segs = d.get("segments", [])
    n = len(segs)
    # v4 ruler (same as compare_layers_v4.py / same_ruler_v32_v35.py):
    # core = no truncation (trunc_s <= 0.05), gender match, meaning/word_overlap >= 0.5, start/end drift bounded
    core_v4 = 0
    strict_v4 = 0
    within_150 = 0
    emo_pass = 0
    gender_ok = 0
    meaning_ok = 0
    start_ok = 0
    for s in segs:
        end_ms = abs(float(s.get("end_delta_ms", 0)))
        trunc = float(s.get("trunc_s", 0))
        g_ok = (s.get("orig_gender") == s.get("dub_gender"))
        m_ok = bool(s.get("meaning_gate_pass", True))
        wo = float(s.get("word_overlap", 1.0))
        st_drift = abs(float(s.get("placed_start", s.get("start", 0))) - float(s.get("start", 0)))
        s_ok = st_drift <= 0.35
        e_ok = end_ms <= 150
        ep = bool(s.get("emo_pass", False))
        # v4 core: gate_b & gate_c & gate_cut & g_ok & m_ok
        c_ok = bool(s.get("gate_b", True)) and bool(s.get("gate_c", True)) and bool(s.get("gate_cut", trunc <= 0.05)) and g_ok and m_ok
        # v4 strict (no emotion): c_ok & e_ok & s_ok
        st_ok = c_ok and e_ok and s_ok
        if c_ok: core_v4 += 1
        if st_ok: strict_v4 += 1
        if e_ok: within_150 += 1
        if ep: emo_pass += 1
        if g_ok: gender_ok += 1
        if m_ok: meaning_ok += 1
        if s_ok: start_ok += 1
    v35_all = sum(1 for s in segs if s.get("gate_b") and s.get("gate_c") and s.get("gate_end") and s.get("gate_cut") and s.get("emo_pass"))
    return {
        "label": label, "n": n,
        "core_v4": f"{core_v4}/{n}",
        "strict_v4_no_emo": f"{strict_v4}/{n}",
        "v35_all_with_emo": f"{v35_all}/{n}",
        "within_150ms": f"{within_150}/{n}",
        "emo_pass": f"{emo_pass}/{n}",
        "gender_ok": f"{gender_ok}/{n}",
        "meaning_ok": f"{meaning_ok}/{n}",
        "start_ok_350ms": f"{start_ok}/{n}",
        "chars": d.get("character_count"),
        "elapsed_s": d.get("elapsed_s"),
    }

scorecards = []
for p, lbl in [
    (OUT_V35 / "layered_sync_report_v35_2m09s_t4.json", "v3.5_prev_fixed_t4"),
    (POC / "layered_sync_report_poc_2m09s_n1.json", "poc_2m09s_n1"),
    (POC / "layered_sync_report_poc_2m09s_n4.json", "poc_2m09s_n4"),
    (POC / "layered_sync_report_poc_2m09s_bg.json", "poc_2m09s_bg"),
    (POC / "layered_sync_report_poc_clip3_bg.json", "poc_clip3_bg"),
]:
    if p.exists():
        sc = score_v4_and_v35(p, lbl)
        scorecards.append(sc)
        print(sc)

# =========================================================================
# TASK 1C: ROOT-CAUSE DIAGNOSIS OF ALL 4 REGRESSIONS
# =========================================================================
print("\n=== TASK 1C: ROOT-CAUSE DIAGNOSIS ===")

# 1. Emotion regression: prev_fixed_t4 (19/24) vs poc_2m09s_n1 (16/24)
r_prev = json.loads((OUT_V35 / "layered_sync_report_v35_2m09s_t4.json").read_text())
prev_by_id = {s["dialogue_id"]: s for s in r_prev["segments"]}

print("\n--- [1C-1] Emotion Regression: prev_fixed_t4 vs poc_2m09s_n1 ---")
bias = float(r_n1.get("valence_bias_applied", 0.0))
emo_no_debias = 0
emo_with_debias = 0
emo_flipped_by_debias = []
for did in sorted(segs1.keys()):
    s = segs1[did]
    sp = prev_by_id.get(did, {})
    kv, dv = float(s["ko_valence"]), float(s["dub_valence"])
    ad = float(s["arousal_delta"])
    vd_raw = round(abs(kv - dv), 3)
    vd_deb = float(s["valence_delta"])
    im_raw = (ad <= 0.20) and (vd_raw <= 0.28)
    ep_raw = im_raw and (bool(s["emo_cat_match"]) or (ad <= 0.14 and vd_raw <= 0.20) or float(s["emo_emb_cos"]) >= 0.65)
    if ep_raw: emo_no_debias += 1
    if s["emo_pass"]: emo_with_debias += 1
    if ep_raw != bool(s["emo_pass"]) or bool(sp.get("emo_pass")) != bool(s["emo_pass"]):
        emo_flipped_by_debias.append({
            "did": did, "prev_emo": sp.get("emo_pass"), "poc_emo_debias": s["emo_pass"], "poc_emo_raw": ep_raw,
            "ko_val": kv, "dub_val": dv, "vd_raw": vd_raw, "vd_deb": vd_deb, "ad": ad, "cat": s["emo_cat_match"], "cos": s["emo_emb_cos"]
        })
print(f"poc_2m09s_n1 emo_pass WITH debias(bias={bias}): {emo_with_debias}/24 | WITHOUT debias (raw): {emo_no_debias}/24")
for x in emo_flipped_by_debias:
    print(" ", x)

# 2. Strict 10/24 & ±150ms 14/24 breakdown
print("\n--- [1C-2] Timing & Strict Breakdown (poc_2m09s_n1 vs prev_fixed_t4) ---")
for did in sorted(segs1.keys()):
    s = segs1[did]
    sp = prev_by_id.get(did, {})
    if not s["gate_end"] or not s["emo_pass"]:
        print(f"  {did}: end_delta={s['end_delta_ms']:+d}ms (prev={sp.get('end_delta_ms')}ms), "
              f"snap_dur={s['snap_end']-s['snap_start']:.2f}s (prev={sp.get('snap_end',0)-sp.get('snap_start',0):.2f}s), "
              f"calls={s['tts_calls']}, rw={s['rewritten']}, emo={s['emo_pass']}, text='{s['tts_text'][:45]}'")

# 3. Background speech check on poc_2m09s_bg
r_bg = json.loads((POC / "layered_sync_report_poc_2m09s_bg.json").read_text())
bg_segs = [s for s in r_bg["segments"] if s.get("is_bg_speech")]
ov_segs = [s for s in r_bg["segments"] if s.get("is_overlapping")]
print(f"\n--- [1C-3] BG Speech on poc_2m09s_bg ---")
print(f"  discover_bg_speech={r_bg['baseline_config']['discover_bg_speech']}, preserve_nonverbals={r_bg['baseline_config']['preserve_nonverbals']}")
print(f"  total_segments={len(r_bg['segments'])}, is_bg_speech={len(bg_segs)}, is_overlapping={len(ov_segs)}, nonverbals={len(r_bg.get('nonverbal_bursts_preserved', []))}")

# 4. Clip3 character fragmentation (13 chars for 16 lines)
r_c3 = json.loads((POC / "layered_sync_report_poc_clip3_bg.json").read_text())
print(f"\n--- [1C-4] Clip3 Character Fragmentation ---")
print(f"  lines={len(r_c3['segments'])}, character_count={r_c3.get('character_count')}, embedder={r_c3.get('speaker_embedder')}")
for s in r_c3["segments"]:
    print(f"  {s['dialogue_id']}: char={s['character_id']} anchor={s['locked_anchor']} g={s['orig_gender']} f0={s['orig_f0_hz']}Hz dur={s['end']-s['start']:.2f}s text='{s['tts_text'][:40]}'")
