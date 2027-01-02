"""ISSUE-109 POC — per-line original-voice fingerprint + original-vs-dub frame forensics.

Runs three analyses against the gpu_session4 artifacts:

  A) fingerprint the ORIGINAL Korean voice per line (vocals stem x original.srt
     windows) using autodub.audio.diarize.estimate_clip_acoustics + RMS envelope
  B) frame/timing forensics: measured original-voice onset/offset on the vocals
     stem vs measured dub onset/offset on the foreground stem ("is the mouth
     still talking after the dub line ends?")
  C) fingerprint-vs-render deltas (pitch/rms/duration ratio), a restore-identity
     demo that resample-shifts the worst pitch offenders toward the original f0,
     and inter-cue gap ambience levels (dead-bed check)

Self-contained: imports repo code via sys.path; writes all outputs next to this
file. Nothing under src/ is modified.

Usage:  python fingerprint_poc.py [artifact_dir]
        artifact_dir defaults to <repo>/.qa-temp/gpu_session4
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample as scipy_resample

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from autodub.audio.diarize import estimate_clip_acoustics  # noqa: E402
from autodub.audio.io import load_wav, save_wav, to_mono  # noqa: E402
from autodub.audio.vad import frame_rms_envelope  # noqa: E402

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / ".qa-temp" / "gpu_session4"
OUT = Path(__file__).resolve().parent

FRAME_MS = 20.0          # RMS frame size for activity detection
SEARCH_S = 1.5           # onset/offset search radius around each window
TAIL_S = 1.0             # extra tail after original end for mouth_residual
MIN_ACTIVE = 0.01        # absolute RMS floor for "voice active"
PEAK_FRAC = 0.15         # relative-to-line-peak activity threshold
PITCH_LO, PITCH_HI = 0.85, 1.18   # pitch-ratio mismatch band
DUR_LO, DUR_HI = 0.80, 1.25       # duration-ratio mismatch band
GAP_MIN_S = 0.5          # only measure ambience in gaps longer than this
RESTORE_K = 3            # how many worst pitch-ratio lines to restore


def parse_srt(path: Path) -> list[dict]:
    """Return [{'idx','start','end','text'}] from an SRT file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    cues = []
    pat = re.compile(
        r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            m = pat.search(ln)
            if m:
                g = m.groups()
                to_s = lambda h, m_, s, ms: int(h) * 3600 + int(m_) * 60 + int(s) + int(ms) / 1000.0
                cues.append({
                    "idx": len(cues),
                    "start": to_s(*g[:4]),
                    "end": to_s(*g[4:]),
                    "text": re.sub(r"<[^>]+>", "", " ".join(lines[i + 1:])).strip(),
                })
                break
    return cues


def activity_bounds(env: np.ndarray, hop_s: float, win_a: float, win_b: float,
                    total_s: float, search_s: float = SEARCH_S
                    ) -> tuple[float | None, float | None, float, np.ndarray, int, int]:
    """Onset/offset of the voiced run belonging to [win_a, win_b].

    Threshold = max(MIN_ACTIVE, PEAK_FRAC * peak-in-window), per the issue spec.
    The detected run is anchored on voiced frames that overlap the labelled
    window (expanded while voiced, mirroring audio.vad.onset_offset_in_window)
    so a neighbouring line inside the +/-search window cannot be stolen.
    Returns (onset_s, offset_s, thresh, voiced_mask, search_ia, search_ib).
    """
    ia = max(0, int((max(0.0, win_a - search_s)) / hop_s))
    ib = min(env.size, int(math.ceil(min(total_s, win_b + search_s) / hop_s)))
    la = max(ia, int(win_a / hop_s))
    lb = min(ib, int(math.ceil(win_b / hop_s)))
    peak = float(env[la:lb].max()) if lb > la else 0.0
    thresh = max(MIN_ACTIVE, PEAK_FRAC * peak)
    voiced = env[ia:ib] > thresh
    if not voiced.any():
        return None, None, thresh, voiced, ia, ib
    oa, ob = la - ia, lb - ia
    inside = np.flatnonzero(voiced[max(0, oa):min(voiced.size, ob)])
    if inside.size:
        on = max(0, oa) + int(inside[0])
        off = max(0, oa) + int(inside[-1])
    else:  # cue window holds no active frame: take nearest voiced island
        idxs = np.flatnonzero(voiced)
        on = off = int(idxs[np.argmin(np.abs(idxs - oa))])
    while on > 0 and voiced[on - 1]:
        on -= 1
    while off + 1 < voiced.size and voiced[off + 1]:
        off += 1
    t0 = max(0.0, win_a - search_s)
    return t0 + on * hop_s, min(total_s, t0 + (off + 1) * hop_s), thresh, voiced, ia, ib


def env_stats(env: np.ndarray) -> tuple[float, float, float]:
    if env.size == 0:
        return 0.0, 0.0, 0.0
    return float(env.mean()), float(env.max()), float(env.std())


def dbfs(rms_v: float) -> float:
    return 20.0 * math.log10(max(rms_v, 1e-8))


def fmt(x: float | None, nd: int = 3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cues = parse_srt(DATA / "K2_ep.dense.original.srt")
    report = json.loads((DATA / "K2_ep.dense.sync_report.json").read_text(encoding="utf-8"))
    segs = {s["segment_id"]: s for s in report["segments"]}
    seg_order = [s["segment_id"] for s in report["segments"]]
    if len(cues) != len(seg_order):
        print(f"WARN: {len(cues)} srt cues vs {len(seg_order)} segments; pairing by index")

    vocals, sr = load_wav(DATA / "vocals.wav")
    fg, _ = load_wav(DATA / "fg_vocals.wav")
    orig_mix, _ = load_wav(DATA / "orig_audio.wav")
    dub_mix, _ = load_wav(DATA / "K2_ep.dense.dubbed.wav")
    v_mono, f_mono = to_mono(vocals), to_mono(fg)
    o_mono, d_mono = to_mono(orig_mix), to_mono(dub_mix)
    total_s = min(v_mono.size, f_mono.size) / sr

    # One RMS envelope per stem, reused by every line.
    v_env, hop_s = frame_rms_envelope(v_mono, sr, frame_ms=FRAME_MS)
    f_env, _ = frame_rms_envelope(f_mono, sr, frame_ms=FRAME_MS)

    # ---------- Part A + B + C deltas, per line ----------
    fps_rows, frame_rows, delta_rows = [], [], []
    for i, cue in enumerate(cues):
        sid = seg_order[i] if i < len(seg_order) else f"cue_{i:03d}"
        seg = segs.get(sid, {})
        o_a, o_b = float(cue["start"]), float(cue["end"])
        p_a = float(seg.get("placed_start", o_a))
        p_b = float(seg.get("placed_end", o_b))
        text = re.sub(r"[\u200e\u200f\u202a-\u202e]", "", cue["text"])  # bidi marks
        en_text = str(seg.get("rewritten_text") or seg.get("original_text") or "")

        # --- Part A: original-voice fingerprint ---
        clip = v_mono[int(o_a * sr):int(o_b * sr)]
        ac = estimate_clip_acoustics(clip, sr)
        la, lb = int(o_a / hop_s), min(v_env.size, int(math.ceil(o_b / hop_s)))
        r_mean, r_peak, r_std = env_stats(v_env[la:lb])
        dur = o_b - o_a
        syl = len(text) / 3.0 / dur if dur > 0 else 0.0
        fp = {
            "seg": sid, "speaker": seg.get("speaker", "?"),
            "orig_start": o_a, "orig_end": o_b, "duration_s": round(dur, 3),
            "f0_median": round(ac.median_f0_hz, 1), "f0_p10": round(ac.f0_p10, 1),
            "f0_p90": round(ac.f0_p90, 1), "f0_std": round(ac.f0_std, 1),
            "gender": ac.gender, "voiced_frames": ac.voiced_frames,
            "rms_mean": round(r_mean, 4), "rms_peak": round(r_peak, 4),
            "rms_std": round(r_std, 4), "rms_mean_dbfs": round(dbfs(r_mean), 1),
            "spectral_centroid_hz": round(ac.spectral_centroid_hz, 0),
            "syl_per_s": round(syl, 2),
            "emotion": seg.get("emotion", "?"), "text": text, "text_en": en_text,
        }
        fps_rows.append(fp)

        # --- Part B: original-vs-dub frame forensics ---
        o_on, o_off, o_th, _, _, _ = activity_bounds(v_env, hop_s, o_a, o_b, total_s)
        d_on, d_off, d_th, _, _, _ = activity_bounds(f_env, hop_s, p_a, p_b, total_s)
        # mouth residual + overlap over [orig_start, orig_end + TAIL_S]
        ra = int(o_a / hop_s)
        rb = min(v_env.size, int(math.ceil(min(total_s, o_b + TAIL_S) / hop_s)))
        o_act = v_env[ra:rb] > o_th
        d_act = f_env[ra:rb] > d_th
        n_o = int(o_act.sum())
        resid = float(np.sum(o_act & ~d_act)) * hop_s
        overlap = float(np.sum(o_act & d_act)) / n_o if n_o else 0.0
        start_d = (d_on - o_on) if (o_on is not None and d_on is not None) else None
        end_d = (d_off - o_off) if (o_off is not None and d_off is not None) else None
        frame_rows.append({
            "seg": sid, "speaker": fp["speaker"],
            "orig_on": o_on, "orig_off": o_off, "dub_on": d_on, "dub_off": d_off,
            "start_delta": start_d, "end_delta": end_d,
            "mouth_residual_s": round(resid, 3), "activity_overlap": round(overlap, 3),
            "text": en_text or text,
        })

        # --- Part C: dub's own acoustics vs original fingerprint ---
        dclip = f_mono[int(p_a * sr):int(p_b * sr)]
        dac = estimate_clip_acoustics(dclip, sr)
        d_la, d_lb = int(p_a / hop_s), min(f_env.size, int(math.ceil(p_b / hop_s)))
        d_rms, _, _ = env_stats(f_env[d_la:d_lb])
        p_ratio = dac.median_f0_hz / ac.median_f0_hz if ac.median_f0_hz > 0 and dac.median_f0_hz > 0 else None
        r_ratio = d_rms / r_mean if r_mean > 0 else None
        d_ratio = (p_b - p_a) / dur if dur > 0 else None
        flags = []
        if p_ratio is not None and (p_ratio < PITCH_LO or p_ratio > PITCH_HI):
            flags.append("PITCH")
        if d_ratio is not None and (d_ratio < DUR_LO or d_ratio > DUR_HI):
            flags.append("DUR")
        if ac.gender != "unknown" and dac.gender != "unknown" and ac.gender != dac.gender:
            flags.append(f"GENDER:{ac.gender}->{dac.gender}")
        delta_rows.append({
            "seg": sid, "speaker": fp["speaker"],
            "orig_f0": fp["f0_median"], "dub_f0": round(dac.median_f0_hz, 1),
            "pitch_ratio": round(p_ratio, 3) if p_ratio else None,
            "orig_gender": ac.gender, "dub_gender": dac.gender,
            "rms_ratio": round(r_ratio, 3) if r_ratio else None,
            "dur_ratio": round(d_ratio, 3) if d_ratio else None,
            "flags": flags, "text": en_text or text,
        })
        print(f"[{i + 1:02d}/{len(cues)}] {sid} f0 {fp['f0_median']:6.1f}->{dac.median_f0_hz:6.1f} "
              f"end_d {fmt(end_d, 2)} resid {resid:.2f}s {' '.join(flags)}")

    # ---------- emit fingerprint table ----------
    hdr = ("| seg | speaker | window (s) | f0 med | p10 | p90 | f0 std | gender | "
           "rms mean (dB) | rms peak | rms std | centroid Hz | syl/s | emotion | text |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [hdr]
    for r in fps_rows:
        lines.append(
            f"| {r['seg']} | {r['speaker']} | {r['orig_start']:.2f}-{r['orig_end']:.2f} | "
            f"{r['f0_median']:.1f} | {r['f0_p10']:.1f} | {r['f0_p90']:.1f} | {r['f0_std']:.1f} | "
            f"{r['gender']} | {r['rms_mean_dbfs']:.1f} | {r['rms_peak']:.3f} | {r['rms_std']:.3f} | "
            f"{r['spectral_centroid_hz']:.0f} | {r['syl_per_s']:.2f} | {r['emotion']} | "
            f"{(r['text_en'] or r['text'])[:40]} |")
    (OUT / "fingerprint_table.md").write_text(
        "# Part A — per-line fingerprint of the ORIGINAL voice (vocals stem x original.srt windows)\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "fingerprints.json").write_text(
        json.dumps(fps_rows, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------- emit frame-match table, worst first ----------
    def bad_key(r):
        return (abs(min(0.0, r["end_delta"] or 0.0)) + r["mouth_residual_s"])
    ordered = sorted(frame_rows, key=bad_key, reverse=True)
    hdr = ("| seg | speaker | orig on-off | dub on-off | start_delta | end_delta | "
           "mouth_residual s | overlap | text |\n|---|---|---|---|---|---|---|---|---|")
    lines = [hdr]
    for r in ordered:
        lines.append(
            f"| {r['seg']} | {r['speaker']} | {fmt(r['orig_on'],2)}-{fmt(r['orig_off'],2)} | "
            f"{fmt(r['dub_on'],2)}-{fmt(r['dub_off'],2)} | {fmt(r['start_delta'])} | "
            f"{fmt(r['end_delta'])} | {r['mouth_residual_s']:.3f} | {r['activity_overlap']:.2f} | "
            f"{r['text'][:42]} |")
    sd = [abs(r["start_delta"]) for r in frame_rows if r["start_delta"] is not None]
    ed = [r["end_delta"] for r in frame_rows if r["end_delta"] is not None]
    resid = [r["mouth_residual_s"] for r in frame_rows]
    stats = {
        "median_abs_start_delta_s": round(float(np.median(sd)), 3) if sd else None,
        "median_end_delta_s": round(float(np.median(ed)), 3) if ed else None,
        "median_end_deficit_s": round(float(np.median([-e for e in ed if e < 0] or [0.0])), 3),
        "lines_end_deficit_gt_150ms": sum(1 for e in ed if e < -0.15),
        "lines_start_delta_gt_150ms": sum(1 for s_ in sd if s_ > 0.15),
        "median_mouth_residual_s": round(float(np.median(resid)), 3),
        "lines_residual_gt_300ms": sum(1 for r in resid if r > 0.30),
        "mean_overlap": round(float(np.mean([r["activity_overlap"] for r in frame_rows])), 3),
    }
    (OUT / "frame_match_table.md").write_text(
        "# Part B — original-vs-dubbed frame/timing forensics\n\n"
        "start_delta = dub_onset - orig_onset (negative = dub starts before the mouth moves)\n"
        "end_delta   = dub_offset - orig_offset (negative = dub ended while mouth still talks)\n\n"
        + json.dumps(stats, indent=1) + "\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")

    # ---------- Part C: restore-identity demo on worst pitch ratios ----------
    cand = [r for r in delta_rows if r["pitch_ratio"]]
    worst = sorted(cand, key=lambda r: abs(math.log2(r["pitch_ratio"])), reverse=True)[:RESTORE_K]
    restore_rows = []
    for r in worst:
        i = seg_order.index(r["seg"])
        p_a = float(segs[r["seg"]].get("placed_start", cues[i]["start"]))
        p_b = float(segs[r["seg"]].get("placed_end", cues[i]["end"]))
        clip = f_mono[int(p_a * sr):int(p_b * sr)]
        k = r["orig_f0"] / r["dub_f0"] if r["dub_f0"] > 0 else 1.0
        shifted = scipy_resample(clip, max(16, int(round(clip.size / k))))
        # place back into a small timeline slice so the artifact is listenable
        pad = int(0.30 * sr)
        base = int(p_a * sr)
        canvas = np.zeros(pad + shifted.size + pad, dtype=np.float32)
        canvas[pad:pad + shifted.size] = shifted
        save_wav(OUT / f"restored_{r['seg']}.wav", np.stack([canvas, canvas], axis=1), sr)
        corr = estimate_clip_acoustics(shifted, sr)
        new_ratio = corr.median_f0_hz / r["orig_f0"] if r["orig_f0"] > 0 else None
        restore_rows.append({
            "seg": r["seg"], "orig_f0": r["orig_f0"], "dub_f0": r["dub_f0"],
            "shift_factor": round(k, 3), "before_ratio": r["pitch_ratio"],
            "after_f0": round(corr.median_f0_hz, 1),
            "after_ratio": round(new_ratio, 3) if new_ratio else None,
            "after_gender": corr.gender,
            "wav": f"restored_{r['seg']}.wav",
        })
        print(f"restore {r['seg']}: k={k:.3f} ratio {r['pitch_ratio']} -> {fmt(new_ratio, 3)} "
              f"({r['dub_gender']}->{corr.gender})")

    # ---------- Part C: inter-cue gap ambience ----------
    gap_rows = []
    for i in range(len(cues) - 1):
        g_a, g_b = cues[i]["end"], cues[i + 1]["start"]
        if g_b - g_a < GAP_MIN_S:
            continue
        o_seg = o_mono[int(g_a * sr):int(min(g_b, o_mono.size / sr) * sr)]
        d_seg = d_mono[int(g_a * sr):int(min(g_b, d_mono.size / sr) * sr)]
        o_r = float(np.sqrt(np.mean(o_seg ** 2))) if o_seg.size else 0.0
        d_r = float(np.sqrt(np.mean(d_seg ** 2))) if d_seg.size else 0.0
        gap_rows.append({
            "gap": f"{g_a:.2f}-{g_b:.2f}", "len_s": round(g_b - g_a, 2),
            "orig_rms_db": round(dbfs(o_r), 1), "dub_rms_db": round(dbfs(d_r), 1),
            "delta_db": round(dbfs(d_r) - dbfs(o_r), 1),
            "between": f"{seg_order[i]} -> {seg_order[i + 1]}",
        })
    hdr = ("| gap (s) | len | orig rms dB | dub rms dB | delta dB | between |\n"
           "|---|---|---|---|---|---|")
    lines = [hdr] + [
        f"| {g['gap']} | {g['len_s']:.2f} | {g['orig_rms_db']:.1f} | {g['dub_rms_db']:.1f} | "
        f"{g['delta_db']:+.1f} | {g['between']} |" for g in gap_rows]
    gstats = {}
    if gap_rows:
        gstats = {
            "n_gaps": len(gap_rows),
            "median_orig_db": round(float(np.median([g["orig_rms_db"] for g in gap_rows])), 1),
            "median_dub_db": round(float(np.median([g["dub_rms_db"] for g in gap_rows])), 1),
            "median_delta_db": round(float(np.median([g["delta_db"] for g in gap_rows])), 1),
            "gaps_dub_below_-60db": sum(1 for g in gap_rows if g["dub_rms_db"] < -60),
        }
    (OUT / "gap_table.md").write_text(
        "# Part C — inter-cue gap ambience (dead-bed check)\n\n"
        + json.dumps(gstats, indent=1) + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")

    # ---------- stdout summary for the report writer ----------
    pitch_flags = [r for r in delta_rows if r["pitch_ratio"] and
                   (r["pitch_ratio"] < PITCH_LO or r["pitch_ratio"] > PITCH_HI)]
    dur_flags = [r for r in delta_rows if r["dur_ratio"] and
                 (r["dur_ratio"] < DUR_LO or r["dur_ratio"] > DUR_HI)]
    gender_flags = [r for r in delta_rows if any(f.startswith("GENDER") for f in r["flags"])]
    summary = {
        "frame_stats": stats,
        "pitch_mismatch_count": len(pitch_flags),
        "pitch_mismatch": [(r["seg"], r["pitch_ratio"], r["orig_f0"], r["dub_f0"],
                            r["orig_gender"], r["dub_gender"]) for r in pitch_flags],
        "duration_mismatch_count": len(dur_flags),
        "gender_label_flips": [(r["seg"], r["orig_gender"], r["dub_gender"]) for r in gender_flags],
        "restore_demo": restore_rows,
        "gap_stats": gstats,
        "worst_end_delta": sorted(
            [(r["seg"], r["end_delta"], r["mouth_residual_s"]) for r in frame_rows
             if r["end_delta"] is not None], key=lambda x: x[1])[:10],
        "worst_residual": sorted(
            [(r["seg"], r["mouth_residual_s"], r["end_delta"]) for r in frame_rows],
            key=lambda x: -x[1])[:10],
    }
    print("\n===SUMMARY_JSON===")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
