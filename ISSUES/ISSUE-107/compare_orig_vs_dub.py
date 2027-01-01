#!/usr/bin/env python3
"""Original-vs-dub scoreboard in the v3.2 compare_metadata layout.

Language-agnostic: cue windows come from the subtitle files, speech bounds
come from energy, and gender comes from the pipeline F0 estimator. Meaning
and source-language leak stay unscored unless a back-ASR transcript is passed.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import soundfile as sf

TIME_RE = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
)


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -90.0
    return 20.0 * math.log10(float(np.sqrt(np.mean(np.square(x)) + 1e-12)))


def parse_srt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\n\s*\n", text.strip())
    cues = []
    for block in blocks:
        lines = [line.strip("\ufeff") for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        stamp = next((line for line in lines if "-->" in line), "")
        match = TIME_RE.search(stamp)
        if not match:
            continue
        nums = [int(part) for part in match.groups()]
        start = nums[0] * 3600 + nums[1] * 60 + nums[2] + nums[3] / 1000.0
        end = nums[4] * 3600 + nums[5] * 60 + nums[6] + nums[7] / 1000.0
        body = " ".join(line for line in lines if line != stamp and not line.isdigit())
        cues.append({"start": start, "end": end, "text": body})
    return cues


def slice_audio(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(round(start * sr)))
    b = min(len(audio), int(round(end * sr)))
    if b <= a:
        return np.zeros(0, dtype=np.float32)
    return audio[a:b]


def active_mask(audio: np.ndarray, sr: int, thresh_db: float = -36.0) -> np.ndarray:
    hop = max(1, int(sr * 0.02))
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = audio[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    return db > thresh_db


def speech_bounds(audio: np.ndarray, sr: int, t0: float, thresh_db: float = -36.0) -> tuple[float, float, float]:
    mask = active_mask(audio, sr, thresh_db)
    if mask.size == 0 or not np.any(mask):
        return t0, t0, 0.0
    idx = np.where(mask)[0]
    start = t0 + int(idx[0]) * 0.02
    end = t0 + (int(idx[-1]) + 1) * 0.02
    cov = 100.0 * float(idx.size) / float(mask.size)
    return start, end, cov


def onset_before(audio: np.ndarray, sr: int, cue_start: float, cue_end: float, lookback_s: float = 0.80) -> float:
    """First speech onset near the cue. Ignore a search window that begins mid-speech."""
    search_start = max(0.0, cue_start - lookback_s)
    window = slice_audio(audio, sr, search_start, cue_end + 0.25)
    mask = active_mask(window, sr)
    if mask.size == 0 or not np.any(mask):
        return cue_start
    # Walk left from the cue start so earlier dialogue does not become this line's onset.
    cue_frame = int(round((cue_start - search_start) / 0.02))
    cue_frame = min(max(cue_frame, 0), mask.size - 1)
    if mask[cue_frame]:
        i = cue_frame
        while i > 0 and mask[i - 1]:
            i -= 1
        return search_start + i * 0.02
    later = np.where(mask[cue_frame:])[0]
    if later.size:
        return cue_start + int(later[0]) * 0.02
    earlier = np.where(mask[:cue_frame])[0]
    if earlier.size:
        return search_start + int(earlier[-1]) * 0.02
    return cue_start


def gender_of(path: Path) -> tuple[str, float]:
    try:
        from autodub.audio.diarize import estimate_wav_gender

        return estimate_wav_gender(path)
    except Exception:
        return "unknown", 0.0


def write_slice(audio: np.ndarray, sr: int, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), audio, sr)
    return dest


def pearson(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or len(a) != len(b):
        return 0.0
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if float(np.std(x)) < 1e-9 or float(np.std(y)) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def compare(
    *,
    orig_wav: Path,
    dub_wav: Path,
    fg_wav: Path,
    orig_srt: Path,
    dub_srt: Path,
    out_txt: Path,
    work: Path,
    orig_pad_s: float = 0.0,
    qa_report: Path | None = None,
) -> dict:
    orig, orig_sr = load_mono(orig_wav)
    dub, dub_sr = load_mono(dub_wav)
    fg, fg_sr = load_mono(fg_wav)
    if orig_pad_s > 0:
        orig = np.concatenate([np.zeros(int(round(orig_pad_s * orig_sr)), dtype=np.float32), orig])
    orig_cues = parse_srt(orig_srt)
    dub_cues = parse_srt(dub_srt)
    n = min(len(orig_cues), len(dub_cues))
    rows = []
    taxonomy: dict[str, list[str]] = {}
    orig_levels: list[float] = []
    dub_levels: list[float] = []

    def add(kind: str, label: str) -> None:
        taxonomy.setdefault(kind, []).append(label)

    for index in range(n):
        src = orig_cues[index]
        tgt = dub_cues[index]
        cue_id = f"cue_{index + 1:04d}"
        pad = 0.20
        fg_win = slice_audio(fg, fg_sr, src["start"], src["end"] + pad)
        dub_win = slice_audio(dub, dub_sr, src["start"], src["end"] + pad)
        _fg_st, dub_en, cov = speech_bounds(fg_win, fg_sr, src["start"])
        if dub_en <= src["start"]:
            _fg_st, dub_en, cov = speech_bounds(dub_win, dub_sr, src["start"])
        dub_st = onset_before(fg, fg_sr, src["start"], src["end"])
        if rms_db(slice_audio(fg, fg_sr, src["start"], src["end"])) < -40.0:
            dub_st = onset_before(dub, dub_sr, src["start"], src["end"])
        start_ms = int(round((dub_st - src["start"]) * 1000))
        end_ms = int(round((dub_en - src["end"]) * 1000))
        orig_dur = max(0.04, src["end"] - src["start"])
        dub_dur = max(0.0, dub_en - dub_st)
        dur_ratio = dub_dur / orig_dur
        orig_rms = rms_db(slice_audio(orig, orig_sr, src["start"], src["end"]))
        dub_rms = rms_db(slice_audio(dub, dub_sr, src["start"], src["end"]))
        orig_levels.append(orig_rms)
        dub_levels.append(dub_rms)

        orig_clip = write_slice(slice_audio(orig, orig_sr, src["start"], src["end"]), orig_sr, work / f"{cue_id}_orig.wav")
        dub_clip = write_slice(slice_audio(fg, fg_sr, src["start"], max(src["end"], dub_en)), fg_sr, work / f"{cue_id}_dub.wav")
        orig_gender, orig_f0 = gender_of(orig_clip)
        dub_gender, dub_f0 = gender_of(dub_clip)

        fails: list[str] = []
        label = f"{src['start']:.2f}-{src['end']:.2f}s ({cue_id})"
        if dub_dur < 0.08 or cov < 20.0:
            fails.append("dropped_line")
            add("dropped_line", label)
        elif cov < 55.0:
            fails.append("silence_gap")
            add("silence_gap", label)
        if abs(start_ms) > 150:
            fails.append("start_drift")
            add("start_drift", label)
        if end_ms > 150:
            fails.append("late_end")
            add("late_end", label)
        elif end_ms < -150:
            fails.append("early_end")
            add("early_end", label)
        if orig_gender in {"male", "female"} and dub_gender in {"male", "female"} and orig_gender != dub_gender:
            fails.append("gender_mismatch")
            add("gender_mismatch", label)
        if abs(dub_rms - orig_rms) > 4.5:
            fails.append("intensity_mismatch")
            add("intensity_mismatch", label)
        overlap = 0.0
        if index + 1 < n:
            next_start = orig_cues[index + 1]["start"]
            overlap = max(0.0, dub_en - next_start)
            if overlap > 0.02:
                fails.append("overlap")
                add("overlap", label)

        core_fail = {"dropped_line", "silence_gap", "start_drift", "late_end", "gender_mismatch", "overlap"}
        rows.append(
            {
                "id": cue_id,
                "orig": f"{src['start']:.1f}-{src['end']:.1f}",
                "dub": f"{dub_st:.1f}-{dub_en:.1f}",
                "start_ms": start_ms,
                "end_ms": end_ms,
                "dur_ratio": dur_ratio,
                "cov": cov,
                "orig_f0": orig_f0,
                "dub_f0": dub_f0,
                "orig_g": orig_gender,
                "dub_g": dub_gender,
                "orig_rms": orig_rms,
                "dub_rms": dub_rms,
                "overlap": overlap,
                "fails": fails,
                "core": not (core_fail & set(fails)),
                "strict": not fails,
                "src_text": src["text"],
                "dub_text": tgt["text"],
            }
        )

    silence = []
    duration = min(len(orig) / orig_sr, len(fg) / fg_sr)
    t = 0.0
    while t < duration - 1.0:
        orig_db = rms_db(slice_audio(orig, orig_sr, t, t + 1.0))
        fg_db = rms_db(slice_audio(fg, fg_sr, t, t + 1.0))
        if orig_db > -30.0 and fg_db < -40.0:
            silence.append((t, t + 1.0, orig_db, fg_db))
            add("silence_sweep_vs_orig", f"{t:.1f}-{t + 1.0:.1f}s")
        t += 1.0

    core = sum(1 for row in rows if row["core"])
    strict = sum(1 for row in rows if row["strict"])
    gender_n = sum(1 for row in rows if "gender_mismatch" in row["fails"])
    overlap_n = sum(1 for row in rows if "overlap" in row["fails"])
    timing_n = sum(1 for row in rows if abs(row["end_ms"]) <= 150)
    intensity_n = sum(1 for row in rows if "intensity_mismatch" in row["fails"])
    dropped_n = sum(1 for row in rows if "dropped_line" in row["fails"] or "silence_gap" in row["fails"])
    median_end = float(np.median([row["end_ms"] for row in rows])) if rows else 0.0
    intensity_corr = pearson(orig_levels, dub_levels)

    lines = [
        "=== SIDE-BY-SIDE ORIGINAL vs DUB METADATA REPORT (session-2) ===",
        "Reference ruler: v3.2 compare_metadata columns, language-agnostic.",
        "This scoreboard measures the uploaded session-2 dub. It is the baseline,",
        "not a GPU listen of the code fixes on this branch.",
        f"Original: {orig_wav.name} ({len(orig) / orig_sr:.3f}s, pad {orig_pad_s:.3f}s)",
        f"Dub mix:  {dub_wav.name} ({len(dub) / dub_sr:.3f}s)",
        f"Dub fg:   {fg_wav.name} ({len(fg) / fg_sr:.3f}s)",
        f"Cues compared: {n} (original {len(orig_cues)}, dubbed {len(dub_cues)})",
        f"Core PASS: {core}/{n} ({100.0 * core / max(1, n):.1f}%)",
        f"Strict PASS: {strict}/{n} ({100.0 * strict / max(1, n):.1f}%)",
        f"Timing within ±150 ms (end): {timing_n}/{n}",
        f"Gender mismatches: {gender_n}",
        f"Overlap count: {overlap_n}",
        f"Dropped or silent cues: {dropped_n}",
        f"Intensity fails: {intensity_n}",
        f"Intensity correlation: {intensity_corr:.3f}",
        f"Median end delta: {median_end:+.0f} ms",
        f"1s-sweep silence gaps: {len(silence)}",
        "Meaning drift: not scored (no back-ASR on this machine)",
        "Source-language leak: not scored (no separated residual stems)",
        "Intensity column compares original mix with dubbed mix on the same cue window.",
        "",
        "--- ISSUE TAXONOMY (counts & timestamps) ---",
    ]
    if not taxonomy:
        lines.append("  (none)")
    for kind, items in sorted(taxonomy.items(), key=lambda kv: -len(kv[1])):
        preview = ", ".join(items[:8]) + (f" (+{len(items) - 8} more)" if len(items) > 8 else "")
        lines.append(f"  {kind:24s}: {len(items):2d} | {preview}")
    lines.append("")
    lines.append("--- 1s-STEP SILENCE SWEEP (orig mix > -30 dB & dub fg < -40 dB) ---")
    if not silence:
        lines.append("  (none)")
    for start, end, orig_db, fg_db in silence:
        lines.append(f"  {start:5.1f}-{end:5.1f}s orig={orig_db:.1f}dB dub_fg={fg_db:.1f}dB")
    lines.append("")
    header = (
        f"{'ID':9s} {'Orig(s)':11s} {'Dub(s)':11s} {'StMs':6s} {'EnMs':6s} "
        f"{'DurR':4s} {'Cov%':5s} {'F0(O->D)':11s} {'G':5s} {'RMS(O->D)':13s} {'OV':5s} | Fails"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in rows:
        g = f"{(row['orig_g'][:1] or '?').upper()}>{(row['dub_g'][:1] or '?').upper()}"
        lines.append(
            f"{row['id']:9s} {row['orig']:11s} {row['dub']:11s} "
            f"{row['start_ms']:+6d} {row['end_ms']:+6d} {row['dur_ratio']:4.2f} {row['cov']:5.1f} "
            f"{row['orig_f0']:5.0f}->{row['dub_f0']:<4.0f} {g:5s} "
            f"{row['orig_rms']:5.1f}->{row['dub_rms']:<5.1f} {row['overlap']:5.2f} | "
            f"{';'.join(row['fails']) or 'PASS'}"
        )
    lines.append("")
    if qa_report is not None and qa_report.exists():
        import json

        summary = json.loads(qa_report.read_text(encoding="utf-8")).get("summary") or {}
        lines.append("")
        lines.append("--- SESSION-2 PIPELINE QA SUMMARY (uploaded qa_report) ---")
        for key in (
            "gender_mismatches",
            "intensity_correlation",
            "intensity_fails",
            "timing_fails",
            "overlap_count",
            "intelligibility_fails",
            "max_start_drift_s",
            "max_end_overrun_s",
            "layer_fail",
            "layer_total",
        ):
            if key in summary:
                lines.append(f"  {key}: {summary[key]}")
    lines.append("")
    lines.append("--- CUE TEXT (original | dubbed subtitle) ---")
    for row in rows:
        lines.append(f"{row['id']}: {row['src_text']} | {row['dub_text']}")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "cues": n,
        "core": core,
        "strict": strict,
        "gender_mismatches": gender_n,
        "overlaps": overlap_n,
        "silence_gaps": len(silence),
        "intensity_corr": intensity_corr,
        "out": str(out_txt),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig", type=Path, required=True)
    parser.add_argument("--dub", type=Path, required=True)
    parser.add_argument("--fg", type=Path, required=True)
    parser.add_argument("--orig-srt", type=Path, required=True)
    parser.add_argument("--dub-srt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/autodub-scoreboard"))
    parser.add_argument("--orig-pad-s", type=float, default=0.0)
    parser.add_argument("--qa-report", type=Path, default=None)
    args = parser.parse_args()
    summary = compare(
        orig_wav=args.orig,
        dub_wav=args.dub,
        fg_wav=args.fg,
        orig_srt=args.orig_srt,
        dub_srt=args.dub_srt,
        out_txt=args.out,
        work=args.work,
        orig_pad_s=args.orig_pad_s,
        qa_report=args.qa_report,
    )
    print(summary)


if __name__ == "__main__":
    main()
