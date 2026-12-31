"""Full-column scorecard — ISSUE-105 rebuild of the deleted
``v3.x/_shared/compare_timing_report.py`` as a *view over the reports
src/autodub already writes* (``stage5/sync_report.json`` + ``fitted.json``,
``stage6/qa_report.json``, ``stage2/speaker_evidence.json``). No GPU, no audio:
the old tool re-measured waveforms; this one folds the per-line measurements the
pipeline already persisted into the old column layout:

    MEANING        translation sanity/verify gate      qa_report.translation[].ok
    BACK_ASR       back-ASR intelligibility (WER)      qa_report.layers[] + tts_intelligibility
    GENDER         orig-vs-dub gender conflict         qa_report.layers[].gender_mismatch
    TRUNC          truncated text/audio                "extreme_truncation" / "length_mismatch" reasons
    OVERLAP        dub crosses into the next line      qa_report.sync overlaps
    TIMING_LATE    end past source end by >150ms       sync end_overrun_s / layer "end_overrun"
    PM150          |end delta| <= 150ms, with the      sync_report placed_end - original_end
                   early-end-pass rule (see UNFILLED)
    EMOTION        prosody/emotion mismatch gate       layer "prosody_mismatch" + arousal delta
    ROBOTIC-UTMOS  UTMOS < 3.4                         NOT MEASURED in src/autodub -> n/a (gap)
    AGE            orig-vs-dub age-band mismatch       NOT MEASURED per line -> n/a (gap)
    EARLY_ONSET    dub starts >50ms before onset       sync start_drift_s < -0.05
    INTERNAL_SILENCE  >=80ms hole inside the dub       not persisted by trim stage -> n/a (gap)
    PITCH_DISTANCE |12*log2(dub_f0/orig_f0)| > 4 st    layer original/dubbed f0 fields

    UNFILLED (red mark): end delta < -150ms means the dub stops early and the
    tail stays bed-only. It still *passes* PM150 when the start is within
    +/-150ms, it is not late, it does not overlap, and meaning+truncation pass —
    but it is always red-marked with the gap in ms, exactly like the old rule.

**Honesty rule (binding):** a column is ``"n/a"`` whenever the source reports
cannot answer it — never faked. Columns that are ``n/a`` everywhere land in
``summary["gaps"]`` with the reason, which is the standing record of what the
pipeline does not yet measure.

Usage::

    python scorecard.py --work-dir .work_ep01__hash
    python scorecard.py --qa-report qa.json --sync-report sync.json --json
    scorecard = build_scorecard(qa_report=..., sync_report=...)

Self-test: ``python ISSUES/ISSUE-105/scorecard.py``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Column definitions as metric thresholds — the numbers ARE the old scorecard's
# semantics (PM150 = plus/minus 150ms, etc.), overridable for experiments. No
# word/language lists anywhere; everything below is report parsing + arithmetic.
DEFAULT_LIMITS = {
    "pm150_ms": 150.0,
    "early_onset_ms": 50.0,
    "internal_silence_ms": 80.0,
    "pitch_semitones": 4.0,
    "utmos_min": 3.4,
    "overlap_s": 0.02,
}

COLUMNS = [
    "meaning",
    "back_asr",
    "gender",
    "trunc",
    "overlap",
    "timing_late",
    "pm150",
    "emotion",
    "robotic_utmos",
    "age",
    "early_onset",
    "internal_silence",
    "pitch_distance",
]

# Columns the old report counted as the "core" pass (hard gates).
CORE_COLUMNS = {
    "meaning",
    "back_asr",
    "gender",
    "trunc",
    "overlap",
    "timing_late",
    "early_onset",
    "internal_silence",
}

UNKNOWN_GENDERS = {"", "unknown", "none", "null"}


def _num(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _opt_num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coalesce_num(*values):
    """First value that parses as a number — unlike ``or``, keeps real 0.0s."""
    for value in values:
        out = _opt_num(value)
        if out is not None:
            return out
    return None


def _index(rows, *keys) -> dict:
    out = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        key = None
        for k in keys:
            if row.get(k) is not None:
                key = str(row.get(k))
                break
        if key:
            out[key] = row
    return out


def build_scorecard(
    *,
    qa_report: dict | None = None,
    sync_report: dict | None = None,
    fitted: list | None = None,
    speaker_evidence: dict | None = None,
    limits: dict | None = None,
) -> dict:
    """Fold every available per-line measurement into the scorecard grid."""
    lim = {**DEFAULT_LIMITS, **(limits or {})}
    qa = qa_report or {}
    rep = sync_report or {}
    fitted = fitted or []

    decisions = _index(rep.get("segments"), "segment_id", "id")
    qa_sync = qa.get("sync") or {}
    sync_rows = _index(qa_sync.get("segments"), "segment_id", "id")
    layer_rows = _index(qa.get("layers"), "segment_id", "id")
    trans_rows = _index(qa.get("translation"), "segment_id", "id")
    clarity_rows = _index(qa.get("clarity"), "segment_id", "id")
    intensity_rows = _index(qa.get("intensity"), "segment_id", "id")
    fitted_rows = _index(fitted, "segment_id", "id")

    # Back-ASR evidence: tts_intelligibility entries exist only when the check
    # actually ran (stage5 caches them per synthesized segment).
    intel: dict[str, dict] = {}
    for row in rep.get("tts_intelligibility") or []:
        if isinstance(row, dict) and row.get("segment_id"):
            intel[str(row["segment_id"])] = row
    for row in fitted:
        entry = (row or {}).get("tts_intelligibility")
        seg_id = (row or {}).get("segment_id")
        if isinstance(entry, dict) and seg_id:
            intel.setdefault(str(seg_id), entry)
    turn_map = {str(k): str(v) for k, v in (rep.get("turn_map") or {}).items()}
    emotions = rep.get("emotions") or {}
    faults = rep.get("faults") or []
    fault_by_seg = _index(faults, "segment_id", "id")

    # Overlap pairs: "a" is the line that crosses into "b" (old `crosses_next`).
    overlap_pairs = qa_sync.get("overlaps") or []
    crossing_ids = {str(o.get("a")) for o in overlap_pairs if isinstance(o, dict) and o.get("a")}

    def _seg_sort_key(seg_id: str):
        row = decisions.get(seg_id) or sync_rows.get(seg_id) or {}
        return (
            _num(row.get("placed_start") or row.get("start") or row.get("original_start") or 0.0),
            str(seg_id),
        )

    seg_ids = sorted(
        set(decisions) | set(sync_rows) | set(layer_rows) | set(trans_rows),
        key=_seg_sort_key,
    )

    rows = []
    for seg_id in seg_ids:
        rows.append(
            _build_row(
                seg_id,
                decision=decisions.get(seg_id),
                sync_row=sync_rows.get(seg_id),
                layer=layer_rows.get(seg_id),
                translation=trans_rows.get(seg_id),
                clarity=clarity_rows.get(seg_id),
                intensity=intensity_rows.get(seg_id),
                fitted=fitted_rows.get(seg_id),
                intel=intel.get(seg_id) or intel.get(turn_map.get(seg_id, "")),
                emotion_target=emotions.get(seg_id) or emotions.get(turn_map.get(seg_id, "")),
                fault=fault_by_seg.get(seg_id),
                crossed_next=seg_id in crossing_ids,
                speaker_evidence=(speaker_evidence or {}).get(
                    str((decisions.get(seg_id) or layer_rows.get(seg_id) or {}).get("speaker") or "")
                ),
                lim=lim,
            )
        )

    summary = _summarize(rows, lim)
    return {"columns": COLUMNS, "limits": lim, "rows": rows, "summary": summary}


def _build_row(
    seg_id: str,
    *,
    decision: dict | None,
    sync_row: dict | None,
    layer: dict | None,
    translation: dict | None,
    clarity: dict | None,
    intensity: dict | None,
    fitted: dict | None,
    intel: dict | None,
    emotion_target: dict | None,
    fault: dict | None,
    crossed_next: bool,
    speaker_evidence: dict | None,
    lim: dict,
) -> dict:
    decision = decision or {}
    sync_row = sync_row or {}
    layer = layer or {}
    translation = translation or {}
    reasons = [str(r) for r in (layer.get("reasons") or [])]
    trans_reasons = [str(r) for r in (translation.get("reasons") or [])]

    placed_start = _coalesce_num(decision.get("placed_start"), sync_row.get("placed_start"))
    placed_end = _coalesce_num(decision.get("placed_end"), sync_row.get("placed_end"))
    original_start = _opt_num(decision.get("original_start"))
    original_end = _opt_num(decision.get("original_end"))

    # Signed deltas. qa audit only keeps drift (signed) + overrun (clamped); the
    # signed END delta needs original_end from the sync report — when it is
    # missing and overrun is 0 the true delta magnitude is unknowable -> abstain.
    start_drift = _opt_num(sync_row.get("start_drift_s"))
    if start_drift is None and placed_start is not None and original_start is not None:
        start_drift = placed_start - original_start
    end_overrun = _opt_num(sync_row.get("end_overrun_s"))
    if end_overrun is None and "end_overrun_s" in layer:
        end_overrun = _opt_num(layer.get("end_overrun_s"))
    end_delta_ms = None
    if placed_end is not None and original_end is not None:
        end_delta_ms = round((placed_end - original_end) * 1000.0)
    elif end_overrun is not None and end_overrun > 0:
        end_delta_ms = round(end_overrun * 1000.0)  # only the positive half is recoverable

    cols: dict[str, str] = {}
    detail: dict[str, object] = {}

    # --- MEANING: translation verify + sanity gate -------------------------
    if translation:
        cols["meaning"] = "pass" if translation.get("ok") else "fail"
        detail["meaning_reasons"] = trans_reasons
    else:
        cols["meaning"] = "n/a"

    # --- BACK_ASR: intelligibility (WER) gate -------------------------------
    if "intelligibility" in reasons:
        cols["back_asr"] = "fail"
    elif intel is not None:
        cols["back_asr"] = "pass" if intel.get("ok", True) else "fail"
        detail["wer"] = intel.get("wer")
    elif layer:
        # compare_vocal_layers defaults words_ok=True when the check never ran —
        # a pass with no evidence is an assumed pass, which we refuse to fake.
        cols["back_asr"] = "n/a"
    else:
        cols["back_asr"] = "n/a"
    if layer.get("wer") is not None:
        detail.setdefault("wer", layer.get("wer"))

    # --- GENDER -------------------------------------------------------------
    orig_g = str(layer.get("original_gender") or "").lower()
    dub_g = str(layer.get("dubbed_gender") or "").lower()
    if layer.get("gender_mismatch") or "gender_mismatch" in reasons:
        cols["gender"] = "fail"
    elif orig_g not in UNKNOWN_GENDERS and dub_g not in UNKNOWN_GENDERS:
        cols["gender"] = "pass"
    else:
        cols["gender"] = "n/a"
    if orig_g or dub_g:
        detail["gender"] = f"{orig_g or '?'}>{dub_g or '?'}"

    # --- TRUNC --------------------------------------------------------------
    if "extreme_truncation" in trans_reasons or "length_mismatch" in reasons:
        cols["trunc"] = "fail"
    elif translation or layer:
        cols["trunc"] = "pass"
    else:
        cols["trunc"] = "n/a"

    # --- OVERLAP ------------------------------------------------------------
    overlap_s = _opt_num(sync_row.get("overlap_s"))
    if crossed_next or (overlap_s or 0.0) > lim["overlap_s"]:
        cols["overlap"] = "fail"
    elif sync_row or decision:
        cols["overlap"] = "pass"
    else:
        cols["overlap"] = "n/a"
    detail["overlap_s"] = overlap_s

    # --- TIMING_LATE ----------------------------------------------------------
    late = (end_overrun or 0.0) > (lim["pm150_ms"] / 1000.0)
    if late or "end_overrun" in reasons or sync_row.get("past_media_end"):
        cols["timing_late"] = "fail"
    elif end_overrun is not None or decision:
        cols["timing_late"] = "pass"
    else:
        cols["timing_late"] = "n/a"

    # --- PM150 (+ UNFILLED early-pass rule) -----------------------------------
    unfilled = {"marked": False, "gap_ms": 0}
    pm150_strict = None
    early_pass = False
    if end_delta_ms is not None:
        pm150_strict = abs(end_delta_ms) <= lim["pm150_ms"]
        unfilled["marked"] = end_delta_ms < -lim["pm150_ms"]
        unfilled["gap_ms"] = max(0, -end_delta_ms) if unfilled["marked"] else 0
        start_ok = abs(start_drift or 0.0) * 1000.0 <= lim["pm150_ms"]
        meaning_complete = cols["meaning"] == "pass" and cols["trunc"] == "pass"
        early_pass = bool(
            unfilled["marked"] and start_ok and not late and cols["overlap"] != "fail" and meaning_complete
        )
        cols["pm150"] = "pass" if (pm150_strict or early_pass) else "fail"
    else:
        # overrun == 0 and no original_end: we know it is not late, but the
        # early gap size is unknowable — abstain rather than guess a pass.
        cols["pm150"] = "n/a"
    detail["end_delta_ms"] = end_delta_ms
    detail["pm150_strict"] = pm150_strict
    detail["early_pass"] = early_pass

    # --- EMOTION --------------------------------------------------------------
    orig_arousal = _opt_num(layer.get("original_arousal"))
    dub_arousal = _opt_num(layer.get("dubbed_arousal"))
    if "prosody_mismatch" in reasons:
        cols["emotion"] = "fail"
    elif orig_arousal is not None or dub_arousal is not None:
        cols["emotion"] = "pass"
    else:
        cols["emotion"] = "n/a"
    if orig_arousal is not None and dub_arousal is not None:
        detail["arousal_delta"] = round(dub_arousal - orig_arousal, 4)
    if emotion_target:
        detail["emotion_target"] = emotion_target.get("emotion")

    # --- ROBOTIC-UTMOS --------------------------------------------------------
    utmos = None
    for record in (decision, layer, fitted or {}):
        if record and record.get("utmos") is not None:
            utmos = _opt_num(record.get("utmos"))
            break
    if utmos is None:
        cols["robotic_utmos"] = "n/a"  # UTMOS model not integrated — optional gate.
    else:
        cols["robotic_utmos"] = "pass" if utmos >= lim["utmos_min"] else "fail"
    detail["utmos"] = utmos

    # --- AGE -------------------------------------------------------------------
    # No per-line orig-vs-dub age measurement exists in the reports. Speaker-level
    # evidence (stage2) is attached for context but cannot score the column.
    cols["age"] = "n/a"
    if speaker_evidence:
        age_info = speaker_evidence.get("age") or {}
        if age_info.get("group"):
            detail["speaker_age_group"] = age_info.get("group")

    # --- EARLY_ONSET ------------------------------------------------------------
    if start_drift is not None:
        cols["early_onset"] = "fail" if start_drift * 1000.0 < -lim["early_onset_ms"] else "pass"
    else:
        cols["early_onset"] = "n/a"
    detail["start_drift_ms"] = round((start_drift or 0.0) * 1000.0) if start_drift is not None else None

    # --- INTERNAL_SILENCE --------------------------------------------------------
    internal_ms = None
    for record in (decision, layer, fitted or {}):
        for key in ("internal_silence_ms", "internal_silence_s"):
            if record and record.get(key) is not None:
                val = _opt_num(record.get(key))
                if val is not None:
                    internal_ms = val if key.endswith("_ms") else val * 1000.0
                    break
        if internal_ms is not None:
            break
    if internal_ms is None:
        cols["internal_silence"] = "n/a"  # trim stage does not persist gap sizes.
    else:
        cols["internal_silence"] = "fail" if internal_ms >= lim["internal_silence_ms"] else "pass"
    detail["internal_silence_ms"] = internal_ms

    # --- PITCH_DISTANCE ----------------------------------------------------------
    orig_f0 = _opt_num(layer.get("original_f0_hz") or (decision.get("median_f0_hz") if decision else None))
    dub_f0 = _opt_num(layer.get("dubbed_f0_hz"))
    if orig_f0 and dub_f0 and orig_f0 > 0 and dub_f0 > 0:
        st = round(12.0 * math.log2(dub_f0 / orig_f0), 2)
        cols["pitch_distance"] = "fail" if abs(st) > lim["pitch_semitones"] else "pass"
        detail["pitch_semitones"] = st
    else:
        cols["pitch_distance"] = "n/a"
        detail["pitch_semitones"] = None

    fails = [c for c in COLUMNS if cols[c] == "fail"]
    return {
        "segment_id": seg_id,
        "speaker": decision.get("speaker") or layer.get("speaker") or "",
        "layer": decision.get("layer") or layer.get("layer") or "",
        "window": {
            "original_start": original_start,
            "original_end": original_end,
            "placed_start": placed_start,
            "placed_end": placed_end,
        },
        "columns": cols,
        "unfilled": unfilled,
        "fails": fails or ["PASS"],
        "fault": (fault or {}).get("error"),
        "sync_status": decision.get("status"),
        "clarity_margin_db": (clarity or {}).get("margin_db"),
        "intensity_mismatch": bool((intensity or {}).get("mismatch")) if intensity else None,
        "details": detail,
    }


def _summarize(rows: list[dict], lim: dict) -> dict:
    per_col = {c: {"pass": 0, "fail": 0, "n/a": 0, "failing": []} for c in COLUMNS}
    for row in rows:
        for c in COLUMNS:
            v = row["columns"][c]
            per_col[c][v] += 1
            if v == "fail":
                per_col[c]["failing"].append(row["segment_id"])
    all_pass = sum(1 for r in rows if r["fails"] == ["PASS"])
    core_pass = sum(1 for r in rows if not (set(r["fails"]) & CORE_COLUMNS))
    unfilled = [r["segment_id"] for r in rows if r["unfilled"]["marked"]]
    gaps = {}
    for c in COLUMNS:
        if rows and per_col[c]["n/a"] == len(rows):
            gaps[c] = _GAP_REASONS.get(c, "no data source in current reports")
    return {
        "lines": len(rows),
        "all_column_pass": all_pass,
        "core_pass": core_pass,
        "unfilled_marked": len(unfilled),
        "unfilled_ids": unfilled,
        "per_column": {c: {k: v for k, v in d.items() if k != "failing"} | {"failing": d["failing"]} for c, d in per_col.items()},
        "gaps": gaps,
    }


_GAP_REASONS = {
    "robotic_utmos": "UTMOS model not integrated in src/autodub -- optional model gate, add a scorer then fold it in",
    "age": "no per-line orig-vs-dub age-band measurement in reports (speaker_evidence is speaker-level, not a comparison)",
    "internal_silence": "internal pause sizes not persisted (audio/trim.py computes but drops them; layer metrics don't include a silence-hole measure)",
    "back_asr": "intelligibility check never ran for these lines (verify_tts_intelligibility off / no ASR backend)",
    "pm150": "no original end times recoverable -- sync_report.segments missing",
    "meaning": "no translation gate ran (stage6 QA translation rows absent)",
    "gender": "gender acoustics unknown on both sides",
}


def format_table(scorecard: dict) -> str:
    """Console rendering in the spirit of the old per-line table."""
    rows = scorecard.get("rows") or []
    summary = scorecard.get("summary") or {}
    marks = {"pass": ".", "fail": "X", "n/a": "-"}
    head = " ".join(f"{c.upper()[:7]:>7s}" for c in COLUMNS)
    lines = [
        f"=== AUTODUB SCORECARD -- {summary.get('lines', 0)} lines ===",
        f"All-column PASS {summary.get('all_column_pass', 0)}/{summary.get('lines', 0)} | "
        f"Core PASS {summary.get('core_pass', 0)}/{summary.get('lines', 0)} | "
        f"UNFILLED (red) {summary.get('unfilled_marked', 0)}",
        "",
        f"{'ID':<12} {'SPK':<10} {'EndMs':>7} {'Gap':>18} {head}  FAILS",
    ]
    for row in rows:
        det = row.get("details") or {}
        delta = det.get("end_delta_ms")
        gap = (
            f"[RED:UNFILLED -{row['unfilled']['gap_ms']}ms]"
            if row["unfilled"]["marked"]
            else ("LATE!" if row["columns"]["timing_late"] == "fail" else ("OK" if delta is not None else "n/a"))
        )
        cells = " ".join(f"{marks.get(row['columns'][c], '-'):>7s}" for c in COLUMNS)
        delta_s = f"{delta:+7d}" if delta is not None else "    n/a"
        lines.append(f"{row['segment_id']:<12} {str(row['speaker'])[:10]:<10} {delta_s} {gap:>18} {cells}  {','.join(row['fails'])}")
    lines.append("")
    lines.append("--- PER-COLUMN FAILING CELLS ---")
    for c in COLUMNS:
        d = (summary.get("per_column") or {}).get(c) or {}
        failing = d.get("failing") or []
        lines.append(
            f"  {c.upper():<16} fail {d.get('fail', 0):>2}/{summary.get('lines', 0)} "
            f"(n/a {d.get('n/a', 0)}): {', '.join(failing) if failing else '-'}"
        )
    gaps = summary.get("gaps") or {}
    if gaps:
        lines.append("")
        lines.append("--- HONEST GAPS (columns with no data source) ---")
        for c, why in gaps.items():
            lines.append(f"  {c.upper():<16} {why}")
    return "\n".join(lines)


def load_reports(
    work_dir: Path | str | None = None,
    *,
    qa_report_path: Path | str | None = None,
    sync_report_path: Path | str | None = None,
    fitted_path: Path | str | None = None,
    speaker_evidence_path: Path | str | None = None,
) -> dict:
    """Load the report JSONs the scorecard views. Every input is optional."""

    def _load(path):
        path = Path(path) if path else None
        if not path or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — a corrupt report degrades to n/a cells
            return None

    wd = Path(work_dir) if work_dir else None
    return {
        "qa_report": _load(qa_report_path or (wd / "stage6" / "qa_report.json" if wd else None)),
        "sync_report": _load(sync_report_path or (wd / "stage5" / "sync_report.json" if wd else None)),
        "fitted": _load(fitted_path or (wd / "stage5" / "fitted.json" if wd else None)) or [],
        "speaker_evidence": _load(speaker_evidence_path or (wd / "stage2" / "speaker_evidence.json" if wd else None)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fold autodub run reports into the full-column scorecard")
    p.add_argument("--work-dir", type=Path, help="run work dir (stage2/stage5/stage6 under it)")
    p.add_argument("--qa-report", type=Path)
    p.add_argument("--sync-report", type=Path)
    p.add_argument("--fitted", type=Path)
    p.add_argument("--speaker-evidence", type=Path)
    p.add_argument("--out", type=Path, help="write the scorecard JSON here")
    p.add_argument("--json", action="store_true", help="print JSON instead of the table")
    args = p.parse_args(argv)

    reports = load_reports(
        args.work_dir,
        qa_report_path=args.qa_report,
        sync_report_path=args.sync_report,
        fitted_path=args.fitted,
        speaker_evidence_path=args.speaker_evidence,
    )
    if not any(reports.values()):
        print("no reports found — pass --work-dir or report paths", file=sys.stderr)
        return 2
    card = build_scorecard(**reports)
    if args.out:
        Path(args.out).write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(card, indent=2, ensure_ascii=False) if args.json else format_table(card))
    return 0


def _selftest() -> None:
    sync_report = {
        "segments": [
            {  # clean pass
                "segment_id": "seg_0000", "speaker": "SPEAKER_00", "layer": "foreground",
                "original_start": 0.0, "original_end": 2.0,
                "placed_start": 0.05, "placed_end": 2.10, "status": "natural",
            },
            {  # late by 300ms + crossing next line
                "segment_id": "seg_0001", "speaker": "SPEAKER_00", "layer": "foreground",
                "original_start": 2.5, "original_end": 4.0,
                "placed_start": 2.5, "placed_end": 4.30, "status": "capped",
            },
            {  # next line (overlapped-into)
                "segment_id": "seg_0002", "speaker": "SPEAKER_01", "layer": "foreground",
                "original_start": 4.2, "original_end": 5.0,
                "placed_start": 4.35, "placed_end": 5.02, "status": "natural",
            },
            {  # early end, meaning verified -> early-pass + red UNFILLED
                "segment_id": "seg_0003", "speaker": "SPEAKER_01", "layer": "foreground",
                "original_start": 6.0, "original_end": 8.0,
                "placed_start": 6.05, "placed_end": 7.30, "status": "natural",
            },
            {  # early end but meaning NOT verifiable -> PM150 strict fail
                "segment_id": "seg_0004", "speaker": "SPEAKER_02", "layer": "foreground",
                "original_start": 9.0, "original_end": 10.0,
                "placed_start": 9.0, "placed_end": 9.30, "status": "natural",
            },
            {  # pitch distance fail
                "segment_id": "seg_0005", "speaker": "SPEAKER_00", "layer": "foreground",
                "original_start": 11.0, "original_end": 12.0,
                "placed_start": 11.0, "placed_end": 12.0, "status": "natural",
            },
        ],
        "turn_map": {},
        "emotions": {"seg_0000": {"emotion": "sad", "emotion_intensity": 0.6}},
        "tts_intelligibility": [
            {"segment_id": "seg_0000", "ok": True, "wer": 0.02, "transcript": "hello there"},
            {"segment_id": "seg_0003", "ok": True, "wer": 0.0, "transcript": "i'm fine"},
        ],
        "faults": [],
    }
    qa_report = {
        "sync": {
            "segments": [
                {"segment_id": "seg_0000", "placed_start": 0.05, "placed_end": 2.10,
                 "start_drift_s": 0.05, "end_overrun_s": 0.10, "overlap_s": 0.0},
                {"segment_id": "seg_0001", "placed_start": 2.5, "placed_end": 4.30,
                 "start_drift_s": 0.0, "end_overrun_s": 0.30, "overlap_s": 0.05},
                {"segment_id": "seg_0002", "placed_start": 4.35, "placed_end": 5.02,
                 "start_drift_s": 0.15, "end_overrun_s": 0.02, "overlap_s": 0.0},
                {"segment_id": "seg_0003", "placed_start": 6.05, "placed_end": 7.30,
                 "start_drift_s": 0.05, "end_overrun_s": 0.0, "overlap_s": 0.0},
                {"segment_id": "seg_0004", "placed_start": 9.0, "placed_end": 9.30,
                 "start_drift_s": 0.0, "end_overrun_s": 0.0, "overlap_s": 0.0},
                {"segment_id": "seg_0005", "placed_start": 11.0, "placed_end": 12.0,
                 "start_drift_s": -0.09, "end_overrun_s": 0.0, "overlap_s": 0.0},
            ],
            "overlaps": [{"a": "seg_0001", "b": "seg_0002", "overlap_s": 0.05}],
            "ok": False,
        },
        "layers": [
            {"segment_id": "seg_0000", "speaker": "SPEAKER_00", "ok": True, "reasons": [],
             "original_gender": "female", "dubbed_gender": "female",
             "intelligibility_ok": True, "wer": 0.02, "transcript": "hello there",
             "original_f0_hz": 210.0, "dubbed_f0_hz": 220.0,
             "original_arousal": 0.5, "dubbed_arousal": 0.55},
            {"segment_id": "seg_0001", "speaker": "SPEAKER_00", "ok": False,
             "reasons": ["end_overrun", "gender_mismatch"],
             "original_gender": "female", "dubbed_gender": "male",
             "gender_mismatch": True, "intelligibility_ok": True, "wer": 0.0, "transcript": "wait no",
             "original_f0_hz": 210.0, "dubbed_f0_hz": 120.0,
             "original_arousal": 0.7, "dubbed_arousal": 0.6, "end_overrun_s": 0.30},
            {"segment_id": "seg_0003", "speaker": "SPEAKER_01", "ok": True, "reasons": [],
             "original_gender": "unknown", "dubbed_gender": "unknown",
             "intelligibility_ok": True, "wer": 0.0, "transcript": "i'm fine",
             "original_f0_hz": 0.0, "dubbed_f0_hz": 0.0},
            {"segment_id": "seg_0005", "speaker": "SPEAKER_00", "ok": False,
             "reasons": ["prosody_mismatch"],
             "original_gender": "female", "dubbed_gender": "female",
             "intelligibility_ok": True, "wer": 0.1, "transcript": "stay",
             "original_f0_hz": 200.0, "dubbed_f0_hz": 300.0,
             "original_arousal": 0.8, "dubbed_arousal": 0.4},
        ],
        "translation": [
            {"segment_id": "seg_0000", "ok": True, "text": "hello there", "reasons": []},
            {"segment_id": "seg_0001", "ok": False, "text": "wait", "reasons": ["extreme_truncation"]},
            {"segment_id": "seg_0003", "ok": True, "text": "i'm fine", "reasons": []},
            {"segment_id": "seg_0005", "ok": True, "text": "stay", "reasons": []},
        ],
        "clarity": [],
        "intensity": [],
    }

    card = build_scorecard(qa_report=qa_report, sync_report=sync_report)
    by_id = {r["segment_id"]: r for r in card["rows"]}

    r0 = by_id["seg_0000"]
    assert r0["fails"] == ["PASS"], r0["fails"]
    assert r0["columns"]["pm150"] == "pass" and not r0["unfilled"]["marked"]
    assert r0["columns"]["back_asr"] == "pass"  # intel entry exists
    assert r0["columns"]["pitch_distance"] == "pass"  # ~0.8 st
    assert r0["columns"]["robotic_utmos"] == "n/a"
    assert r0["columns"]["age"] == "n/a"
    assert r0["columns"]["internal_silence"] == "n/a"

    r1 = by_id["seg_0001"]
    assert r1["columns"]["timing_late"] == "fail" and r1["columns"]["overlap"] == "fail"
    assert r1["columns"]["gender"] == "fail" and r1["columns"]["meaning"] == "fail"
    assert r1["columns"]["trunc"] == "fail"  # extreme_truncation
    assert r1["columns"]["pm150"] == "fail"  # +300ms
    assert r1["columns"]["pitch_distance"] == "fail"  # 210->120 Hz ≈ -9.7 st
    assert r1["columns"]["back_asr"] == "n/a"  # no intel entry -> honest abstain

    r2 = by_id["seg_0002"]
    assert r2["columns"]["overlap"] == "pass"  # being overlapped-into is not crossing
    assert r2["columns"]["timing_late"] == "pass"  # 20ms < 150ms
    assert r2["columns"]["pm150"] == "pass"  # strict +20ms

    r3 = by_id["seg_0003"]
    assert r3["unfilled"]["marked"] and r3["unfilled"]["gap_ms"] == 700
    assert r3["columns"]["pm150"] == "pass" and r3["details"]["early_pass"] is True
    assert r3["details"]["pm150_strict"] is False
    assert r3["columns"]["gender"] == "n/a"  # unknown/unknown is not a pass
    assert r3["columns"]["pitch_distance"] == "n/a"  # zero f0s

    r4 = by_id["seg_0004"]
    assert r4["unfilled"]["marked"] and r4["unfilled"]["gap_ms"] == 700
    assert r4["columns"]["pm150"] == "fail"  # meaning unverifiable -> early pass NOT granted
    assert r4["columns"]["meaning"] == "n/a"

    r5 = by_id["seg_0005"]
    assert r5["columns"]["early_onset"] == "fail"  # -90ms < -50ms
    assert r5["columns"]["emotion"] == "fail"  # prosody_mismatch
    assert r5["columns"]["pitch_distance"] == "fail"  # +7.02 st
    assert r5["details"]["arousal_delta"] == -0.4

    s = card["summary"]
    assert s["lines"] == 6
    assert s["unfilled_marked"] == 2
    assert s["per_column"]["robotic_utmos"]["n/a"] == 6
    assert s["per_column"]["age"]["n/a"] == 6
    assert set(s["gaps"]) >= {"robotic_utmos", "age", "internal_silence"}

    # Minimal-data run: only a sync report, no QA at all.
    minimal = build_scorecard(sync_report={"segments": sync_report["segments"][:1]})
    m0 = minimal["rows"][0]
    assert m0["columns"]["pm150"] == "pass" and m0["columns"]["meaning"] == "n/a"
    assert minimal["summary"]["lines"] == 1

    # Rendering smoke-test + JSON round-trip.
    table = format_table(card)
    assert "UNFILLED" in table and "seg_0003" in table
    json.loads(json.dumps(card))
    print("scorecard self-test OK")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(main())
    _selftest()
