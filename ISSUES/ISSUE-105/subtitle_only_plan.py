"""Subtitle-only line planner — skeleton for ISSUE-105's no-audio mode.

The confirmed gap (FEATURES.md row 52): a video with subtitles but no usable
audio produces nothing today — cues are bound to vocal windows, and
``classify_vocal_layers``'s SNR floor demotes every cue-pinned segment to
``ambient_bed`` on a silent track. This planner is the replacement: cues drive
timing directly, there is nothing to snap to and nothing to classify.

Contract::

    plan_subtitle_only(cues, media_duration=None, ...)
        -> {"lines": [per-cue synth plan], "summary": {...}}

- ``cues`` is a parsed cue list — ``{"start", "end", "text", "speaker"?}``
  dicts. Cleaning/dash-dialogue splitting is upstream
  (``subtitles/parse.py``); this function never re-parses text.
- Each emitted line is a fixed-window TTS job: ``window_start/window_end``,
  ``text``, ``speaker``, and ``constraints`` — the word budget and duration
  bounds the synth stage must hit, the fit class (``fits``/``tight``/``loose``)
  estimated from words-per-second, and explicit ``skip_*`` markers for every
  source-audio transfer the normal pipeline does (vocal snap, envelope
  transfer, affect curve, prosody match, bleed mask) so the port cannot
  "forget" them into a fake measurement.
- ``emotion`` is deliberately ``None``: there is no source performance to copy
  and guessing "neutral" is a fake measurement — left for the downstream LLM
  emotion tagger.
- ``speaker``: cue-carried tag when present (``NAME:`` prefixes / ASS name
  fields, however the caller preserved them), else one default voice. No
  diarization, no cloning — no source voices exist.
- Cues dropped (empty text, fully outside media, zero window) are listed in
  ``summary["dropped"]`` with the reason — nothing vanishes silently.

No GPU, no audio, no language data: windows, word budgets, and arithmetic.

Self-test: ``python ISSUES/ISSUE-105/subtitle_only_plan.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

# Prefer the real tokenizer when the repo source tree is importable (counts
# spaceless-script characters, not just whitespace words). The port then calls
# it directly; the fallback keeps this draft runnable standalone.
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
try:  # pragma: no cover - depends on caller environment
    from autodub.sync.length import word_tokens as _word_tokens
except Exception:  # noqa: BLE001

    def _word_tokens(text: str) -> list[str]:
        return [tok for tok in (text or "").split() if tok.strip()]


MIN_WINDOW_S = 0.04  # hard floor — a window must at least exist


def plan_subtitle_only(
    cues: list[dict],
    media_duration: float | None = None,
    *,
    default_speaker: str = "SPEAKER_00",
    min_window_s: float = 0.6,
    min_gap_s: float = 0.06,
    words_per_second: float = 2.5,
    max_stretch_pct: float = 8.0,
) -> dict:
    """Turn parsed cues into fixed-window synth jobs. Pure logic, no audio."""
    wps = max(0.5, float(words_per_second))
    pct = max(0.0, float(max_stretch_pct)) / 100.0
    lo, hi = 1.0 - pct, 1.0 + pct
    limit = float(media_duration) if media_duration else None

    normalized: list[dict] = []
    dropped: list[dict] = []
    for i, cue in enumerate(cues or []):
        start, end, text = _coerce(cue, i)
        if not text:
            dropped.append({"index": i, "reason": "empty_text", "cue": dict(cue)})
            continue
        if limit is not None:
            if end <= 0.0 or start >= limit:
                dropped.append({"index": i, "reason": "outside_media", "cue": dict(cue)})
                continue
            start, end = max(0.0, start), min(limit, end)
        if end - start < MIN_WINDOW_S:
            dropped.append({"index": i, "reason": "zero_window", "cue": dict(cue)})
            continue
        normalized.append(
            {"index": i, "start": start, "end": end, "text": text,
             "speaker": str(cue.get("speaker") or "").strip() or default_speaker,
             "notes": []}
        )
    normalized.sort(key=lambda c: (c["start"], c["end"]))

    # Overlap hygiene: split contested space at the midpoint — the same rule
    # _separate_overlaps applies to dubbed windows. Keeps both cues anchored.
    for prev, curr in zip(normalized, normalized[1:]):
        if curr["start"] >= prev["end"] + min_gap_s:
            continue
        mid = 0.5 * (prev["end"] + curr["start"])
        new_prev_end = max(prev["start"] + MIN_WINDOW_S, mid - 0.5 * min_gap_s)
        new_curr_start = min(curr["end"] - MIN_WINDOW_S, mid + 0.5 * min_gap_s)
        if new_curr_start < new_prev_end + min_gap_s:
            new_curr_start = min(curr["end"] - MIN_WINDOW_S, new_prev_end + min_gap_s)
        prev["notes"].append("overlap_split_with_next")
        curr["notes"].append("overlap_split_with_prev")
        prev["end"], curr["start"] = new_prev_end, max(new_curr_start, new_prev_end + min_gap_s)

    # Floor tiny windows, expanding symmetrically into free space only.
    for i, cue in enumerate(normalized):
        dur = cue["end"] - cue["start"]
        if dur >= min_window_s:
            continue
        prev_end = normalized[i - 1]["end"] + min_gap_s if i else 0.0
        next_start = normalized[i + 1]["start"] - min_gap_s if i + 1 < len(normalized) else (limit or cue["end"] + 1.0)
        pad = 0.5 * (min_window_s - dur)
        cue["start"] = max(prev_end, cue["start"] - pad)
        cue["end"] = min(next_start, cue["end"] + pad)
        if cue["end"] - cue["start"] < min_window_s:
            cue["end"] = min(next_start, cue["start"] + min_window_s)
        cue["notes"].append("expanded_to_min_window")

    lines: list[dict] = []
    for n, cue in enumerate(normalized):
        window = max(MIN_WINDOW_S, cue["end"] - cue["start"])
        words = _word_tokens(cue["text"])
        est_spoken = len(words) / wps if words else 0.0
        ratio = est_spoken / window if window else 99.0
        fit = "tight" if ratio > hi else ("loose" if ratio < lo else "fits")
        lines.append(
            {
                "id": f"cue_{n:04d}",
                "cue_index": cue["index"],
                "window_start": round(cue["start"], 3),
                "window_end": round(cue["end"], 3),
                "text": cue["text"],
                "speaker": cue["speaker"],
                "emotion": None,  # abstained: no source performance, no fake label
                "constraints": {
                    "word_budget": max(1, int(round(window * wps))),
                    "est_spoken_s": round(est_spoken, 3),
                    "acceptable_duration_s": [round(window * lo, 3), round(window * hi, 3)],
                    "fit": fit,
                    "rewrite_hint": "shorter" if fit == "tight" else ("fuller" if fit == "loose" else "none"),
                    "max_stretch_pct": float(max_stretch_pct),
                    # Source-audio transfers are IMPOSSIBLE in this mode — recorded
                    # as explicit skips so the port cannot silently "measure" them.
                    "skip_vocal_snap": True,
                    "skip_envelope_transfer": True,
                    "skip_affect_curve": True,
                    "skip_source_prosody_match": True,
                    "skip_bleed_mask": True,
                    "skip_source_asr": True,
                },
                "notes": cue["notes"],
            }
        )

    speakers = sorted({line["speaker"] for line in lines})
    return {
        "mode": "subtitle_only",
        "lines": lines,
        "summary": {
            "cues_in": len(cues or []),
            "planned": len(lines),
            "dropped": dropped,
            "speakers": speakers,
            "single_voice": len(speakers) <= 1,
            "fit_counts": {k: sum(1 for l in lines if l["constraints"]["fit"] == k) for k in ("fits", "tight", "loose")},
            "total_window_s": round(sum(l["window_end"] - l["window_start"] for l in lines), 3),
            "gaps": [
                g
                for g in (
                    "emotion unassigned — no source performance to copy; left for the LLM emotion tagger",
                    "speaker attribution default single voice" if len(speakers) <= 1 else "",
                    "no source-ASR original text — source-language cues go through the normal translate stage; target-language cues are already the target text",
                )
                if g
            ],
        },
    }


def _coerce(cue: dict, index: int) -> tuple[float, float, str]:
    try:
        start = float(cue.get("start", 0.0))
    except (TypeError, ValueError):
        start = 0.0
    try:
        end = float(cue.get("end", start))
    except (TypeError, ValueError):
        end = start
    return start, end, str(cue.get("text") or "").strip()


if __name__ == "__main__":
    cues = [
        {"start": 0.0, "end": 2.0, "text": "Hello. How are you today?"},            # fits
        {"start": 1.9, "end": 3.6, "text": "- I'm good. - Me too."},                 # overlaps -> split
        {"start": 5.0, "end": 5.3, "text": "No."},                                   # tiny -> expanded
        {"start": 6.0, "end": 6.4, "text": "Wait a minute I am not done talking yet"},  # tight
        {"start": 8.0, "end": 14.0, "text": "Oh."},                                  # loose
        {"start": 20.0, "end": 21.0, "text": "ALICE: tagged speaker line", "speaker": "SPEAKER_07"},
        {"start": 22.0, "end": 23.0, "text": "   "},                                 # dropped: empty
        {"start": 99.0, "end": 100.0, "text": "past the credits"},                   # dropped: outside media
    ]
    plan = plan_subtitle_only(cues, media_duration=30.0)
    lines = {l["cue_index"]: l for l in plan["lines"]}
    s = plan["summary"]

    assert s["cues_in"] == 8 and s["planned"] == 6
    assert {d["reason"] for d in s["dropped"]} == {"empty_text", "outside_media"}
    assert lines[0]["constraints"]["fit"] == "fits"
    assert lines[1]["window_start"] >= lines[0]["window_end"] + 0.05  # midpoint split + gap
    assert lines[1]["notes"] == ["overlap_split_with_prev"] or "overlap_split_with_prev" in lines[1]["notes"]
    assert lines[2]["window_end"] - lines[2]["window_start"] >= 0.6 - 1e-9
    assert "expanded_to_min_window" in lines[2]["notes"]
    assert lines[3]["constraints"]["fit"] == "tight" and lines[3]["constraints"]["rewrite_hint"] == "shorter"
    assert lines[4]["constraints"]["fit"] == "loose" and lines[4]["constraints"]["rewrite_hint"] == "fuller"
    assert lines[5]["speaker"] == "SPEAKER_07"
    assert lines[0]["speaker"] == "SPEAKER_00"  # default voice
    for line in plan["lines"]:
        assert line["emotion"] is None
        assert line["constraints"]["skip_vocal_snap"] and line["constraints"]["skip_affect_curve"]
        assert line["constraints"]["acceptable_duration_s"][0] < line["window_end"] - line["window_start"] + 1e-6
    import json
    json.loads(json.dumps(plan))
    print("subtitle_only_plan self-test OK")
