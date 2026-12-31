#!/usr/bin/env python3
"""v3.5.3-dev: assign every dialogue/background line to the character stem that carries it.

Rules
  1. A line takes the character of the separated stem whose energy dominates the line window.
  2. Overlapped s1/s2 pairs (same cue, two speakers) go to different characters when their
     separated streams differ by >= 3 semitones. s1 keeps the stem that dominates its solo part
     (before s2 starts); s2 takes the other separated stream of the overlap.
"""
from __future__ import annotations
import re
import numpy as np
import multi_character_fixes as fx

PAIR_MIN_ST = 3.0
ACTIVE_REL_DB = 15.0


def _energy(x):
    return float(np.sum(np.asarray(x, dtype=np.float64) ** 2))


def stem_window_stats(stems: dict, sr: int, a: float, b: float) -> dict:
    out = {}
    for ch, st in stems.items():
        seg = fx.slice_t(st, sr, a, b)
        e = _energy(seg)
        f0 = fx.median_f0(seg, sr) if len(seg) > int(0.08 * sr) and fx.rms_db(seg) > -55 else None
        out[ch] = {"energy": e, "energy_db": round(10 * np.log10(e + 1e-12), 2),
                   "f0_hz": None if f0 is None else round(float(f0), 1)}
    return out


def _dominant(stats: dict) -> str | None:
    act = {ch: s for ch, s in stats.items() if s["energy"] > 0}
    return max(act, key=lambda c: act[c]["energy"]) if act else None


def assign_lines(lines: list[dict], stems: dict, sr: int) -> dict:
    """lines: dicts with dialogue_id, start, end (source window). Returns {dialogue_id: record}."""
    res = {}
    for ln in lines:
        a, b = float(ln["start"]), float(ln["end"])
        st = stem_window_stats(stems, sr, a, b)
        ch = _dominant(st)
        res[ln["dialogue_id"]] = {"dialogue_id": ln["dialogue_id"], "start": a, "end": b, "character": ch,
                                  "rule": "dominant_stem_energy", "stem_stats": st,
                                  "source_f0_hz": st[ch]["f0_hz"] if ch else None}
    by_id = {ln["dialogue_id"]: ln for ln in lines}
    for lid in list(by_id):
        m = re.match(r"^(.*)_s1$", lid)
        if not m or f"{m.group(1)}_s2" not in by_id:
            continue
        r1, r2 = res[lid], res[f"{m.group(1)}_s2"]
        ov_a, ov_b = max(r1["start"], r2["start"]), min(r1["end"], r2["end"])
        if ov_b - ov_a < 0.1:
            continue
        # s1 solo part: from s1 start until s2 starts
        solo_a, solo_b = r1["start"], min(r1["end"], r2["start"])
        if solo_b - solo_a >= 0.2:
            solo = stem_window_stats(stems, sr, solo_a, solo_b)
            c1 = _dominant(solo) or r1["character"]
        else:
            solo, c1 = None, r1["character"]
        ov = stem_window_stats(stems, sr, ov_a, ov_b)
        top = ov[c1]["energy"] if c1 in ov else 0.0
        cands = [c for c, s in ov.items() if c != c1 and s["energy"] > 0 and
                 10 * np.log10(s["energy"] + 1e-12) >= 10 * np.log10(top + 1e-12) - ACTIVE_REL_DB]
        info = {"overlap": [round(ov_a, 3), round(ov_b, 3)], "s1_solo_character": c1,
                "overlap_stats": ov}
        if not cands:
            info["pair_note"] = "no second separated stream active in the overlap; s2 keeps dominant stem"
            r2["pair"] = info
            continue
        c2 = max(cands, key=lambda c: ov[c]["energy"])
        f1 = ov[c1]["f0_hz"] if c1 in ov else None
        f2 = ov[c2]["f0_hz"]
        sep_st = abs(12 * np.log2(f2 / f1)) if f1 and f2 else None
        info.update({"other_stream": c2, "overlap_f0": {c1: f1, c2: f2},
                     "stream_f0_diff_st": None if sep_st is None else round(sep_st, 2)})
        if sep_st is not None and sep_st >= PAIR_MIN_ST:
            if r1["character"] != c1:
                r1["dominant_before_pair_rule"] = r1["character"]
            r1["character"], r1["rule"] = c1, "pair_s1_solo_part"
            r1["source_f0_hz"] = stem_window_stats({c1: stems[c1]}, sr, r1["start"], r1["end"])[c1]["f0_hz"]
            if r2["character"] != c2:
                r2["dominant_before_pair_rule"] = r2["character"]
            r2["character"], r2["rule"] = c2, "pair_s2_other_separated_stream"
            # s2 source F0: its own stream over the overlap (where the two voices are separated)
            r2["source_f0_hz"] = f2
            info["pair_note"] = f"streams differ by {sep_st:.2f} st >= {PAIR_MIN_ST}: s1 -> {c1}, s2 -> {c2}"
        else:
            info["pair_note"] = "streams differ by < 3 st or F0 missing; dominant-stem assignment kept"
        r1["pair"] = info
        r2["pair"] = info
    return res


def semitones(a, b):
    return None if not a or not b else 12 * np.log2(float(a) / float(b))
