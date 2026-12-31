#!/usr/bin/env python3
"""AutoDub v3.6: Hard late-line prevention helpers & surgical patcher for layer_dub_pipeline.py.

Root cause of dash_0001_s2 (+330ms) and dash_0002_s1 (+321ms) LATE violations in v3.5.3:
  1. layer_dub_pipeline.py:1560-1565 checked 'if item.get("is_overlapping", False):' BEFORE
     'elif cfg.timing_rule == "v3.5.1":', setting hard_max_end = ko_en + 0.45 (+450ms!)
     instead of ko_en + 0.15 (+150ms). Because hard_max_end was +450ms, simulate_placement
     did not truncate (+330ms/+321ms had trunc_s=0, gate_cut=True), and when max_tts_calls=5
     exhausted, the pipeline placed the late take anyway.
  2. layer_dub_pipeline.py:1749 (hybrid TTS full_c promotion) checked only gate_b and gate_cut,
     not gate_timing / late_ms <= 150.
  3. layer_dub_pipeline.py:1991 (step_8b_voice_identity_gate _rerender) could swap in a longer
     WAV without re-checking late_ms <= 150 / hard_max_end.
"""
from __future__ import annotations
from pathlib import Path

LATE_TOLERANCE_S = 0.150  # Wasim timing rule (v3.5.1): early end OK, NEVER > +150ms late


def compute_hard_max_end(
    snap_start: float,
    ko_en: float,
    next_s0: float,
    total_dur: float,
    is_overlapping: bool,
    timing_rule: str = "v3.5.1",
) -> float:
    """Compute hard_max_end so late > +150ms is impossible under timing_rule == 'v3.5.1'."""
    if timing_rule == "v3.5.1":
        strict_end = min(total_dur, ko_en + LATE_TOLERANCE_S)
        if is_overlapping:
            # Overlapping speakers may overlap the next speaker, but NEVER end >150ms after their own Korean line.
            return max(min(total_dur, snap_start + 0.25), strict_end) if strict_end < snap_start + 0.25 else strict_end
        return min(total_dur, max(snap_start + 0.25, min(strict_end, next_s0 - 0.04)))
    # Legacy v3.2 compatibility
    if is_overlapping:
        return min(total_dur, ko_en + 0.45)
    # item #69 (A-CRIT): this must be min(), not max() -- the line's end has to respect
    # BOTH the +0.20s floor past its own Korean audio AND the deadline before the next
    # line's start (next_s0 - 0.04). Using max() here let a take legally overlap the
    # next line's window under --timing-rule v3.2 (the supposed frozen golden baseline).
    return min(total_dur, min(ko_en + 0.20, next_s0 - 0.04))


def should_accept_hybrid_full_take(best: dict, full_c: dict, timing_rule: str = "v3.5.1") -> bool:
    """Accept full Chatterbox take over Turbo draft only if it does not introduce a late violation."""
    if not (full_c.get("gate_b") and full_c.get("gate_cut")):
        return False
    if timing_rule == "v3.5.1":
        return bool(full_c.get("gate_timing")) and int(full_c.get("late_ms", 0)) <= 150
    return True


def identity_rerender_fits_window(
    wav_len_samples: int,
    sr: int,
    placed_start: float,
    hard_max_end: float,
    ko_active_end: float,
    timing_rule: str = "v3.5.1",
) -> bool:
    """Ensure a step_8b_voice_identity_gate rerender never ends late or past hard_max_end."""
    if sr <= 0 or wav_len_samples <= 0:
        return False
    pl_en = placed_start + (wav_len_samples / float(sr))
    if pl_en > hard_max_end + 1e-6:
        return False
    if timing_rule == "v3.5.1" and (pl_en - ko_active_end) > LATE_TOLERANCE_S + 1e-6:
        return False
    return True


def patch_layer_dub_pipeline_source(src_text: str) -> str:
    """Apply the minimal surgical late-line fix to layer_dub_pipeline.py text."""
    old_block = (
        '            if item.get("is_overlapping", False):\n'
        '                hard_max_end = min(total_dur, ko_en + 0.45)\n'
        '            elif cfg.timing_rule == "v3.5.1":\n'
        '                hard_max_end = min(total_dur, max(item["snap_start"] + 0.25, min(ko_en + 0.15, next_s0 - 0.04)))\n'
        '            else:\n'
        '                hard_max_end = min(total_dur, max(ko_en + 0.20, next_s0 - 0.04))'
    )
    new_block = (
        '            if cfg.timing_rule == "v3.5.1":\n'
        '                if item.get("is_overlapping", False):\n'
        '                    hard_max_end = min(total_dur, ko_en + 0.15)\n'
        '                else:\n'
        '                    hard_max_end = min(total_dur, max(item["snap_start"] + 0.25, min(ko_en + 0.15, next_s0 - 0.04)))\n'
        '            elif item.get("is_overlapping", False):\n'
        '                hard_max_end = min(total_dur, ko_en + 0.45)\n'
        '            else:\n'
        '                hard_max_end = min(total_dur, min(ko_en + 0.20, next_s0 - 0.04))'
    )
    if old_block not in src_text:
        raise ValueError("Expected hard_max_end block not found in layer_dub_pipeline.py")
    out = src_text.replace(old_block, new_block, 1)

    old_hybrid = '                if full_c["gate_b"] and full_c["gate_cut"]:\n                    best = full_c'
    new_hybrid = (
        '                _hybrid_timing_ok = (full_c["gate_timing"] and full_c["late_ms"] <= 150) if cfg.timing_rule == "v3.5.1" else True\n'
        '                if full_c["gate_b"] and full_c["gate_cut"] and _hybrid_timing_ok:\n'
        '                    best = full_c'
    )
    if old_hybrid in out:
        out = out.replace(old_hybrid, new_hybrid, 1)
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        src = Path(sys.argv[1]).read_text(encoding="utf-8")
        patched = patch_layer_dub_pipeline_source(src)
        Path(sys.argv[2]).write_text(patched, encoding="utf-8")
        print(f"Patched {sys.argv[1]} -> {sys.argv[2]}")
