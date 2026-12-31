"""Regression tests for tts/timing_guard.py, ported from layer_pipeline's
pipeline/layer_pipeline/v3.x/v3.6/test_late_line_fix.py (ISSUES.md items 43/48/50/51).

Kept as close as practical to the original test cases and their exact numeric parameters
(dash_0001_s2 / dash_0002_s1 from a real GPU run's sync report), just renamed to this module's
"strict"/"legacy" TimingRule enum instead of the original "v3.5.1"/"v3.2" version strings.
"""

from __future__ import annotations

from autodub.tts.timing_guard import (
    LATE_TOLERANCE_S,
    compute_hard_max_end,
    fits_available_window,
    identity_rerender_fits_window,
    should_accept_hybrid_full_take,
)


def test_dash_overlapping_lines_cannot_exceed_150ms():
    # Exact dash_0001_s2 parameters from a real GPU run's layered sync report.
    h1 = compute_hard_max_end(
        snap_start=9.131,
        source_active_end=11.271,
        next_start=11.563,
        total_duration=22.0,
        is_overlapping=True,
        timing_rule="strict",
    )
    assert abs((h1 - 11.271) - LATE_TOLERANCE_S) < 1e-6, f"dash_0001_s2 hard_max_end allowed late: {h1 - 11.271:.3f}s"

    # Exact dash_0002_s1 parameters.
    h2 = compute_hard_max_end(
        snap_start=11.563,
        source_active_end=12.962,
        next_start=22.0,
        total_duration=22.0,
        is_overlapping=True,
        timing_rule="strict",
    )
    assert abs((h2 - 12.962) - LATE_TOLERANCE_S) < 1e-6, f"dash_0002_s1 hard_max_end allowed late: {h2 - 12.962:.3f}s"

    # Legacy rule still reproduces the looser +0.45s overlap allowance.
    h_legacy = compute_hard_max_end(
        snap_start=9.131,
        source_active_end=11.271,
        next_start=11.563,
        total_duration=22.0,
        is_overlapping=True,
        timing_rule="legacy",
    )
    assert abs((h_legacy - 11.271) - 0.45) < 1e-6


def test_legacy_non_overlapping_never_crosses_next_line():
    """item #69: under the legacy timing rule, a non-overlapping line's hard_max_end must
    never exceed the next line's start minus the 40ms guard, even though the +0.20s floor past
    source_active_end would otherwise push it later. Before the fix this branch used max()
    instead of min() and could legally place audio past next_start - 0.04, overlapping the next
    line's own window."""
    h = compute_hard_max_end(
        snap_start=9.0,
        source_active_end=11.0,
        next_start=11.10,
        total_duration=22.0,
        is_overlapping=False,
        timing_rule="legacy",
    )
    # source_active_end + 0.20 = 11.20, next_start - 0.04 = 11.06 -- must take the SMALLER one.
    assert abs(h - 11.06) < 1e-6, f"legacy non-overlapping hard_max_end crossed next line: {h}"


def test_hybrid_and_identity_gate_reject_late():
    best = {"gate_b": True, "gate_cut": True, "gate_timing": True, "late_ms": 40}
    late_full = {"gate_b": True, "gate_cut": True, "gate_timing": False, "late_ms": 321}
    ok_full = {"gate_b": True, "gate_cut": True, "gate_timing": True, "late_ms": 110}
    assert not should_accept_hybrid_full_take(best, late_full, "strict")
    assert should_accept_hybrid_full_take(best, ok_full, "strict")

    # Identity rerender: +330ms take rejected, +100ms take accepted.
    sr = 44100
    assert not identity_rerender_fits_window(int(2.47 * sr), sr, 9.131, 11.421, 11.271, "strict")
    assert identity_rerender_fits_window(int(2.24 * sr), sr, 9.131, 11.421, 11.271, "strict")


def test_fits_available_window_rejects_overrun_and_late_rerender():
    sr = 44100
    # Fits comfortably inside the window and within tolerance of its own source duration.
    assert fits_available_window(int(2.0 * sr), sr, available_window_s=2.5, own_source_duration_s=1.95)
    # Exceeds the available placement window outright.
    assert not fits_available_window(int(3.0 * sr), sr, available_window_s=2.5, own_source_duration_s=1.95)
    # Fits the window, but runs more than LATE_TOLERANCE_S past its own source duration under
    # the strict rule.
    assert not fits_available_window(int(2.2 * sr), sr, available_window_s=3.0, own_source_duration_s=2.0)
    # The same candidate is fine under the legacy rule (no lateness check).
    assert fits_available_window(int(2.2 * sr), sr, available_window_s=3.0, own_source_duration_s=2.0, timing_rule="legacy")


def test_fits_available_window_rejects_degenerate_inputs():
    assert not fits_available_window(0, 44100, available_window_s=2.0, own_source_duration_s=2.0)
    assert not fits_available_window(100, 0, available_window_s=2.0, own_source_duration_s=2.0)
