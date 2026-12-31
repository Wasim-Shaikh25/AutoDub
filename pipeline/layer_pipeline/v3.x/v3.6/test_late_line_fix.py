#!/usr/bin/env python3
"""CPU unit tests for v3.6 late-line fix (including exact dash_0001_s2 and dash_0002_s1 cases)."""
from pathlib import Path
from late_line_fix import (
    compute_hard_max_end,
    should_accept_hybrid_full_take,
    identity_rerender_fits_window,
    patch_layer_dub_pipeline_source,
)

def test_dash_overlapping_lines_cannot_exceed_150ms():
    # Exact dash_0001_s2 parameters from v353_gpu/j1/layered_sync_report_v353_dash.json
    h1 = compute_hard_max_end(
        snap_start=9.131, ko_en=11.271, next_s0=11.563, total_dur=22.0,
        is_overlapping=True, timing_rule="v3.5.1",
    )
    assert abs((h1 - 11.271) - 0.15) < 1e-6, f"dash_0001_s2 hard_max_end allowed late: {h1 - 11.271:.3f}s"

    # Exact dash_0002_s1 parameters
    h2 = compute_hard_max_end(
        snap_start=11.563, ko_en=12.962, next_s0=22.0, total_dur=22.0,
        is_overlapping=True, timing_rule="v3.5.1",
    )
    assert abs((h2 - 12.962) - 0.15) < 1e-6, f"dash_0002_s1 hard_max_end allowed late: {h2 - 12.962:.3f}s"

    # Legacy v3.2 still reproduces +0.45s
    h_legacy = compute_hard_max_end(
        snap_start=9.131, ko_en=11.271, next_s0=11.563, total_dur=22.0,
        is_overlapping=True, timing_rule="v3.2",
    )
    assert abs((h_legacy - 11.271) - 0.45) < 1e-6

def test_v32_non_overlapping_never_crosses_next_line():
    """item #69 (A-CRIT): under --timing-rule v3.2, a non-overlapping line's
    hard_max_end must never exceed the next line's start minus the 40ms guard,
    even though the +0.20s floor past ko_en would otherwise push it later.
    Before the fix this branch used max() instead of min() and could legally
    place audio past next_s0 - 0.04, overlapping the next line's own window."""
    h = compute_hard_max_end(
        snap_start=9.0, ko_en=11.0, next_s0=11.10, total_dur=22.0,
        is_overlapping=False, timing_rule="v3.2",
    )
    # ko_en + 0.20 = 11.20, next_s0 - 0.04 = 11.06 -- must take the SMALLER one.
    assert abs(h - 11.06) < 1e-6, f"v3.2 non-overlapping hard_max_end crossed next line: {h}"

def test_hybrid_and_identity_gate_reject_late():
    best = {"gate_b": True, "gate_cut": True, "gate_timing": True, "late_ms": 40}
    late_full = {"gate_b": True, "gate_cut": True, "gate_timing": False, "late_ms": 321}
    ok_full = {"gate_b": True, "gate_cut": True, "gate_timing": True, "late_ms": 110}
    assert not should_accept_hybrid_full_take(best, late_full, "v3.5.1")
    assert should_accept_hybrid_full_take(best, ok_full, "v3.5.1")

    # Identity rerender: +330ms take rejected, +100ms take accepted
    sr = 44100
    assert not identity_rerender_fits_window(int(2.47 * sr), sr, 9.131, 11.421, 11.271, "v3.5.1")
    assert identity_rerender_fits_window(int(2.24 * sr), sr, 9.131, 11.421, 11.271, "v3.5.1")

def test_patch_applies_cleanly_to_v353_dev():
    """The patcher applies cleanly to an UNFIXED copy of layer_dub_pipeline.py."""
    src_path = Path(__file__).resolve().parent.parent / "v3.5.3-dev" / "code" / "layer_dub_pipeline.py"
    if not src_path.exists():
        return
    src_text = src_path.read_text(encoding="utf-8")
    if "hard_max_end = min(total_dur, ko_en + 0.15)" in src_text and "_hybrid_timing_ok" in src_text:
        # Already fixed directly (not via the patcher) -- covered by
        # test_fix_is_wired_into_pipeline_copies() instead.
        return
    patched = patch_layer_dub_pipeline_source(src_text)
    assert "hard_max_end = min(total_dur, ko_en + 0.15)" in patched
    assert "_hybrid_timing_ok" in patched
    compile(patched, str(src_path), "exec")


def test_fix_is_wired_into_pipeline_copies():
    """v3.6: both the tagged incremental line (M) and the dev line (D) must carry the fix.

    restructure/split-pipeline-entrypoint: M's layer_dub_pipeline.py is now a thin orchestrator;
    this fix's actual code (the synthesis closures) lives in phases/phase9_synthesis.py. D's
    entry point is untouched by that restructuring (still one monolithic file), so its check is
    unchanged."""
    root = Path(__file__).resolve().parent.parent
    m_path = root / "v3.5.3" / "phases" / "phase9_synthesis.py"
    d_path = root / "v3.5.3-dev" / "code" / "layer_dub_pipeline.py"
    for p in (m_path, d_path):
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        assert 'if cfg.timing_rule == "v3.5.1":' in text
        assert "hard_max_end = min(total_dur, ko_en + 0.15)" in text, f"{p} missing +150ms overlap fix"
        assert "_hybrid_timing_ok" in text, f"{p} missing hybrid-promotion timing gate"
        compile(text, str(p), "exec")
    # D-only: the identity-gate rerender must reject a take that overruns its window.
    if d_path.exists():
        d_text = d_path.read_text(encoding="utf-8")
        assert "_hard_max_end = pl.get(\"hard_max_end\")" in d_text
        assert "_pl_en > float(_hard_max_end) + 1e-6" in d_text

if __name__ == "__main__":
    test_dash_overlapping_lines_cannot_exceed_150ms()
    test_v32_non_overlapping_never_crosses_next_line()
    test_hybrid_and_identity_gate_reject_late()
    test_patch_applies_cleanly_to_v353_dev()
    test_fix_is_wired_into_pipeline_copies()
    print("ALL v3.6 late_line_fix tests PASSED")
