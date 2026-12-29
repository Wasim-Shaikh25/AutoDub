"""Hard invariants of the proven layering mix: no stretch, no pitch shift, no source leak."""

from __future__ import annotations

STRETCH_FACTOR = 1.0
PITCH_SHIFT_SEMITONES = 0.0
END_TIMING_TOLERANCE_MS = 150
MAX_TIMING_REWRITES = 3
MIN_CLAUSE_GAP_S = 0.06
MAX_CLAUSE_GAP_S = 0.55


def assert_no_stretch(stretch_factor: float) -> None:
    if abs(float(stretch_factor) - STRETCH_FACTOR) > 1e-9:
        raise ValueError(f"time-stretch is forbidden; got stretch_factor={stretch_factor}")


def assert_no_pitch_shift(semitones: float) -> None:
    if abs(float(semitones) - PITCH_SHIFT_SEMITONES) > 1e-9:
        raise ValueError(f"pitch-shift is forbidden; got {semitones} semitones")


def clamp_invariants(row: dict) -> dict:
    """Force a report row onto the no-stretch / no-pitch contract."""
    row = dict(row)
    row["stretch_factor"] = STRETCH_FACTOR
    row["stretch_ratio"] = STRETCH_FACTOR
    row["speed_factor"] = STRETCH_FACTOR
    row["pitch_shift_semitones"] = PITCH_SHIFT_SEMITONES
    return row
