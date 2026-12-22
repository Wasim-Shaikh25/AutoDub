"""Bidirectional rewrite-first timing helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewriteCandidate:
    text: str
    duration: float
    attempt: int
    path: str = ""


def stretch_bounds(max_stretch_pct: float = 8.0) -> tuple[float, float]:
    pct = max(0.0, float(max_stretch_pct)) / 100.0
    return 1.0 - pct, 1.0 + pct


def duration_ratio(actual_sec: float, target_sec: float) -> float:
    if target_sec <= 0:
        return 99.0
    return float(actual_sec) / float(target_sec)


def outside_polish_band(actual_sec: float, target_sec: float, max_stretch_pct: float = 8.0) -> bool:
    lo, hi = stretch_bounds(max_stretch_pct)
    ratio = duration_ratio(actual_sec, target_sec)
    return ratio < lo - 1e-9 or ratio > hi + 1e-9


def rewrite_direction(actual_sec: float, target_sec: float, max_stretch_pct: float = 8.0) -> str:
    lo, hi = stretch_bounds(max_stretch_pct)
    ratio = duration_ratio(actual_sec, target_sec)
    if ratio > hi:
        return "shorter"
    if ratio < lo:
        return "fuller"
    return "ok"


def pick_closest(candidates: list[RewriteCandidate], target_sec: float) -> RewriteCandidate:
    if not candidates:
        raise ValueError("no rewrite candidates")
    return min(candidates, key=lambda c: abs(duration_ratio(c.duration, target_sec) - 1.0))


def capped_speed(actual_sec: float, target_sec: float, max_stretch_pct: float = 8.0, allow_hard: bool = False) -> float:
    ratio = duration_ratio(actual_sec, target_sec)
    if allow_hard:
        return ratio
    lo, hi = stretch_bounds(max_stretch_pct)
    return min(hi, max(lo, ratio))
