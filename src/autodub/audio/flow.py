"""Whole-episode flow report: does the dub sit evenly in the mix from start to end?

Per-minute dialogue loudness, music-to-dialogue ratio, how often the voice changes
between neighbouring lines, how far lines drifted from the original timing, and
whether any clip join clicks. Written next to the sync report so a bad stretch can
be found without listening to the whole episode.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from autodub.audio.io import load_wav

_FLOOR_DB = -90.0


def _db(value: float) -> float:
    return float(20.0 * math.log10(max(value, 1e-6))) if value > 0 else _FLOOR_DB


def _mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def _active_rms(x: np.ndarray, sr: int, start: float, end: float) -> float:
    a, b = int(max(0.0, start) * sr), int(max(0.0, end) * sr)
    seg = x[a:b]
    return float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0


def minute_levels(
    fg: np.ndarray,
    bgm: np.ndarray | None,
    sr: int,
    rows: list[dict],
    *,
    window_s: float = 60.0,
) -> list[dict[str, Any]]:
    """Dialogue level (dBFS RMS over spoken time) and music level per window."""
    total = len(fg) / float(sr)
    out: list[dict[str, Any]] = []
    t = 0.0
    while t < total - 1e-6:
        end = min(total, t + window_s)
        spoken = [
            (max(t, float(r["placed_start"])), min(end, float(r["placed_end"])))
            for r in rows
            if float(r["placed_end"]) > t and float(r["placed_start"]) < end
        ]
        dialogue = [_active_rms(fg, sr, a, b) for a, b in spoken if b > a]
        weights = [b - a for a, b in spoken if b > a]
        dlg = float(np.average(dialogue, weights=weights)) if dialogue and sum(weights) > 0 else 0.0
        music = _active_rms(bgm, sr, t, end) if bgm is not None else 0.0
        dlg_db, music_db = _db(dlg), _db(music)
        out.append(
            {
                "start_s": round(t, 2),
                "dialogue_db": round(dlg_db, 1),
                "music_db": round(music_db, 1) if bgm is not None else None,
                "music_over_dialogue_db": round(music_db - dlg_db, 1) if dlg > 0 and bgm is not None else None,
                "spoken_s": round(sum(weights), 1),
            }
        )
        t = end
    return out


def voice_switches(rows: list[dict]) -> dict[str, Any]:
    """How often the speaker changes between neighbouring dubbed lines."""
    ordered = sorted(rows, key=lambda r: float(r["placed_start"]))
    switches = sum(1 for a, b in zip(ordered, ordered[1:]) if a.get("speaker") != b.get("speaker"))
    speakers: dict[str, int] = {}
    for r in ordered:
        speakers[str(r.get("speaker"))] = speakers.get(str(r.get("speaker")), 0) + 1
    return {"lines": len(ordered), "switches": switches, "lines_per_speaker": speakers}


def timing_drift(rows: list[dict]) -> dict[str, Any]:
    """Start/end drift of dubbed lines against the original, and frame alignment."""
    starts = [abs(float(r["placed_start"]) - float(r["original_start"])) for r in rows if "original_start" in r]
    ends = [abs(float(r["placed_end"]) - float(r["original_end"])) for r in rows if "original_end" in r]
    on_frame = [r for r in rows if r.get("start_frame") is not None]
    return {
        "max_start_drift_s": round(max(starts), 3) if starts else 0.0,
        "mean_start_drift_s": round(float(np.mean(starts)), 3) if starts else 0.0,
        "max_end_drift_s": round(max(ends), 3) if ends else 0.0,
        "frame_aligned_lines": len(on_frame),
    }


def find_clicks(mixed: np.ndarray, sr: int, rows: list[dict], *, jump: float = 0.35) -> list[float]:
    """Times where a clip edge produces a sample-to-sample jump (an audible click)."""
    hits: list[float] = []
    for r in rows:
        for edge in (float(r["placed_start"]), float(r["placed_end"])):
            i = int(edge * sr)
            lo, hi = max(1, i - 4), min(len(mixed) - 1, i + 4)
            if hi <= lo:
                continue
            if float(np.max(np.abs(np.diff(mixed[lo - 1 : hi])))) > jump:
                hits.append(round(edge, 3))
    return sorted(set(hits))


def build_flow_report(
    mixed_path: Path,
    fg_path: Path,
    bgm_path: Path | None,
    rows: list[dict],
) -> dict[str, Any]:
    rows = [r for r in rows if "placed_start" in r and "placed_end" in r]
    mixed, sr = load_wav(mixed_path)
    fg, fsr = load_wav(fg_path)
    bgm = None
    if bgm_path and Path(bgm_path).exists():
        bgm_audio, bsr = load_wav(bgm_path)
        bgm = _mono(bgm_audio) if bsr == sr else None
    minutes = minute_levels(_mono(fg), bgm, fsr, rows)
    levels = [m["dialogue_db"] for m in minutes if m["spoken_s"] >= 5.0]
    spread = round(max(levels) - min(levels), 1) if len(levels) >= 2 else 0.0
    clicks = find_clicks(_mono(mixed), sr, rows)
    quiet = [m["start_s"] for m in minutes if m["spoken_s"] >= 5.0 and levels and m["dialogue_db"] < np.median(levels) - 4.0]
    buried = [
        m["start_s"]
        for m in minutes
        if m["music_over_dialogue_db"] is not None and m["music_over_dialogue_db"] > -3.0 and m["spoken_s"] >= 5.0
    ]
    return {
        "minutes": minutes,
        "dialogue_level_spread_db": spread,
        "quiet_dialogue_minutes": quiet,
        "music_competes_minutes": buried,
        "voice": voice_switches(rows),
        "timing": timing_drift(rows),
        "clicks": clicks,
        "ok": not clicks and spread <= 6.0 and not buried,
    }
