#!/usr/bin/env python3
"""AutoDub v3.5.1 Compatibility & Reproducibility Layer (--baseline v3.2 + togglable v3.3-v3.5.1 features).

Guarantees Wasim's rule: every new version can reproduce earlier versions' exact behaviour
through the new architecture (ledger, silence chunking, reporting), and layer each
improvement as an independently togglable feature.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import random
import threading
import numpy as np


@dataclass
class BaselineConfig:
    baseline: str = "v3.5"
    tts_model: str = "ChatterboxTTS"
    snap_mode: str = "v3.2"            # "v3.2" (clamped +/-220ms start, +/-300ms end) or "v3.5" (unclamped)
    scoring_mode: str = "v3.5"         # "v3.2" (timing/ASR/cut pure) or "v3.5" (+emotion/UTMOS)
    timing_rule: str = "v3.5.1"        # "v3.2" (+/-150ms both ways) or "v3.5.1" (never late/overlap; early allowed & red-marked)
    emotion_controls: bool = True      # False = neutral anchors + v3.2 temp/seed schedule
    voice_lock: bool = True            # False = v3.2 per-line closest-F0 neutral anchor
    natural_pause: bool = False         # False = v3.2 multi-cue-only placement
    strict_name_probe: bool = True     # True = exact-match probe so foreign names get phonetic respelling
    debias_valence: bool = True        # True = directional cross-lingual valence debias (only when ko_val > dub_val)
    retry_on_late: bool = True         # True = never exit at calls=1 on a late line when meaning gate rejects rewrites
    syllable_calibration: bool = True  # True = pre-TTS per-speaker syllable-rate calibration
    max_tts_calls: int = 6             # v3.2 default = 15 (3 ref seeds + 3 rw x 2 cands x 2 seeds)
    discover_bg_speech: bool = True    # v3.2 default = False
    preserve_nonverbals: bool = True   # v3.2 default = False
    ref_seed_schedule: tuple = ((101, 0.42), (202, 0.30), (303, 0.55))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ref_seed_schedule"] = [list(x) for x in self.ref_seed_schedule]
        return d


def resolve_baseline_config(args) -> BaselineConfig:
    """Resolve --baseline preset first, then apply any explicit CLI overrides."""
    base = getattr(args, "baseline", "v3.5")
    if base == "v3.2":
        cfg = BaselineConfig(
            baseline="v3.2",
            tts_model="ChatterboxTurboTTS",
            snap_mode="v3.2",
            scoring_mode="v3.2",
            timing_rule="v3.2",
            emotion_controls=False,
            voice_lock=False,
            natural_pause=False,
            strict_name_probe=True,
            debias_valence=False,
            retry_on_late=False,
            syllable_calibration=False,
            max_tts_calls=15,
            discover_bg_speech=False,
            preserve_nonverbals=False,
        )
    else:
        cfg = BaselineConfig(
            baseline=base,
            tts_model="ChatterboxTTS",
            snap_mode="v3.2",          # Fixed default: always keep v3.2 +/-220ms start clamp!
            scoring_mode="v3.5",
            timing_rule="v3.5.1",
            emotion_controls=True,
            voice_lock=True,
            natural_pause=True,
            strict_name_probe=True,
            debias_valence=True,
            retry_on_late=True,
            syllable_calibration=True,
            max_tts_calls=6,
            discover_bg_speech=True,
            preserve_nonverbals=True,
        )

    # Explicit overrides (None means "use baseline default")
    for attr in (
        "tts_model", "snap_mode", "scoring_mode", "timing_rule", "emotion_controls", "voice_lock",
        "natural_pause", "strict_name_probe", "debias_valence", "retry_on_late",
        "syllable_calibration", "max_tts_calls", "discover_bg_speech", "preserve_nonverbals",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(cfg, attr, val)
    return cfg


def snap_to_vocals_v32(
    vocals_mono: np.ndarray, sr: int, cue_start: float, cue_end: float,
    prev_end: float, next_start: float, total_dur: float,
) -> tuple[float, float]:
    """Exact port of v3.2 snap_to_vocals: +/-0.30s search, adaptive threshold, hard +/-220ms start & +/-300ms end clamps."""
    w0 = max(0.0, max(prev_end, cue_start - 0.30))
    w1 = min(total_dur, min(next_start, cue_end + 0.30))
    if w1 - w0 < 0.15:
        return cue_start, cue_end
    i0 = max(0, int(round(w0 * sr)))
    i1 = min(len(vocals_mono), int(round(w1 * sr)))
    seg = vocals_mono[i0:i1]
    frame = max(1, int(round(0.020 * sr)))
    n = len(seg) // frame
    if n < 2:
        return cue_start, cue_end
    rms = np.sqrt(np.mean(seg[:n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 10.0 ** (-42.0 / 20.0):
        return cue_start, cue_end
    thresh = max(10.0 ** (-38.0 / 20.0), 0.15 * peak)
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return cue_start, cue_end
    s0 = w0 + float(active[0]) * 0.020
    s1 = w0 + float(active[-1] + 1) * 0.020
    s0 = max(cue_start - 0.22, min(cue_start + 0.22, s0))
    s1 = max(cue_end - 0.30, min(cue_end + 0.30, s1))
    if s1 - s0 < 0.25:
        return cue_start, cue_end
    return round(s0, 3), round(s1, 3)


def score_candidate_v32(
    meaning_ok: bool, gate_b: bool, gate_cut: bool, trunc_s: float,
    gate_c: bool, gate_end: bool, word_ov: float, meaning_sim: float, end_delta_ms: float,
) -> float:
    """Exact port of v3.2 candidate selection scoring formula."""
    return (
        (500.0 if meaning_ok else -1000.0)
        + (200.0 if gate_b else 0.0)
        + (90.0 if gate_cut else -90.0 * trunc_s)
        + (60.0 if gate_c else 0.0)
        + (75.0 if gate_end else 0.0)
        + word_ov * 40.0
        + meaning_sim * 20.0
        - min(3000.0, abs(end_delta_ms)) * 0.08
    )


def pick_best_anchors_v32(anchors: dict, orig_g: str, orig_f0: float | None) -> list[str]:
    """Exact port of v3.2 per-line closest-F0 neutral anchor selection (unconditionally excluding child anchors)."""
    non_child = {k: v for k, v in anchors.items() if v.get("age_band") != "child" and "child" not in k}
    src = non_child if non_child else anchors
    same_g = [k for k, v in src.items() if v.get("gender") == orig_g]
    pool = same_g if same_g else list(src.keys())
    if orig_f0 is None:
        return pool
    return sorted(pool, key=lambda k: abs((src[k].get("f0_med") or orig_f0) - orig_f0))


def det_seed(dialogue_id: str, tag: str, sub: int = 0) -> int:
    """Deterministic per-(line, stage, attempt) 31-bit seed."""
    h = hashlib.sha256(f"{dialogue_id}|{tag}|{sub}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


class UnifiedRngGuard:
    """Serializes ALL process-global RNG mutations (random, numpy, torch, torch.cuda) across TTS and LLM threads.

    Fixes the v3.5 N=1 vs N=4 divergence where separate tts_lock and llm_lock allowed Thread A's
    _apply_seed() to clobber Thread B's global torch.cuda RNG mid-generation.
    """
    def __init__(self):
        self._lock = threading.Lock()

    def run_seeded(self, seed: int, fn, *args, **kwargs):
        with self._lock:
            random.seed(seed)
            np.random.seed(seed % (2**32 - 1))
            try:
                import torch
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except ImportError:
                pass
            return fn(*args, **kwargs)
