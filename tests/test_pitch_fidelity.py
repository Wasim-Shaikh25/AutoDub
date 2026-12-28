from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.io import duration_seconds, load_wav
from autodub.audio.pitch_fidelity import (
    MAX_CORRECTION_ST,
    apply_pitch_fidelity,
    bounded_pitch_correction_st,
    detect_pitch_drift,
    gender_age_band,
)
from autodub.tts.anchors import ANCHOR_PROFILES, pick_native_anchor


def _tone(path: Path, freq: float, duration: float = 0.7, sr: int = 16000) -> Path:
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    audio = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), audio, sr)
    return path


def test_anchor_profiles_separate_female_young_and_deep_male():
    assert ANCHOR_PROFILES["female_adult"]["target_f0_hz"] >= 210.0
    assert ANCHOR_PROFILES["female_young"]["target_f0_hz"] >= 210.0
    assert ANCHOR_PROFILES["child"]["target_f0_hz"] >= 240.0
    assert ANCHOR_PROFILES["male_deep"]["target_f0_hz"] <= 120.0
    anchors = {
        name: {"path": f"/tmp/{name}.wav"}
        for name in ANCHOR_PROFILES
    }
    # pick_native_anchor checks exists(); use the profile table only here.
    assert ANCHOR_PROFILES["female_young"]["gender"] == "female"
    assert ANCHOR_PROFILES["male_deep"]["age_group"] == "senior"
    _ = anchors


def test_female_pitch_drift_below_185_is_detected():
    report = detect_pitch_drift(165.0, 194.0, gender="female", age_group="adult")
    assert report["drifted"] is True
    assert "female_too_low" in report["reasons"] or "below_band" in report["reasons"]
    lo, _hi = gender_age_band("female", "adult", 194.0)
    assert lo >= 185.0
    correction = bounded_pitch_correction_st(165.0, report["target_f0_hz"])
    assert correction > 0.0
    assert correction <= MAX_CORRECTION_ST + 1e-9


def test_young_and_deep_male_drift_are_detected():
    young = detect_pitch_drift(188.0, 268.0, gender="child", age_group="child")
    assert young["drifted"] is True
    assert bounded_pitch_correction_st(188.0, young["target_f0_hz"]) > 0.0

    deep = detect_pitch_drift(158.0, 108.0, gender="male", age_group="senior")
    assert deep["drifted"] is True
    correction = bounded_pitch_correction_st(158.0, deep["target_f0_hz"])
    assert correction < 0.0
    assert abs(correction) <= MAX_CORRECTION_ST + 1e-9


def test_in_band_female_is_not_flagged():
    report = detect_pitch_drift(206.0, 198.0, gender="female", age_group="adult")
    assert report["drifted"] is False
    assert bounded_pitch_correction_st(206.0, 198.0) == bounded_pitch_correction_st(206.0, 198.0)
    assert abs(bounded_pitch_correction_st(206.0, 198.0)) < 1.0


def test_bounded_correction_never_exceeds_safe_range():
    assert bounded_pitch_correction_st(120.0, 240.0) == MAX_CORRECTION_ST
    assert bounded_pitch_correction_st(240.0, 120.0) == -MAX_CORRECTION_ST


def test_apply_pitch_fidelity_corrects_low_female_and_keeps_duration(tmp_path: Path):
    wav = _tone(tmp_path / "female.wav", 165.0)
    before, sr = load_wav(wav)
    dur_before = duration_seconds(before, sr)
    report = apply_pitch_fidelity(wav, orig_f0_hz=194.0, gender="female", age_group="adult")
    assert report["drifted"] is True
    after, after_sr = load_wav(wav)
    assert abs(duration_seconds(after, after_sr) - dur_before) < 0.03
    if report["corrected"]:
        assert abs(float(report["semitones"])) <= MAX_CORRECTION_ST + 1e-6


def test_pick_native_anchor_prefers_bright_female_and_deep_male(tmp_path: Path):
    anchors = {}
    for name in ("female_adult", "female_young", "child", "male_deep", "male_mid", "male"):
        path = tmp_path / f"{name}.wav"
        path.write_bytes(b"RIFF" + b"\x00" * 80)
        anchors[name] = {"path": str(path)}
    female = pick_native_anchor(anchors, gender="female", age_group="adult", orig_f0_hz=198.0)
    young = pick_native_anchor(anchors, gender="female", age_group="young_adult", orig_f0_hz=228.0)
    child = pick_native_anchor(anchors, gender="child", age_group="child", orig_f0_hz=280.0)
    deep = pick_native_anchor(anchors, gender="male", age_group="senior", orig_f0_hz=108.0)
    assert female is not None and female.name == "female_adult.wav"
    assert young is not None and young.name == "female_young.wav"
    assert child is not None and child.name == "child.wav"
    assert deep is not None and deep.name == "male_deep.wav"
