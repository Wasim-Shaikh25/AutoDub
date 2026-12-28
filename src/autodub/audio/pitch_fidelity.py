"""Language-agnostic pitch-fidelity checks across gender and age profiles."""

from __future__ import annotations

import logging
from pathlib import Path

from autodub.audio.io import duration_seconds, load_wav
from autodub.audio.pitch import hz_to_semitones, median_voiced_f0, pitch_shift_wav

logger = logging.getLogger(__name__)

MAX_CORRECTION_ST = 2.5
FEMALE_MIN_HZ = 185.0
FEMALE_MAX_HZ = 320.0
CHILD_MIN_HZ = 230.0
YOUNG_MIN_HZ = 200.0
DEEP_MALE_MAX_HZ = 140.0
MALE_MAX_HZ = 170.0
MALE_MIN_HZ = 70.0


def gender_age_band(
    gender: str = "",
    age_group: str = "",
    orig_f0_hz: float = 0.0,
) -> tuple[float, float]:
    """Return the acceptable dubbed F0 band for a speaker profile."""
    g = (gender or "unknown").strip().lower()
    age = (age_group or "unknown").strip().lower()
    orig = float(orig_f0_hz or 0.0)
    if g == "child" or age == "child" or orig >= 250.0:
        return (CHILD_MIN_HZ, 420.0)
    if g == "female" or orig >= FEMALE_MIN_HZ:
        lo = FEMALE_MIN_HZ
        if age in {"teen", "young_adult"} or orig >= 210.0:
            lo = max(lo, YOUNG_MIN_HZ)
        return (lo, FEMALE_MAX_HZ)
    if age == "senior" or (0.0 < orig <= 120.0 and g == "male"):
        return (MALE_MIN_HZ, DEEP_MALE_MAX_HZ)
    if g == "male" or (0.0 < orig < FEMALE_MIN_HZ):
        hi = MALE_MAX_HZ
        if age in {"teen", "young_adult"}:
            hi = 185.0
        return (MALE_MIN_HZ, hi)
    if orig > 1.0:
        return (max(70.0, orig - 25.0), orig + 25.0)
    return (70.0, 320.0)


def detect_pitch_drift(
    dub_f0_hz: float,
    orig_f0_hz: float = 0.0,
    *,
    gender: str = "",
    age_group: str = "",
) -> dict:
    """Decide whether a dubbed take drifted out of the speaker's band."""
    dub = float(dub_f0_hz or 0.0)
    orig = float(orig_f0_hz or 0.0)
    lo, hi = gender_age_band(gender, age_group, orig)
    reasons: list[str] = []
    if dub <= 1.0:
        reasons.append("unvoiced")
    else:
        if dub < lo:
            reasons.append("below_band")
        if dub > hi:
            reasons.append("above_band")
        g = (gender or "").strip().lower()
        age = (age_group or "").strip().lower()
        if g == "female" and dub < FEMALE_MIN_HZ:
            reasons.append("female_too_low")
        if (g == "child" or age == "child" or orig >= 250.0) and dub < CHILD_MIN_HZ:
            reasons.append("young_too_low")
        if (age == "senior" or (g == "male" and 0.0 < orig <= 120.0)) and dub > DEEP_MALE_MAX_HZ:
            reasons.append("deep_male_too_high")
        if orig > 1.0:
            drift_st = abs(hz_to_semitones(dub, orig))
            if drift_st >= 1.6 and (dub < lo or dub > hi):
                reasons.append("orig_mismatch")
    drifted = bool(reasons) and "unvoiced" not in reasons
    target = orig if orig > 1.0 else (lo + hi) / 2.0
    if dub > 1.0 and dub < lo:
        target = max(target, lo)
    if dub > hi:
        target = min(target if orig > 1.0 else hi, hi)
    return {
        "drifted": drifted,
        "reasons": reasons,
        "dub_f0_hz": dub,
        "orig_f0_hz": orig,
        "band_hz": [lo, hi],
        "target_f0_hz": float(target),
        "gender": gender,
        "age_group": age_group,
    }


def bounded_pitch_correction_st(
    dub_f0_hz: float,
    target_f0_hz: float,
    *,
    max_semitones: float = MAX_CORRECTION_ST,
) -> float:
    if dub_f0_hz <= 1.0 or target_f0_hz <= 1.0:
        return 0.0
    raw = hz_to_semitones(dub_f0_hz, target_f0_hz)
    limit = abs(float(max_semitones))
    return float(max(-limit, min(limit, raw)))


def apply_pitch_fidelity(
    wav_path: Path,
    *,
    orig_f0_hz: float = 0.0,
    gender: str = "",
    age_group: str = "",
    max_semitones: float = MAX_CORRECTION_ST,
) -> dict:
    """Measure dubbed F0 and apply a bounded correction when the take drifted."""
    path = Path(wav_path)
    audio, sr = load_wav(path)
    before = duration_seconds(audio, sr)
    dub_f0 = median_voiced_f0(audio, sr)
    report = detect_pitch_drift(dub_f0, orig_f0_hz, gender=gender, age_group=age_group)
    report["corrected"] = False
    report["semitones"] = 0.0
    report["duration_before"] = before
    report["duration_after"] = before
    if not report["drifted"]:
        return report
    semitones = bounded_pitch_correction_st(
        dub_f0,
        float(report["target_f0_hz"]),
        max_semitones=max_semitones,
    )
    if abs(semitones) < 0.08:
        return report
    tmp = path.with_suffix(".pitchfid.wav")
    pitch_shift_wav(path, tmp, semitones, formant=True)
    if tmp.exists():
        tmp.replace(path)
    after_audio, after_sr = load_wav(path)
    report["corrected"] = True
    report["semitones"] = semitones
    report["shifted_f0_hz"] = median_voiced_f0(after_audio, after_sr)
    report["duration_after"] = duration_seconds(after_audio, after_sr)
    logger.info(
        "Pitch fidelity %s: dub=%.1fHz orig=%.1fHz band=%.0f-%.0f shift=%+.2fst (%s)",
        path.name,
        dub_f0,
        orig_f0_hz,
        report["band_hz"][0],
        report["band_hz"][1],
        semitones,
        ",".join(report["reasons"]),
    )
    return report
