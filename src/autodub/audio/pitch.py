"""Formant-preserving dialogue pitch lift and per-speaker F0 matching."""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

import numpy as np

from autodub.proc import CLIP_TIMEOUT_S, run_capture
from autodub.audio.io import duration_seconds, load_wav, save_wav, to_mono
from autodub.audio.prosody import f0_contour

logger = logging.getLogger(__name__)

# No blanket lift — the F0-match correction below handles per-speaker pitch;
# a systematic +0.8 st shift raised every dubbed voice (ISSUE-106 pitch complaints).
DEFAULT_DIALOGUE_PITCH_SEMITONES = 0.0
ADULT_F0_CLAMP_ST = 2.0
CHILD_F0_MAX_ST = 7.0
CHILD_F0_HZ = 250.0


def hz_to_semitones(src_hz: float, dst_hz: float) -> float:
    src = float(src_hz or 0.0)
    dst = float(dst_hz or 0.0)
    if src <= 1.0 or dst <= 1.0:
        return 0.0
    return float(12.0 * math.log2(dst / src))


def is_child_voice(*, gender: str = "", median_f0_hz: float = 0.0) -> bool:
    if str(gender or "").strip().lower() == "child":
        return True
    return float(median_f0_hz or 0.0) >= CHILD_F0_HZ


def combined_pitch_semitones(
    *,
    global_semitones: float = DEFAULT_DIALOGUE_PITCH_SEMITONES,
    original_f0_hz: float = 0.0,
    dubbed_f0_hz: float = 0.0,
    gender: str = "",
) -> float:
    """Global lift plus gentle F0 match, applied as one Rubber Band shift."""
    correction = 0.0
    if original_f0_hz > 1.0 and dubbed_f0_hz > 1.0:
        raw = hz_to_semitones(dubbed_f0_hz, original_f0_hz)
        child = is_child_voice(gender=gender, median_f0_hz=original_f0_hz)
        if child:
            # Children may need a wide upward correction; never drop a child voice.
            correction = float(np.clip(raw, -1.0, CHILD_F0_MAX_ST))
        else:
            correction = float(np.clip(raw, -ADULT_F0_CLAMP_ST, ADULT_F0_CLAMP_ST))
    total = float(global_semitones or 0.0) + correction
    # Keep a sane overall band so a bad F0 estimate cannot chipmunk a line.
    return float(np.clip(total, -3.0, 8.0))


def median_voiced_f0(audio: np.ndarray, sr: int) -> float:
    mono = to_mono(np.asarray(audio, dtype=np.float32))
    if mono.size < 32 or sr <= 0:
        return 0.0
    contour = f0_contour(mono, sr, hop_s=0.02)
    voiced = np.array([v for v in contour if v > 0], dtype=np.float32)
    if voiced.size == 0:
        return 0.0
    return float(np.median(voiced))


def pitch_shift_wav(
    src: Path,
    dst: Path,
    semitones: float,
    *,
    formant: bool = True,
) -> Path:
    """Shift pitch with formant preservation. ``0`` copies through."""
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shift = float(semitones or 0.0)
    if abs(shift) < 0.04:
        if src.resolve() != dst.resolve():
            audio, sr = load_wav(src)
            save_wav(dst, audio, sr)
        return dst
    if _rubberband_cli_pitch(src, dst, shift, formant=formant):
        return dst
    if _pyrubberband_pitch(src, dst, shift):
        return dst
    _fallback_resample_pitch(src, dst, shift)
    return dst


def apply_dialogue_pitch(
    src: Path,
    dst: Path,
    *,
    global_semitones: float = DEFAULT_DIALOGUE_PITCH_SEMITONES,
    original_f0_hz: float = 0.0,
    gender: str = "",
) -> dict:
    """Measure dubbed F0, combine with the global offset, and shift once."""
    audio, sr = load_wav(src)
    dubbed_f0 = median_voiced_f0(audio, sr)
    semitones = combined_pitch_semitones(
        global_semitones=global_semitones,
        original_f0_hz=original_f0_hz,
        dubbed_f0_hz=dubbed_f0,
        gender=gender,
    )
    pitch_shift_wav(src, dst, semitones, formant=True)
    after, after_sr = load_wav(dst)
    return {
        "semitones": semitones,
        "global_semitones": float(global_semitones or 0.0),
        "original_f0_hz": float(original_f0_hz or 0.0),
        "dubbed_f0_hz": dubbed_f0,
        "shifted_f0_hz": median_voiced_f0(after, after_sr),
        "duration": duration_seconds(after, after_sr),
        "child": is_child_voice(gender=gender, median_f0_hz=original_f0_hz),
    }


def _rubberband_cli_pitch(src: Path, dst: Path, semitones: float, *, formant: bool) -> bool:
    binary = shutil.which("rubberband")
    if not binary:
        return False
    cmd = [binary]
    if formant:
        cmd.append("-F")
    cmd.extend(["-p", f"{float(semitones):.4f}", str(src), str(dst)])
    result = run_capture(cmd, timeout=CLIP_TIMEOUT_S)
    if result.returncode != 0 or not dst.exists():
        logger.warning("rubberband pitch shift failed: %s", (result.stderr or "").strip())
        return False
    return True


def _pyrubberband_pitch(src: Path, dst: Path, semitones: float) -> bool:
    try:
        import pyrubberband as pyrb
    except Exception:
        return False
    try:
        audio, sr = load_wav(src)
        shifted = pyrb.pitch_shift(audio, sr, float(semitones))
        save_wav(dst, shifted, sr)
        return True
    except Exception as exc:
        logger.warning("pyrubberband pitch shift failed: %s", exc)
        return False


def _fallback_resample_pitch(src: Path, dst: Path, semitones: float) -> None:
    """Duration-preserving fallback when Rubber Band is unavailable (CI / CPU)."""
    audio, sr = load_wav(src)
    ratio = float(2.0 ** (float(semitones) / 12.0))
    if audio.size == 0 or abs(ratio - 1.0) < 1e-4:
        save_wav(dst, audio, sr)
        return
    n = audio.shape[0]
    new_n = max(1, int(round(n / ratio)))
    src_idx = np.linspace(0.0, n - 1, new_n)
    if audio.ndim == 1:
        pitched = np.interp(src_idx, np.arange(n), audio).astype(np.float32)
        out_idx = np.linspace(0.0, pitched.size - 1, n)
        restored = np.interp(out_idx, np.arange(pitched.size), pitched).astype(np.float32)
    else:
        channels = []
        for ch in range(audio.shape[1]):
            pitched = np.interp(src_idx, np.arange(n), audio[:, ch])
            out_idx = np.linspace(0.0, pitched.size - 1, n)
            channels.append(np.interp(out_idx, np.arange(pitched.size), pitched))
        restored = np.stack(channels, axis=1).astype(np.float32)
    save_wav(dst, restored, sr)
