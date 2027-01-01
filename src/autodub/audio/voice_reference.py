"""Voice-reference selection, denoising, and fallback-flagging.

Merges ``stages/speakers.py``'s existing reference-selection pieces (``_best_reference`` /
``_expressiveness``, which score candidate clips by loudness + spectral dynamics only) with two
concrete quality fixes ported from the deleted ``layer_pipeline`` tree's ``_shared/voice_reference_fallback.py``
and ``v3.x/v3.5.3/voice_reference_resolver.py`` that ``speakers.py`` has no equivalent for:

* :func:`find_misassigned` / :func:`strong_match` -- catch a low-F0 outlier segment inside an
  otherwise high-pitched (female-voted) character, and let a speaker-fingerprint match override
  a disagreeing gender vote, instead of silently keeping a mis-assigned line in the reference pool.
* :func:`build_reference_audio`'s SNR-based double-denoise pass (``MIN_REF_SNR_DB = 18.0``,
  layer_pipeline item 25, the "robotic voice" fix) -- a long-enough reference clip can still carry
  Demucs-separation noise/reverb that duration/loudness checks miss; a second, stronger denoise
  pass runs when the first pass still measures below the SNR floor.

Not ported here (out of scope for Phase A, per the unification plan): the full episode-wide
``fallback_reference()`` search (whole-episode WavLM-SV matching, concatenated-clip assembly,
etc.) -- only the two specific, self-contained fixes named above were in Phase A's spec.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import signal

from autodub.audio.io import rms, to_mono

logger = logging.getLogger(__name__)

MIN_REF_S = 6.0
MAX_REF_S = 12.0
TARGET_REF_S = 8.0

# Item 25 (robotic sound) root cause: a long-enough reference clip can still carry Demucs-
# separation noise/reverb that duration/loudness checks never catch. Below this frame-RMS SNR
# estimate, a reference gets a second, stronger denoise pass (or is flagged "noisy_reference")
# even though it is otherwise long enough.
MIN_REF_SNR_DB = 18.0
STRONG_SEGMENT_COS = 0.82


# --------------------------------------------------------------------------- scoring (speakers.py, kept)
def best_reference(mono: np.ndarray, sr: int, segments: list) -> np.ndarray:
    """Prefer a single clean 6-12s turn; otherwise concatenate nearby lines. ``segments`` are
    objects with ``.start``/``.end`` in seconds (e.g. ``DialogueSegment``)."""
    candidates: list[tuple[float, np.ndarray]] = []
    for seg in segments:
        clip = _slice(mono, sr, seg.start, seg.end)
        dur = len(clip) / sr
        if dur <= 0.2:
            continue
        score = expressiveness(clip, sr) - abs(dur - TARGET_REF_S) * 0.01
        candidates.append((score, clip))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0][1]
        if len(best) / sr >= MIN_REF_S:
            return _trim(best, sr, MAX_REF_S)

    pieces: list[np.ndarray] = []
    total = 0.0
    for seg in segments:
        clip = _slice(mono, sr, seg.start, seg.end)
        if clip.size == 0:
            continue
        pieces.append(clip)
        total += len(clip) / sr
        if total >= MIN_REF_S:
            break
    if not pieces:
        return np.zeros(int(TARGET_REF_S * sr), dtype=np.float32)
    joined = np.concatenate(pieces)
    if len(joined) / sr < MIN_REF_S:
        pad = int(MIN_REF_S * sr) - len(joined)
        joined = np.pad(joined, (0, max(0, pad)))
    return _trim(joined, sr, MAX_REF_S)


def expressiveness(clip: np.ndarray, sr: int) -> float:
    """Prefer clean, dynamic, emotionally varied turns over flat monotone clips."""
    if clip.size == 0:
        return 0.0
    hop = max(1, int(0.02 * sr))
    frames = [clip[i : i + hop] for i in range(0, len(clip), hop) if clip[i : i + hop].size]
    if not frames:
        return rms(clip)
    energies = np.array([rms(f) for f in frames], dtype=np.float32)
    dynamics = float(np.std(energies) / (np.mean(energies) + 1e-6))
    flux = 0.0
    prev = None
    for frame in frames[::2]:
        spec = np.abs(np.fft.rfft(frame.astype(np.float32)))
        if prev is not None and spec.size == prev.size:
            flux += float(np.mean(np.abs(spec - prev)))
        prev = spec
    flux = flux / max(1, len(frames) // 2)
    return float(rms(clip) + 0.35 * dynamics + 0.05 * flux)


def _slice(mono: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    return mono[a:b].copy()


def _trim(clip: np.ndarray, sr: int, max_s: float) -> np.ndarray:
    max_n = int(max_s * sr)
    return clip[:max_n] if len(clip) > max_n else clip


# --------------------------------------------------------------------------- ported fixes
def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def find_misassigned(rows: list[dict], info: dict | None = None) -> list[dict]:
    """Flag a very low male-range segment inside an otherwise high-pitched female character.

    ``rows`` are per-segment analysis dicts (``start``, ``end``, ``f0_hz``, optional
    ``w2v_gender``/``exclude_from_reference``/``reference_flag``). Returns a list of
    ``{"start", "end", "f0_hz", "reason", "action": "excluded_from_voice_reference"}``.
    """
    info = info or {}
    out = []
    for s in rows:
        f0 = s.get("f0_hz")
        reason = ""
        if s.get("exclude_from_reference"):
            reason = s.get("reference_flag") or "marked excluded from voice reference"
        elif f0 and float(f0) <= 120.0:
            others = [o for o in rows if o is not s and o.get("f0_hz")]
            high = [o for o in others if float(o["f0_hz"]) >= 200.0]
            female = (
                info.get("gender_segment_majority") == "F"
                or info.get("gender") == "F"
                or s.get("w2v_gender") == "F"
            )
            if others and len(high) == len(others) and female:
                reason = (
                    f"likely mis-assignment: {float(f0):.1f} Hz vs "
                    + ", ".join(f"{float(o['f0_hz']):.1f}" for o in high)
                    + " Hz in this character's other segments"
                )
        if reason:
            out.append(
                {
                    "start": float(s["start"]),
                    "end": float(s["end"]),
                    "f0_hz": f0,
                    "reason": reason,
                    "action": "excluded_from_voice_reference",
                }
            )
    return out


def excluded(segment: dict, flags: list[dict]) -> bool:
    a, b = float(segment["start"]), float(segment["end"])
    return any(_overlap(a, b, f["start"], f["end"]) > 0.5 * max(0.001, b - a) for f in flags)


def _valid_embedding(e) -> np.ndarray | None:
    if e is None:
        return None
    v = np.asarray(e, dtype=np.float32).reshape(-1)
    if v.size == 0 or not np.all(np.isfinite(v)) or float(np.linalg.norm(v)) < 1e-8:
        return None
    return v / np.linalg.norm(v)


def _similarity(e, fp) -> float | None:
    e, fp = _valid_embedding(e), _valid_embedding(fp)
    if e is None or fp is None:
        return None
    return float(np.dot(e, fp))


def strong_match(
    clip: np.ndarray, sr: int, character: str, fingerprints: dict[str, np.ndarray], embed_fn, fp=None
) -> tuple[bool, float | None]:
    """Does ``clip`` embed closer to ``character``'s own fingerprint than to any other character's,
    with enough margin to override a disagreeing gender vote? Used so a speaker-fingerprint match
    can take precedence over a conflicting gender estimate instead of the segment being rejected
    outright (layer_pipeline's ``conflicting_speaker_gender`` guard)."""
    if embed_fn is None or len(clip) < int(0.5 * sr):
        return False, None
    fp = fingerprints.get(character) if fp is None else fp
    e = embed_fn(clip, sr)
    own = _similarity(e, fp)
    if own is None:
        return False, None
    other = [v for v in (_similarity(e, f) for k, f in fingerprints.items() if k != character) if v is not None]
    return bool(own >= STRONG_SEGMENT_COS and (not other or own + 0.02 >= max(other))), round(own, 3)


# --------------------------------------------------------------------------- SNR double-denoise pass
def estimate_snr_db(x: np.ndarray, sr: int, frame_s: float = 0.025) -> float | None:
    """Rough frame-RMS SNR estimate: active-speech level minus the noise floor from the quietest
    non-silent frames. Duration alone doesn't catch Demucs-separation noise/reverb riding along
    in an otherwise long-enough reference clip (item 25). Returns ``None`` when there isn't enough
    signal to estimate."""
    x = to_mono(np.asarray(x, dtype=np.float64))
    hop = max(1, int(round(frame_s * sr)))
    if x.size < hop * 4:
        return None
    dbs = []
    for i in range(0, x.size - hop + 1, hop):
        d = _rms_db(x[i : i + hop])
        if np.isfinite(d):
            dbs.append(d)
    if len(dbs) < 4:
        return None
    dbs_arr = np.asarray(dbs, dtype=np.float64)
    noise_db = float(np.percentile(dbs_arr, 15))
    active = dbs_arr[dbs_arr > noise_db + 3.0]
    if active.size == 0:
        active = dbs_arr
    signal_db = float(np.percentile(active, 75))
    return round(signal_db - noise_db, 2)


def _rms_db(x: np.ndarray) -> float:
    if x is None or len(x) == 0:
        return -120.0
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), 1e-9)))


def denoise(x: np.ndarray, sr: int, *, noise_profile: np.ndarray | None = None, strength: float = 0.8) -> np.ndarray:
    """Gentle CPU denoising: 70 Hz high-pass + smoothed spectral gain. No time/pitch change.
    ``strength`` (0-1) scales how aggressively the estimated noise floor is subtracted; callers
    raise it for references that still measure a low :func:`estimate_snr_db` after one pass."""
    x = to_mono(np.asarray(x, dtype=np.float64))
    if x.size < 32:
        return x.astype(np.float32)
    sos = signal.butter(2, 70.0, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x) if x.size > 30 else x
    nper = min(1024, len(y))
    _, _, z = signal.stft(y, fs=sr, nperseg=nper, noverlap=nper - max(1, nper // 4))
    mag = np.abs(z) + 1e-10
    noise = noise_profile[:, None] if (noise_profile is not None and len(noise_profile) == len(mag)) else np.percentile(
        mag, 10, axis=1, keepdims=True
    )
    strength = max(0.0, min(0.95, float(strength)))
    gain_floor = max(0.15, 0.35 - 0.2 * (strength - 0.8))
    gain = np.clip(1.0 - strength * noise / mag, gain_floor, 1.0)
    from scipy.ndimage import uniform_filter

    gain = uniform_filter(gain, size=(3, 3), mode="nearest")
    _, out = signal.istft(z * gain, fs=sr, nperseg=nper, noverlap=nper - max(1, nper // 4))
    if len(out) < len(x):
        out = np.pad(out, (0, len(x) - len(out)))
    out = out[: len(x)].astype(np.float32)
    fade = min(int(0.01 * sr), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out


def _noise_profile(stem: np.ndarray, sr: int) -> np.ndarray | None:
    """Estimate stationary noise from the quietest non-silent frames of the character stem."""
    stem = to_mono(stem)
    hop = 1024
    frames = []
    for i in range(0, len(stem) - hop + 1, hop):
        f = stem[i : i + hop]
        db = _rms_db(f)
        if db > -70:
            frames.append((db, f))
    if len(frames) < 5:
        return None
    frames.sort(key=lambda t: t[0])
    quiet = frames[: max(2, len(frames) // 10)]
    win = signal.get_window("hann", hop)
    scale = max(float(win.sum()), 1e-9)
    specs = [np.abs(np.fft.rfft(f * win)) / scale for _, f in quiet]
    return np.median(np.stack(specs), axis=0)


def build_reference_audio(stem: np.ndarray, sr: int, selected: list[dict]) -> np.ndarray:
    """Concatenate the selected reference segments, denoising each; segments still measuring
    below :data:`MIN_REF_SNR_DB` after the first pass get a second, stronger pass rather than
    being handed to TTS conditioning as-is (layer_pipeline item 25, the "robotic voice" fix)."""
    profile = _noise_profile(stem, sr)
    out = []
    for c in selected:
        seg = _slice(to_mono(stem), sr, c["start"], c["end"])
        np_profile = profile if len(seg) >= 1024 else None
        y = denoise(seg, sr, noise_profile=np_profile)
        snr_after = estimate_snr_db(y, sr)
        if snr_after is not None and snr_after < MIN_REF_SNR_DB:
            y = denoise(seg, sr, noise_profile=np_profile, strength=0.92)
        if out:
            out.append(np.zeros(int(round(0.08 * sr)), dtype=np.float32))
        out.append(y)
    if not out:
        return np.zeros(0, dtype=np.float32)
    w = np.concatenate(out).astype(np.float32)
    lv = _rms_db(w)
    gain_db = min(12.0, max(-6.0, -24.0 - lv))
    peak = float(np.max(np.abs(w))) if w.size else 0.0
    if peak > 0:
        gain_db = min(gain_db, 20 * np.log10(0.95 / peak))
    return (w * (10 ** (gain_db / 20.0))).astype(np.float32)
