"""Original-vs-dubbed audio QA measurements and targeted mix repairs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autodub.asr.hallucination import looks_like_source_language
from autodub.audio.diarize import estimate_clip_acoustics, genders_conflict
from autodub.audio.dynamics import rms_db, soft_limit
from autodub.audio.intelligibility import check_intelligibility
from autodub.audio.intensity import active_speech_db, rms_to_db, slice_db
from autodub.audio.io import duration_seconds, load_wav, save_wav, to_mono, to_stereo
from autodub.audio.vad import frame_rms_envelope
from autodub.sync.length import spoken_characters, word_tokens
from autodub.translate.verify import verify_translation_line

DURATION_TOLERANCE_S = 0.10
CLARITY_REPAIR_DB = 6.0
CLARITY_TARGET_DB = 10.5
SPEECH_OUTLIER_DB = 6.0
INTENSITY_MISMATCH = 0.45
MAX_REPAIR_GAIN_DB = 8.0
SYNC_DRIFT_FAIL_S = 0.25
SYNC_OVERRUN_FAIL_S = 0.35
PACE_RUSHED_RATIO = 0.55
PACE_SLOW_RATIO = 1.85
PROSODY_CORR_FAIL = 0.12
MAX_QA_RESYNTH = 24


def match_audio_duration(
    audio: np.ndarray,
    sr: int,
    target_duration: float,
    *,
    tolerance_s: float = DURATION_TOLERANCE_S,
) -> tuple[np.ndarray, dict]:
    """Pad or trim dubbed audio so it matches the original duration."""
    clip = to_stereo(np.asarray(audio, dtype=np.float32))
    current = duration_seconds(clip, sr)
    target = max(0.0, float(target_duration))
    info = {
        "original_duration": target,
        "dubbed_duration": current,
        "delta_s": current - target,
        "repaired": False,
        "action": "none",
    }
    if target <= 0 or abs(current - target) <= tolerance_s:
        return clip, info
    target_n = max(1, int(round(target * sr)))
    if clip.shape[0] > target_n:
        repaired = clip[:target_n]
        info["action"] = "trim"
    else:
        pad = np.zeros((target_n - clip.shape[0], clip.shape[1]), dtype=np.float32)
        repaired = np.concatenate([clip, pad], axis=0)
        info["action"] = "pad"
    info["repaired"] = True
    info["dubbed_duration"] = duration_seconds(repaired, sr)
    info["delta_s"] = info["dubbed_duration"] - target
    return repaired, info


OVERLAP_TOLERANCE_S = 0.02


def audit_rendered_overlaps(fitted: list[dict], *, gap_s: float = 0.0) -> list[dict]:
    """Flag a fitted wav that runs into the next line's start."""
    from autodub.audio.io import duration_seconds, load_wav

    rows = []
    ordered = sorted(fitted, key=lambda item: float(item.get("start") or 0.0))
    for index, item in enumerate(ordered):
        path = Path(str(item.get("path") or ""))
        if not path.exists():
            continue
        audio, sr = load_wav(path)
        rendered_end = float(item.get("start") or 0.0) + duration_seconds(audio, sr)
        # Rule 2: a line may end early but never late — flag the render that
        # runs past its own placed end, or into the next line's start when no
        # end bound exists yet (older fitted entries).
        bound = float(item.get("end") or 0.0)
        bound_kind = "placed_end"
        if bound <= 0.0:
            if index + 1 >= len(ordered):
                continue
            bound = float(ordered[index + 1].get("start") or 0.0)
            bound_kind = "next_start"
        overlap = rendered_end - (bound - float(gap_s))
        if overlap > OVERLAP_TOLERANCE_S:
            rows.append(
                {
                    "segment_id": item.get("segment_id"),
                    "next_segment_id": (ordered[index + 1] or {}).get("segment_id") if index + 1 < len(ordered) else None,
                    "rendered_end": rendered_end,
                    "bound": bound,
                    "bound_kind": bound_kind,
                    "overlap_s": overlap,
                }
            )
    return rows


def audit_segment_sync(segments: list[dict], *, media_duration: float) -> dict:
    rows = []
    max_start_drift = 0.0
    max_end_overrun = 0.0
    overlaps = []
    ordered = sorted(segments, key=lambda item: float(item.get("placed_start") or item.get("start") or 0.0))
    prev = None
    for item in ordered:
        start = float(item.get("placed_start") or item.get("start") or 0.0)
        end = float(item.get("placed_end") or item.get("end") or start)
        original_start = float(item.get("original_start") or item.get("start") or start)
        original_end = float(item.get("original_end") or item.get("end") or end)
        drift = start - original_start
        overrun = max(0.0, end - original_end)
        max_start_drift = max(max_start_drift, abs(drift))
        max_end_overrun = max(max_end_overrun, overrun)
        row = {
            "segment_id": item.get("segment_id") or item.get("id"),
            "placed_start": start,
            "placed_end": end,
            "start_drift_s": drift,
            "end_overrun_s": overrun,
            "overlap_s": 0.0,
        }
        if prev is not None:
            overlap = max(0.0, float(prev["placed_end"]) - start)
            same_speaker = (prev.get("speaker") or "") == (item.get("speaker") or "")
            if overlap > 0.02 and same_speaker:
                row["overlap_s"] = overlap
                overlaps.append(
                    {
                        "a": prev.get("segment_id"),
                        "b": row["segment_id"],
                        "overlap_s": overlap,
                    }
                )
        rows.append(row)
        prev = {**item, **row}
        if media_duration and end > media_duration + 0.05:
            row["past_media_end"] = True
    return {
        "max_start_drift_s": max_start_drift,
        "max_end_overrun_s": max_end_overrun,
        "overlaps": overlaps,
        "segments": rows,
        "ok": max_start_drift <= SYNC_DRIFT_FAIL_S and max_end_overrun <= SYNC_OVERRUN_FAIL_S and not overlaps,
    }


def measure_clarity(
    mixed: np.ndarray,
    fg: np.ndarray,
    bgm: np.ndarray,
    sr: int,
    start: float,
    end: float,
    *,
    mixed_mono: np.ndarray | None = None,
    fg_mono: np.ndarray | None = None,
    bgm_mono: np.ndarray | None = None,
) -> dict:
    mixed_m = mixed_mono if mixed_mono is not None else to_mono(mixed)
    fg_m = fg_mono if fg_mono is not None else to_mono(fg)
    bgm_m = bgm_mono if bgm_mono is not None else to_mono(bgm)
    a = max(0, int(round(start * sr)))
    b = min(len(mixed_m), int(round(end * sr)))
    if b <= a:
        return {"speech_db": -120.0, "bgm_db": -120.0, "margin_db": 0.0}
    speech = fg_m[a : min(len(fg_m), b)]
    mix_slice = mixed_m[a:b]
    speech_db = active_speech_db(speech, sr) if speech.size else -120.0
    # Measure the bed that is actually in the finished mix, not the raw
    # unducked BGM stem (which overstates music after ducking / loudnorm).
    n = min(mix_slice.size, speech.size)
    if n > 0:
        residual = mix_slice[:n] - speech[:n]
        bgm_db = slice_db(residual, sr, 0.0, n / float(sr))
    else:
        bed = bgm_m[a : min(len(bgm_m), b)]
        bgm_db = slice_db(bed, sr, 0.0, (b - a) / float(sr)) if bed.size else -120.0
    if bgm_db < -80 and mixed_m.size:
        mix_db = slice_db(mixed_m, sr, start, end)
        bgm_db = mix_db
    return {
        "speech_db": float(speech_db),
        "bgm_db": float(bgm_db),
        "margin_db": float(speech_db - bgm_db),
        "mix_db": float(slice_db(mixed_m, sr, start, end)),
    }


def intensity_features(mono: np.ndarray, sr: int) -> dict:
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    if clip.size == 0:
        return {"rms_db": -120.0, "dynamic_range_db": 0.0, "peak_db": -120.0}
    env, _ = frame_rms_envelope(clip, sr, frame_ms=20.0)
    active = env[env > max(1e-4, float(np.percentile(env, 40)))] if env.size else env
    if active.size == 0:
        active = env
    rms = float(np.sqrt(np.mean(np.square(clip))))
    peak = float(np.max(np.abs(clip))) if clip.size else 0.0
    lo = float(np.percentile(active, 15)) if active.size else 0.0
    hi = float(np.percentile(active, 90)) if active.size else 0.0
    dyn = rms_to_db(hi) - rms_to_db(lo) if hi > 0 else 0.0
    return {
        "rms_db": rms_to_db(rms),
        "dynamic_range_db": float(dyn),
        "peak_db": rms_to_db(peak),
        "active_db": active_speech_db(clip, sr),
    }


def compare_intensity(original: dict, dubbed: dict) -> dict:
    rms_delta = float(dubbed.get("active_db") or dubbed.get("rms_db") or -120.0) - float(
        original.get("active_db") or original.get("rms_db") or -120.0
    )
    dyn_delta = float(dubbed.get("dynamic_range_db") or 0.0) - float(original.get("dynamic_range_db") or 0.0)
    orig_dyn = max(0.5, float(original.get("dynamic_range_db") or 0.5))
    dub_dyn = float(dubbed.get("dynamic_range_db") or 0.0)
    flatter = dub_dyn < orig_dyn * (1.0 - INTENSITY_MISMATCH) and orig_dyn >= 4.0
    hotter = rms_delta > 6.0
    quieter = rms_delta < -6.0
    mismatch = bool(flatter or hotter or quieter or abs(dyn_delta) > 8.0)
    return {
        "rms_delta_db": rms_delta,
        "dynamic_range_delta_db": dyn_delta,
        "flatter": flatter,
        "hotter": hotter,
        "quieter": quieter,
        "mismatch": mismatch,
    }


def slice_audio(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    clip = to_mono(np.asarray(audio, dtype=np.float32))
    a = max(0, int(round(float(start) * sr)))
    b = min(clip.size, int(round(float(end) * sr)))
    if b <= a:
        return np.zeros(1, dtype=np.float32)
    return clip[a:b].copy()


def envelope_correlation(original: np.ndarray, dubbed: np.ndarray, sr: int) -> float:
    """Pearson correlation of 20 ms RMS envelopes, resampled to the shorter clip."""
    orig_env, _ = frame_rms_envelope(to_mono(original), sr, frame_ms=20.0)
    dub_env, _ = frame_rms_envelope(to_mono(dubbed), sr, frame_ms=20.0)
    n = min(int(orig_env.size), int(dub_env.size))
    if n < 3:
        return 0.0
    return pearson(orig_env[:n].tolist(), dub_env[:n].tolist())


def compare_vocal_layers(
    original_clip: np.ndarray,
    dubbed_clip: np.ndarray,
    sr: int,
    *,
    target_text: str,
    original_duration: float,
    dubbed_duration: float,
    start_drift_s: float = 0.0,
    end_overrun_s: float = 0.0,
    transcribe_fn=None,
    dubbed_wav: Path | None = None,
    cached_intelligibility: dict | None = None,
    target_lang: str,
) -> dict:
    """Compare separated original vocals against the dubbed vocal layer."""
    orig = to_mono(np.asarray(original_clip, dtype=np.float32))
    dub = to_mono(np.asarray(dubbed_clip, dtype=np.float32))
    orig_ac = estimate_clip_acoustics(orig, sr) if orig.size > 8 else None
    dub_ac = estimate_clip_acoustics(dub, sr) if dub.size > 8 else None
    orig_gender = orig_ac.gender if orig_ac is not None else "unknown"
    dub_gender = dub_ac.gender if dub_ac is not None else "unknown"
    orig_f0 = float(orig_ac.median_f0_hz) if orig_ac is not None else 0.0
    dub_f0 = float(dub_ac.median_f0_hz) if dub_ac is not None else 0.0
    gender_mismatch = genders_conflict(orig_gender, dub_gender)

    intel = None
    cached = cached_intelligibility or {}
    cached_text = str(cached.get("text") or cached.get("target") or "")
    reuse_cached = bool(cached.get("ok")) and (
        not cached_text or cached_text.strip() == (target_text or "").strip()
    )
    if reuse_cached:
        words_ok = True
        wer = float(cached.get("wer") or 0.0)
        transcript = str(cached.get("transcript") or target_text or "")
    else:
        if dubbed_wav is not None and Path(dubbed_wav).exists():
            intel = check_intelligibility(dubbed_wav, target_text, transcribe_fn=transcribe_fn, target_lang=target_lang)
        words_ok = True if intel is None else bool(intel.ok)
        wer = 0.0 if intel is None else float(intel.wer)
        transcript = "" if intel is None else intel.transcript

    orig_dur = max(0.04, float(original_duration) or 0.04)
    dub_dur = max(0.04, float(dubbed_duration) or 0.04)
    pace_ratio = dub_dur / orig_dur
    rushed = pace_ratio < PACE_RUSHED_RATIO and orig_dur >= 0.45
    slow = pace_ratio > PACE_SLOW_RATIO and orig_dur >= 0.45
    drift_fail = abs(float(start_drift_s)) > SYNC_DRIFT_FAIL_S
    overrun_fail = float(end_overrun_s) > SYNC_OVERRUN_FAIL_S
    prosody_corr = envelope_correlation(orig, dub, sr) if orig.size > 8 and dub.size > 8 else 0.0
    orig_feat = intensity_features(orig, sr)
    dub_feat = intensity_features(dub, sr)
    intensity = compare_intensity(orig_feat, dub_feat)
    orig_acoustics = _prosody_snapshot(orig, sr)
    dub_acoustics = _prosody_snapshot(dub, sr)
    pitch_flat = (
        orig_dur >= 0.55
        and orig_acoustics["f0_std"] >= 18.0
        and dub_acoustics["f0_std"] < orig_acoustics["f0_std"] * 0.45
    )
    arousal_drop = (
        orig_dur >= 0.55
        and orig_acoustics["arousal"] >= 0.58
        and dub_acoustics["arousal"] < orig_acoustics["arousal"] - 0.18
    )
    rate_mismatch = (
        orig_dur >= 0.55
        and orig_acoustics["cadence"] >= 3.0
        and abs(dub_acoustics["cadence"] - orig_acoustics["cadence"]) / max(orig_acoustics["cadence"], 1e-3) > 0.55
    )
    prosody_fail = orig_dur >= 0.55 and (
        (prosody_corr < PROSODY_CORR_FAIL and (bool(intensity.get("mismatch")) or orig_acoustics["arousal"] >= 0.55))
        or pitch_flat
        or arousal_drop
        or rate_mismatch
    )
    intensity_fail = bool(intensity.get("mismatch"))
    length_delta = abs(dub_dur - orig_dur)

    reasons: list[str] = []
    if not words_ok:
        reasons.append("intelligibility")
    if gender_mismatch:
        reasons.append("gender_mismatch")
    if rushed:
        reasons.append("rushed_pace")
    if slow:
        reasons.append("slow_pace")
    if drift_fail:
        reasons.append("start_drift")
    if overrun_fail:
        reasons.append("end_overrun")
    if length_delta > 0.45 and orig_dur >= 0.45:
        reasons.append("length_mismatch")
    if intensity_fail:
        reasons.append("intensity_mismatch")
    if prosody_fail:
        reasons.append("prosody_mismatch")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "original_gender": orig_gender,
        "dubbed_gender": dub_gender,
        "original_f0_hz": round(orig_f0, 2),
        "dubbed_f0_hz": round(dub_f0, 2),
        "gender_mismatch": gender_mismatch,
        "wer": round(wer, 4),
        "intelligibility_ok": words_ok,
        "transcript": transcript,
        "pace_ratio": round(pace_ratio, 4),
        "rushed": rushed,
        "slow": slow,
        "start_drift_s": float(start_drift_s),
        "end_overrun_s": float(end_overrun_s),
        "length_delta_s": round(float(length_delta), 4),
        "prosody_correlation": round(float(prosody_corr), 4),
        "original_arousal": round(float(orig_acoustics["arousal"]), 4),
        "dubbed_arousal": round(float(dub_acoustics["arousal"]), 4),
        "original_f0_std": round(float(orig_acoustics["f0_std"]), 3),
        "dubbed_f0_std": round(float(dub_acoustics["f0_std"]), 3),
        "intensity_mismatch": intensity_fail,
        "needs_resynth": bool(
            (not words_ok)
            or gender_mismatch
            or rushed
            or slow
            or drift_fail
            or overrun_fail
            or intensity_fail
            or prosody_fail
            or ("length_mismatch" in reasons)
        ),
    }


def _prosody_snapshot(clip: np.ndarray, sr: int) -> dict[str, float]:
    from autodub.audio.prosody import extract_prosody
    from autodub.emotion import score_vocal_arousal

    mono = to_mono(np.asarray(clip, dtype=np.float32))
    if mono.size < 16:
        return {"f0_std": 0.0, "cadence": 0.0, "arousal": 0.2}
    try:
        feat = extract_prosody(mono, sr)
    except Exception:
        return {"f0_std": 0.0, "cadence": 0.0, "arousal": 0.2}
    arousal = score_vocal_arousal(
        intensity_mean=feat.intensity_mean,
        intensity_peak=feat.intensity_peak,
        intensity_std=feat.intensity_std,
        f0_std=feat.f0_std,
        f0_slope=feat.f0_slope,
        cadence=feat.cadence,
    )
    return {"f0_std": float(feat.f0_std), "cadence": float(feat.cadence), "arousal": float(arousal)}


def translation_sanity(
    text: str,
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    duration_s: float,
) -> dict:
    checked = verify_translation_line(
        text,
        source_text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
        duration_s=duration_s,
    )
    reasons = []
    if not checked.ok:
        reasons.append(checked.reason or "verify_failed")
    stripped = (text or "").strip()
    if not stripped:
        reasons.append("empty")
    if looks_like_source_language(stripped, source_lang, target_lang):
        reasons.append("source_language")
    tokens = word_tokens(stripped)
    if len(tokens) <= 1:
        tokens = [ch.lower() for ch in spoken_characters(stripped)]
    if len(tokens) >= 4 and len(set(tokens)) == 1:
        reasons.append("repeated_word_garbage")
    expected_words = max(1.0, float(duration_s) * 2.4)
    if duration_s >= 0.8 and len(tokens) > max(14, expected_words * 3.2):
        reasons.append("word_count_mismatch")
    if duration_s >= 2.0 and len(tokens) <= 1:
        reasons.append("word_count_mismatch")
    unique = []
    for reason in reasons:
        if reason and reason not in unique:
            unique.append(reason)
    return {
        "ok": not unique,
        "text": checked.text or stripped,
        "reasons": unique,
    }


def repair_segment_mix(
    mixed: np.ndarray,
    fg: np.ndarray,
    bgm: np.ndarray,
    sr: int,
    start: float,
    end: float,
    *,
    speech_gain_db: float = 0.0,
    extra_duck_db: float = 0.0,
    fade_ms: float = 40.0,
) -> np.ndarray:
    """Remix one region from dialogue + residual bed. Never subtract raw BGM.

    The finished mix is already ducked and loudness-normalised, so subtracting
    the original BGM stem inverts phase and can make music louder. Extra ducking
    attenuates the residual accompaniment that is actually in the mix.
    """
    out = to_stereo(np.asarray(mixed, dtype=np.float32)).copy()
    fg_st = to_stereo(fg)
    n = out.shape[0]
    a = max(0, int(round(start * sr)))
    b = min(n, int(round(end * sr)))
    if b <= a:
        return out
    fade = max(1, int(round(sr * fade_ms / 1000.0)))
    env = np.ones(b - a, dtype=np.float32)
    fade = min(fade, max(1, (b - a) // 4))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    env[:fade] = ramp
    env[-fade:] = ramp[::-1]

    fg_slice = np.zeros((b - a, 2), dtype=np.float32)
    src_b = min(fg_st.shape[0], b)
    if src_b > a:
        fg_slice[: src_b - a] = fg_st[a:src_b]
    residual = out[a:b] - fg_slice

    speech_gain = 10 ** (float(speech_gain_db) / 20.0) if abs(speech_gain_db) > 0.05 else 1.0
    duck_gain = 10 ** (-float(extra_duck_db) / 20.0) if extra_duck_db > 0.05 else 1.0
    repaired = fg_slice * speech_gain + residual * duck_gain
    blend = env[:, None]
    out[a:b] = out[a:b] * (1.0 - blend) + repaired * blend

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = soft_limit(out, ceiling=0.97)
    _ = bgm  # kept for call-site compatibility; raw BGM is never subtracted
    return out.astype(np.float32)


def apply_intensity_repair_gain(comparison: dict, *, current_margin_db: float) -> float:
    """Return a bounded gain that tracks original intensity without killing clarity."""
    gain = 0.0
    if comparison.get("quieter"):
        gain += min(MAX_REPAIR_GAIN_DB, abs(float(comparison.get("rms_delta_db") or 0.0)) * 0.65)
    if comparison.get("hotter"):
        gain -= min(MAX_REPAIR_GAIN_DB, abs(float(comparison.get("rms_delta_db") or 0.0)) * 0.55)
    if comparison.get("flatter") and current_margin_db >= CLARITY_REPAIR_DB:
        gain += 1.2
    # Never push a quiet line so far down that it becomes unintelligible.
    if current_margin_db + gain < CLARITY_REPAIR_DB and gain < 0:
        gain = min(0.0, CLARITY_REPAIR_DB - current_margin_db)
    return float(max(-MAX_REPAIR_GAIN_DB, min(MAX_REPAIR_GAIN_DB, gain)))


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if float(np.std(x)) < 1e-9 or float(np.std(y)) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def load_aligned(path: Path, total_frames: int, sr: int) -> np.ndarray:
    if not path or not Path(path).exists():
        return np.zeros((total_frames, 2), dtype=np.float32)
    audio, file_sr = load_wav(path)
    stereo = to_stereo(audio)
    if file_sr != sr and stereo.size:
        duration = stereo.shape[0] / float(file_sr)
        target_n = max(1, int(round(duration * sr)))
        idx = np.clip((np.arange(target_n) * file_sr / sr).astype(int), 0, stereo.shape[0] - 1)
        stereo = stereo[idx]
    out = np.zeros((max(total_frames, stereo.shape[0]), 2), dtype=np.float32)
    out[: stereo.shape[0]] = stereo
    if total_frames:
        if out.shape[0] < total_frames:
            pad = np.zeros((total_frames - out.shape[0], 2), dtype=np.float32)
            out = np.concatenate([out, pad], axis=0)
        out = out[:total_frames]
    return out


def write_wav(path: Path, audio: np.ndarray, sr: int) -> Path:
    return save_wav(path, audio, sr)


def db_delta(a: float, b: float) -> float:
    return float(a) - float(b)


def safe_median(values: list[float], default: float = -22.0) -> float:
    cleaned = [float(v) for v in values if math.isfinite(float(v))]
    if not cleaned:
        return default
    return float(np.median(np.asarray(cleaned, dtype=np.float64)))
