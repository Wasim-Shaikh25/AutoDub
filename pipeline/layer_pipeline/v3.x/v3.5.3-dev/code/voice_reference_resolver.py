#!/usr/bin/env python3
"""v3.5.3 voice source: reuse a per-show character reference or clone from that character's own clean stem.
CPU only. No synthetic voice fallback, no pitch shifting."""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# This D-line copy and the M-line copy each carry a feature the other lacks (ISSUES.md #98):
# - D-only: build_character_dub_stems() -- per-character dub stem assembly (steps 3-4 of the
#   per-character design), used with D's separated per-character stems (item 24).
# - M-only: build_line_level_res() -- the items 41/42 adapter that builds the generic
#   {stems, segments, overlaps, fingerprints} structure directly from the main pipeline's
#   per-line `snapped` items, with NO separated per-character stems.
# Divergence reason: D's per-character stem assembly was built for D's separated-stems
# design (item 24) and has no M-line equivalent to port to, since M has no per-character
# stems to assemble from; M's items 41/42 adapter was never ported to D. Not merged in this
# pass (see pipeline/layer_pipeline/v3.x/v3.5.3/voice_reference_resolver.py).
# --- end divergence note ---
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import multi_character_fixes as fx

VOICE_SOURCES = ("dataset_or_clone", "synthetic")
DEFAULT_VOICE_SOURCE = "dataset_or_clone"
REF_MIN_S = 6.0
REF_MAX_S = 15.0
MATCH_COS = 0.82
# Conservative projection threshold: at most 10% of the reference energy may follow the background stem.
MAX_BLEED_CORR = 0.316
JOIN_S = 0.08
# Item 25 (robotic sound) root cause #1: GPU v3.5.3-dev scored 0/4 and 0/3 ROBOTIC even on
# 7.1-7.4 s references that cleared REF_MIN_S (see v3.x/v3.6/NOTES.md 1.3) -- duration alone did
# not catch Demucs-separation noise/reverb riding along in the Korean stem. Below this frame-RMS
# SNR estimate, a candidate is penalized hard (and the finished reference is flagged
# "noisy_reference") even though it is long enough, so a cleaner segment is preferred when one
# exists and the choice is visible to anyone reviewing the scorecard/registry.
MIN_REF_SNR_DB = 18.0


def resolve_voice_source(args) -> str:
    v = getattr(args, "voice_source", None) or DEFAULT_VOICE_SOURCE
    if v not in VOICE_SOURCES:
        raise ValueError(f"Unknown --voice-source {v!r}; choose one of {VOICE_SOURCES}")
    return v


def mono(x):
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim > 1 else x


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (float(np.linalg.norm(v)) + 1e-9)


def music_bleed_check(x, bg) -> dict:
    """Measure whether the background stem is linearly present in the vocal reference.
    Uses the largest normalised cross-correlation within +/-20 ms. Loud background alone is not bleed."""
    if bg is None:
        return {"pass": False, "status": "unverified", "reason": "background stem unavailable"}
    x, bg = mono(x), mono(bg)
    n = min(len(x), len(bg))
    x, bg = x[:n].astype(np.float64), bg[:n].astype(np.float64)
    if n == 0:
        return {"pass": False, "status": "unverified", "reason": "empty audio"}
    if np.sqrt(np.mean(bg ** 2)) < 1e-6:
        return {"pass": True, "status": "pass", "correlation": 0.0, "projection_db": -120.0}
    if np.sqrt(np.mean(x ** 2)) < 1e-9:
        return {"pass": False, "status": "fail", "reason": "silent reference"}
    # Compare silent-padded shifted signals at a small set of lags.
    maxlag = min(960, max(1, n // 4))
    corr = signal.correlate(x, bg, mode="full", method="fft")
    c0 = n - 1
    local = corr[c0 - maxlag:c0 + maxlag + 1]
    peak = float(np.max(np.abs(local)) / (np.linalg.norm(x) * np.linalg.norm(bg) + 1e-12))
    ok = peak <= MAX_BLEED_CORR
    return {"pass": bool(ok), "status": "pass" if ok else "fail", "correlation": round(peak, 4),
            "projection_db": round(float(20 * np.log10(max(peak, 1e-6))), 2),
            "background_minus_voice_db": round(fx.rms_db(bg) - fx.rms_db(x), 2)}


def estimate_snr_db(x: np.ndarray, sr: int, frame_s: float = 0.025) -> float | None:
    """Rough frame-RMS SNR estimate: active-speech level minus the noise floor estimated from the
    quietest non-silent frames. Duration alone (REF_MIN_S) did not catch Demucs-separation noise and
    reverb riding along in a long-enough Korean stem (item 25, v3.x/v3.6/NOTES.md 1.3); this gives
    select_reference and build_reference_audio a cheap, CPU-only way to tell a long-but-noisy
    candidate from a genuinely clean one. Returns None when there isn't enough signal to estimate.
    """
    x = mono(x).astype(np.float64)
    hop = max(1, int(round(frame_s * sr)))
    if x.size < hop * 4:
        return None
    dbs = []
    for i in range(0, x.size - hop + 1, hop):
        d = fx.rms_db(x[i:i + hop])
        if np.isfinite(d):
            dbs.append(d)
    if len(dbs) < 4:
        return None
    dbs = np.asarray(dbs, dtype=np.float64)
    noise_db = float(np.percentile(dbs, 15))
    active = dbs[dbs > noise_db + 3.0]
    if active.size == 0:
        active = dbs
    signal_db = float(np.percentile(active, 75))
    return round(signal_db - noise_db, 2)


def denoise(x: np.ndarray, sr: int, noise_profile=None, strength: float = 0.8) -> np.ndarray:
    """Gentle CPU denoising: 70 Hz high-pass and smoothed spectral gain. No time or pitch change.
    `strength` (0-1) scales how aggressively the estimated noise floor is subtracted; callers raise
    it for references that measure a low estimate_snr_db() even after one pass (item 25)."""
    x = mono(x).astype(np.float64)
    if x.size < 32:
        return x.astype(np.float32)
    sos = signal.butter(2, 70.0, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x) if x.size > 30 else x
    nper = min(1024, len(y))
    _, _, z = signal.stft(y, fs=sr, nperseg=nper, noverlap=nper - max(1, nper // 4))
    mag = np.abs(z) + 1e-10
    if noise_profile is not None and len(noise_profile) == len(mag):
        noise = noise_profile[:, None]
    else:
        noise = np.percentile(mag, 10, axis=1, keepdims=True)
    strength = max(0.0, min(0.95, float(strength)))
    gain_floor = max(0.15, 0.35 - 0.2 * (strength - 0.8))
    gain = np.clip(1.0 - strength * noise / mag, gain_floor, 1.0)
    from scipy.ndimage import uniform_filter
    gain = uniform_filter(gain, size=(3, 3), mode="nearest")
    _, out = signal.istft(z * gain, fs=sr, nperseg=nper, noverlap=nper - max(1, nper // 4))
    if len(out) < len(x):
        out = np.pad(out, (0, len(x) - len(out)))
    out = out[:len(x)].astype(np.float32)
    fade = min(int(0.01 * sr), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out


def _noise_profile(stem, sr):
    """Estimate stationary noise from the quietest non-silent frames of the character stem."""
    stem = mono(stem)
    hop = 1024
    frames = []
    for i in range(0, len(stem) - hop + 1, hop):
        f = stem[i:i + hop]
        db = fx.rms_db(f)
        if db > -70:
            frames.append((db, f))
    if len(frames) < 5:
        return None
    frames.sort(key=lambda t: t[0])
    quiet = frames[:max(2, len(frames) // 10)]
    win = signal.get_window("hann", hop)
    scale = max(float(win.sum()), 1e-9)
    specs = [np.abs(np.fft.rfft(f * win)) / scale for _, f in quiet]
    return np.median(np.stack(specs), axis=0)


def _child_status(segments) -> tuple[bool, str]:
    clean = [s for s in segments if s.get("source") == "single" and float(s["end"]) - float(s["start"]) >= 0.3]
    total = child = 0.0
    for s in clean:
        d = float(s["end"]) - float(s["start"])
        cp = s.get("child_prob_raw", s.get("child_prob"))
        age = s.get("age_years_raw", s.get("age_years"))
        if cp is None and age is None:
            continue
        total += d
        cp = float(cp or 0)
        if cp >= 0.65 or (age is not None and float(age) < 12 and cp >= 0.45):
            child += d
    if total > 0 and child >= 0.5 * total:
        return True, "child detected on clean single-speaker segments"
    return False, ""


def select_reference(ch: str, res: dict, analysis: dict, sr: int, background=None, nonverbal=None,
                     embed_fn=None) -> dict:
    stems, segments = res["stems"], res["segments"]
    stem = mono(stems[ch])
    bg = None if background is None else mono(background)
    others = []
    for oc, segs in segments.items():
        if oc != ch:
            others.extend((float(s["start"]), float(s["end"])) for s in segs)
    for o in res.get("overlaps", []):
        # Exclude separation regions even if the other stream was not retained.
        if o.get("separation") == "accepted" or len([s for s in o.get("streams", []) if s.get("assigned") is not None]) > 1:
            others.append((float(o["start"]), float(o["end"])))
    nv = [(float(b["start"]), float(b["end"])) for b in (nonverbal or [])]
    rows = (analysis.get(ch) or {}).get("segments") or segments.get(ch, [])
    char_gender = (analysis.get(ch) or {}).get("gender_segment_majority") or (analysis.get(ch) or {}).get("gender")
    rejected, pieces = [], []
    for s in rows:
        a, b = float(s["start"]), float(s["end"])
        reason = ""
        asr = s.get("asr") or s.get("src_asr") or ""
        if isinstance(asr, dict):
            asr = asr.get("text", "")
        fp0 = (res.get("fingerprints") or {}).get(ch)
        if s.get("exclude_from_reference"):
            reason = "likely_misassignment_excluded"
        elif s.get("source") != "single":
            reason = "overlapping_or_separated"
        elif asr and fx.classify_nonverbal_v353(str(asr))["nonverbal"]:
            reason = "nonverbal"
        elif (char_gender in ("M", "F") and s.get("gender") in ("M", "F") and s.get("gender") != char_gender
              and float(s.get("w2v_gender_conf") or 0) >= 0.85 and b - a >= 0.5):
            # A speaker-fingerprint match takes precedence over a disagreeing gender estimate.
            from voice_reference_fallback import strong_match
            strong, _ = strong_match(fx.slice_t(stem, sr, a, b), sr, ch, res, embed_fn, fp0)
            if not strong:
                reason = "conflicting_speaker_gender"
        if reason:
            rejected.append({"start": a, "end": b, "reason": reason})
            continue
        for p, q in fx.subtract_intervals((a, b), others + nv):
            pieces.append([p, q, str(asr)])
    pieces.sort()
    merged = []
    for p in pieces:
        if merged and p[0] <= merged[-1][1] + 0.02:
            merged[-1][1] = max(merged[-1][1], p[1])
            merged[-1][2] = (merged[-1][2] + " " + p[2]).strip()
        else:
            merged.append(list(p))

    candidates = []
    fp = (res.get("fingerprints") or {}).get(ch)
    for a, b, asr in merged:
        # Long passages are split so selection can choose the best portions.
        pos = a
        while b - pos > 0.01:
            end = min(b, pos + 7.0)
            if 0 < b - end < 0.4:
                end = b
            x = fx.slice_t(stem, sr, pos, end)
            dur = len(x) / sr
            rec = {"start": round(pos, 3), "end": round(end, 3), "asr": asr}
            why = ""
            if dur < 0.40:
                why = "too_short"
            elif fx.active_rms_db(x, sr) < -45:
                why = "too_quiet"
            elif float(np.mean(np.abs(x) >= 0.99)) > 0.001:
                why = "clipping"
            if not why:
                bx = None if bg is None else fx.slice_t(bg, sr, pos, end)
                bleed = music_bleed_check(x, bx)
                rec["music_bleed"] = bleed
                if not bleed["pass"]:
                    why = "music_bleed_" + bleed["status"]
            if not why:
                f0 = fx.median_f0(x, sr)
                rec["f0_hz"] = None if f0 is None else round(float(f0), 1)
                if f0 is None:
                    why = "no_voiced_speech"
            if not why and embed_fn is not None and fp is not None and dur >= 0.5:
                e = embed_fn(x, sr)
                sim = fx.cosine(e, fp)
                rec["speaker_cos"] = None if sim is None else round(float(sim), 3)
                own = -1.0 if sim is None else float(sim)
                other_best = max([float(fx.cosine(e, f) or -1) for k, f in (res.get("fingerprints") or {}).items()
                                  if k != ch] or [-1.0])
                if own < 0.45 or other_best > own + 0.10:
                    why = "speaker_fingerprint_mismatch"
            if why:
                rejected.append({"start": rec["start"], "end": rec["end"], "reason": why})
            else:
                # Prefer longer lexical segments with less music, less background and consistent identity.
                ble = rec["music_bleed"].get("correlation", 0.0)
                bg_pen = max(0.0, rec["music_bleed"].get("background_minus_voice_db", 0.0)) / 30.0
                lexical_bonus = 1.0 if asr else 0.0
                # Item 25 (robotic sound): a long, low-noise-floor segment can still carry Demucs
                # separation artifacts that duration/bleed checks miss. Penalize candidates below
                # MIN_REF_SNR_DB so a cleaner, even if shorter, segment is preferred when available.
                snr = estimate_snr_db(x, sr)
                rec["snr_db"] = snr
                snr_pen = max(0.0, (MIN_REF_SNR_DB - snr) / 6.0) if snr is not None else 0.0
                rec["score"] = round(min(dur, 3.0) + lexical_bonus - 4.0 * ble - bg_pen - snr_pen
                                     + float(rec.get("speaker_cos", 0.0)), 4)
                candidates.append(rec)
            pos = end

    chosen, total = [], 0.0
    for c in sorted(candidates, key=lambda c: c["score"], reverse=True):
        joiner = JOIN_S if chosen else 0.0
        room = REF_MAX_S - total - joiner
        if room < 0.40:
            break
        c = dict(c)
        d = c["end"] - c["start"]
        if d > room:
            c["end"] = round(c["start"] + room, 3)
            d = c["end"] - c["start"]
        chosen.append(c)
        total += d + joiner
        if total >= REF_MAX_S - 0.4:
            break
    chosen.sort(key=lambda c: c["start"])
    return {"selected": chosen, "rejected": rejected, "duration_s": round(total, 3)}


def build_reference_audio(stem, sr, selected) -> np.ndarray:
    prof = _noise_profile(stem, sr)
    out = []
    for c in selected:
        seg = fx.slice_t(mono(stem), sr, c["start"], c["end"])
        np_ = prof if len(seg) >= 1024 else None
        y = denoise(seg, sr, noise_profile=np_)
        # Item 25 (robotic sound): if this segment's SNR is still low after the normal pass
        # (Demucs separation noise, not just a quiet recording), run a second, stronger pass
        # rather than handing Chatterbox a noisy conditioning clip as-is.
        snr_after = estimate_snr_db(y, sr)
        if snr_after is not None and snr_after < MIN_REF_SNR_DB:
            y = denoise(y, sr, noise_profile=np_, strength=0.92)
        if out:
            out.append(np.zeros(int(round(JOIN_S * sr)), dtype=np.float32))
        out.append(y)
    if not out:
        return np.zeros(0, dtype=np.float32)
    w = np.concatenate(out).astype(np.float32)
    # Linear level adjustment for the conditioning clip only; final dub levels are set per line.
    lv = fx.active_rms_db(w, sr)
    gain_db = min(12.0, max(-6.0, -24.0 - lv))
    peak = float(np.max(np.abs(w))) if w.size else 0.0
    if peak > 0:
        gain_db = min(gain_db, 20 * np.log10(0.95 / peak))
    return (w * (10 ** (gain_db / 20.0))).astype(np.float32)


def _registry(ds_dir: Path) -> dict:
    p = ds_dir / "character_registry.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _save_registry(ds_dir: Path, reg: dict):
    ds_dir.mkdir(parents=True, exist_ok=True)
    p = ds_dir / "character_registry.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _write_wav(path: Path, w, sr):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), w, sr, subtype="PCM_16")


def match_dataset(reg: dict, fp, used=()) -> tuple[str | None, float | None]:
    best, score = None, -1.0
    if fp is None:
        return None, None
    for cid, rec in reg.items():
        if cid in used or not rec.get("voiceprint"):
            continue
        v = np.asarray(rec["voiceprint"], dtype=np.float32)
        if v.shape != np.asarray(fp).reshape(-1).shape:
            continue
        c = float(np.dot(unit(fp), unit(v)))
        if c > score:
            best, score = cid, c
    return (best, score) if best is not None and score >= MATCH_COS else (None, None if best is None else score)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_voice_references(res: dict, analysis: dict, sr: int, dataset_dir: Path, background=None,
                             nonverbal=None, embed_fn=None, scene: str = "", characters=None,
                             episode=None, shared_lookup=False) -> dict:
    """Reuse stored references for matching characters; otherwise create and register cloned references."""
    from voice_reference_fallback import (FALLBACK_MIN_S, excluded, fallback_reference,
                                     find_misassigned, load_episode, majority_gender)
    if episode is not None:
        episode = load_episode(episode)
    dataset_dir = Path(dataset_dir)
    reg = _registry(dataset_dir)
    chars = list(res["stems"] if characters is None else characters)
    fps = res.get("fingerprints") or {}

    analysis_before = analysis
    # Flag misassigned segments without changing the caller's analysis.
    analysis = dict(analysis)
    exclusions = {}
    gender_resolved = {}
    for ch in chars:
        info = dict(analysis.get(ch) or {})
        rows = [dict(s) for s in (info.get("segments") or res["segments"].get(ch, []))]
        flags = find_misassigned(rows, info)
        exclusions[ch] = flags
        for row in rows:
            if excluded(row, flags):
                row["exclude_from_reference"] = True
        kept = [row for row in rows if not row.get("exclude_from_reference")]
        gs = {row.get("gender") for row in kept if row.get("gender") in ("M", "F")}
        if len(gs) > 1 and ch in res["stems"]:
            majority = majority_gender(kept, info.get("gender", "U"))
            from voice_reference_fallback import strong_match
            # Resolve disagreement by majority when the dissenting segment matches the speaker.
            reference_parts = [fx.slice_t(mono(res["stems"][ch]), sr, row["start"], row["end"]) for row in kept]
            reference_audio = np.concatenate(reference_parts) if reference_parts else np.zeros(0, np.float32)
            if embed_fn is not None and len(reference_audio) >= int(0.5 * sr):
                own_fp = embed_fn(reference_audio, sr)
                local = {**res, "fingerprints": {**fps, ch: own_fp}}
                for row in kept:
                    if row.get("gender") in ("M", "F") and row.get("gender") != majority:
                        ok, sim = strong_match(fx.slice_t(mono(res["stems"][ch]), sr, row["start"], row["end"]),
                                               sr, ch, local, embed_fn, own_fp)
                        if ok:
                            gender_resolved[ch] = {"gender": majority, "speaker_cos": sim,
                                                   "reason": "gender disagreement; strong WavLM-SV match; majority across segments"}
                            break
        if flags or ch in gender_resolved:
            majority = majority_gender(kept, info.get("gender", "U"))
            info["gender"] = majority
            info["gender_segment_majority"] = majority
        if rows or info:
            info["segments"] = rows
        analysis[ch] = info

    # Clean out excluded audio from the fingerprints used to compare against other characters.
    effective_fps = dict(fps)
    clean_fps = {}
    for ch in chars:
        flags = exclusions[ch]
        parts = [fx.slice_t(mono(res["stems"][ch]), sr, s["start"], s["end"])
                 for s in res["segments"].get(ch, []) if s.get("source") == "single" and not excluded(s, flags)]
        cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        if embed_fn is not None and len(cat) >= int(0.5 * sr):
            clean_fps[ch] = unit(embed_fn(cat, sr))
        elif flags and embed_fn is not None:
            allowed = [fx.slice_t(mono(res["stems"][ch]), sr, s["start"], s["end"])
                       for s in res["segments"].get(ch, []) if not excluded(s, flags)]
            cat = np.concatenate(allowed) if allowed else np.zeros(0, np.float32)
            if len(cat) >= int(0.5 * sr):
                clean_fps[ch] = unit(embed_fn(cat, sr))
        elif ch in fps and fps[ch] is not None:
            clean_fps[ch] = unit(fps[ch])
        if flags and ch in clean_fps:
            effective_fps[ch] = clean_fps[ch]
    res = {**res, "fingerprints": effective_fps}

    def contains_excluded(ch, record):
        if record.get("reference_scene") != scene:
            return False
        for seg in record.get("reference_segments", []):
            if seg.get("source_type") == "episode_clean":
                continue
            a = float(seg.get("original_start", seg["start"]))
            b = float(seg.get("original_end", seg["end"]))
            if any(fx._overlap(a, b, f["start"], f["end"]) > 0.05 for f in exclusions.get(ch, [])):
                return True
        return False

    # Global best-first assignment: two distinct characters in one scene cannot take the same saved voice.
    pairs = []
    for ch in chars:
        if ch not in clean_fps or clean_fps[ch].size != 512:
            raise RuntimeError(f"{ch}: WavLM-SV 512-dimensional fingerprint required for voice cloning")
        for cid, rec in reg.items():
            v = np.asarray(rec.get("voiceprint") or [], dtype=np.float32)
            if v.shape == clean_fps[ch].shape:
                c = float(np.dot(clean_fps[ch], unit(v)))
                if c >= MATCH_COS:
                    pairs.append((c, ch, cid))
    shared_fps = {}
    if shared_lookup and embed_fn is not None:
        # The audio actually used for dubbing must follow the same fingerprint decision as the ledger.
        import voice_fingerprint_gate as vfp
        pairs = []
        reg_fps = vfp.registry_voiceprints(reg)
        for ch in chars:
            fp = vfp.stem_fingerprint(mono(res["stems"][ch]), sr, res["segments"].get(ch, []), embed_fn)
            if fp is None and fps.get(ch) is not None:
                fp = vfp.unit(fps[ch])
            if fp is not None:
                shared_fps[ch] = fp
            lk = vfp.lookup_dataset_fingerprint(fp, reg_fps, vfp.character_gender(analysis_before.get(ch)))
            if lk["fingerprint_found"]:
                pairs.append((lk["similarity"], ch, lk["dataset_character"]))
    matches, used = {}, set()
    for c, ch, cid in sorted(pairs, reverse=True):
        if ch not in matches and cid not in used:
            matches[ch] = (cid, c)
            used.add(cid)

    out = {}
    for ch in chars:
        info = analysis.get(ch) or {}
        rows = info.get("segments") or res["segments"].get(ch, [])
        child, child_why = _child_status(rows)
        matched = matches.get(ch)
        rec = reg.get(matched[0]) if matched else None
        if rec and rec.get("age_band") == "child":
            child, child_why = True, "per-show dataset marks this character as a child"
        base = {"character": ch, "gender": info.get("gender_segment_majority") or info.get("gender", "U"),
                "age_band": "child" if child else "adult", "pitch_shift": False}
        if child:
            out[ch] = {**base, "status": "blocked_child", "usable": False, "path": None,
                       "flag": "CHILD: " + child_why + "; no adult anchor and no automatic dubbing",
                       "dataset_character": matched[0] if matched else None}
            continue

        if rec and rec.get("voice_source") == DEFAULT_VOICE_SOURCE and rec.get("reference_path"):
            p = dataset_dir / rec["reference_path"]
            if p.is_file():
                if rec.get("reference_sha256") and _sha(p) != rec["reference_sha256"]:
                    raise RuntimeError(f"Stored voice reference changed for {matched[0]}: {p}")
                stored, ssr = sf.read(str(p), dtype="float32")
                # Item 25 (robotic sound): a stored reference flagged noisy (low estimate_snr_db(),
                # even if long enough) is retried too, not just a short one -- duration alone was
                # letting Demucs-noisy clone references through unchanged scene after scene.
                provisional = rec.get("reference_status") in (
                    "short_reference", "noisy_reference", "short_and_noisy_reference")
                replacement = None
                if provisional:
                    replacement = select_reference(ch, res, analysis, sr, background, nonverbal, embed_fn)
                replacement_ok = bool(replacement) and replacement["duration_s"] >= REF_MIN_S
                invalidated = contains_excluded(ch, rec)
                if not invalidated and not replacement_ok:
                    out[ch] = {**base, "status": "reused_dataset", "usable": True, "path": str(p),
                               "dataset_character": matched[0], "match_cos": round(matched[1], 3),
                               "duration_s": round(len(stored) / ssr, 3), "f0_hz": rec.get("reference_f0_hz"),
                               "reference_status": rec.get("reference_status"),
                               "snr_db": rec.get("reference_snr_db"),
                               "selected": rec.get("reference_segments", []),
                               "source_scene": rec.get("reference_scene"),
                               "music_bleed": rec.get("music_bleed"),
                               "reference_method": rec.get("reference_method", "clean_scene_speech"),
                               "stored_gender": rec.get("gender"),
                               "fallback_attempts": rec.get("reference_fallbacks", []),
                               "excluded_segments": exclusions[ch],
                               "gender_resolution": rec.get("gender_resolution"),
                               "flag": "short stored reference (<6 s)" if provisional else ""}
                    continue

        sel = select_reference(ch, res, analysis, sr, background, nonverbal, embed_fn)
        sel["reference_method"] = "clean_scene_speech"
        if sel["duration_s"] < FALLBACK_MIN_S:
            fb = fallback_reference(ch, res, analysis, sr, background, nonverbal, embed_fn,
                                    episode=episode, fp=clean_fps[ch], excluded_segments=exclusions[ch],
                                    rejected=sel["rejected"], scene=scene,
                                    short_own_fp=shared_fps.get(ch))
            if fb["selected"] or not sel["selected"]:
                sel = {**fb, "primary_duration_s": sel["duration_s"]}
            else:
                # Preserve previously usable clean speech only as a flagged provisional reference
                # when every fallback is exhausted.
                sel["fallback_attempts"] = fb.get("fallback_attempts", [])
        if not sel["selected"]:
            out[ch] = {**base, "status": "blocked_no_clean_reference", "usable": False, "path": None,
                       "duration_s": 0.0, "f0_hz": None, "selected": [], "rejected": sel["rejected"],
                       "fallback_attempts": sel.get("fallback_attempts", []),
                       "excluded_segments": exclusions[ch],
                       "dataset_character": matched[0] if matched else None,
                       "flag": "no voice reference of at least 3 s after all fallbacks; synthetic fallback disabled"}
            continue

        source_stem = sel.get("fallback_audio", res["stems"][ch])
        source_bg = sel.get("fallback_background", background)
        w = build_reference_audio(source_stem, sr, sel["selected"])
        post = []
        offset = 0
        for i, c in enumerate(sel["selected"]):
            if i:
                offset += int(round(JOIN_S * sr))
            a, b = int(round(c["start"] * sr)), int(round(c["end"] * sr))
            n = b - a
            if source_bg is not None:
                post.append(music_bleed_check(w[offset:offset + n], fx.slice_t(mono(source_bg), sr, c["start"], c["end"])))
            offset += n
        bleed_ok = bool(post) and all(p["pass"] for p in post)
        if not bleed_ok:
            out[ch] = {**base, "status": "blocked_music_bleed", "usable": False, "path": None,
                       "duration_s": 0.0, "f0_hz": None, "selected": sel["selected"], "rejected": sel["rejected"],
                       "flag": "cleaned reference failed the music-bleed check"}
            continue

        if "fallback_audio" in sel:
            restored = []
            for c in sel["selected"]:
                c = dict(c)
                d = float(c["end"]) - float(c["start"])
                c["start"] = round(float(c.pop("original_start")), 3)
                c.pop("original_end", None)
                c["end"] = round(c["start"] + d, 3)
                restored.append(c)
            sel = {**sel, "selected": restored}

        if rec is not None:
            cid = matched[0]
        else:
            k = 1
            g = base["gender"] if base["gender"] in ("M", "F") else "U"
            while any(key.startswith(f"show_char_{k:03d}_") for key in reg):
                k += 1
            cid = f"show_char_{k:03d}_{g}"
        used.add(cid)
        rel = f"voice_refs/{cid}.wav"
        path = dataset_dir / rel
        _write_wav(path, w, sr)
        f0 = fx.median_f0(w, sr)
        dur = round(len(w) / sr, 3)
        snr_final = estimate_snr_db(w, sr)
        noisy = snr_final is not None and snr_final < MIN_REF_SNR_DB
        # Item 25 (robotic sound): duration alone (REF_MIN_S) let 7+ s Demucs-separated clone
        # references through on the GPU run that still scored 0/4 and 0/3 ROBOTIC. Track the
        # measured SNR and flag it explicitly, even when the reference is otherwise "ok", so the
        # registry and scorecard both show which clone references remain suspect.
        status = "ok" if dur >= REF_MIN_S else "short_reference"
        if noisy:
            status = "noisy_reference" if status == "ok" else "short_and_noisy_reference"
        bleed = {"pass": True, "status": "pass",
                 "max_correlation": round(max(p.get("correlation", 0.0) for p in post), 4)}
        entry = dict(rec or {})
        entry.update({
            "character_id": cid, "gender": base["gender"], "age_band": "adult",
            "median_f0_hz": round(float(f0 or 0), 1),
            "locked_anchor": f"clone::{cid}", "anchor_voice": f"clone::{cid}",
            "voiceprint": [round(float(v), 6) for v in shared_fps.get(ch, clean_fps[ch])],
            "voiceprint_model": "microsoft/wavlm-base-plus-sv",
            "voice_source": DEFAULT_VOICE_SOURCE, "reference_path": rel,
            "reference_sha256": _sha(path), "reference_duration_s": dur,
            "reference_f0_hz": None if f0 is None else round(float(f0), 1),
            "reference_snr_db": snr_final,
            "reference_status": status, "reference_segments": sel["selected"],
            "reference_scene": scene, "reference_stem": ch, "music_bleed": bleed,
            "reference_method": sel.get("reference_method", "clean_scene_speech"),
            "reference_fallbacks": sel.get("fallback_attempts", []),
            "reference_exclusions": exclusions[ch],
            "gender_resolution": gender_resolved.get(ch),
            "denoised": True, "pitch_shift": False,
        })
        reg[cid] = entry
        _save_registry(dataset_dir, reg)
        flags = []
        if status in ("short_reference", "short_and_noisy_reference"):
            flags.append("short reference (<6 s); provisional until a longer clean reference is available")
        if noisy:
            flags.append(f"low estimated SNR ({snr_final} dB < {MIN_REF_SNR_DB} dB) after denoising; "
                         "Chatterbox conditioning on this clip is more likely to sound robotic -- "
                         "needs a GPU listen")
        out[ch] = {**base, "status": "cloned_and_registered", "usable": True, "path": str(path),
                   "dataset_character": cid, "match_cos": round(matched[1], 3) if matched else None,
                   "duration_s": dur, "f0_hz": entry["reference_f0_hz"], "reference_status": status,
                   "snr_db": snr_final,
                   "selected": sel["selected"], "rejected": sel["rejected"], "source_scene": scene,
                   "music_bleed": bleed, "reference_method": entry["reference_method"],
                   "fallback_attempts": entry["reference_fallbacks"],
                   "excluded_segments": exclusions[ch], "gender_resolution": gender_resolved.get(ch),
                   "flag": "; ".join(flags)}
    return out


def map_lines_to_stems(lines: list[dict], res: dict) -> dict:
    """Map dialogue lines to character stems by time overlap and speaker fingerprint."""
    mapping = {}
    fps = res.get("fingerprints") or {}
    for ln in lines:
        if not ln.get("has_speech", True):
            continue
        a = float(ln.get("snap_start", ln["start"]))
        b = float(ln.get("snap_end", ln["end"]))
        scores = {}
        for ch, segs in res["segments"].items():
            ov = sum(fx._overlap(a, b, float(s["start"]), float(s["end"])) for s in segs)
            frac = min(1.0, ov / max(0.01, b - a))
            e = ln.get("spk_emb")
            cos = fx.cosine(e, fps.get(ch)) if e is not None and ch in fps else None
            scores[ch] = frac + (max(-1.0, float(cos)) if cos is not None else 0.0)
        if scores:
            mapping[ln["dialogue_id"]] = max(scores, key=scores.get)
    return mapping


def anchor_records(refs: dict) -> dict:
    anchors = {}
    for ch, r in refs.items():
        if not r.get("usable"):
            continue
        key = f"clone::{r['dataset_character']}"
        p = str(r["path"])
        anchors[key] = {"path": p, "style_paths": {"neutral": p}, "gender": r["gender"],
                        "f0_hz": float(r.get("f0_hz") or 0), "age_band": r["age_band"],
                        "w2v_age": None, "centroid_hz": 0.0, "flatness": 0.0, "jitter_pct": 0.0,
                        "utmos": None, "dur_s": r["duration_s"], "syl_rate": 4.3,
                        "voice": key, "voice_source": DEFAULT_VOICE_SOURCE}
    return anchors


def build_character_dub_stems(dub_lines: list[dict], sr: int, n_samples: int, source_stems: dict | None = None,
                             level_report: list | None = None) -> dict:
    """Per-character dub stem assembly (steps 3-4 of the per-character design).

    dub_lines: dicts with
      character      character/stem id
      placed_start   exact timestamp (s) where the line starts
      wav            mono dubbed audio for the line
      gain_db        optional explicit gain
      src_start/src_end  optional window of the line on the character's own source stem
    Each line is placed at its exact timestamp on its own character's dub stem. When source_stems
    ({character: source stem audio}) is given and the line has no gain_db, the line is level-matched
    to that character's own source stem: LUFS of the source stem over the line window (src_start..src_end,
    default placed_start..placed_start+len(wav)) minus LUFS of the dubbed line. No minimum-loudness floor.
    Returns {character: dub stem}.
    """
    import char_stems as cs
    prepared = []
    for ln in dub_lines:
        ln = dict(ln)
        ch = ln["character"]
        w = np.asarray(ln["wav"], dtype=np.float32)
        if ln.get("gain_db") is None and source_stems is not None and ch in source_stems:
            a = float(ln.get("src_start", ln["placed_start"]))
            b = float(ln.get("src_end", a + len(w) / float(sr)))
            src = fx.slice_t(mono(source_stems[ch]), sr, a, b)
            if len(src) >= int(0.1 * sr) and len(w) >= int(0.1 * sr) and fx.rms_db(src) > -60 and fx.rms_db(w) > -60:
                src_l = float(fx.lufs(src, sr))
                dub_l = float(fx.lufs(w, sr))
                ln["gain_db"] = round(src_l - dub_l, 2)
                ln["src_stem_lufs"] = round(src_l, 2)
                ln["dub_lufs"] = round(dub_l, 2)
        if level_report is not None:
            level_report.append({k: ln.get(k) for k in ("dialogue_id", "character", "placed_start", "gain_db",
                                                        "src_stem_lufs", "dub_lufs")})
        prepared.append(ln)
    stems = cs.build_character_dub_stems(prepared, sr, n_samples)
    for ch in (source_stems or {}):
        stems.setdefault(ch, np.zeros(n_samples, dtype=np.float32))
    return stems
