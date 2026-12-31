#!/usr/bin/env python3
"""Ordered voice-reference fallbacks for AutoDub v3.5.3-dev. No synthetic voices."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import multi_character_fixes as fx

FALLBACK_MIN_S = 3.0
EPISODE_MATCH_COS = 0.82
STRONG_SEGMENT_COS = 0.82


def _vr():
    import voice_reference_resolver
    return voice_reference_resolver


def resample(x, src, dst):
    x = np.asarray(x, dtype=np.float32)
    if int(src) == int(dst) or not len(x):
        return x
    g = gcd(int(src), int(dst))
    return signal.resample_poly(x, int(dst) // g, int(src) // g).astype(np.float32)


def majority_gender(rows, default="U"):
    """One vote per segment; duration breaks ties."""
    counts, durations = {"M": 0, "F": 0}, {"M": 0.0, "F": 0.0}
    for s in rows:
        g = s.get("gender")
        if g in counts:
            counts[g] += 1
            durations[g] += float(s["end"]) - float(s["start"])
    best = max(("M", "F"), key=lambda g: (counts[g], durations[g], g == default))
    return best if counts[best] else default


def find_misassigned(rows, info=None):
    """Flag a very low male-range segment inside an otherwise high-pitched female character."""
    info = info or {}
    out = []
    for s in rows:
        f = s.get("f0_hz")
        reason = ""
        if s.get("exclude_from_reference"):
            reason = s.get("reference_flag") or "marked excluded from voice reference"
        elif f and float(f) <= 120.0:
            others = [o for o in rows if o is not s and o.get("f0_hz")]
            high = [o for o in others if float(o["f0_hz"]) >= 200.0]
            female = (info.get("gender_segment_majority") == "F" or info.get("gender") == "F"
                      or s.get("w2v_gender") == "F")
            if others and len(high) == len(others) and female:
                reason = (f"likely mis-assignment: {float(f):.1f} Hz vs "
                          + ", ".join(f"{float(o['f0_hz']):.1f}" for o in high)
                          + " Hz in this character's other segments")
        if reason:
            out.append({"start": float(s["start"]), "end": float(s["end"]),
                        "f0_hz": f, "reason": reason, "action": "excluded_from_voice_reference"})
    return out


def excluded(s, flags):
    a, b = float(s["start"]), float(s["end"])
    return any(fx._overlap(a, b, f["start"], f["end"]) > 0.5 * max(0.001, b - a) for f in flags)


def stability(x, sr):
    import librosa
    if len(x) < int(0.08 * sr):
        return {"stable": False, "f0_hz": None, "voiced_fraction": 0.0, "iqr_semitones": None}
    y = resample(x, sr, 16000)
    f0, vf, _ = librosa.pyin(y, fmin=65.0, fmax=600.0, sr=16000, frame_length=1024, hop_length=160)
    v = f0[np.isfinite(f0) & vf]
    if len(v) < 3:
        return {"stable": False, "f0_hz": None, "voiced_fraction": 0.0, "iqr_semitones": None}
    med = float(np.median(v))
    st = 12 * np.log2(v / med)
    iqr = float(np.percentile(st, 75) - np.percentile(st, 25))
    frac = float(len(v) / max(1, len(f0)))
    return {"stable": bool(iqr <= 8.0 and frac >= 0.20), "f0_hz": round(med, 1),
            "voiced_fraction": round(frac, 3), "iqr_semitones": round(iqr, 2)}


def _valid_embedding(e):
    if e is None:
        return None
    v = np.asarray(e, dtype=np.float32).reshape(-1)
    if v.size != 512 or not np.all(np.isfinite(v)) or float(np.linalg.norm(v)) < 1e-8:
        return None
    return v / np.linalg.norm(v)


def _similarity(e, fp):
    e, fp = _valid_embedding(e), _valid_embedding(fp)
    if e is None or fp is None:
        return None
    return float(np.dot(e, fp))


def strong_match(x, sr, ch, res, embed_fn, fp=None):
    if embed_fn is None or len(x) < int(0.5 * sr):
        return False, None
    fps = res.get("fingerprints") or {}
    fp = fps.get(ch) if fp is None else fp
    e = embed_fn(x, sr)
    own = _similarity(e, fp)
    if own is None:
        return False, None
    other = [v for v in (_similarity(e, f) for k, f in fps.items() if k != ch) if v is not None]
    return bool(own >= STRONG_SEGMENT_COS and (not other or own + 0.02 >= max(other))), round(own, 3)


def load_episode(sources, batch_embed_fn=None):
    """sources: iterable of dicts with vocals, background, optional name and offset_s.
    Audio may be a WAV path or an ndarray (then sr is required)."""
    if isinstance(sources, dict):
        if "sources" in sources:
            return sources
        sources = [sources]
    return {"sources": [dict(s) for s in sources], "_cache": {}, "batch_embed_fn": batch_embed_fn}


class _Audio:
    def __init__(self, audio, sr=None):
        self.audio = audio
        if isinstance(audio, (str, Path)):
            info = sf.info(str(audio))
            self.sr, self.n = int(info.samplerate), int(info.frames)
            self.file = True
        else:
            if sr is None:
                raise ValueError("sr is required for episode audio arrays")
            self.sr = int(sr)
            self.n = len(audio)
            self.file = False

    def read(self, a, b):
        i = max(0, int(round(a * self.sr)))
        j = min(self.n, int(round(b * self.sr)))
        if j <= i:
            return np.zeros(0, np.float32)
        if self.file:
            y, _ = sf.read(str(self.audio), start=i, stop=j, dtype="float32")
        else:
            y = np.asarray(self.audio[i:j], dtype=np.float32)
        return y.mean(axis=1) if y.ndim > 1 else y

    @property
    def duration(self):
        return self.n / self.sr


def _windows(voc):
    """Active speech windows, at most 4 s. Read in blocks to bound memory for a full episode."""
    hop_s = 0.02
    levels = []
    block = 30.0
    t = 0.0
    while t < voc.duration:
        y = voc.read(t, min(voc.duration, t + block))
        h = max(1, int(round(hop_s * voc.sr)))
        n = len(y) // h
        if n:
            db = 10 * np.log10(np.mean(y[:n * h].reshape(n, h).astype(np.float64) ** 2, axis=1) + 1e-18)
            levels.extend((t + i * h / voc.sr, float(d)) for i, d in enumerate(db))
        t += block
    if not levels:
        return []
    times = np.array([v[0] for v in levels])
    db = np.array([v[1] for v in levels])
    ref = float(np.percentile(db[db > -45], 95)) if np.any(db > -45) else -20.0
    active = db > max(-45.0, ref - 30.0)
    spans = []
    start = None
    for i, on in enumerate(active):
        if on and start is None:
            start = i
        if start is not None and (not on or i == len(active) - 1):
            end = i + 1 if on else i
            a, b = float(times[start]), float(times[min(end, len(times) - 1)])
            if spans and a - spans[-1][1] <= 0.25 and b - spans[-1][0] <= 4.0:
                spans[-1][1] = b
            else:
                spans.append([a, b])
            start = None
    out = []
    for a, b in spans:
        if b - a < 0.7:
            continue
        # Split long utterances evenly, preferring windows of about 3-4 seconds.
        n = int(np.ceil((b - a) / 4.0))
        step = (b - a) / n
        for k in range(n):
            out.append((round(a + k * step, 3), round(a + (k + 1) * step, 3)))
    return out


def _index(episode, embed_fn):
    cache = episode.setdefault("_cache", {})
    if "index" in cache:
        return cache["index"]
    index = []
    batch = episode.get("batch_embed_fn")
    for si, src in enumerate(episode["sources"]):
        voc = _Audio(src["vocals"], src.get("sr"))
        bg = _Audio(src["background"], src.get("background_sr", src.get("sr"))) if src.get("background") is not None else None
        cache.setdefault("audio", []).append((voc, bg))
        spans = [tuple(map(float, s)) for s in src["segments"]] if src.get("segments") is not None else _windows(voc)
        exclude = [tuple(map(float, s)) for s in src.get("exclude", [])]
        candidates = []
        for a, b in spans:
            if any(fx._overlap(a, b, p, q) > 0 for p, q in exclude):
                continue
            x = voc.read(a, b)
            if fx.active_rms_db(x, voc.sr) < -45 or float(np.mean(np.abs(x) >= 0.99)) > 0.001:
                continue
            candidates.append((a, b))
        print(f"[REF-EPISODE] {src.get('name', si)}: indexing {len(candidates)} windows, {voc.duration:.1f} s", flush=True)
        for j in range(0, len(candidates), 8):
            group = candidates[j:j + 8]
            if batch is not None:
                embs = batch([resample(voc.read(a, b), voc.sr, 16000) for a, b in group], 16000)
            else:
                embs = [embed_fn(voc.read(a, b), voc.sr) for a, b in group]
            for (a, b), e in zip(group, embs):
                e = _valid_embedding(e)
                if e is not None:
                    index.append({"si": si, "start": a, "end": b, "emb": e})
            if j and j % 160 == 0:
                print(f"[REF-EPISODE] {src.get('name', si)}: {j}/{len(candidates)}", flush=True)
    cache["index"] = index
    return index


def _pack(parts, sr, source, attempts, rejected):
    """Pack selected original clips and aligned background for the common reference builder."""
    audios, bgs, selected = [], [], []
    pos = 0
    speech = 0.0
    vr = _vr()
    for p in parts:
        x = np.asarray(p["audio"], np.float32)
        remaining = vr.REF_MAX_S - speech
        if remaining < 0.15:
            break
        if len(x) / sr > remaining:
            x = x[:int(remaining * sr)]
        b = p.get("background")
        if b is None:
            continue
        b = np.asarray(b, np.float32)[:len(x)]
        if len(b) < len(x):
            b = np.pad(b, (0, len(x) - len(b)))
        if audios:
            gap = np.zeros(int(round(0.02 * sr)), np.float32)
            audios.append(gap); bgs.append(gap); pos += len(gap)
        original = dict(p["meta"])
        original["original_end"] = round(float(original["start"]) + len(x) / sr, 3)
        rec = {**original, "start": round(pos / sr, 6), "end": round((pos + len(x)) / sr, 6),
               "original_start": original["start"]}
        selected.append(rec)
        audios.append(x); bgs.append(b)
        pos += len(x)
        speech += len(x) / sr
    if not selected:
        return None
    return {"selected": selected, "rejected": rejected, "duration_s": round(speech, 3),
            "fallback_audio": np.concatenate(audios), "fallback_background": np.concatenate(bgs),
            "reference_method": source, "fallback_attempts": attempts}


def _speech_seconds(parts, sr):
    return sum(len(p["audio"]) for p in parts) / sr


def _nonverbal(s):
    asr = s.get("asr") or s.get("src_asr") or ""
    if isinstance(asr, dict):
        asr = asr.get("text", "")
    return bool(asr and fx.classify_nonverbal_v353(str(asr))["nonverbal"])


def fallback_reference(ch, res, analysis, sr, background=None, nonverbal=None, embed_fn=None,
                       episode=None, fp=None, excluded_segments=None, rejected=None, scene="", short_own_fp=None):
    vr = _vr()
    info = analysis.get(ch) or {}
    rows = info.get("segments") or res["segments"].get(ch, [])
    flags = list(excluded_segments or [])
    rejected = list(rejected or [])
    attempts = []
    fps = dict(res.get("fingerprints") or {})
    if fp is not None:
        fps[ch] = fp
    local_res = {**res, "fingerprints": fps}
    fp = fps.get(ch)
    gender = majority_gender([s for s in rows if not excluded(s, flags)], info.get("gender", "U"))
    nv = [(float(n["start"]), float(n["end"])) for n in (nonverbal or [])]
    episode_short = []

    # (a) Whole episode, matched by WavLM-SV fingerprint.
    if episode is not None and embed_fn is not None and fp is not None:
        index = _index(episode, embed_fn)
        cache = episode["_cache"]
        ranked = []
        for i, item in enumerate(index):
            src = episode["sources"][item["si"]]
            a, b = item["start"], item["end"]
            skip = False
            if src.get("name") == scene:
                skip = True
            if src.get("offset_s") is not None and episode.get("scene_spans", {}).get(scene):
                sa, sb = episode["scene_spans"][scene]
                off = float(src["offset_s"])
                if fx._overlap(a + off, b + off, sa, sb) > 0:
                    skip = True
            if skip:
                continue
            own = _similarity(item["emb"], fp)
            if own is None or own < EPISODE_MATCH_COS:
                continue
            other = [v for v in (_similarity(item["emb"], f) for k, f in fps.items() if k != ch) if v is not None]
            if other and max(other) > own:
                continue
            ranked.append((own + 0.03 * min(b - a, 3.0), own, i))
        matches = []
        for _, own, i in sorted(ranked, reverse=True):
            item = index[i]
            src = episode["sources"][item["si"]]
            voc, bg = cache["audio"][item["si"]]
            a, b = item["start"], item["end"]
            off = float(src.get("offset_s") or 0.0)
            absolute_a = a + off
            if any(abs(absolute_a - (m["meta"].get("episode_start", m["meta"]["start"]))) < 0.01
                   for m in matches):
                continue
            x = resample(voc.read(a, b), voc.sr, sr)
            if bg is None:
                continue
            y = resample(bg.read(a, b), bg.sr, sr)
            bleed = vr.music_bleed_check(x, y)
            if not bleed["pass"]:
                continue
            st = stability(vr.denoise(x, sr), sr)
            if not st["stable"]:
                continue
            # Require stable segments to agree with the character's high/low pitch range.
            known = [float(s["f0_hz"]) for s in rows if s.get("f0_hz") and not excluded(s, flags)]
            if known:
                med = float(np.median(known))
                if med >= 200 and st["f0_hz"] <= 120:
                    continue
            # Reject windows containing a large speaker change between their two halves.
            if len(x) >= int(2.0 * sr):
                half = len(x) // 2
                halves = []
                for z in (x[:half], x[half:]):
                    if fx.active_rms_db(z, sr) >= -45:
                        v = _similarity(embed_fn(z, sr), fp)
                        if v is not None:
                            halves.append(v)
                if halves and min(halves) < 0.65:
                    continue
            meta = {"start": a, "end": b, "asr": "", "f0_hz": st["f0_hz"],
                    "speaker_cos": round(own, 3), "music_bleed": bleed,
                    "stability": st, "source_name": src.get("name", str(item["si"])),
                    "source_type": "episode_clean"}
            if src.get("offset_s") is not None:
                meta["episode_start"] = round(a + off, 3)
            # Avoid duplicate coverage from overlapping source files.
            if src.get("offset_s") is not None and any(
                m["meta"].get("episode_start") is not None and
                fx._overlap(absolute_a, absolute_a + b - a, m["meta"]["episode_start"],
                            m["meta"]["episode_start"] + m["meta"]["end"] - m["meta"]["start"]) > 0
                for m in matches):
                continue
            matches.append({"audio": x, "background": y, "meta": meta})
            if _speech_seconds(matches, sr) >= 7.0:
                break
        attempts.append({"step": "a", "status": "matched" if _speech_seconds(matches, sr) >= FALLBACK_MIN_S else "insufficient",
                         "windows_searched": len(index), "matched_s": round(_speech_seconds(matches, sr), 3),
                         "threshold_cos": EPISODE_MATCH_COS})
        if _speech_seconds(matches, sr) >= FALLBACK_MIN_S:
            return _pack(matches, sr, "a_episode_wavlm_sv", attempts, rejected)
        episode_short = matches
    else:
        attempts.append({"step": "a", "status": "unavailable",
                         "reason": "episode vocals or speaker embedder not supplied"})

    stem = vr.mono(res["stems"][ch])
    bg = None if background is None else vr.mono(background)

    def local_part(s, a, b, kind, threshold=0.45):
        x = fx.slice_t(stem, sr, a, b)
        why = ""
        if len(x) < int(0.15 * sr):
            why = "too_short"
        elif fx.active_rms_db(x, sr) < -45:
            why = "too_quiet"
        elif float(np.mean(np.abs(x) >= 0.99)) > 0.001:
            why = "clipping"
        y = None if bg is None else fx.slice_t(bg, sr, a, b)
        bleed = vr.music_bleed_check(x, y)
        if not why and not bleed["pass"]:
            why = "music_bleed_" + bleed["status"]
        sim = None
        if not why and embed_fn is not None and fp is not None:
            if len(x) >= int(0.5 * sr):
                e = embed_fn(x, sr)
                sim = _similarity(e, fp)
                other = [v for v in (_similarity(e, f) for k, f in fps.items() if k != ch) if v is not None]
                if sim is None or sim < threshold or (other and max(other) > sim + 0.10):
                    why = "speaker_fingerprint_mismatch"
                elif s.get("gender") in ("M", "F") and gender in ("M", "F") and s.get("gender") != gender:
                    if sim < STRONG_SEGMENT_COS:
                        why = "conflicting_speaker_gender"
            else:
                # Very short clips cannot produce a reliable embedding; use their assigned character
                # only when the segment itself agrees with that character's majority.
                if s.get("gender") in ("M", "F") and s.get("gender") != gender:
                    why = "conflicting_speaker_gender"
        st = None
        if not why:
            st = stability(vr.denoise(x, sr), sr)
            if not st["stable"]:
                why = "unstable_or_missing_f0"
        if why:
            rejected.append({"start": round(a, 3), "end": round(b, 3), "reason": f"fallback_{kind}:" + why})
            return None
        meta = {"start": round(a, 3), "end": round(b, 3), "asr": str(s.get("asr") or ""),
                "f0_hz": st["f0_hz"], "speaker_cos": None if sim is None else round(sim, 3),
                "music_bleed": bleed, "stability": st, "source_name": scene, "source_type": kind}
        return {"audio": x, "background": y, "meta": meta}

    def accepted(s):
        ovs = res.get("overlaps") or []
        for o in ovs:
            if abs(float(o["start"]) - float(s["start"])) < 0.02 and abs(float(o["end"]) - float(s["end"])) < 0.02:
                return o.get("separation") == "accepted"
        return s.get("source") == "separated"

    # (b) Best accepted separated stream, denoised.
    separated = []
    for s in rows:
        if s.get("source") != "separated" or not accepted(s) or excluded(s, flags) or _nonverbal(s):
            continue
        for a, b in fx.subtract_intervals((float(s["start"]), float(s["end"])), nv):
            p = local_part(s, a, b, "separated")
            if p is not None:
                separated.append(p)

    def score(p):
        m = p["meta"]
        return (float(m.get("speaker_cos") or 0) + 0.25 * min(len(p["audio"]) / sr, 4.0)
                - 0.04 * float(m["stability"].get("iqr_semitones") or 0)
                - float(m["music_bleed"].get("correlation") or 0))

    separated.sort(key=score, reverse=True)
    single = [p for p in separated if len(p["audio"]) / sr >= FALLBACK_MIN_S]
    if single:
        attempts.append({"step": "b", "status": "selected", "candidate_s": round(len(single[0]["audio"]) / sr, 3)})
        return _pack([single[0]], sr, "b_denoised_separated", attempts, rejected)

    # (c) Concatenate short clean single-speaker clips.
    others = [(float(s["start"]), float(s["end"])) for oc, segs in res["segments"].items()
              if oc != ch for s in segs]
    for o in res.get("overlaps", []):
        if o.get("separation") == "accepted":
            others.append((float(o["start"]), float(o["end"])))
    clean = []
    for s in rows:
        if s.get("source") != "single" or excluded(s, flags) or _nonverbal(s):
            continue
        for a, b in fx.subtract_intervals((float(s["start"]), float(s["end"])), others + nv):
            p = local_part(s, a, b, "short_clean")
            if p is not None:
                clean.append(p)
    # Short verified episode matches can also contribute to a concatenated reference.
    clean.extend(episode_short)
    clean.sort(key=score, reverse=True)
    chosen = []
    all_clean_s = _speech_seconds(clean, sr)

    def add_consistent(target, p):
        if target:
            ref = float(np.median([t["meta"]["f0_hz"] for t in target]))
            if abs(12 * np.log2(float(p["meta"]["f0_hz"]) / ref)) > 9.0:
                return False
        target.append(p)
        return True

    for p in clean:
        if _speech_seconds(chosen, sr) >= 7.0:
            break
        add_consistent(chosen, p)
    if _speech_seconds(chosen, sr) >= FALLBACK_MIN_S:
        attempts.append({"step": "b", "status": "insufficient",
                         "longest_separated_s": round(max([len(p["audio"]) / sr for p in separated] or [0]), 3)})
        attempts.append({"step": "c", "status": "selected", "available_s": round(all_clean_s, 3)})
        chosen.sort(key=lambda p: p["meta"]["start"])
        return _pack(chosen, sr, "c_concatenated_clean", attempts, rejected)

    # If no single separated stream reaches 3 s, several separated streams of the same character
    # may reach it together. Use them only after clean short clips have failed.
    combined = list(chosen)
    for p in separated:
        if _speech_seconds(combined, sr) >= 7.0:
            break
        add_consistent(combined, p)
    if separated and _speech_seconds(combined, sr) >= FALLBACK_MIN_S:
        audio = np.concatenate([vr.denoise(p["audio"], sr) for p in combined])
        st = stability(audio, sr)
        if st["stable"]:
            attempts.append({"step": "b", "status": "selected_combined_separated_streams",
                             "longest_separated_s": round(max(len(p["audio"]) / sr for p in separated), 3)})
            attempts.append({"step": "c", "status": "insufficient", "available_s": round(_speech_seconds(chosen, sr), 3)})
            method = "b_denoised_separated_combined" if not chosen else "c_concatenated_clean_and_separated"
            return _pack(combined, sr, method, attempts, rejected)

    # (d) Last resort before dropping a spoken line: the character's own short, clean audio.
    # Every piece must match the character's stem fingerprint at the normal identity threshold.
    if short_own_fp is not None and embed_fn is not None:
        short = []
        for p in sorted(clean + separated, key=score, reverse=True):
            x = vr.denoise(p["audio"], sr)
            if len(x) < int(0.5 * sr):
                continue
            e = embed_fn(x, sr)
            own = _similarity(e, short_own_fp)
            other = [v for v in (_similarity(e, f) for k, f in fps.items() if k != ch) if v is not None]
            if own is None or own < STRONG_SEGMENT_COS or (other and max(other) >= own):
                continue
            if short:
                ref = float(np.median([t["meta"]["f0_hz"] for t in short]))
                if abs(12 * np.log2(float(p["meta"]["f0_hz"]) / ref)) > 4.0:
                    continue
            p = {**p, "meta": {**p["meta"], "speaker_cos": round(own, 3)}}
            short.append(p)
        if short:
            short.sort(key=lambda p: p["meta"]["start"])
            attempts.append({"step": "d", "status": "selected_short_own_reference",
                             "available_s": round(_speech_seconds(short, sr), 3)})
            packed = _pack(short, sr, "d_short_own_reference", attempts, rejected)
            if packed:
                return packed

    attempts.append({"step": "b", "status": "insufficient",
                     "longest_separated_s": round(max([len(p["audio"]) / sr for p in separated] or [0]), 3),
                     "total_separated_s": round(_speech_seconds(separated, sr), 3)})
    attempts.append({"step": "c", "status": "insufficient", "available_s": round(_speech_seconds(chosen, sr), 3),
                     "combined_with_separated_s": round(_speech_seconds(combined, sr), 3)})
    return {"selected": [], "rejected": rejected, "duration_s": 0.0, "fallback_attempts": attempts,
            "available_s": round(max(_speech_seconds(chosen, sr), _speech_seconds(combined, sr)), 3)}
