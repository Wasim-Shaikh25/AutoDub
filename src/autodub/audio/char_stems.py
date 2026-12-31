"""Per-character audio-source separation.

``src/autodub``'s diarization (``audio/diarize.py``) clusters speakers, but it never separates
*overlapping* audio into individual per-character stems: two characters talking over each other
stay mixed in the same vocal track. This module ports that missing capability from
``pipeline/layer_pipeline``'s per-character stem pipeline (``_shared/char_stems.py``), adapted to
this package's conventions.

Pipeline, per scene:

1. Speech-activity detection on the shared vocals track, short-window WavLM-SV embeddings,
   agglomerative clustering into single-speaker windows (:func:`speech_activity`,
   :func:`window_embeddings`, :func:`cluster_windows`).
2. Overlap-region detection (subtitle/dash-cue hints, embedding-label flips, multi-speaker
   windows inside one subtitle line) and SepFormer-based separation of each overlap region
   (:func:`separate_region`), with each separated stream re-assigned to a character by
   WavLM-SV similarity (+F0 continuity).
3. :func:`build_character_stems` assembles the above into one ``char_XX`` stem per character
   (full scene length, silence elsewhere) plus its segment list; :func:`prune_fragment_stems`
   folds speech-fragment stems (false extra "characters") into their nearest real character.
4. :func:`build_character_dub_stems` / :func:`stack_final_mix` are the dub-side mirror: each
   dubbed line is placed on its own character's stem at its exact timestamp, and the final mix
   is background + the sum of all per-character dub stems (DAW-style layering).

Per-stem *analysis* (ASR text, gender/age, emotion) is deliberately NOT ported here — that
overlaps with ``src/autodub``'s existing age/gender/emotion modules and is out of scope for
Phase A (voice identity & stems only); wiring separated stems into those existing analysis
stages is left for a later phase (see ``pipeline/layer_pipeline/UNIFICATION_PLAN.md`` Phase D).

GPU/CPU note: the SepFormer separation model (``speechbrain/sepformer-libri2mix``) and the
WavLM-SV embedding function passed in as ``embed_fn`` are both real neural models. This module
was verified here for import/structure/pure-numpy logic only; the separation and clustering
quality need a real GPU/CPU run with actual multi-character audio to confirm (consistent with
how prior ported items in this repo were verified before a GPU A/B pass).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

# Agglomerative average-linkage stop threshold (calibrated on layer_pipeline's party/dash shows;
# needs recalibration against this repo's own WavLM-SV embedding space before being trusted, same
# caveat as voice_identity.MATCH_COS_THRESHOLD below).
WINDOW_S = 0.60
HOP_S = 0.15
CLUSTER_COS = 0.72
SEP_DISTINCT_COS_MAX = 0.80
SEP_F0_DISTINCT_SEMITONES = 3.0
CHAR_MERGE_COS = 0.75
ASSIGN_MIN_COS = 0.45
OVERLAP_MIN_S = 0.20
MIN_STEM_SPEECH_S = 0.5
SEPFORMER_MODEL_ID = "speechbrain/sepformer-libri2mix"

EmbedFn = Callable[[np.ndarray, int], np.ndarray]


# --------------------------------------------------------------------------- small shared helpers
def _rms_db(x: np.ndarray) -> float:
    if x is None or len(x) == 0:
        return -120.0
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), 1e-9)))


def _slice_t(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    return x[i0:i1] if i1 > i0 else np.zeros(0, dtype=np.float32)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        return None
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


def _median_f0(x: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 600.0) -> float | None:
    try:
        import librosa
    except ImportError:
        return None
    if x is None or len(x) < int(0.08 * sr):
        return None
    y = x.astype(np.float32)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, voiced_flag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=160)
    voiced = f0[np.isfinite(f0)]
    if len(voiced) < 3:
        return None
    return float(np.median(voiced))


# --------------------------------------------------------------------------- 1. speech activity
def speech_activity(
    vocals: np.ndarray,
    sr: int,
    *,
    frame_s: float = 0.02,
    rel_db: float = 28.0,
    floor_db: float = -45.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(active_mask, frame_db, hop_samples)`` with small gaps/islands cleaned up."""
    hop = int(frame_s * sr)
    n = len(vocals) // hop
    if n == 0:
        return np.zeros(0, bool), np.zeros(0, dtype=np.float32), hop
    db = np.array([_rms_db(vocals[i * hop : (i + 1) * hop]) for i in range(n)])
    ref = np.percentile(db[db > floor_db], 95) if np.any(db > floor_db) else -20.0
    active = db > max(floor_db, ref - rel_db)

    a = active.copy()
    i = 0
    while i < n:  # close gaps < 120 ms
        if not a[i]:
            j = i
            while j < n and not a[j]:
                j += 1
            if i > 0 and j < n and (j - i) * frame_s < 0.12:
                a[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < n:  # drop islands < 80 ms
        if a[i]:
            j = i
            while j < n and a[j]:
                j += 1
            if (j - i) * frame_s < 0.08:
                a[i:j] = False
            i = j
        else:
            i += 1
    return a, db, hop


def active_segments(active: np.ndarray, hop: int, sr: int) -> list[tuple[float, float]]:
    segs: list[tuple[float, float]] = []
    i, n = 0, len(active)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            segs.append((i * hop / sr, j * hop / sr))
            i = j
        else:
            i += 1
    return segs


# --------------------------------------------------------------------------- 2. separation
_SEPARATOR_CACHE: dict[str, object] = {}


def load_sepformer(model_id: str = SEPFORMER_MODEL_ID):
    """Lazily load (and cache) a SepFormer separator. Requires ``speechbrain``/``torch``."""
    if model_id in _SEPARATOR_CACHE:
        return _SEPARATOR_CACHE[model_id]
    import os

    from speechbrain.inference.separation import SepformerSeparation

    cache_root = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
    separator = SepformerSeparation.from_hparams(
        source=model_id,
        savedir=str(Path(cache_root) / model_id.split("/")[-1]),
        run_opts={"device": "cpu"},
    )
    _SEPARATOR_CACHE[model_id] = separator
    return separator


def _cache_lookup(cache: dict | None, sr: int, a: float, b: float) -> list[np.ndarray] | None:
    """Reuse a separation result some earlier caller already computed for a region that fully
    contains ``[a, b]`` instead of re-running SepFormer. Never raises: a miss just means "compute it"."""
    if not cache:
        return None
    for (cached_a, cached_b), streams in cache.items():
        if cached_a <= a + 1e-6 and b <= cached_b + 1e-6:
            i0 = int(round((a - cached_a) * sr))
            i1 = int(round((b - cached_a) * sr))
            sliced = [s[i0:i1] for s in streams]
            if sliced and all(len(s) > 0 for s in sliced):
                return sliced
    return None


def separate_region(
    vocals: np.ndarray,
    sr: int,
    a: float,
    b: float,
    model_id: str = SEPFORMER_MODEL_ID,
    *,
    model=None,
    cache: dict | None = None,
) -> list[np.ndarray] | None:
    """Separate ``vocals[a:b]`` into per-stream estimates with SepFormer.

    ``model``, when given, is an already-loaded separator to reuse instead of loading a second
    copy. ``cache``, when given, is a shared ``{(start, end): streams}`` dict: a hit avoids
    re-running SepFormer for a region already separated elsewhere in the pipeline.
    """
    import librosa
    import torch

    seg = _slice_t(vocals, sr, a, b)
    if len(seg) < int(0.3 * sr):
        return None
    cached = _cache_lookup(cache, sr, a, b)
    if cached is not None:
        return cached
    separator = model if model is not None else load_sepformer(model_id)
    seg_8k = librosa.resample(seg.astype(np.float32), orig_sr=sr, target_sr=8000)
    with torch.no_grad():
        est = separator.separate_batch(torch.from_numpy(seg_8k).unsqueeze(0))
    streams = [librosa.resample(est[0, :, k].cpu().numpy(), orig_sr=8000, target_sr=sr) for k in range(est.shape[-1])]

    # Scale separated streams (least squares) so their sum matches the mixture, keeping relative levels.
    length = min([len(seg)] + [len(s) for s in streams])
    stacked = np.stack([s[:length] for s in streams], axis=1).astype(np.float64)
    try:
        gains, *_ = np.linalg.lstsq(stacked, seg[:length].astype(np.float64), rcond=None)
    except np.linalg.LinAlgError:
        gains = np.ones(len(streams))
    result = [(s[:length] * float(g)).astype(np.float32) for s, g in zip(streams, gains)]
    if cache is not None:
        cache[(round(a, 3), round(b, 3))] = result
    return result


# --------------------------------------------------------------------------- 3. windowed clustering
def window_embeddings(
    vocals: np.ndarray,
    sr: int,
    active: np.ndarray,
    hop: int,
    embed_fn: EmbedFn,
) -> list[dict]:
    windows = []
    duration = len(vocals) / sr
    t = 0.0
    frame_s = hop / sr
    while t + WINDOW_S <= duration + 1e-6:
        i0, i1 = int(t / frame_s), int((t + WINDOW_S) / frame_s)
        active_frac = float(np.mean(active[i0:i1])) if i1 > i0 else 0.0
        if active_frac >= 0.6:
            clip = _slice_t(vocals, sr, t, t + WINDOW_S)
            windows.append(
                {
                    "start": round(t, 3),
                    "end": round(t + WINDOW_S, 3),
                    "emb": embed_fn(clip, sr),
                    "f0": _median_f0(clip, sr),
                }
            )
        t += HOP_S
    return windows


def cluster_windows(windows: list[dict], cos_threshold: float = CLUSTER_COS) -> tuple[np.ndarray, int]:
    """Agglomerative average-linkage clustering of window embeddings into single-speaker clusters."""
    clusters = [[i] for i in range(len(windows))]

    def centroid(members: list[int]) -> np.ndarray:
        v = np.mean([windows[i]["emb"] for i in members], axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    while len(clusters) > 1:
        best_score, best_pair = -1.0, None
        centroids = [centroid(c) for c in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                score = float(np.dot(centroids[i], centroids[j]))
                if score > best_score:
                    best_score, best_pair = score, (i, j)
        if best_score < cos_threshold:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    big = [c for c in clusters if len(c) >= 3]
    small = [c for c in clusters if len(c) < 3]
    labels = np.full(len(windows), -1, int)
    ordered = sorted(big, key=lambda c: min(windows[i]["start"] for i in c))
    for cid, members in enumerate(ordered):
        for i in members:
            labels[i] = cid
    if ordered:
        centroids = []
        for members in ordered:
            v = np.mean([windows[i]["emb"] for i in members], axis=0)
            centroids.append(v / (np.linalg.norm(v) + 1e-9))
        for members in small:  # tiny clusters get folded into their nearest real cluster
            for i in members:
                v = windows[i]["emb"]
                labels[i] = int(np.argmax([float(np.dot(v, c)) for c in centroids]))
    return labels, len(ordered)


def merge_short_turns(turns: list[dict], min_s: float = 0.25) -> list[dict]:
    out: list[dict] = []
    for turn in turns:
        if out and turn["char"] == out[-1]["char"] and turn["start"] - out[-1]["end"] < 0.2:
            out[-1]["end"] = turn["end"]
        else:
            out.append(dict(turn))
    return out


# --------------------------------------------------------------------------- 4. assembly
def build_character_stems(
    vocals: np.ndarray,
    sr: int,
    embed_fn: EmbedFn,
    *,
    overlap_hints: list[tuple[float, float]] | None = None,
    line_spans: list[tuple[float, float]] | None = None,
    sep_model: str = SEPFORMER_MODEL_ID,
    sep_model_instance=None,
    sep_cache: dict | None = None,
    log: Callable[[str], None] = logger.info,
) -> dict:
    """Build one stem per character from a scene's shared vocals track.

    Returns ``{"stems": {char: ndarray}, "segments": {char: [...]}, "overlaps": [...], ...}``.
    """
    active, _db, hop = speech_activity(vocals, sr)
    windows = window_embeddings(vocals, sr, active, hop, embed_fn)
    labels, n_speakers = cluster_windows(windows)
    log(f"char_stems: {len(windows)} active windows, {n_speakers} single-speaker clusters")

    # Overlap regions. Subtitle/dash-cue hints are the most reliable and keep their own bounds;
    # a speaker change inside one subtitle line is only a separation region when no hint covers it.
    overlaps: list[list] = []
    for a, b in overlap_hints or []:
        overlaps.append([float(a), float(b), "subtitle_overlap"])
    for k in range(1, len(windows) - 1):
        if (
            labels[k] >= 0
            and labels[k - 1] >= 0
            and labels[k + 1] >= 0
            and labels[k] != labels[k - 1]
            and labels[k - 1] == labels[k + 1]
            and any(_overlap(windows[k]["start"], windows[k]["end"], a, b) > 0 for a, b in (overlap_hints or []))
        ):
            overlaps.append([windows[k]["start"], windows[k]["end"], "embedding_flip"])
    for a, b in line_spans or []:
        inside = [int(lb) for w, lb in zip(windows, labels) if w["start"] >= a - 0.05 and w["end"] <= b + 0.05 and lb >= 0]
        if len(set(inside)) >= 2:
            overlaps.append([float(a), float(b), "speaker_change_in_line"])

    hints_only = [o for o in overlaps if o[2] == "subtitle_overlap"]
    kept = list(hints_only)
    for o in overlaps:
        if o[2] == "subtitle_overlap":
            continue
        if any(_overlap(o[0], o[1], h[0], h[1]) > 0.3 * (h[1] - h[0]) for h in hints_only):
            continue
        if any(_overlap(o[0], o[1], k[0], k[1]) > 0.5 * min(o[1] - o[0], k[1] - k[0]) for k in kept):
            continue
        kept.append(o)
    overlaps = sorted(kept)
    segs_act = active_segments(active, hop, sr)
    overlaps = [[max(0.0, a - 0.1), b + 0.1, why] for a, b, why in overlaps]

    def in_overlap(t0: float, t1: float) -> bool:
        return any(_overlap(t0, t1, a, b) > 0.5 * (t1 - t0) for a, b, _ in overlaps)

    frame_votes: dict[int, list[int]] = {}
    for w, lb in zip(windows, labels):
        if lb < 0 or in_overlap(w["start"], w["end"]):
            continue
        k0, k1 = int(round(w["start"] / HOP_S)), int(round(w["end"] / HOP_S))
        for k in range(k0, k1):
            frame_votes.setdefault(k, []).append(int(lb))
    turns = []
    for k in sorted(frame_votes):
        v = max(set(frame_votes[k]), key=frame_votes[k].count)
        t0, t1 = k * HOP_S, (k + 1) * HOP_S
        if turns and turns[-1]["char"] == v and t0 - turns[-1]["end"] <= HOP_S + 1e-6:
            turns[-1]["end"] = t1
        else:
            turns.append({"char": v, "start": t0, "end": t1})

    clean_turns = []
    for t in turns:
        for s0, s1 in segs_act:
            a, b = max(t["start"], s0), min(t["end"], s1)
            if b - a >= 0.08:
                clean_turns.append({"char": t["char"], "start": round(a, 3), "end": round(b, 3), "source": "single"})
    clean_turns = merge_short_turns(sorted(clean_turns, key=lambda x: x["start"]))

    chars: dict[int, list[np.ndarray]] = {}
    for t in clean_turns:
        chars.setdefault(t["char"], []).append(_slice_t(vocals, sr, t["start"], t["end"]))
    fingerprints: dict[int, np.ndarray] = {}
    for c, parts in chars.items():
        cat = np.concatenate(parts)
        if len(cat) >= int(0.3 * sr):
            fingerprints[c] = embed_fn(cat, sr)
    for w, lb in zip(windows, labels):
        if lb >= 0 and lb not in fingerprints:
            fingerprints[lb] = w["emb"]

    stems = {c: np.zeros_like(vocals) for c in fingerprints}
    segments: dict[int, list[dict]] = {c: [] for c in fingerprints}
    for t in clean_turns:
        if t["char"] in stems:
            i0, i1 = int(t["start"] * sr), int(t["end"] * sr)
            stems[t["char"]][i0:i1] = vocals[i0:i1]
            segments[t["char"]].append(t)

    overlap_log = _separate_overlaps(
        vocals, sr, overlaps, fingerprints, stems, segments, embed_fn,
        sep_model=sep_model, sep_model_instance=sep_model_instance, sep_cache=sep_cache,
    )

    for c in list(stems):  # drop empty stems
        if not segments[c] or _rms_db(stems[c]) < -60:
            stems.pop(c)
            segments.pop(c)
            fingerprints.pop(c, None)

    merge_log = _merge_similar_characters(stems, segments, fingerprints, overlap_log, embed_fn, sr)

    fingerprints = {
        c: embed_fn(
            np.concatenate([_slice_t(stems[c], sr, sg["start"], sg["end"]) for sg in segments[c]]), sr
        )
        for c in stems
    }

    names = {c: f"char_{i + 1:02d}" for i, c in enumerate(sorted(stems))}
    return {
        "stems": {names[c]: stems[c] for c in stems},
        "segments": {names[c]: sorted(segments[c], key=lambda s: s["start"]) for c in segments},
        "fingerprints": {names[c]: fingerprints[c] for c in fingerprints},
        "overlaps": overlap_log,
        "n_window_clusters": n_speakers,
        "activity_segments": segs_act,
        "merges": merge_log,
    }


def _separate_overlaps(
    vocals: np.ndarray,
    sr: int,
    overlaps: list[list],
    fingerprints: dict[int, np.ndarray],
    stems: dict[int, np.ndarray],
    segments: dict[int, list[dict]],
    embed_fn: EmbedFn,
    *,
    sep_model: str,
    sep_model_instance,
    sep_cache: dict | None,
) -> list[dict]:
    overlap_log: list[dict] = []
    next_char = max(fingerprints) + 1 if fingerprints else 0
    for a, b, why in overlaps:
        if b - a < OVERLAP_MIN_S:
            continue
        streams = separate_region(vocals, sr, a, b, sep_model, model=sep_model_instance, cache=sep_cache)
        if not streams:
            continue
        i0 = int(a * sr)
        info: dict = {"start": round(a, 3), "end": round(b, 3), "why": why, "streams": []}
        mix = _slice_t(vocals, sr, a, b)
        written: list[tuple[int, np.ndarray, int]] = []
        for si, st in enumerate(streams):
            length = min(len(st), len(mix))
            st = st[:length]
            rel_db = _rms_db(st) - _rms_db(mix[:length])
            e = embed_fn(st, sr) if length >= int(0.3 * sr) else None
            sims = {c: _cosine(e, f) for c, f in fingerprints.items()} if e is not None else {}
            sims = {c: v for c, v in sims.items() if v is not None}
            best_c = max(sims, key=sims.get) if sims else None
            stream_info = {
                "stream": si,
                "rel_db": round(rel_db, 1),
                "sims": {int(c): round(v, 3) for c, v in sims.items()},
                "f0": _median_f0(st, sr),
            }
            if rel_db < -15.0:
                stream_info["assigned"] = None
                stream_info["note"] = "near-silent stream (no second speaker)"
                info["streams"].append(stream_info)
                continue
            if best_c is None or sims[best_c] < ASSIGN_MIN_COS:
                best_c = next_char
                next_char += 1
                fingerprints[best_c] = e
                stems[best_c] = np.zeros_like(vocals)
                segments[best_c] = []
                stream_info["note"] = "new character"
            stream_info["assigned"] = int(best_c)
            stems[best_c][i0 : i0 + length] += st
            written.append((best_c, st, length))
            segments[best_c].append(
                {"char": int(best_c), "start": round(a, 3), "end": round(a + length / sr, 3),
                 "source": "separated", "overlap_with": why}
            )
            info["streams"].append(stream_info)

        assigned = [s["assigned"] for s in info["streams"] if s.get("assigned") is not None]
        weak = None
        if len(assigned) < 2:
            weak = "one stream carries no speech (single speaker in region)"
        elif len(streams) == 2:
            cs = _cosine(embed_fn(streams[0], sr), embed_fn(streams[1], sr))
            info["stream_cos"] = None if cs is None else round(cs, 3)
            f0s = [_median_f0(s, sr) for s in streams]
            f0_semitones = abs(12 * np.log2(f0s[0] / f0s[1])) if all(f0s) else 0.0
            info["stream_f0_semitones"] = round(float(f0_semitones), 2)
            distinct_pitch = f0_semitones >= SEP_F0_DISTINCT_SEMITONES
            if assigned[0] == assigned[1]:
                weak = "both streams assigned to the same character"
                if distinct_pitch and len(written) == 2:
                    weak = None
                    info["separation_note"] = (
                        f"same-character assignment overridden: stream F0 differ by {f0_semitones:.1f} st"
                    )
            elif cs is not None and cs > SEP_DISTINCT_COS_MAX and not distinct_pitch:
                weak = f"streams not distinct (cos={cs:.2f})"

        if weak:
            info["separation"] = "rejected: " + weak
            length = len(mix)
            for c, st, L in written:
                stems[c][i0 : i0 + L] -= st[:L]
                for seg in list(segments[c]):
                    if seg.get("source") == "separated" and abs(seg["start"] - round(a, 3)) < 1e-3:
                        segments[c].remove(seg)
            near = []
            for c, segs in segments.items():
                for sg in segs:
                    if sg.get("source") == "single":
                        dist = 0.0 if _overlap(sg["start"], sg["end"], a - 1.0, b + 1.0) > 0 else min(
                            abs(sg["start"] - b), abs(a - sg["end"])
                        )
                        near.append((dist, c))
            candidates = {c for d, c in near if d <= (min(near)[0] + 1e-6)} if near else set(fingerprints)
            e_mix = embed_fn(mix, sr)
            dominant = max(candidates, key=lambda c: _cosine(e_mix, fingerprints.get(c)) or -1)
            stems[dominant][i0 : i0 + length] += mix
            segments[dominant].append(
                {"char": int(dominant), "start": round(a, 3), "end": round(a + length / sr, 3),
                 "source": "overlap_unseparated", "overlap_with": why}
            )
        else:
            info["separation"] = "accepted"
        overlap_log.append(info)
    return overlap_log


def _merge_similar_characters(
    stems: dict[int, np.ndarray],
    segments: dict[int, list[dict]],
    fingerprints: dict[int, np.ndarray],
    overlap_log: list[dict],
    embed_fn: EmbedFn,
    sr: int,
) -> list[dict]:
    """Merge characters whose concatenated-stem fingerprints agree (short-window clusters over-split)."""
    merge_log: list[dict] = []
    changed = True
    while changed and len(stems) > 1:
        changed = False
        fp = {}
        for c in stems:
            parts = [_slice_t(stems[c], sr, sg["start"], sg["end"]) for sg in segments[c]]
            cat = np.concatenate(parts) if parts else stems[c]
            fp[c] = embed_fn(cat, sr) if len(cat) >= int(0.3 * sr) else fingerprints.get(c)
        best_cos, best_pair = 0.0, None
        keys = sorted(stems)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                v = _cosine(fp[keys[i]], fp[keys[j]]) or 0.0
                if v > best_cos:
                    best_cos, best_pair = v, (keys[i], keys[j])
        if best_pair and best_cos >= CHAR_MERGE_COS:
            a, b = best_pair
            conflict = False
            for o in overlap_log:
                if o.get("separation") == "accepted":
                    assigned = {s.get("assigned") for s in o["streams"] if s.get("assigned") is not None}
                    if a in assigned and b in assigned:
                        conflict = True
            if conflict:
                merge_log.append({"pair": [int(a), int(b)], "cos": round(best_cos, 3), "skipped": "separated co-speakers"})
                break
            stems[a] = stems[a] + stems[b]
            segments[a] = segments[a] + segments[b]
            stems.pop(b)
            segments.pop(b)
            fingerprints.pop(b, None)
            for o in overlap_log:
                for s in o["streams"]:
                    if s.get("assigned") == b:
                        s["assigned"] = int(a)
            merge_log.append({"pair": [int(a), int(b)], "cos": round(best_cos, 3), "merged": True})
            changed = True
    return merge_log


def prune_fragment_stems(
    result: dict,
    sr: int,
    *,
    embed_fn: EmbedFn | None = None,
    min_s: float = MIN_STEM_SPEECH_S,
    log: Callable[[str], None] = logger.info,
) -> dict:
    """Fold stems holding < ``min_s`` of speech (fragments) into the nearest real character in
    time, when that character's fingerprint agrees (cos >= 0.60), or drop them."""
    stems, segments = result["stems"], result["segments"]
    fingerprints = result.get("fingerprints") or {}

    def speech(ch: str) -> float:
        return sum(sg["end"] - sg["start"] for sg in segments[ch])

    frag_log = []
    fragments = [ch for ch in stems if speech(ch) < min_s]
    keep = [ch for ch in stems if speech(ch) >= min_s]
    for f in fragments:
        f_segs = segments[f]
        if not keep:
            frag_log.append({"stem": f, "speech_s": round(speech(f), 3), "action": "kept (no other stem)"})
            continue

        def dist(ch: str) -> float:
            return min(
                min(
                    abs(a["start"] - b["end"]),
                    abs(b["start"] - a["end"]),
                    0.0 if _overlap(a["start"], a["end"], b["start"], b["end"]) > 0 else 9e9,
                )
                for a in f_segs
                for b in segments[ch]
            )

        nearest = min(keep, key=dist)
        cos = None
        if embed_fn is not None and speech(f) >= 0.3 and f in fingerprints and nearest in fingerprints:
            cos = _cosine(fingerprints[f], fingerprints[nearest])
        action = "dropped" if (cos is not None and cos < 0.60) else f"merged_into_{nearest}"
        if action != "dropped":
            stems[nearest] = stems[nearest] + stems[f]
            for sg in f_segs:
                sg = dict(sg)
                sg["merged_from_fragment"] = f
                segments[nearest].append(sg)
            segments[nearest].sort(key=lambda x: x["start"])
        stems.pop(f)
        segments.pop(f)
        fingerprints.pop(f, None)
        frag_log.append(
            {
                "stem": f,
                "speech_s": round(sum(sg["end"] - sg["start"] for sg in f_segs), 3),
                "nearest": nearest,
                "gap_s": round(dist(nearest), 3),
                "cos": None if cos is None else round(cos, 3),
                "action": action,
            }
        )
        log(f"char_stems: fragment {f}: {action}")

    names = {c: f"char_{i + 1:02d}" for i, c in enumerate(sorted(stems))}
    result["stems"] = {names[c]: stems[c] for c in stems}
    result["segments"] = {names[c]: segments[c] for c in segments}
    if fingerprints:
        result["fingerprints"] = {names[c]: fingerprints[c] for c in fingerprints if c in stems}
    result["fragment_log"] = frag_log
    result["rename_after_prune"] = names
    return result


# --------------------------------------------------------------------------- dub-side stacking
def build_character_dub_stems(dub_lines: list[dict], sr: int, n_samples: int) -> dict[str, np.ndarray]:
    """``dub_lines``: dicts with ``character``, ``placed_start``, ``wav`` (mono ndarray), optional
    ``gain_db``. Each line is placed on its own character's dub stem at its exact timestamp."""
    stems: dict[str, np.ndarray] = {}
    for line in dub_lines:
        ch = line["character"]
        if ch not in stems:
            stems[ch] = np.zeros(n_samples, dtype=np.float32)
        w = np.asarray(line["wav"], dtype=np.float32)
        if line.get("gain_db") is not None:
            w = w * (10 ** (float(line["gain_db"]) / 20.0))
        i0 = max(0, int(round(float(line["placed_start"]) * sr)))
        i1 = min(n_samples, i0 + len(w))
        if i1 > i0:
            stems[ch][i0:i1] += w[: i1 - i0]
    return stems


def stack_final_mix(background: np.ndarray, char_dub_stems: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """background (n[, 2]) + sum of per-character dub stems. Returns (dub_foreground, final_mix)."""
    n = background.shape[0]
    foreground = np.zeros(n, dtype=np.float32)
    for ch in sorted(char_dub_stems):
        s = char_dub_stems[ch]
        foreground[: min(n, len(s))] += s[:n]
    if background.ndim == 2:
        mix = background + foreground[:, None]
    else:
        mix = background + foreground
    return foreground, mix


def save_stems(result: dict, sr: int, out_dir: Path, prefix: str) -> dict[str, str]:
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_path in list(out_dir.glob(f"{prefix}_char_*.wav")):
        if old_path.stem[len(prefix) + 1 :] not in result["stems"]:
            old_path.unlink()
    paths = {}
    for ch, stem in result["stems"].items():
        p = out_dir / f"{prefix}_{ch}.wav"
        sf.write(str(p), stem, sr, subtype="PCM_16")
        paths[ch] = str(p)
    (out_dir / f"{prefix}_segments.json").write_text(
        json.dumps(
            {"segments": result["segments"], "overlaps": result["overlaps"]},
            indent=1,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    )
    return paths
