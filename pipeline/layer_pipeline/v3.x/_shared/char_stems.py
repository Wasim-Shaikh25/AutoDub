#!/usr/bin/env python3
"""AutoDub v3.5.3-dev per-character stem pipeline (Wasim's architecture directive).

"Every single character's speech should be extracted, then analysed individually, kept as it is,
 and at the end stacked all on top of one another, like we stack on the background sounds."

Steps
 1. vocals (after Demucs) -> one stem per character:
      speech activity -> short-window WavLM-SV embeddings -> agglomerative clustering (single speakers)
      -> overlap regions (subtitle/dash overlap, or a window unlike both neighbours)
      -> SepFormer (libri2mix, CPU) separation of each overlap region
      -> each separated stream assigned to a character by WavLM-SV similarity (+ F0 continuity)
      -> char_XX.wav (full scene length, silence elsewhere) + per-character segment list.
 2. All analysis on the character stem only: ASR text, gender, age, F0, LUFS, emotion
      (SenseVoice + WavLM dims), exact onset/offset.
 3. Dub per character (needs TTS/GPU): each line from that character's own analysis + voice lock,
      placed at that character's timestamps, level matched to that character's own source stem.
 4. Final mix = background stem + sum of per-character dub stems (DAW-style layering).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import multi_character_fixes as fx

WIN_S = 0.60
HOP_S = 0.15
CLUSTER_COS = 0.72          # agglomerative average-linkage stop threshold (calibrated on party/dash)
SEP_DISTINCT_COS_MAX = 0.80
SEP_F0_DISTINCT_ST = 3.0   # separated streams this far apart in pitch are two speakers  # two separated streams more similar than this = separation failed
CHAR_MERGE_COS = 0.75
ASSIGN_MIN_COS = 0.45       # separated stream -> existing character minimum similarity
OVERLAP_MIN_S = 0.20
SEP_MODEL = "speechbrain/sepformer-libri2mix"


# ------------------------------------------------------------------ activity
def speech_activity(voc: np.ndarray, sr: int, frame_s: float = 0.02, rel_db: float = 28.0, floor_db: float = -45.0):
    hop = int(frame_s * sr)
    n = len(voc) // hop
    db = np.array([fx.rms_db(voc[i * hop:(i + 1) * hop]) for i in range(n)])
    if n == 0:
        return np.zeros(0, bool), db, hop
    ref = np.percentile(db[db > floor_db], 95) if np.any(db > floor_db) else -20.0
    act = (db > max(floor_db, ref - rel_db))
    # close gaps < 120 ms, drop islands < 80 ms
    a = act.copy()
    i = 0
    while i < n:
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
    while i < n:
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


def active_segments(act: np.ndarray, hop: int, sr: int):
    segs, i, n = [], 0, len(act)
    while i < n:
        if act[i]:
            j = i
            while j < n and act[j]:
                j += 1
            segs.append((i * hop / sr, j * hop / sr))
            i = j
        else:
            i += 1
    return segs


# ------------------------------------------------------------------ separation
_SEP = {}


def load_sep(model_id: str = SEP_MODEL):
    if model_id in _SEP:
        return _SEP[model_id]
    from speechbrain.inference.separation import SepformerSeparation
    import os
    cache = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
    _SEP[model_id] = SepformerSeparation.from_hparams(
        source=model_id, savedir=str(Path(cache) / model_id.split("/")[-1]), run_opts={"device": "cpu"})
    return _SEP[model_id]


def _cache_lookup(cache: dict | None, sr: int, a: float, b: float):
    """Item 83 (duplicate SepFormer separation): reuse a separation result some earlier caller
    (e.g. overlap_speaker_split, which usually runs first in the main pipeline) already computed
    for a region that fully contains [a, b], instead of re-running SepFormer independently here.
    Never raises -- a miss just means "go compute it"."""
    if not cache:
        return None
    for (ca, cb), streams in cache.items():
        if ca <= a + 1e-6 and b <= cb + 1e-6:
            i0 = int(round((a - ca) * sr))
            i1 = int(round((b - ca) * sr))
            sliced = [s[i0:i1] for s in streams]
            if sliced and all(len(s) > 0 for s in sliced):
                return sliced
    return None


def separate_region(voc: np.ndarray, sr: int, a: float, b: float, model_id: str = SEP_MODEL,
                     model=None, cache: dict | None = None):
    """`model`, when given, is an already-loaded SepFormer separator (e.g. the one
    overlap_speaker_split.load_sepformer() built) to reuse instead of loading a second copy here.
    `cache`, when given, is the same shared ``{(start, end): streams}`` dict overlap_speaker_split
    uses (item 83): a hit avoids re-running SepFormer for a region already separated elsewhere."""
    import torch, librosa
    seg = fx.slice_t(voc, sr, a, b)
    if len(seg) < int(0.3 * sr):
        return None
    cached = _cache_lookup(cache, sr, a, b)
    if cached is not None:
        return cached
    m = model if model is not None else load_sep(model_id)
    x8 = librosa.resample(seg.astype(np.float32), orig_sr=sr, target_sr=8000)
    with torch.no_grad():
        est = m.separate_batch(torch.from_numpy(x8).unsqueeze(0))
    outs = [librosa.resample(est[0, :, k].cpu().numpy(), orig_sr=8000, target_sr=sr) for k in range(est.shape[-1])]
    # scale separated streams so that their sum matches the mixture (least squares), keeping relative levels
    L = min([len(seg)] + [len(o) for o in outs])
    S = np.stack([o[:L] for o in outs], axis=1).astype(np.float64)
    try:
        g, *_ = np.linalg.lstsq(S, seg[:L].astype(np.float64), rcond=None)
    except Exception:
        g = np.ones(len(outs))
    result = [(o[:L] * float(gk)).astype(np.float32) for o, gk in zip(outs, g)]
    if cache is not None:
        cache[(round(a, 3), round(b, 3))] = result
    return result


# ------------------------------------------------------------------ diarization
def window_embeddings(voc, sr, act, hop, embed_fn):
    wins = []
    dur = len(voc) / sr
    t = 0.0
    frame_s = hop / sr
    while t + WIN_S <= dur + 1e-6:
        i0, i1 = int(t / frame_s), int((t + WIN_S) / frame_s)
        frac = float(np.mean(act[i0:i1])) if i1 > i0 else 0.0
        if frac >= 0.6:
            w = fx.slice_t(voc, sr, t, t + WIN_S)
            wins.append({"start": round(t, 3), "end": round(t + WIN_S, 3), "emb": embed_fn(w, sr),
                         "f0": fx.median_f0(w, sr)})
        t += HOP_S
    return wins


def cluster_windows(wins, cos_thr=CLUSTER_COS):
    clusters = [[i] for i in range(len(wins))]
    def cen(c):
        v = np.mean([wins[i]["emb"] for i in c], axis=0)
        return v / (np.linalg.norm(v) + 1e-9)
    while len(clusters) > 1:
        best, bp = -1.0, None
        cents = [cen(c) for c in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = float(np.dot(cents[i], cents[j]))
                if s > best:
                    best, bp = s, (i, j)
        if best < cos_thr:
            break
        i, j = bp
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)
    # drop tiny clusters (< 3 windows) -> mark unknown
    big = [c for c in clusters if len(c) >= 3]
    small = [c for c in clusters if len(c) < 3]
    labels = np.full(len(wins), -1, int)
    order = sorted(big, key=lambda c: min(wins[i]["start"] for i in c))
    for cid, c in enumerate(order):
        for i in c:
            labels[i] = cid
    if order:
        cents = []
        for c in order:
            v = np.mean([wins[i]["emb"] for i in c], axis=0)
            cents.append(v / (np.linalg.norm(v) + 1e-9))
        for c in small:
            for i in c:
                v = wins[i]["emb"]
                labels[i] = int(np.argmax([float(np.dot(v, cc)) for cc in cents]))
    return labels, len(order)


def merge_short_turns(turns, min_s=0.25):
    out = []
    for t in turns:
        if out and t["char"] == out[-1]["char"] and t["start"] - out[-1]["end"] < 0.2:
            out[-1]["end"] = t["end"]
        else:
            out.append(dict(t))
    return out


def build_character_stems(
    voc: np.ndarray, sr: int, embed_fn, gender_fn, overlap_hints: list[tuple[float, float]] | None = None,
    line_spans: list[tuple[float, float]] | None = None,
    dataset_fingerprints: dict | None = None, sep_model: str = SEP_MODEL, log=print,
    sep_model_instance=None, sep_cache: dict | None = None,
) -> dict:
    """Return dict with stems {char: np.ndarray}, segments {char: [...]}, speakers, overlaps."""
    act, db, hop = speech_activity(voc, sr)
    wins = window_embeddings(voc, sr, act, hop, embed_fn)
    labels, n_spk = cluster_windows(wins)
    log(f"[STEMS] {len(wins)} active windows, {n_spk} single-speaker clusters")

    # Overlap regions. Priority: subtitle overlap hints (dash cues) are the most reliable and are used
    # with their own bounds. A speaker change inside one subtitle line is only a separation region when
    # no hint covers it. Regions are NOT merged: merging a hint with its whole line (dash 7.62-11.61)
    # made libri2mix return 363/329 Hz streams instead of the 514/328 Hz split seen on the hint itself.
    overlaps = []
    for a, b in overlap_hints or []:
        overlaps.append([float(a), float(b), "subtitle_overlap"])
    for k in range(1, len(wins) - 1):
        if labels[k] >= 0 and labels[k - 1] >= 0 and labels[k + 1] >= 0 and labels[k] != labels[k - 1] and labels[k - 1] == labels[k + 1]:
            if any(fx._overlap(wins[k]["start"], wins[k]["end"], a, b) > 0 for a, b in (overlap_hints or [])):
                overlaps.append([wins[k]["start"], wins[k]["end"], "embedding_flip"])
    for a, b in (line_spans or []):
        inside = [int(lb) for w, lb in zip(wins, labels) if w["start"] >= a - 0.05 and w["end"] <= b + 0.05 and lb >= 0]
        if len(set(inside)) >= 2:
            overlaps.append([float(a), float(b), "speaker_change_in_line"])
    hints_ = [o for o in overlaps if o[2] == "subtitle_overlap"]
    kept = list(hints_)
    for o in overlaps:
        if o[2] == "subtitle_overlap":
            continue
        if any(fx._overlap(o[0], o[1], h[0], h[1]) > 0.3 * (h[1] - h[0]) for h in hints_):
            continue  # covered by a tighter subtitle hint
        if any(fx._overlap(o[0], o[1], k_[0], k_[1]) > 0.5 * min(o[1] - o[0], k_[1] - k_[0]) for k_ in kept):
            continue
        kept.append(o)
    overlaps = sorted(kept)
    # small pad only (bounded by the active region), never extend to the whole active segment
    segs_act = active_segments(act, hop, sr)
    overlaps = [[max(0.0, a - 0.1), b + 0.1, why] for a, b, why in overlaps]

    def in_overlap(t0, t1):
        return any(fx._overlap(t0, t1, a, b) > 0.5 * (t1 - t0) for a, b, _ in overlaps)

    # single-speaker turns from windows outside overlaps
    frame_votes = {}
    for w, lb in zip(wins, labels):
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
    # restrict turns to active audio
    clean_turns = []
    for t in turns:
        for s0, s1 in segs_act:
            a, b = max(t["start"], s0), min(t["end"], s1)
            if b - a >= 0.08:
                clean_turns.append({"char": t["char"], "start": round(a, 3), "end": round(b, 3), "source": "single"})
    clean_turns = merge_short_turns(sorted(clean_turns, key=lambda x: x["start"]))

    # character fingerprints from single-speaker turns
    chars = {}
    for t in clean_turns:
        chars.setdefault(t["char"], []).append(fx.slice_t(voc, sr, t["start"], t["end"]))
    fingerprints = {}
    for c, parts in chars.items():
        cat = np.concatenate(parts)
        if len(cat) >= int(0.3 * sr):
            fingerprints[c] = embed_fn(cat, sr)
    for w, lb in zip(wins, labels):
        if lb >= 0 and lb not in fingerprints:
            fingerprints[lb] = w["emb"]

    # separate overlaps and assign streams
    stems = {c: np.zeros_like(voc) for c in fingerprints}
    segments = {c: [] for c in fingerprints}
    for t in clean_turns:
        if t["char"] in stems:
            i0, i1 = int(t["start"] * sr), int(t["end"] * sr)
            stems[t["char"]][i0:i1] = voc[i0:i1]
            segments[t["char"]].append(t)
    overlap_log = []
    next_char = max(fingerprints) + 1 if fingerprints else 0
    for a, b, why in overlaps:
        if b - a < OVERLAP_MIN_S:
            continue
        streams = separate_region(voc, sr, a, b, sep_model, model=sep_model_instance, cache=sep_cache)
        if not streams:
            continue
        i0 = int(a * sr)
        info = {"start": round(a, 3), "end": round(b, 3), "why": why, "streams": []}
        # activity mask inside the region, from the mixture
        mix = fx.slice_t(voc, sr, a, b)
        written = []
        for si, st in enumerate(streams):
            L = min(len(st), len(mix))
            st = st[:L]
            # a stream that carries almost no energy is a separation artefact (single speaker)
            rel = fx.rms_db(st) - fx.rms_db(mix[:L])
            e = embed_fn(st, sr) if L >= int(0.3 * sr) else None
            sims = {c: fx.cosine(e, f) for c, f in fingerprints.items()} if e is not None else {}
            best_c = max(sims, key=lambda c: sims[c]) if sims else None
            sinfo = {"stream": si, "rel_db": round(rel, 1), "sims": {int(c): round(v, 3) for c, v in sims.items()},
                     "f0": fx.median_f0(st, sr)}
            if rel < -15.0:
                sinfo["assigned"] = None
                sinfo["note"] = "near-silent stream (no second speaker)"
                info["streams"].append(sinfo)
                continue
            if best_c is None or sims[best_c] < ASSIGN_MIN_COS:
                best_c = next_char
                next_char += 1
                fingerprints[best_c] = e
                stems[best_c] = np.zeros_like(voc)
                segments[best_c] = []
                sinfo["note"] = "new character"
            sinfo["assigned"] = int(best_c)
            stems[best_c][i0:i0 + L] += st
            written.append((best_c, st, L))
            segments[best_c].append({"char": int(best_c), "start": round(a, 3), "end": round(a + L / sr, 3),
                                     "source": "separated", "overlap_with": why})
            info["streams"].append(sinfo)
        assigned = [s["assigned"] for s in info["streams"] if s.get("assigned") is not None]
        weak = None
        if len(assigned) < 2:
            weak = "one stream carries no speech (single speaker in region)"
        elif len(streams) == 2:
            cs_ = fx.cosine(embed_fn(streams[0], sr), embed_fn(streams[1], sr))
            info["stream_cos"] = None if cs_ is None else round(cs_, 3)
            f_ = [fx.median_f0(st_, sr) for st_ in streams]
            f0_st = abs(12 * np.log2(f_[0] / f_[1])) if all(f_) else 0.0
            info["stream_f0_semitones"] = round(float(f0_st), 2)
            distinct_pitch = f0_st >= SEP_F0_DISTINCT_ST
            if assigned[0] == assigned[1]:
                if distinct_pitch and len(written) == 2:
                    # fingerprints of short separated streams are unreliable; a clear pitch split means two
                    # speakers. Move the stream that fits the shared character worse to its next best character.
                    (c0, s0_, L0), (c1, s1_, L1) = written
                    sims_ = [next(x["sims"] for x in info["streams"] if x["stream"] == k_) for k_ in range(2)]
                    shared = assigned[0]
                    mv = 0 if sims_[0].get(shared, sims_[0].get(str(shared), 0)) < sims_[1].get(shared, sims_[1].get(str(shared), 0)) else 1
                    order = sorted(range(2), key=lambda k_: sims_[mv].get(k_, sims_[mv].get(str(k_), -1)), reverse=True)
                    alt = next((k_ for k_ in order if k_ != shared and k_ in stems), None)
                    if alt is None:
                        alt = next_char; next_char += 1
                        fingerprints[alt] = embed_fn(streams[mv], sr)
                        stems[alt] = np.zeros_like(voc); segments[alt] = []
                    c_mv, st_mv, L_mv = written[mv]
                    stems[c_mv][i0:i0 + L_mv] -= st_mv[:L_mv]
                    stems[alt][i0:i0 + L_mv] += st_mv[:L_mv]
                    for segm in segments[c_mv]:
                        if segm.get("source") == "separated" and abs(segm["start"] - round(a, 3)) < 1e-3:
                            segments[c_mv].remove(segm); segm = dict(segm); segm["char"] = int(alt); segments[alt].append(segm); break
                    written[mv] = (alt, st_mv, L_mv)
                    for x in info["streams"]:
                        if x["stream"] == mv:
                            x["assigned"] = int(alt); x["note"] = "reassigned by pitch split"
                    info["separation_note"] = f"same-character assignment overridden: stream F0 differ by {f0_st:.1f} st"
                else:
                    weak = "both streams assigned to the same character"
            elif cs_ is not None and cs_ > SEP_DISTINCT_COS_MAX and not distinct_pitch:
                weak = f"streams not distinct (cos={cs_:.2f})"
        if weak:
            # undo the separated writes: remove exactly what was added, then put the mixture on the
            # character that dominates the single-speaker audio nearest to this region.
            info["separation"] = "rejected: " + weak
            L = len(mix)
            for (c_, st_, L_) in written:
                stems[c_][i0:i0 + L_] -= st_[:L_]
                for segm in list(segments[c_]):
                    if segm.get("source") == "separated" and abs(segm["start"] - round(a, 3)) < 1e-3:
                        segments[c_].remove(segm)
            near = []
            for c_, segs_ in segments.items():
                for sg in segs_:
                    if sg.get("source") == "single":
                        dist = 0.0 if fx._overlap(sg["start"], sg["end"], a - 1.0, b + 1.0) > 0 else min(abs(sg["start"] - b), abs(a - sg["end"]))
                        near.append((dist, c_))
            if near:
                near.sort()
                cands = {c_ for d_, c_ in near if d_ <= near[0][0] + 1e-6}
            else:
                cands = set(fingerprints)
            e_mix = embed_fn(mix, sr)
            dom = max(cands, key=lambda c_: fx.cosine(e_mix, fingerprints.get(c_)) or -1)
            stems[dom][i0:i0 + L] += mix
            segments[dom].append({"char": int(dom), "start": round(a, 3), "end": round(a + L / sr, 3),
                                  "source": "overlap_unseparated", "overlap_with": why})
        else:
            info["separation"] = "accepted"
        overlap_log.append(info)

    # drop empty stems
    for c in list(stems):
        if not segments[c] or fx.rms_db(stems[c]) < -60:
            stems.pop(c); segments.pop(c); fingerprints.pop(c, None)

    # merge characters whose concatenated-stem fingerprints agree (short-window clusters over-split speakers)
    changed = True
    merge_log = []
    while changed and len(stems) > 1:
        changed = False
        fp = {}
        for c in stems:
            parts = [fx.slice_t(stems[c], sr, sg["start"], sg["end"]) for sg in segments[c]]
            cat = np.concatenate(parts) if parts else stems[c]
            fp[c] = embed_fn(cat, sr) if len(cat) >= int(0.3 * sr) else fingerprints.get(c)
        best = (0.0, None)
        ks = sorted(stems)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                v = fx.cosine(fp[ks[i]], fp[ks[j]]) or 0.0
                if v > best[0]:
                    best = (v, (ks[i], ks[j]))
        if best[1] and best[0] >= CHAR_MERGE_COS:
            a_, b_ = best[1]
            # do not merge two characters that were separated from the same overlap and assigned differently
            conflict = False
            for o in overlap_log:
                if o.get("separation") == "accepted":
                    ass = {s_.get("assigned") for s_ in o["streams"] if s_.get("assigned") is not None}
                    if a_ in ass and b_ in ass:
                        conflict = True
            if conflict:
                merge_log.append({"pair": [int(a_), int(b_)], "cos": round(best[0], 3), "skipped": "separated co-speakers"})
                break
            stems[a_] = stems[a_] + stems[b_]
            segments[a_] = segments[a_] + segments[b_]
            stems.pop(b_); segments.pop(b_); fingerprints.pop(b_, None)
            for o in overlap_log:
                for s_ in o["streams"]:
                    if s_.get("assigned") == b_:
                        s_["assigned"] = int(a_)
            merge_log.append({"pair": [int(a_), int(b_)], "cos": round(best[0], 3), "merged": True})
            changed = True
    fingerprints = {c: embed_fn(np.concatenate([fx.slice_t(stems[c], sr, sg["start"], sg["end"]) for sg in segments[c]]), sr)
                    for c in stems}

    # map to show dataset fingerprints if provided
    ds_map = {}
    if dataset_fingerprints:
        for c, f in fingerprints.items():
            best = max(dataset_fingerprints, key=lambda k: fx.cosine(f, dataset_fingerprints[k]) or -1)
            ds_map[c] = {"dataset_character": best, "cos": round(fx.cosine(f, dataset_fingerprints[best]) or 0, 3)}

    names = {c: f"char_{i+1:02d}" for i, c in enumerate(sorted(stems))}
    return {
        "stems": {names[c]: stems[c] for c in stems},
        "segments": {names[c]: sorted(segments[c], key=lambda s: s["start"]) for c in segments},
        "fingerprints": {names[c]: fingerprints[c] for c in fingerprints},
        "overlaps": overlap_log,
        "n_window_clusters": n_spk,
        "dataset_map": {names[c]: v for c, v in ds_map.items()},
        "activity_segments": segs_act,
        "merges": merge_log,
    }


MIN_STEM_SPEECH_S = 0.5     # stems with less speech than this are fragments


def prune_fragment_stems(res: dict, sr: int, embed_fn=None, min_s: float = MIN_STEM_SPEECH_S, log=print) -> dict:
    """Stems holding < min_s of speech are fragments (e.g. party char_03 = 0.1 s). Merge each into the
    nearest character in time when that character's fingerprint agrees (cos >= 0.60) or the fragment is
    too short to fingerprint (< 0.3 s); otherwise drop it (audio returns to no stem -> logged)."""
    stems, segments = res["stems"], res["segments"]
    fps = res.get("fingerprints") or {}
    def speech(ch):
        return sum(sg["end"] - sg["start"] for sg in segments[ch])
    frag_log = []
    frags = [ch for ch in stems if speech(ch) < min_s]
    keep = [ch for ch in stems if speech(ch) >= min_s]
    for f in frags:
        fsegs = segments[f]
        if not keep:
            frag_log.append({"stem": f, "speech_s": round(speech(f), 3), "action": "kept (no other stem)"})
            continue
        def dist(ch):
            return min(min(abs(a["start"] - b["end"]), abs(b["start"] - a["end"]),
                           0.0 if fx._overlap(a["start"], a["end"], b["start"], b["end"]) > 0 else 9e9)
                       for a in fsegs for b in segments[ch])
        near = min(keep, key=dist)
        cos = None
        if embed_fn is not None and speech(f) >= 0.3 and f in fps and near in fps:
            cos = fx.cosine(fps[f], fps[near])
        if cos is not None and cos < 0.60:
            action = "dropped"
        else:
            action = "merged_into_" + near
            stems[near] = stems[near] + stems[f]
            for sg in fsegs:
                sg = dict(sg); sg["merged_from_fragment"] = f
                segments[near].append(sg)
            segments[near].sort(key=lambda x: x["start"])
        if action == "dropped":
            pass
        stems.pop(f); segments.pop(f); fps.pop(f, None)
        frag_log.append({"stem": f, "speech_s": round(speech_before := sum(sg["end"] - sg["start"] for sg in fsegs), 3),
                         "nearest": near, "gap_s": round(dist(near), 3), "cos": None if cos is None else round(cos, 3),
                         "action": action})
        log(f"[STEMS] fragment {f}: {action}")
    # rename sequentially
    names = {c: f"char_{i+1:02d}" for i, c in enumerate(sorted(stems))}
    res["stems"] = {names[c]: stems[c] for c in stems}
    res["segments"] = {names[c]: segments[c] for c in segments}
    if fps:
        res["fingerprints"] = {names[c]: fps[c] for c in fps if c in stems}
    for o in res.get("overlaps", []):
        for st_ in o.get("streams", []):
            a = st_.get("assigned")
    res["fragment_log"] = frag_log
    res["rename_after_prune"] = names
    return res


# ------------------------------------------------------------------ per-stem analysis
def analyse_character_stems(res: dict, sr: int, gender_age_fn, sv_fn=None, dims_fn=None, asr_fn=None) -> dict:
    out = {}
    for ch, stem in res["stems"].items():
        rows = []
        for s in res["segments"][ch]:
            seg = fx.slice_t(stem, sr, s["start"], s["end"])
            if len(seg) < int(0.15 * sr) or fx.rms_db(seg) < -50:
                continue
            ga = gender_age_fn(seg, sr)
            f0 = fx.median_f0(seg, sr)
            g, conf, why = fx.gender_from_signals(f0, ga.get("w2v_gender", "U"), float(ga.get("w2v_gender_conf", 0.0)))
            row = {**s, "f0_hz": None if f0 is None else round(f0, 1), "gender": g, "gender_conf": round(conf, 3),
                   "gender_why": why, "w2v_gender": ga.get("w2v_gender"), "w2v_gender_conf": ga.get("w2v_gender_conf"),
                   "male_prob": ga.get("male_prob"), "female_prob": ga.get("female_prob"),
                   "child_prob": ga.get("child_prob"), "age_years": ga.get("age_years"),
                   "lufs": round(fx.lufs(seg, sr), 2), "rms_db": round(fx.active_rms_db(seg, sr), 2)}
            if sv_fn:
                row["sensevoice"] = sv_fn(seg, sr)
            if dims_fn:
                row["wavlm_dims"] = dims_fn(seg, sr)
            if asr_fn:
                row["asr"] = asr_fn(seg, sr)
            rows.append(row)
        # Age on separated streams is not trusted: libri2mix output makes the age/gender model say
        # "child" (child_prob up to 0.99) although the same speaker's clean audio says adult.
        # Inherit age from this character's clean (single-speaker) segments.
        clean = [r for r in rows if r.get("source") == "single" and r.get("age_years") is not None
                 and float(r.get("child_prob") or 0) < 0.5]
        clean_age = float(np.median([r["age_years"] for r in clean])) if clean else None
        clean_child = float(np.median([float(r.get("child_prob") or 0) for r in clean])) if clean else None
        for r in rows:
            r["age_years_raw"] = r.get("age_years")
            r["child_prob_raw"] = r.get("child_prob")
            r["w2v_gender_raw"] = r.get("w2v_gender")
            if r.get("source") in ("separated", "overlap_unseparated"):
                if clean_age is not None:
                    r["age_years"] = round(clean_age, 1)
                    r["child_prob"] = round(clean_child, 3)
                    r["age_source"] = "inherited_from_clean_segments"
                else:
                    r["age_years"] = None
                    r["age_source"] = "untrusted_separated_no_clean_segments"
                if r.get("w2v_gender") == "child":
                    # gender from pitch + male/female probabilities only (child label is the artefact)
                    mp, fp_ = float(r.get("male_prob") or 0), float(r.get("female_prob") or 0)
                    if r["f0_hz"] is not None:
                        r["gender"] = "F" if r["f0_hz"] >= 175.0 else "M"
                    else:
                        r["gender"] = "F" if fp_ >= mp else "M"
                    r["gender_why"] = "separated_stream_child_label_ignored"
            else:
                r["age_source"] = "measured"
        f0s = [r["f0_hz"] for r in rows if r["f0_hz"]]
        genders = [r["gender"] for r in rows if r["gender"] in ("M", "F")]
        out[ch] = {"segments": rows,
                   "median_f0_hz": round(float(np.median(f0s)), 1) if f0s else None,
                   "gender": max(set(genders), key=genders.count) if genders else "U",
                   "age_years": round(clean_age, 1) if clean_age is not None else None,
                   "age_band": ("child" if (clean_age is not None and clean_age < 13) else "adult") if clean_age is not None else "adult",
                   "speech_s": round(sum(r["end"] - r["start"] for r in rows), 2)}
    return out


# ------------------------------------------------------------------ steps 3-4: per-character dub stems + stacking
def build_character_dub_stems(dub_lines: list[dict], sr: int, n_samples: int) -> dict:
    """dub_lines: dicts with character, placed_start, wav (np.ndarray mono), optional target/source level.
    Each line goes onto its own character's dub stem at its exact timestamp."""
    stems = {}
    for ln in dub_lines:
        ch = ln["character"]
        if ch not in stems:
            stems[ch] = np.zeros(n_samples, dtype=np.float32)
        w = np.asarray(ln["wav"], dtype=np.float32)
        if ln.get("gain_db") is not None:
            w = w * (10 ** (float(ln["gain_db"]) / 20.0))
        i0 = max(0, int(round(float(ln["placed_start"]) * sr)))
        i1 = min(n_samples, i0 + len(w))
        if i1 > i0:
            stems[ch][i0:i1] += w[:i1 - i0]
    return stems


def stack_final_mix(background: np.ndarray, char_dub_stems: dict) -> tuple[np.ndarray, np.ndarray]:
    """background (n, 2) + sum of per-character dub stems. Returns (dub_fg, final_mix)."""
    n = background.shape[0]
    fg = np.zeros(n, dtype=np.float32)
    for ch in sorted(char_dub_stems):
        s = char_dub_stems[ch]
        fg[:min(n, len(s))] += s[:n]
    if background.ndim == 2:
        mix = background + fg[:, None]
    else:
        mix = background + fg
    return fg, mix


def save_stems(res: dict, sr: int, out_dir: Path, prefix: str) -> dict:
    import soundfile as sf
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_p in list(out_dir.glob(f"{prefix}_char_*.wav")):
        if old_p.stem[len(prefix) + 1:] not in res["stems"]:
            old_p.unlink()
    paths = {}
    for ch, stem in res["stems"].items():
        p = out_dir / f"{prefix}_{ch}.wav"
        sf.write(str(p), stem, sr, subtype="PCM_16")
        paths[ch] = str(p)
    (out_dir / f"{prefix}_segments.json").write_text(json.dumps(
        {"segments": res["segments"], "overlaps": res["overlaps"], "dataset_map": res["dataset_map"]},
        indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return paths
