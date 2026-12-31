#!/usr/bin/env python3
"""AutoDub v3.6 -- item 31: overlapping speakers split apart.

Scope (read this before assuming this duplicates item 24 / per-character stems):

`split_and_tag_overlaps()` (v35_emotion_and_chunking.py, merged since v3.5.2) already splits a
dash-prefixed two-speaker subtitle cue ("-Line A -Line B") into separate dialogue items with their
own timestamps, tags them `is_overlapping=True`, and the main pipeline already synthesizes each one
independently and mixes them *additively* into the output (`layer_dub_v35.py` GLOBAL PHASE 11:
`dubbed_fg[i0:i1] += seg` per placement, not a concatenation) -- so two overlapping dubbed lines were
never actually concatenated or clobbering each other at the mixing stage. That part of "split apart"
was already correct.

What was still missing, and what this module adds: when `is_overlapping=True`, every per-line
*analysis* step upstream of synthesis (source ASR fallback, gender/age, emotion, speaker-embedding --
GLOBAL PHASE 5 in `layer_dub_v35.py`) read its features from `seg_an`, which for an overlapping line
is a slice of the raw mixed vocals track covering BOTH speakers talking at once. Each speaker's
features were measured on a signal containing the other speaker's voice bled in, which the full
per-character-stems branch (item 24, blocked by its own VAD regression bug) was designed to fix but
never shipped. This module splits exactly that audio -- the overlap window shared by sibling cues in
the same `overlap_scene_group` -- into per-speaker streams with SpeechBrain SepFormer (libri2mix,
CPU), the same model and acceptance/rejection logic as `v3.5.3-dev/code/v353_char_stems.py`'s
`separate_region()`, but WITHOUT that file's full windowed-embedding speaker clustering / VAD
pipeline (the part with the dropped-background-line / swapped-voice bug). It is a narrow, standalone
slice: given a group of already-known overlapping dialogue items and the shared mixed-vocals track,
return a cleaned per-item mono stream to use for analysis (or `None` to fall back to the existing raw
-mixture behaviour -- the original, pre-v3.6 default, so no regression risk when SpeechBrain is
unavailable or separation is rejected as not acoustically distinct).

Explicitly NOT in scope here (left for item 24 when its VAD bug is fixed):
  - Character clustering across the whole clip / windowed-embedding diarization.
  - Persisting separated streams as "stems" for stacking background layers.
  - Any change to timing, placement, or additive mixing -- that was already correct.

GPU verification is a follow-up (no GPU access in this session); this module runs on CPU and is
covered here only by pure-Python unit tests with a mocked separation backend (see
`test_overlap_speaker_split.py`).
"""
from __future__ import annotations

import numpy as np

SEP_MODEL = "speechbrain/sepformer-libri2mix"
SEP_DISTINCT_COS_MAX = 0.80     # two streams this similar in embedding = separation failed (one speaker)
SEP_F0_DISTINCT_ST = 3.0        # ...unless their pitch differs by at least this many semitones
MIN_REGION_S = 0.20             # shorter overlap windows are not worth separating
MIN_STREAM_RMS_REL_DB = -15.0   # a stream this much quieter than the mixture is a separation artefact

_SEP_CACHE: dict = {}


# ------------------------------------------------------------------ tiny, self-contained helpers
# (Deliberately duplicated from `v353_fixes.py` rather than imported: this module must still work,
#  and be testable, from a bare v3.6 checkout with no `v3.5.3-dev/code` on sys.path.)
def rms_db(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    return 20.0 * np.log10(max(rms, 1e-9))


def slice_t(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = max(i0, int(round(b * sr)))
    i1 = min(len(x), i1)
    return x[i0:i1] if i1 > i0 else np.zeros(0, dtype=x.dtype if hasattr(x, "dtype") else np.float32)


def cosine(a, b) -> float | None:
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return None
    return float(np.dot(a, b) / (na * nb))


def median_f0(x: np.ndarray, sr: int) -> float | None:
    """Very small autocorrelation F0 estimate, good enough to tell two voices apart. Real pipeline
    wiring should prefer its own f0 estimator; this is only a fallback for standalone use/tests."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < int(0.05 * sr):
        return None
    x = x - np.mean(x)
    if np.allclose(x, 0):
        return None
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo = int(sr / 400.0)   # 400 Hz
    hi = min(len(corr) - 1, int(sr / 60.0))  # 60 Hz
    if hi <= lo:
        return None
    seg = corr[lo:hi]
    if seg.size == 0 or np.max(seg) <= 0:
        return None
    peak = lo + int(np.argmax(seg))
    if peak <= 0:
        return None
    return float(sr / peak)


# ------------------------------------------------------------------ SepFormer backend (lazy, optional)
def load_sepformer(model_id: str = SEP_MODEL):
    """Return a SpeechBrain SepFormer separator, or None if the dependency isn't installed.
    Never raises: the caller must treat None as "separation unavailable, use raw mixture"."""
    if model_id in _SEP_CACHE:
        return _SEP_CACHE[model_id]
    try:
        from speechbrain.inference.separation import SepformerSeparation
        import os
        from pathlib import Path
        cache = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
        model = SepformerSeparation.from_hparams(
            source=model_id, savedir=str(Path(cache) / model_id.split("/")[-1]), run_opts={"device": "cpu"})
    except Exception:
        model = None
    _SEP_CACHE[model_id] = model
    return model


def _cache_lookup(cache: dict | None, sr: int, a: float, b: float) -> list[np.ndarray] | None:
    """Item 83 (duplicate SepFormer separation): if some earlier caller already separated a region
    that fully contains [a, b] (e.g. overlap_speaker_split's own union-of-analysis-windows region
    covering char_stems' tighter pairwise-intersection hint for the same dash cue), slice that
    result instead of re-running SepFormer. Exact-region re-use also works, as a special case of
    containment. Never raises -- a cache miss just means "go compute it"."""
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
                     model=None, cache: dict | None = None) -> list[np.ndarray] | None:
    """Run SepFormer on vocals[a:b] and return a list of separated mono streams at `sr`, scaled by
    least squares so their sum best matches the mixture. Returns None when separation can't run
    (missing dependency, region too short, or the model failed) -- callers must fall back cleanly.

    `cache`, when given, is a shared ``{(region_start, region_end): streams}`` dict (item 83): on a
    hit the cached separation is sliced and reused instead of re-running SepFormer; on a miss, a
    freshly-computed result is stored back into it keyed by this call's own (a, b), so a later
    caller covering the same or a narrower region can reuse it in turn.
    """
    seg = slice_t(voc, sr, a, b)
    if len(seg) < int(MIN_REGION_S * sr):
        return None
    cached = _cache_lookup(cache, sr, a, b)
    if cached is not None:
        return cached
    m = model if model is not None else load_sepformer(model_id)
    if m is None:
        return None
    try:
        import torch
        import librosa
        x8 = librosa.resample(seg.astype(np.float32), orig_sr=sr, target_sr=8000)
        with torch.no_grad():
            est = m.separate_batch(torch.from_numpy(x8).unsqueeze(0))
        outs = [librosa.resample(est[0, :, k].cpu().numpy(), orig_sr=8000, target_sr=sr)
                for k in range(est.shape[-1])]
    except Exception:
        return None
    L = min([len(seg)] + [len(o) for o in outs])
    if L <= 0:
        return None
    S = np.stack([o[:L] for o in outs], axis=1).astype(np.float64)
    try:
        g, *_ = np.linalg.lstsq(S, seg[:L].astype(np.float64), rcond=None)
    except Exception:
        g = np.ones(len(outs))
    result = [(o[:L] * float(gk)).astype(np.float32) for o, gk in zip(outs, g)]
    if cache is not None:
        cache[(round(a, 3), round(b, 3))] = result
    return result


# ------------------------------------------------------------------ orchestration for one overlap group
def split_overlap_group(
    vocals_mono: np.ndarray, sr: int, group_items: list[dict], *,
    sep_model: str = SEP_MODEL, model=None, embed_fn=None, log=print, cache: dict | None = None,
) -> dict[str, dict]:
    """`group_items`: the sibling dialogue items sharing one `overlap_scene_group` (already produced
    by `split_and_tag_overlaps`), ordered by onset. Uses each item's `analysis_window` (falling back
    to `start`/`end`) to find the shared mixed-audio span, separates it, and assigns one stream per
    item in onset order (refined by embedding similarity to each item's OWN stream-length-matched
    region when `embed_fn` is given and more than 2 streams/items are present).

    Returns {dialogue_id: {"audio": np.ndarray|None, "accepted": bool, "reason": str}}.
    `audio=None` / `accepted=False` means: use the existing raw-mixture slice (pre-v3.6 behaviour).
    """
    out: dict[str, dict] = {}
    if len(group_items) < 2:
        for it in group_items:
            out[it["dialogue_id"]] = {"audio": None, "accepted": False, "reason": "not a group (<2 items)"}
        return out

    wins = []
    for it in group_items:
        aw = it.get("analysis_window")
        if aw:
            wins.append((float(aw[0]), float(aw[1])))
        else:
            wins.append((float(it["start"]), float(it["end"])))
    a = min(w[0] for w in wins)
    b = max(w[1] for w in wins)

    streams = separate_region(vocals_mono, sr, a, b, sep_model, model=model, cache=cache)
    if not streams:
        reason = "separation unavailable (no SpeechBrain backend, region too short, or model failed)"
        log(f"[OVERLAP-SPLIT] group of {len(group_items)} @ [{a:.2f},{b:.2f}]s: {reason} -> raw mixture kept")
        for it in group_items:
            out[it["dialogue_id"]] = {"audio": None, "accepted": False, "reason": reason}
        return out

    mix = slice_t(vocals_mono, sr, a, b)
    L_mix = len(mix)
    kept_streams = []
    for si, st in enumerate(streams):
        L = min(len(st), L_mix)
        st = st[:L]
        rel = rms_db(st) - rms_db(mix[:L]) if L > 0 else -999.0
        if rel < MIN_STREAM_RMS_REL_DB:
            continue  # near-silent -> separation artefact, not a real second speaker
        kept_streams.append((si, st))

    if len(kept_streams) < 2:
        reason = f"only {len(kept_streams)} stream(s) carry speech -- not a genuine two-speaker overlap"
        log(f"[OVERLAP-SPLIT] group of {len(group_items)} @ [{a:.2f},{b:.2f}]s: {reason} -> raw mixture kept")
        for it in group_items:
            out[it["dialogue_id"]] = {"audio": None, "accepted": False, "reason": reason}
        return out

    # 3+-speaker guard: SepFormer-libri2mix is a fixed 2-source model, so `kept_streams` can never
    # structurally exceed 2 real voices. When a group has MORE items than separated streams (e.g. a
    # 3-way dash cue grouped into one `overlap_scene_group`), the two strongest-onset items can pass
    # the 2-stream distinctness check below "by coincidence" and be confidently (and wrongly) assigned
    # a stream, leaving the third item's contribution to the mixture completely unaccounted for -- an
    # undefined decomposition of 3+ real sources, not a verified 2-speaker split. Require an exact 1:1
    # speaker:stream correspondence before accepting ANY assignment in this group, and flag it clearly
    # (ledger-visible via `overlap_speaker_split_accepted`/`_reason`) rather than silently accepting a
    # plausible-looking but unverified 2-way split.
    if len(group_items) != len(kept_streams):
        reason = (
            f"3plus_speakers_unsupported: {len(group_items)} speakers in this overlap group but SepFormer "
            f"separated {len(kept_streams)} distinct speech stream(s); a fixed 2-source model cannot be "
            f"reliably assigned 1:1 against a different number of speakers -- skipping split for this group"
        )
        log(f"[OVERLAP-SPLIT] group of {len(group_items)} @ [{a:.2f},{b:.2f}]s: rejected: {reason}")
        for it in group_items:
            out[it["dialogue_id"]] = {"audio": None, "accepted": False, "reason": "3plus_speakers_unsupported"}
        return out

    # distinctness check (same acceptance rule as v353_char_stems.separate_region's caller)
    if len(kept_streams) == 2:
        (_, s0), (_, s1) = kept_streams
        L = min(len(s0), len(s1))
        cs = cosine(s0[:L], s1[:L])
        f0a, f0b = median_f0(s0, sr), median_f0(s1, sr)
        distinct_pitch = (f0a and f0b and abs(12 * np.log2(f0a / f0b)) >= SEP_F0_DISTINCT_ST)
        if cs is not None and cs > SEP_DISTINCT_COS_MAX and not distinct_pitch:
            reason = f"separated streams not distinct (cos={cs:.2f}, pitch not distinct)"
            log(f"[OVERLAP-SPLIT] group of {len(group_items)} @ [{a:.2f},{b:.2f}]s: rejected: {reason}")
            for it in group_items:
                out[it["dialogue_id"]] = {"audio": None, "accepted": False, "reason": reason}
            return out

    # assign streams to items. Default: onset order (dash sub-cues are already ordered s1, s2, ...
    # by `split_and_tag_overlaps`, and streams are returned in the model's own arbitrary channel
    # order, so pick an assignment that maximizes each item's own-window energy on its stream --
    # the item whose own slice [start,end] is earliest should get the stream with the earliest/
    # strongest onset energy inside the shared window).
    n = min(len(group_items), len(kept_streams))
    order_items = sorted(range(len(group_items)), key=lambda i: wins[i][0])
    # Onset-energy ordering for streams: compare mean energy in the first third of the window vs the
    # last third, as a quick proxy for "this stream is the one that starts talking first".
    def onset_score(st):
        L = len(st)
        if L < 3:
            return 0.0
        third = max(1, L // 3)
        return rms_db(st[:third]) - rms_db(st[-third:])
    order_streams = sorted(range(len(kept_streams)), key=lambda k: -onset_score(kept_streams[k][1]))

    assigned = {}
    for rank in range(n):
        item_idx = order_items[rank]
        stream_idx = order_streams[rank]
        assigned[group_items[item_idx]["dialogue_id"]] = kept_streams[stream_idx][1]

    # optional refinement by speaker-embedding similarity to the item's own fingerprint, if supplied.
    # Assign by descending best-match score with mutual exclusion (each stream used at most once) --
    # a naive "each item independently picks its argmax stream" is greedy-with-replacement and can
    # double-assign the same stream to two different items when both items' embeddings happen to
    # score closest to the same stream, silently dropping the other real speaker's stream entirely.
    if embed_fn is not None:
        try:
            fps = {it["dialogue_id"]: it.get("spk_emb") for it in group_items if it.get("spk_emb") is not None}
            if fps and len(kept_streams) >= 2:
                cand_embs = {si: embed_fn(st, sr) for si, st in kept_streams}
                pairs = []
                for did, ref_emb in fps.items():
                    for si, e in cand_embs.items():
                        sim = cosine(ref_emb, e)
                        if sim is not None:
                            pairs.append((sim, did, si))
                pairs.sort(key=lambda p: -p[0])
                best_assignment = dict(assigned)
                used_dids, used_streams = set(), set()
                for sim, did, si in pairs:
                    if did in used_dids or si in used_streams:
                        continue
                    for sk, st in kept_streams:
                        if sk == si:
                            best_assignment[did] = st
                            break
                    used_dids.add(did)
                    used_streams.add(si)
                assigned = best_assignment
        except Exception as e:
            log(f"[OVERLAP-SPLIT] embedding refinement skipped: {e}")

    for it in group_items:
        did = it["dialogue_id"]
        if did in assigned:
            out[did] = {"audio": assigned[did], "accepted": True, "reason": "sepformer-separated"}
        else:
            out[did] = {"audio": None, "accepted": False, "reason": "no stream left to assign (more items than speech streams)"}

    log(f"[OVERLAP-SPLIT] group of {len(group_items)} @ [{a:.2f},{b:.2f}]s: "
        f"{sum(1 for v in out.values() if v['accepted'])}/{len(group_items)} items got a separated stream")
    return out


def split_all_overlap_groups(
    dialogues_or_snapped: list[dict], vocals_mono: np.ndarray, sr: int, *,
    sep_model: str = SEP_MODEL, model=None, embed_fn=None, log=print, cache: dict | None = None,
) -> dict[str, dict]:
    """Convenience wrapper: groups items by `overlap_scene_group` (set by `split_and_tag_overlaps`
    on the dash-prefixed-cue path) and runs `split_overlap_group` on each group. Items with
    `is_overlapping=True` but no `overlap_scene_group` (e.g. a genuine timestamp overlap between two
    independently-detected lines, not from a dash cue) are grouped by raw timestamp overlap instead.
    Returns the per-dialogue_id result dict across all groups."""
    groups: dict[str, list[dict]] = {}
    ungrouped = []
    for d in dialogues_or_snapped:
        if not d.get("is_overlapping"):
            continue
        gkey = d.get("overlap_scene_group")
        if gkey:
            groups.setdefault(gkey, []).append(d)
        else:
            ungrouped.append(d)

    # pair up any ungrouped overlapping items purely by timestamp overlap
    used = set()
    for i, d in enumerate(ungrouped):
        if i in used:
            continue
        a0, a1 = float(d.get("analysis_window", [d["start"], d["end"]])[0]), float(d.get("analysis_window", [d["start"], d["end"]])[1])
        bucket = [d]
        for j, d2 in enumerate(ungrouped):
            if j <= i or j in used:
                continue
            b0, b1 = float(d2.get("analysis_window", [d2["start"], d2["end"]])[0]), float(d2.get("analysis_window", [d2["start"], d2["end"]])[1])
            if min(a1, b1) - max(a0, b0) > 0:
                bucket.append(d2)
                used.add(j)
        if len(bucket) >= 2:
            groups[f"_ts_overlap_{i}"] = bucket
        used.add(i)

    result: dict[str, dict] = {}
    for gkey, items in groups.items():
        items_sorted = sorted(items, key=lambda it: float(it.get("analysis_window", [it["start"], it["end"]])[0]))
        result.update(split_overlap_group(
            vocals_mono, sr, items_sorted, sep_model=sep_model, model=model, embed_fn=embed_fn, log=log,
            cache=cache))
    return result
