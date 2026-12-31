"""Overlap-window audio separation for *analysis* inputs (not timing/placement).

Ported from the deleted ``layer_pipeline`` tree's ``v3.x/v3.6/overlap_speaker_split.py`` (ISSUES.md item
31), per the unification plan's section 1.5. Per that plan: this is a feature-extraction-time
module feeding emotion/speaker-embedding analysis for lines already tagged as overlapping
(``is_overlapping=True`` / a shared ``overlap_scene_group``), complementary to -- not competing
with -- :mod:`autodub.sync.engine`'s placement-level overlap allowance (``allow_overlap``,
``_is_foreground``, and Phase C's own ``SyncConfig.late_tolerance_ms``). Nothing in this module
touches timing, placement, or mixing: it only produces a cleaned, per-speaker analysis stream to
feed into upstream feature extraction (ASR fallback, gender/age, emotion, speaker-embedding) for
an overlapping line, instead of analysing a slice of the raw mixed-vocals track that has both
speakers' voices bled into it.

**Model/cache reuse (explicitly checked per this phase's brief).** :mod:`autodub.audio.char_stems`
(Phase A) already has a real, working SepFormer loader+cache (``load_sepformer`` /
``_SEPARATOR_CACHE``) and a ``separate_region`` function with the same scale-to-match-mixture
least-squares logic layer_pipeline's own ``overlap_speaker_split.separate_region`` used. Rather
than loading and caching a second, independent SepFormer instance, this module calls directly
into ``char_stems.load_sepformer`` / ``char_stems.separate_region`` -- one SepFormer model, one
cache, shared by both per-character-stem building (Phase A) and this module's overlap-window
analysis cleanup (Phase C). The small numeric helpers below (``_rms_db``/``_cosine``/``_median_f0``)
are likewise reused from ``char_stems`` rather than re-implemented a second time; only the
*orchestration* this module adds -- grouping sibling overlapping dialogue items, assigning
separated streams to the correct item by onset order (refined by speaker-embedding similarity
when available), the 3+-speaker guard, and the distinctness/rejection bookkeeping -- is new code,
ported from ``overlap_speaker_split.py``'s ``split_overlap_group``/``split_all_overlap_groups``.

Never raises on a missing dependency or an inconclusive separation: every rejection path returns
``accepted=False`` with a ``reason`` string, falling back to the pre-existing raw-mixture
behaviour (the only option that existed before this module), so a caller can always safely ignore
this module's absence or a rejection and keep working as it already did.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from autodub.audio.char_stems import load_sepformer as _load_sepformer
from autodub.audio.char_stems import separate_region as _char_stems_separate_region
from autodub.audio.char_stems import _cosine, _median_f0, _rms_db, _slice_t

SEP_MODEL = "speechbrain/sepformer-libri2mix"
SEP_DISTINCT_COS_MAX = 0.80  # two streams this similar in embedding = separation failed (one speaker)
SEP_F0_DISTINCT_SEMITONES = 3.0  # ...unless their pitch differs by at least this many semitones
MIN_REGION_S = 0.20  # shorter overlap windows are not worth separating
MIN_STREAM_RMS_REL_DB = -15.0  # a stream this much quieter than the mixture is a separation artefact

EmbedFn = Callable[[np.ndarray, int], np.ndarray]


def load_sepformer(model_id: str = SEP_MODEL):
    """Return the shared SepFormer separator (same model/cache as ``audio.char_stems``), or
    ``None`` if the dependency isn't installed. Never raises -- a ``None`` return means
    "separation unavailable, use the raw mixture"."""
    try:
        return _load_sepformer(model_id)
    except Exception:
        return None


def separate_region(
    vocals_mono: np.ndarray,
    sr: int,
    a: float,
    b: float,
    model_id: str = SEP_MODEL,
    *,
    model=None,
    cache: dict | None = None,
) -> list[np.ndarray] | None:
    """Thin wrapper around ``char_stems.separate_region`` with this module's own minimum-region
    guard (``MIN_REGION_S``) and a never-raises contract -- ``char_stems``'s own region-length
    floor (0.3s) is slightly different, kept here so this module's own threshold stays explicit
    and testable independent of char_stems's internal tuning."""
    seg = _slice_t(vocals_mono, sr, a, b)
    if len(seg) < int(MIN_REGION_S * sr):
        return None
    try:
        return _char_stems_separate_region(vocals_mono, sr, a, b, model_id, model=model, cache=cache)
    except Exception:
        return None


def _onset_score(stream: np.ndarray) -> float:
    """Quick proxy for "this stream is the one that starts talking first": mean energy in the
    first third of the window minus the last third."""
    length = len(stream)
    if length < 3:
        return 0.0
    third = max(1, length // 3)
    return _rms_db(stream[:third]) - _rms_db(stream[-third:])


def split_overlap_group(
    vocals_mono: np.ndarray,
    sr: int,
    group_items: list[dict],
    *,
    sep_model: str = SEP_MODEL,
    model=None,
    embed_fn: EmbedFn | None = None,
    log=print,
    cache: dict | None = None,
) -> dict[str, dict]:
    """``group_items``: sibling dialogue items sharing one ``overlap_scene_group`` (or otherwise
    known to overlap in time), ordered by onset. Uses each item's ``analysis_window`` (falling
    back to ``start``/``end``) to find the shared mixed-audio span, separates it, and assigns one
    stream per item in onset order (refined by embedding similarity to each item's own
    fingerprint when ``embed_fn`` is given).

    Returns ``{dialogue_id: {"audio": np.ndarray | None, "accepted": bool, "reason": str}}``.
    ``audio=None`` / ``accepted=False`` means: use the existing raw-mixture slice (unchanged,
    pre-existing behaviour) for that item's analysis.
    """
    out: dict[str, dict] = {}
    if len(group_items) < 2:
        for item in group_items:
            out[item["dialogue_id"]] = {"audio": None, "accepted": False, "reason": "not a group (<2 items)"}
        return out

    windows = []
    for item in group_items:
        analysis_window = item.get("analysis_window")
        if analysis_window:
            windows.append((float(analysis_window[0]), float(analysis_window[1])))
        else:
            windows.append((float(item["start"]), float(item["end"])))
    region_start = min(w[0] for w in windows)
    region_end = max(w[1] for w in windows)

    streams = separate_region(vocals_mono, sr, region_start, region_end, sep_model, model=model, cache=cache)
    if not streams:
        reason = "separation unavailable (no SpeechBrain backend, region too short, or model failed)"
        log(f"[OVERLAP-AUDIO] group of {len(group_items)} @ [{region_start:.2f},{region_end:.2f}]s: {reason} -> raw mixture kept")
        for item in group_items:
            out[item["dialogue_id"]] = {"audio": None, "accepted": False, "reason": reason}
        return out

    mix = _slice_t(vocals_mono, sr, region_start, region_end)
    mix_len = len(mix)
    kept_streams: list[tuple[int, np.ndarray]] = []
    for stream_idx, stream in enumerate(streams):
        length = min(len(stream), mix_len)
        stream = stream[:length]
        rel_db = _rms_db(stream) - _rms_db(mix[:length]) if length > 0 else -999.0
        if rel_db < MIN_STREAM_RMS_REL_DB:
            continue  # near-silent -> separation artefact, not a real second speaker
        kept_streams.append((stream_idx, stream))

    if len(kept_streams) < 2:
        reason = f"only {len(kept_streams)} stream(s) carry speech -- not a genuine two-speaker overlap"
        log(f"[OVERLAP-AUDIO] group of {len(group_items)} @ [{region_start:.2f},{region_end:.2f}]s: {reason} -> raw mixture kept")
        for item in group_items:
            out[item["dialogue_id"]] = {"audio": None, "accepted": False, "reason": reason}
        return out

    # SepFormer-libri2mix is a fixed 2-source model: `kept_streams` can never structurally exceed
    # 2 real voices. Require an exact 1:1 speaker:stream correspondence before accepting ANY
    # assignment in a group (e.g. a 3-way overlap), rather than silently accepting an unverified
    # 2-way split for a 3+-speaker group.
    if len(group_items) != len(kept_streams):
        reason = (
            f"3plus_speakers_unsupported: {len(group_items)} speakers in this overlap group but "
            f"separation produced {len(kept_streams)} distinct speech stream(s); a fixed 2-source "
            f"model cannot be reliably assigned 1:1 against a different number of speakers"
        )
        log(f"[OVERLAP-AUDIO] group of {len(group_items)} @ [{region_start:.2f},{region_end:.2f}]s: rejected: {reason}")
        for item in group_items:
            out[item["dialogue_id"]] = {"audio": None, "accepted": False, "reason": "3plus_speakers_unsupported"}
        return out

    if len(kept_streams) == 2:
        (_, stream_a), (_, stream_b) = kept_streams
        length = min(len(stream_a), len(stream_b))
        cos = _cosine(stream_a[:length], stream_b[:length])
        f0_a, f0_b = _median_f0(stream_a, sr), _median_f0(stream_b, sr)
        distinct_pitch = bool(f0_a and f0_b and abs(12 * np.log2(f0_a / f0_b)) >= SEP_F0_DISTINCT_SEMITONES)
        if cos is not None and cos > SEP_DISTINCT_COS_MAX and not distinct_pitch:
            reason = f"separated streams not distinct (cos={cos:.2f}, pitch not distinct)"
            log(f"[OVERLAP-AUDIO] group of {len(group_items)} @ [{region_start:.2f},{region_end:.2f}]s: rejected: {reason}")
            for item in group_items:
                out[item["dialogue_id"]] = {"audio": None, "accepted": False, "reason": reason}
            return out

    # Assign streams to items by onset order: the item whose own window starts earliest gets the
    # stream whose onset-energy proxy is strongest/earliest.
    n = min(len(group_items), len(kept_streams))
    order_items = sorted(range(len(group_items)), key=lambda i: windows[i][0])
    order_streams = sorted(range(len(kept_streams)), key=lambda k: -_onset_score(kept_streams[k][1]))

    assigned: dict[str, np.ndarray] = {}
    for rank in range(n):
        item_idx = order_items[rank]
        stream_idx = order_streams[rank]
        assigned[group_items[item_idx]["dialogue_id"]] = kept_streams[stream_idx][1]

    # Optional refinement by speaker-embedding similarity to each item's own fingerprint, with
    # mutual exclusion (each stream used at most once): a naive "each item independently argmaxes
    # its own best stream" can double-assign the same stream to two items, silently dropping the
    # other real speaker's stream.
    if embed_fn is not None:
        try:
            fingerprints = {
                item["dialogue_id"]: item.get("spk_emb") for item in group_items if item.get("spk_emb") is not None
            }
            if fingerprints and len(kept_streams) >= 2:
                candidate_embeddings = {stream_idx: embed_fn(stream, sr) for stream_idx, stream in kept_streams}
                pairs = []
                for dialogue_id, ref_emb in fingerprints.items():
                    for stream_idx, emb in candidate_embeddings.items():
                        sim = _cosine(ref_emb, emb)
                        if sim is not None:
                            pairs.append((sim, dialogue_id, stream_idx))
                pairs.sort(key=lambda p: -p[0])
                best_assignment = dict(assigned)
                used_ids: set[str] = set()
                used_streams: set[int] = set()
                for sim, dialogue_id, stream_idx in pairs:
                    if dialogue_id in used_ids or stream_idx in used_streams:
                        continue
                    for candidate_idx, stream in kept_streams:
                        if candidate_idx == stream_idx:
                            best_assignment[dialogue_id] = stream
                            break
                    used_ids.add(dialogue_id)
                    used_streams.add(stream_idx)
                assigned = best_assignment
        except Exception as exc:  # pragma: no cover - defensive, never fatal
            log(f"[OVERLAP-AUDIO] embedding refinement skipped: {exc}")

    for item in group_items:
        dialogue_id = item["dialogue_id"]
        if dialogue_id in assigned:
            out[dialogue_id] = {"audio": assigned[dialogue_id], "accepted": True, "reason": "sepformer-separated"}
        else:
            out[dialogue_id] = {
                "audio": None,
                "accepted": False,
                "reason": "no stream left to assign (more items than speech streams)",
            }

    log(
        f"[OVERLAP-AUDIO] group of {len(group_items)} @ [{region_start:.2f},{region_end:.2f}]s: "
        f"{sum(1 for v in out.values() if v['accepted'])}/{len(group_items)} items got a separated stream"
    )
    return out


def split_all_overlap_groups(
    dialogues_or_snapped: list[dict],
    vocals_mono: np.ndarray,
    sr: int,
    *,
    sep_model: str = SEP_MODEL,
    model=None,
    embed_fn: EmbedFn | None = None,
    log=print,
    cache: dict | None = None,
) -> dict[str, dict]:
    """Convenience wrapper: groups items by ``overlap_scene_group`` and runs
    :func:`split_overlap_group` on each group. Items with ``is_overlapping=True`` but no
    ``overlap_scene_group`` are grouped by raw timestamp overlap instead. Returns the per-
    ``dialogue_id`` result dict across all groups."""
    groups: dict[str, list[dict]] = {}
    ungrouped = []
    for d in dialogues_or_snapped:
        if not d.get("is_overlapping"):
            continue
        group_key = d.get("overlap_scene_group")
        if group_key:
            groups.setdefault(group_key, []).append(d)
        else:
            ungrouped.append(d)

    used: set[int] = set()
    for i, d in enumerate(ungrouped):
        if i in used:
            continue
        a0, a1 = _item_window(d)
        bucket = [d]
        for j, d2 in enumerate(ungrouped):
            if j <= i or j in used:
                continue
            b0, b1 = _item_window(d2)
            if min(a1, b1) - max(a0, b0) > 0:
                bucket.append(d2)
                used.add(j)
        if len(bucket) >= 2:
            groups[f"_ts_overlap_{i}"] = bucket
        used.add(i)

    result: dict[str, dict] = {}
    for items in groups.values():
        items_sorted = sorted(items, key=lambda item: _item_window(item)[0])
        result.update(
            split_overlap_group(
                vocals_mono, sr, items_sorted, sep_model=sep_model, model=model, embed_fn=embed_fn, log=log, cache=cache
            )
        )
    return result


def _item_window(item: dict) -> tuple[float, float]:
    analysis_window = item.get("analysis_window")
    if analysis_window:
        return float(analysis_window[0]), float(analysis_window[1])
    return float(item["start"]), float(item["end"])


__all__ = [
    "SEP_MODEL",
    "SEP_DISTINCT_COS_MAX",
    "SEP_F0_DISTINCT_SEMITONES",
    "MIN_REGION_S",
    "MIN_STREAM_RMS_REL_DB",
    "load_sepformer",
    "separate_region",
    "split_overlap_group",
    "split_all_overlap_groups",
]
