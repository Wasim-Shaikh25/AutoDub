"""Split multi-speaker dash cues and keep each speaker on a separate turn."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from autodub.audio.intensity import active_speech_db
from autodub.audio.prosody import f0_contour
from autodub.audio.vad import frame_rms_envelope
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

MIN_TURN_S = 0.18
PAUSE_S = 0.12


def proportional_windows(
    start: float,
    end: float,
    weights: list[float],
) -> list[tuple[float, float]]:
    span = max(0.0, float(end) - float(start))
    cleaned = [max(1.0, float(w)) for w in weights] or [1.0]
    total = float(sum(cleaned))
    windows: list[tuple[float, float]] = []
    cursor = float(start)
    for i, weight in enumerate(cleaned):
        slot = span * (weight / total)
        slot_end = float(end) if i == len(cleaned) - 1 else cursor + slot
        if slot_end - cursor < MIN_TURN_S and i < len(cleaned) - 1:
            slot_end = min(float(end), cursor + MIN_TURN_S)
        windows.append((round(cursor, 3), round(max(cursor + 0.04, slot_end), 3)))
        cursor = slot_end
    if windows:
        windows[-1] = (windows[-1][0], round(float(end), 3))
    return windows


def energy_split_windows(
    start: float,
    end: float,
    n_parts: int,
    *,
    mono: np.ndarray | None = None,
    sr: int | None = None,
    weights: list[float] | None = None,
    words: list[dict] | None = None,
) -> list[tuple[float, float]]:
    """Place ``n_parts`` speaker windows inside ``[start, end]``.

    Prefers internal pauses / word-timestamp gaps. Falls back to proportional
    text-length windows when the speech is continuous.
    """
    n_parts = max(1, int(n_parts))
    weights = list(weights or [1.0] * n_parts)
    if n_parts == 1:
        return [(float(start), float(end))]
    proportional = proportional_windows(start, end, weights[:n_parts])
    cuts = _word_gap_cuts(start, end, n_parts, words or [])
    if len(cuts) < n_parts - 1 and mono is not None and sr:
        cuts = _pause_cuts(start, end, n_parts, mono, int(sr), proportional)
    if len(cuts) != n_parts - 1:
        return proportional
    bounds = [float(start), *cuts, float(end)]
    windows = []
    for a, b in zip(bounds, bounds[1:]):
        windows.append((round(a, 3), round(max(a + 0.04, b), 3)))
    return windows


def refine_multispeaker_segments(
    segments: list[DialogueSegment],
    *,
    mono: np.ndarray | None = None,
    sr: int | None = None,
) -> list[DialogueSegment]:
    """Re-time dash-split sibling cues onto vocal pauses inside the shared window."""
    groups: dict[str, list[DialogueSegment]] = defaultdict(list)
    for seg in segments:
        key = str(getattr(seg, "split_group", "") or "")
        if key:
            groups[key].append(seg)
    if not groups:
        return segments
    by_id = {seg.id: DialogueSegment.from_dict(seg.to_dict()) for seg in segments}
    for key, members in groups.items():
        members = sorted(members, key=lambda s: (s.start, s.end))
        if len(members) < 2:
            continue
        start = min(float(s.start) for s in members)
        end = max(float(s.end) for s in members)
        weights = [max(1.0, float(len((s.translated or s.text or "").replace(" ", "")))) for s in members]
        words: list[dict] = []
        for seg in members:
            words.extend(list(seg.words or []))
        windows = energy_split_windows(
            start,
            end,
            len(members),
            mono=mono,
            sr=sr,
            weights=weights,
            words=words,
        )
        for seg, (a, b) in zip(members, windows):
            updated = by_id[seg.id]
            updated.start = a
            updated.end = b
            if mono is not None and sr:
                clip = _slice(mono, int(sr), a, b)
                updated.original_db = float(active_speech_db(clip, int(sr)))
                updated.target_db = updated.original_db
                f0 = _median_f0(clip, int(sr))
                if f0 > 0:
                    updated.median_f0_hz = f0
                    updated.gender = _gender_from_f0(f0)
        logger.info("Multi-speaker cue %s split into %s turns", key, len(members))
    ordered = [by_id[seg.id] for seg in segments]
    return _enforce_group_order(ordered)


def assign_multispeaker_voices(
    segments: list[DialogueSegment],
    *,
    mono: np.ndarray | None = None,
    sr: int | None = None,
) -> list[DialogueSegment]:
    """Give each dash-split speaker a distinct voice profile."""
    groups: dict[str, list[DialogueSegment]] = defaultdict(list)
    out = [DialogueSegment.from_dict(seg.to_dict()) for seg in segments]
    for seg in out:
        key = str(getattr(seg, "split_group", "") or "")
        if key and seg.is_dubbed:
            groups[key].append(seg)
    for key, members in groups.items():
        members.sort(key=lambda s: (s.start, s.end))
        if len(members) < 2:
            continue
        speakers = [m.speaker for m in members]
        already_split = len(set(speakers)) == len(members)
        for i, seg in enumerate(members):
            if mono is not None and sr:
                clip = _slice(mono, int(sr), seg.start, seg.end)
                f0 = _median_f0(clip, int(sr))
                if f0 > 0:
                    seg.median_f0_hz = f0
                    guessed = _gender_from_f0(f0)
                    if guessed != "unknown":
                        seg.gender = guessed
                if seg.original_db == 0.0:
                    seg.original_db = float(active_speech_db(clip, int(sr)))
                    seg.target_db = seg.original_db
            if not already_split:
                base = members[0].speaker or "SPEAKER_00"
                seg.speaker = f"{base}_MS{i}"
        logger.info(
            "Multi-speaker voices for %s: %s",
            key,
            ", ".join(f"{m.speaker}/{m.gender}" for m in members),
        )
    return out


def _row_window(row: dict) -> tuple[float, float, float, float]:
    start = float(row.get("placed_start", row.get("start", 0.0)))
    end = float(row.get("placed_end", row.get("end", start + 0.04)))
    original_start = float(row.get("original_start", start))
    original_end = float(row.get("original_end", end))
    return start, end, original_start, original_end


def _write_window(row: dict, start: float, end: float) -> None:
    row["placed_start"] = round(start, 3)
    row["placed_end"] = round(end, 3)
    row["start"] = row["placed_start"]
    row["duration"] = round(max(0.04, end - start), 3)


def _split_min_keep(original_start: float, original_end: float) -> float:
    """Keep at least 0.3 s, and half the dash window when a later line runs past it."""
    return max(0.3, 0.5 * max(0.0, original_end - original_start))


MIN_ORDINARY_KEEP_S = 0.15


def _trim_ordinary_after(row: dict, boundary: float) -> None:
    """Keep the tail of an ordinary line only when that tail stays inside its window."""
    start, end, _original_start, original_end = _row_window(row)
    new_start = max(start, boundary)
    new_end = min(end, original_end)
    if new_end - new_start < MIN_ORDINARY_KEEP_S or new_start >= original_end - 1e-6:
        logger.warning(
            "Remerge left ordinary line %s at %.3f-%.3f; trimming it past %.3f would drop the line",
            row.get("segment_id"),
            start,
            end,
            boundary,
        )
        return
    if new_start > start + 1e-6 or new_end < end - 1e-6:
        logger.info(
            "Remerge trimmed ordinary line %s from %.3f-%.3f to %.3f-%.3f",
            row.get("segment_id"),
            start,
            end,
            new_start,
            new_end,
        )
        row["remerge_trimmed"] = True
    _write_window(row, new_start, new_end)


def remerge_speaker_turns(
    rows: list[dict],
    *,
    min_gap_s: float = 0.0,
) -> list[dict]:
    """Place speaker turns back in original order with zero overlap."""
    ordered = sorted(rows, key=lambda r: (float(r.get("placed_start", r.get("start", 0.0))), float(r.get("placed_end", r.get("end", 0.0)))))
    out: list[dict] = []
    for row in ordered:
        item = dict(row)
        start = float(item.get("placed_start", item.get("start", 0.0)))
        end = float(item.get("placed_end", item.get("end", start + 0.04)))
        original_start = float(item.get("original_start", start))
        original_end = float(item.get("original_end", end))
        # Keep the original order and lock dash-split turns to their windows.
        if item.get("split_group"):
            start = original_start
            end = original_end
        # Ordinary overlaps stay as placed. A dash-split turn must not sit under
        # an earlier line, including a long line that an interjection overlapped.
        if out and (item.get("split_group") or any(prev.get("split_group") for prev in out)):
            for prev in out:
                if not (item.get("split_group") or prev.get("split_group")):
                    continue
                if float(prev["placed_end"]) <= start + min_gap_s:
                    continue
                # A row that already starts at or after this turn is not an earlier overlap.
                if float(prev["placed_start"]) >= start:
                    continue
                # A later ordinary line must not shorten a split turn that already owns this window.
                if prev.get("split_group") and not item.get("split_group") and start >= float(prev.get("original_start", prev["placed_start"])):
                    continue
                trimmed = max(float(prev["placed_start"]) + 0.04, start - min_gap_s)
                if trimmed < float(prev["placed_end"]):
                    prev["placed_end"] = round(trimmed, 3)
                    prev["duration"] = round(max(0.04, trimmed - float(prev["placed_start"])), 3)
                    prev["remerge_trimmed"] = True
            if item.get("split_group"):
                later = [
                    prev
                    for prev in out
                    if float(prev["placed_start"]) >= start and float(prev["placed_end"]) > start
                ]
                if later:
                    candidate = max(float(prev["placed_end"]) for prev in later) + min_gap_s
                    remaining = original_end - candidate
                    crosses_end = any(float(prev["placed_end"]) > original_end for prev in later)
                    min_keep = _split_min_keep(original_start, original_end) if crosses_end else 0.3
                    if candidate < original_end and remaining + 1e-9 >= min_keep:
                        logger.info(
                            "Remerge moved split turn %s from %.3f to %.3f so a later line stays intact",
                            item.get("segment_id"),
                            start,
                            candidate,
                        )
                        start = candidate
                    else:
                        logger.info(
                            "Remerge kept split turn %s at %.3f-%.3f; pushing it to %.3f would leave %.3fs",
                            item.get("segment_id"),
                            original_start,
                            original_end,
                            candidate,
                            remaining,
                        )
                        for prev in later:
                            if prev.get("split_group"):
                                continue
                            _trim_ordinary_after(prev, original_end + min_gap_s)
            else:
                for prev in out:
                    if not prev.get("split_group"):
                        continue
                    prev_start, prev_end, _prev_original_start, prev_original_end = _row_window(prev)
                    if prev_end <= start or prev_start >= end:
                        continue
                    # Fully inside the split window: move the split turn after this line
                    # when that still leaves the turn a usable share of its window.
                    if start >= prev_start and end <= prev_end:
                        candidate = end + min_gap_s
                        remaining = prev_original_end - candidate
                        if candidate < prev_original_end and remaining + 1e-9 >= 0.3:
                            logger.info(
                                "Remerge moved split turn %s to %.3f after ordinary line %s",
                                prev.get("segment_id"),
                                candidate,
                                item.get("segment_id"),
                            )
                            _write_window(prev, candidate, prev_original_end)
                            continue
                    if start < prev_start:
                        # The line began before the split turn. Shorten its end instead of
                        # moving the whole line past the turn.
                        trimmed_end = min(end, prev_start - min_gap_s)
                        if trimmed_end > start + 0.04 and trimmed_end <= original_end + 1e-6:
                            logger.info(
                                "Remerge trimmed ordinary line %s to end at %.3f before split turn %s",
                                item.get("segment_id"),
                                trimmed_end,
                                prev.get("segment_id"),
                            )
                            end = trimmed_end
                            item["remerge_trimmed"] = True
                        else:
                            logger.warning(
                                "Remerge left ordinary line %s at %.3f-%.3f overlapping split turn %s",
                                item.get("segment_id"),
                                start,
                                end,
                                prev.get("segment_id"),
                            )
                    elif start < prev_end:
                        tail = min(end, original_end) - (prev_end + min_gap_s)
                        if tail >= MIN_ORDINARY_KEEP_S and prev_end < original_end:
                            start = prev_end + min_gap_s
                            item["remerge_trimmed"] = True
                            logger.info(
                                "Remerge trimmed ordinary line %s to start at %.3f after split turn %s",
                                item.get("segment_id"),
                                start,
                                prev.get("segment_id"),
                            )
                        else:
                            logger.warning(
                                "Remerge left ordinary line %s at %.3f-%.3f; moving it past split turn %s would drop the line",
                                item.get("segment_id"),
                                start,
                                end,
                                prev.get("segment_id"),
                            )
        if item.get("split_group"):
            end = original_end if original_end > start else start + 0.04
            if end > original_end:
                end = original_end
        else:
            # Do not slide the whole line later or lengthen it past the end it already had.
            if start >= end:
                end = original_end if original_end > start else start + 0.04
            else:
                end = max(start + 0.04, end)
        item["placed_start"] = round(start, 3)
        item["placed_end"] = round(end, 3)
        item["start"] = item["placed_start"]
        item["duration"] = round(max(0.04, end - start), 3)
        out.append(item)
    return out


def _pause_cuts(
    start: float,
    end: float,
    n_parts: int,
    mono: np.ndarray,
    sr: int,
    proportional: list[tuple[float, float]],
) -> list[float]:
    clip = _slice(mono, sr, start, end)
    env, hop_s = frame_rms_envelope(clip, sr, frame_ms=20.0)
    if env.size < 4:
        return []
    peak = float(np.max(env)) if env.size else 0.0
    if peak <= 1e-6:
        return []
    thresh = max(peak * 0.18, float(np.percentile(env, 25)))
    quiet = env <= thresh
    pauses: list[tuple[float, float, float]] = []
    i = 0
    while i < quiet.size:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < quiet.size and quiet[j]:
            j += 1
        dur = (j - i) * hop_s
        if dur >= PAUSE_S:
            mid = start + (i + j) * 0.5 * hop_s
            if start + 0.12 < mid < end - 0.12:
                pauses.append((mid, dur, float(np.min(env[i:j]))))
        i = j
    if len(pauses) < n_parts - 1:
        return []
    targets = [proportional[i][1] for i in range(n_parts - 1)]
    chosen: list[float] = []
    unused = list(pauses)
    for target in targets:
        unused.sort(key=lambda p: (abs(p[0] - target), -p[1], p[2]))
        pick = unused.pop(0)
        chosen.append(pick[0])
    chosen.sort()
    # Keep cuts strictly inside the window and ordered.
    cleaned: list[float] = []
    cursor = start + MIN_TURN_S
    for cut in chosen:
        cut = min(max(cut, cursor), end - MIN_TURN_S)
        if cut <= cursor - 1e-6:
            return []
        cleaned.append(cut)
        cursor = cut + MIN_TURN_S
    return cleaned


def _word_gap_cuts(start: float, end: float, n_parts: int, words: list[dict]) -> list[float]:
    stamps = []
    for word in words:
        try:
            a = float(word.get("start"))
            b = float(word.get("end"))
        except (TypeError, ValueError):
            continue
        if b > a and a >= start - 0.05 and b <= end + 0.05:
            stamps.append((a, b))
    if len(stamps) < n_parts:
        return []
    stamps.sort()
    gaps = []
    for left, right in zip(stamps, stamps[1:]):
        gap = right[0] - left[1]
        if gap >= 0.08:
            gaps.append(((left[1] + right[0]) / 2.0, gap))
    if len(gaps) < n_parts - 1:
        return []
    gaps.sort(key=lambda g: -g[1])
    cuts = sorted(g[0] for g in gaps[: n_parts - 1])
    if any(cut <= start + 0.08 or cut >= end - 0.08 for cut in cuts):
        return []
    return cuts


def _enforce_group_order(segments: list[DialogueSegment]) -> list[DialogueSegment]:
    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.id))
    prev_end_by_group: dict[str, float] = {}
    for seg in ordered:
        key = str(getattr(seg, "split_group", "") or "")
        if not key:
            continue
        prev = prev_end_by_group.get(key)
        if prev is not None and seg.start < prev:
            seg.start = prev
            seg.end = max(seg.start + 0.04, seg.end)
        prev_end_by_group[key] = float(seg.end)
    return ordered


def _slice(mono: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(round(float(start) * sr)))
    b = min(len(mono), int(round(float(end) * sr)))
    if b <= a:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(mono[a:b], dtype=np.float32)


def _median_f0(clip: np.ndarray, sr: int) -> float:
    if clip.size < int(0.08 * sr):
        return 0.0
    contour = f0_contour(clip, sr)
    voiced = [v for v in contour if v > 0]
    if not voiced:
        return 0.0
    return float(np.median(np.asarray(voiced, dtype=np.float32)))


def _gender_from_f0(f0: float) -> str:
    if f0 <= 0:
        return "unknown"
    if f0 >= 300:
        return "child"
    if f0 >= 175:
        return "female"
    if f0 <= 160:
        return "male"
    return "unknown"
