"""Snap subtitle display times onto real vocal windows."""

from __future__ import annotations

from autodub.models import DialogueSegment
from autodub.subtitles.language import cue_matches_language
from autodub.subtitles.models import SubtitleCue, SubtitleDiscovery


def snap_cues_to_vocals(
    discovery: SubtitleDiscovery,
    vocals: list[DialogueSegment],
    *,
    max_gap_s: float = 1.25,
    subtitle_first: bool = False,
    vocals_mono=None,
    sample_rate: int | None = None,
) -> list[DialogueSegment]:
    """Bind cleaned cues to vocal windows in monotonic time order."""
    dubbed = [v for v in vocals if v.is_dubbed]
    ambient = [DialogueSegment.from_dict(v.to_dict()) for v in vocals if v.is_ambient_bed]
    if not discovery.cues:
        return list(vocals)

    target_lang = discovery.language if discovery.is_target else ""
    cues: list[SubtitleCue] = []
    for cue in discovery.cues:
        if discovery.is_target and target_lang and not cue_matches_language(cue.text, target_lang):
            continue
        cues.append(cue)
    cues.sort(key=lambda c: (c.start, c.end))
    dubbed_sorted = sorted(dubbed, key=lambda v: (v.start, v.end))

    assigned: dict[str, list[SubtitleCue]] = {vocal.id: [] for vocal in dubbed_sorted}
    unmatched: list[SubtitleCue] = []
    used_vocal: set[str] = set()
    vocal_cursor = 0
    for cue in cues:
        match, vocal_cursor = _monotonic_vocal(
            cue,
            dubbed_sorted,
            start_idx=vocal_cursor,
            max_gap_s=max_gap_s,
        )
        if match is None:
            unmatched.append(cue)
            continue
        assigned[match.id].append(cue)
        used_vocal.add(match.id)

    snapped: list[DialogueSegment] = []
    next_idx = 0
    for vocal in dubbed_sorted:
        pairs = assigned.get(vocal.id) or []
        if not pairs:
            if subtitle_first:
                continue
            kept = DialogueSegment.from_dict(vocal.to_dict())
            kept.id = f"seg_{next_idx:04d}"
            kept.translated = ""
            snapped.append(kept)
            next_idx += 1
            continue
        pairs.sort(key=lambda item: item.start)
        windows = split_window_on_cues(
            vocal.start,
            vocal.end,
            pairs,
            mono=vocals_mono,
            sr=sample_rate,
        )
        for cue, (start, end) in zip(pairs, windows):
            if meaning_mismatch(cue, start, end, vocal):
                # Keep the cue, but pin it to its own timestamps so a shifted
                # English line cannot steal a neighbour's Korean window.
                start = max(vocal.start, cue.start)
                end = min(vocal.end, max(start + 0.04, cue.end))
            seg = DialogueSegment.from_dict(vocal.to_dict())
            seg.id = f"seg_{next_idx:04d}"
            seg.start = start
            seg.end = max(start + 0.04, end)
            if discovery.is_target:
                seg.translated = cue.text
                seg.original_translated = cue.text
                if not seg.text:
                    seg.text = cue.text
            else:
                seg.text = cue.text
                seg.translated = ""
            seg.origin = "subtitle"
            seg.split_group = str(getattr(cue, "split_group", "") or "")
            snapped.append(seg)
            next_idx += 1

    if subtitle_first:
        for cue in unmatched:
            seg = DialogueSegment(
                id=f"seg_{next_idx:04d}",
                start=cue.start,
                end=max(cue.start + 0.04, cue.end),
                text=cue.text,
                speaker=_nearest_speaker(cue, dubbed_sorted),
            )
            if discovery.is_target:
                seg.translated = cue.text
                seg.original_translated = cue.text
            seg.origin = "subtitle"
            seg.split_group = str(getattr(cue, "split_group", "") or "")
            snapped.append(seg)
            next_idx += 1
    else:
        # Cover leftover speech-backed cues even when subtitle-first is off.
        for cue in unmatched:
            nearest = _best_vocal(cue, dubbed_sorted, max_gap_s=max_gap_s)
            if nearest is None:
                continue
            seg = DialogueSegment.from_dict(nearest.to_dict())
            seg.id = f"seg_{next_idx:04d}"
            seg.start = cue.start
            seg.end = max(cue.start + 0.04, cue.end)
            if discovery.is_target:
                seg.translated = cue.text
                seg.original_translated = cue.text
            else:
                seg.text = cue.text
                seg.translated = ""
            seg.origin = "subtitle"
            seg.split_group = str(getattr(cue, "split_group", "") or "")
            snapped.append(seg)
            next_idx += 1

    for amb in ambient:
        amb.id = f"seg_{next_idx:04d}"
        snapped.append(amb)
        next_idx += 1

    snapped.sort(key=lambda s: (s.start, s.end))
    for i, seg in enumerate(snapped):
        seg.id = f"seg_{i:04d}"
    return snapped or list(vocals)


def meaning_mismatch(cue: SubtitleCue, start: float, end: float, vocal: DialogueSegment) -> bool:
    """Lightweight source-vs-target timing guard so shifted lines fail before TTS."""
    cue_mid = 0.5 * (float(cue.start) + float(cue.end))
    win_mid = 0.5 * (float(start) + float(end))
    if abs(cue_mid - win_mid) > 1.15:
        return True
    overlap = min(float(cue.end), float(end)) - max(float(cue.start), float(start))
    cue_dur = max(0.04, float(cue.end) - float(cue.start))
    if overlap < 0.18 * cue_dur and abs(cue_mid - 0.5 * (vocal.start + vocal.end)) > 0.85:
        return True
    cue_words = max(1, len((cue.text or "").split()))
    win_dur = max(0.04, float(end) - float(start))
    if cue_words >= 8 and win_dur < 0.45:
        return True
    return False


def split_window_on_cues(
    start: float,
    end: float,
    cues: list[SubtitleCue],
    *,
    mono=None,
    sr: int | None = None,
) -> list[tuple[float, float]]:
    """Split a multi-cue speech window at cue boundaries, snapped to energy minima."""
    if len(cues) <= 1:
        return [(start, end)]
    bounds = [float(start)]
    for left, right in zip(cues, cues[1:]):
        raw = 0.5 * (float(left.end) + float(right.start))
        raw = min(max(raw, float(start) + 0.04), float(end) - 0.04)
        snapped = _snap_to_energy_minimum(raw, start, end, mono=mono, sr=sr)
        if snapped <= bounds[-1] + 0.04:
            snapped = min(float(end) - 0.04, bounds[-1] + 0.04)
        bounds.append(snapped)
    bounds.append(float(end))
    windows = []
    for a, b in zip(bounds, bounds[1:]):
        windows.append((a, max(a + 0.04, b)))
    return windows


def _snap_to_energy_minimum(raw: float, start: float, end: float, *, mono=None, sr: int | None = None) -> float:
    if mono is None or not sr:
        return raw
    import numpy as np

    from autodub.audio.vad import frame_rms_envelope

    clip = np.asarray(mono, dtype=np.float32)
    search = 0.18
    a = max(0, int(round(max(start, raw - search) * sr)))
    b = min(clip.size, int(round(min(end, raw + search) * sr)))
    if b - a < 8:
        return raw
    env, hop_s = frame_rms_envelope(clip[a:b], sr, frame_ms=10.0)
    if env.size == 0:
        return raw
    idx = int(np.argmin(env))
    return float(a / sr + idx * hop_s)


def _monotonic_vocal(
    cue: SubtitleCue,
    vocals: list[DialogueSegment],
    *,
    start_idx: int,
    max_gap_s: float,
) -> tuple[DialogueSegment | None, int]:
    best = None
    best_overlap = 0.0
    best_idx = start_idx
    for i in range(max(0, start_idx), len(vocals)):
        vocal = vocals[i]
        if vocal.end + max_gap_s < cue.start:
            continue
        if vocal.start - max_gap_s > cue.end:
            break
        overlap = min(cue.end, vocal.end) - max(cue.start, vocal.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best = vocal
            best_idx = i
    if best is not None and best_overlap > 0.04:
        return best, best_idx
    nearest = None
    nearest_dist = 1e9
    nearest_idx = start_idx
    cue_mid = (cue.start + cue.end) / 2.0
    for i in range(max(0, start_idx), len(vocals)):
        vocal = vocals[i]
        if vocal.start <= cue_mid <= vocal.end:
            dist = 0.0
        else:
            dist = min(abs(cue_mid - vocal.start), abs(cue_mid - vocal.end))
        if dist < nearest_dist:
            nearest_dist = dist
            nearest = vocal
            nearest_idx = i
        if vocal.start > cue.end + max_gap_s:
            break
    if nearest is not None and nearest_dist <= max_gap_s:
        return nearest, nearest_idx
    return None, start_idx


def _nearest_speaker(cue: SubtitleCue, vocals: list[DialogueSegment]) -> str:
    if not vocals:
        return "SPEAKER_00"
    mid = (cue.start + cue.end) / 2.0
    nearest = min(vocals, key=lambda v: min(abs(mid - v.start), abs(mid - v.end), abs(mid - (v.start + v.end) / 2.0)))
    return nearest.speaker or "SPEAKER_00"


def _best_vocal(cue: SubtitleCue, vocals: list[DialogueSegment], *, max_gap_s: float) -> DialogueSegment | None:
    match, _ = _monotonic_vocal(cue, vocals, start_idx=0, max_gap_s=max_gap_s)
    return match


def _split_window(start: float, end: float, count: int) -> list[tuple[float, float]]:
    """Compatibility wrapper. Equal-length chops are no longer used for mapping."""
    if count <= 1:
        return [(start, end)]
    span = max(0.04, end - start)
    step = span / count
    windows = []
    for i in range(count):
        a = start + i * step
        b = end if i == count - 1 else start + (i + 1) * step
        windows.append((a, max(a + 0.04, b)))
    return windows
