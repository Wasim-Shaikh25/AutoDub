"""Snap subtitle display times onto real vocal windows."""

from __future__ import annotations

from collections import defaultdict

from autodub.models import DialogueSegment
from autodub.subtitles.language import cue_matches_language
from autodub.subtitles.models import SubtitleCue, SubtitleDiscovery


def snap_cues_to_vocals(
    discovery: SubtitleDiscovery,
    vocals: list[DialogueSegment],
    *,
    max_gap_s: float = 1.25,
    subtitle_first: bool = False,
) -> list[DialogueSegment]:
    """Bind cleaned cues to nearest dubbed vocal windows, speakers, and dB layers."""
    dubbed = [v for v in vocals if v.is_dubbed]
    ambient = [DialogueSegment.from_dict(v.to_dict()) for v in vocals if v.is_ambient_bed]
    if not discovery.cues:
        return list(vocals)

    grouped: dict[str, list[tuple[SubtitleCue, DialogueSegment]]] = defaultdict(list)
    unmatched: list[SubtitleCue] = []
    target_lang = discovery.language if discovery.is_target else ""
    for cue in discovery.cues:
        if discovery.is_target and target_lang and not cue_matches_language(cue.text, target_lang):
            continue
        match = _best_vocal(cue, dubbed, max_gap_s=max_gap_s)
        if match is None:
            unmatched.append(cue)
            continue
        grouped[match.id].append((cue, match))

    snapped: list[DialogueSegment] = []
    next_idx = 0
    for vocal in dubbed:
        pairs = grouped.get(vocal.id) or []
        if not pairs:
            # Subtitle-first: do not keep unmatched ASR over music/silence.
            # Otherwise keep ASR dialogue the subtitle file did not cover, but
            # never copy source-language text into `translated`.
            if subtitle_first:
                continue
            kept = DialogueSegment.from_dict(vocal.to_dict())
            kept.id = f"seg_{next_idx:04d}"
            kept.translated = ""
            snapped.append(kept)
            next_idx += 1
            continue
        pairs.sort(key=lambda item: item[0].start)
        windows = _split_window(vocal.start, vocal.end, len(pairs))
        for (cue, match), (start, end) in zip(pairs, windows):
            seg = DialogueSegment.from_dict(match.to_dict())
            seg.id = f"seg_{next_idx:04d}"
            seg.start = start
            seg.end = end
            if discovery.is_target:
                seg.translated = cue.text
                seg.original_translated = cue.text
                if not seg.text:
                    seg.text = cue.text
            else:
                seg.text = cue.text
                seg.translated = ""
            snapped.append(seg)
            next_idx += 1

    # Subtitle-first: keep cues that never overlapped a Whisper window so clean
    # embedded dialogue is not dropped just because ASR missed a line.
    if subtitle_first:
        for cue in unmatched:
            seg = DialogueSegment(
                id=f"seg_{next_idx:04d}",
                start=cue.start,
                end=max(cue.start + 0.04, cue.end),
                text=cue.text,
                speaker=_nearest_speaker(cue, dubbed),
            )
            if discovery.is_target:
                seg.translated = cue.text
                seg.original_translated = cue.text
            snapped.append(seg)
            next_idx += 1

    # Keep ambient ASR events so Layer 3 classification stays intact.
    for amb in ambient:
        amb.id = f"seg_{next_idx:04d}"
        snapped.append(amb)
        next_idx += 1

    snapped.sort(key=lambda s: (s.start, s.end))
    for i, seg in enumerate(snapped):
        seg.id = f"seg_{i:04d}"
    return snapped or list(vocals)


def _nearest_speaker(cue: SubtitleCue, vocals: list[DialogueSegment]) -> str:
    if not vocals:
        return "SPEAKER_00"
    mid = (cue.start + cue.end) / 2.0
    nearest = min(vocals, key=lambda v: min(abs(mid - v.start), abs(mid - v.end), abs(mid - (v.start + v.end) / 2.0)))
    return nearest.speaker or "SPEAKER_00"


def _best_vocal(cue: SubtitleCue, vocals: list[DialogueSegment], *, max_gap_s: float) -> DialogueSegment | None:
    best = None
    best_overlap = 0.0
    for vocal in vocals:
        overlap = min(cue.end, vocal.end) - max(cue.start, vocal.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best = vocal
    if best is not None and best_overlap > 0.04:
        return best
    cue_mid = (cue.start + cue.end) / 2.0
    nearest = None
    nearest_dist = 1e9
    for vocal in vocals:
        if vocal.start <= cue_mid <= vocal.end:
            dist = 0.0
        else:
            dist = min(abs(cue_mid - vocal.start), abs(cue_mid - vocal.end))
        if dist < nearest_dist:
            nearest_dist = dist
            nearest = vocal
    if nearest is not None and nearest_dist <= max_gap_s:
        return nearest
    return None


def _split_window(start: float, end: float, count: int) -> list[tuple[float, float]]:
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
