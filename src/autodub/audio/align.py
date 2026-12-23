"""Snap and expand dialogue windows onto true acoustic speech bounds."""

from __future__ import annotations

import json
from pathlib import Path

from autodub.audio.io import load_wav, to_mono
from autodub.audio.vad import (
    SpeechRegion,
    detect_speech_regions,
    onset_offset_in_window,
    uncovered_speech_regions,
)
from autodub.models import DialogueSegment


DEFAULT_PAD_S = 0.35
DEFAULT_MIN_GAP_S = 0.04


def align_segments_to_vocals(
    segments: list[DialogueSegment],
    vocals_path: Path,
    *,
    pad_s: float = DEFAULT_PAD_S,
    search_s: float = 0.70,
    min_gap_s: float = DEFAULT_MIN_GAP_S,
) -> tuple[list[DialogueSegment], list[SpeechRegion], list[SpeechRegion]]:
    """Expand every dubbed line to the real onset/offset in ``vocals.wav``.

    Returns ``(aligned_segments, all_speech_regions, unsubtitled_regions)``.
    """
    audio, sr = load_wav(vocals_path)
    mono = to_mono(audio)
    duration = len(mono) / float(sr) if sr else 0.0
    regions = detect_speech_regions(mono, sr, pad_s=0.0)
    aligned: list[DialogueSegment] = []
    for seg in segments:
        updated = DialogueSegment.from_dict(seg.to_dict())
        if updated.is_dubbed:
            acoustic_start, acoustic_end = onset_offset_in_window(
                mono,
                sr,
                updated.start,
                updated.end,
                search_s=search_s,
            )
            # Keep start/end on the true acoustic speech bounds. The VAD pad is
            # applied later only to bleed-mask / Korean-suppression windows.
            updated.start = max(0.0, acoustic_start)
            updated.end = min(duration, max(updated.start + 0.08, acoustic_end))
        aligned.append(updated)

    aligned = _separate_overlaps(aligned, min_gap_s=min_gap_s, duration=duration)
    dubbed_windows = [(s.start, s.end) for s in aligned if s.is_dubbed]
    unsubtitled = uncovered_speech_regions(regions, dubbed_windows)
    # Pad unsubtitled Korean so bleed suppression covers the whole utterance.
    padded_unsub = [
        SpeechRegion(max(0.0, r.start - pad_s), min(duration, r.end + pad_s))
        for r in unsubtitled
    ]
    return aligned, regions, padded_unsub


def speech_windows_for_bleed(
    segments: list[DialogueSegment],
    unsubtitled: list[SpeechRegion] | None = None,
    *,
    pad_s: float = DEFAULT_PAD_S,
    duration: float | None = None,
) -> list[tuple[float, float]]:
    """Bleed-mask windows: true speech bounds expanded by ``pad_s``.

    Dub placement must keep using the unpadded segment start/end.
    """
    windows = []
    for seg in segments:
        if not seg.is_dubbed:
            continue
        start = max(0.0, float(seg.start) - float(pad_s))
        end = float(seg.end) + float(pad_s)
        if duration is not None:
            end = min(float(duration), end)
        windows.append((start, end))
    for region in unsubtitled or []:
        windows.append((float(region.start), float(region.end)))
    return _merge_windows(windows)


def save_alignment_meta(
    work_dir: Path,
    *,
    pad_s: float,
    regions: list[SpeechRegion],
    unsubtitled: list[SpeechRegion],
    windows: list[tuple[float, float]],
) -> Path:
    stage_dir = Path(work_dir) / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / "vad_alignment.json"
    payload = {
        "pad_s": pad_s,
        "speech_regions": [{"start": r.start, "end": r.end} for r in regions],
        "unsubtitled_regions": [{"start": r.start, "end": r.end} for r in unsubtitled],
        "bleed_windows": [{"start": a, "end": b} for a, b in windows],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_bleed_windows(work_dir: Path) -> list[tuple[float, float]]:
    path = Path(work_dir) / "stage2" / "vad_alignment.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    windows = []
    for item in data.get("bleed_windows") or []:
        windows.append((float(item["start"]), float(item["end"])))
    return windows


def _separate_overlaps(
    segments: list[DialogueSegment],
    *,
    min_gap_s: float,
    duration: float,
) -> list[DialogueSegment]:
    dubbed = sorted([s for s in segments if s.is_dubbed], key=lambda s: (s.start, s.end))
    for i in range(1, len(dubbed)):
        prev = dubbed[i - 1]
        curr = dubbed[i]
        if curr.start >= prev.end + min_gap_s:
            continue
        # Split the contested padding at the midpoint so windows never overlap.
        mid = 0.5 * (prev.end + curr.start)
        prev.end = max(prev.start + 0.08, mid - 0.5 * min_gap_s)
        curr.start = min(curr.end - 0.08, mid + 0.5 * min_gap_s)
        if curr.start < prev.end + min_gap_s:
            curr.start = min(curr.end - 0.08, prev.end + min_gap_s)
        prev.end = min(duration, prev.end)
        curr.start = max(0.0, curr.start)
    return segments


def _merge_windows(windows: list[tuple[float, float]], gap_s: float = 0.04) -> list[tuple[float, float]]:
    if not windows:
        return []
    ordered = sorted((float(a), float(b)) for a, b in windows if b > a)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + gap_s:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged
