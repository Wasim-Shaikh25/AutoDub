"""Snap and expand dialogue windows onto true acoustic speech bounds."""

from __future__ import annotations

import json
from pathlib import Path

from autodub.audio.io import load_wav, to_mono
from autodub.audio.vad import (
    SpeechRegion,
    detect_speech_regions,
    frame_rms_envelope,
    onset_offset_in_window,
    speech_threshold,
    uncovered_speech_regions,
)
from autodub.models import DialogueSegment


DEFAULT_PAD_S = 0.35
DEFAULT_MIN_GAP_S = 0.04
INTERNAL_GAP_SPLIT_S = 0.90


def align_segments_to_vocals(
    segments: list[DialogueSegment],
    vocals_path: Path,
    *,
    pad_s: float = DEFAULT_PAD_S,
    search_s: float = 0.70,
    min_gap_s: float = DEFAULT_MIN_GAP_S,
) -> tuple[list[DialogueSegment], list[SpeechRegion], list[SpeechRegion], list[tuple[float, float]]]:
    """Expand every dubbed line to the real onset/offset in ``vocals.wav``.

    Returns ``(aligned_segments, all_speech_regions, unsubtitled_regions,
    contested_overlaps)``.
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
            # applied later only to bleed-mask / source-voice suppression windows.
            updated.start = max(0.0, acoustic_start)
            updated.end = min(duration, max(updated.start + 0.08, acoustic_end))
        aligned.append(updated)

    aligned = split_segments_on_internal_gaps(aligned, mono, sr, gap_s=INTERNAL_GAP_SPLIT_S)
    aligned, contested = _separate_overlaps(aligned, min_gap_s=min_gap_s, duration=duration)
    dubbed_windows = [(s.start, s.end) for s in aligned if s.is_dubbed]
    unsubtitled = uncovered_speech_regions(regions, dubbed_windows)
    # Pad unsubtitled speech so bleed suppression covers the whole utterance.
    padded_unsub = [
        SpeechRegion(max(0.0, r.start - pad_s), min(duration, r.end + pad_s))
        for r in unsubtitled
    ]
    return aligned, regions, padded_unsub, contested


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
    contested: list[tuple[float, float]] | None = None,
) -> Path:
    stage_dir = Path(work_dir) / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / "vad_alignment.json"
    payload = {
        "pad_s": pad_s,
        "speech_regions": [{"start": r.start, "end": r.end} for r in regions],
        "unsubtitled_regions": [{"start": r.start, "end": r.end} for r in unsubtitled],
        "bleed_windows": [{"start": a, "end": b} for a, b in windows],
        "contested_windows": [{"start": a, "end": b} for a, b in (contested or [])],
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


def split_segments_on_internal_gaps(
    segments: list[DialogueSegment],
    mono,
    sr: int,
    *,
    gap_s: float = INTERNAL_GAP_SPLIT_S,
) -> list[DialogueSegment]:
    """Split dubbed windows that contain a non-speech hole longer than ``gap_s``."""
    import numpy as np

    clip = np.asarray(mono, dtype=np.float32)
    if clip.size == 0 or sr <= 0:
        return segments
    env, hop_s = frame_rms_envelope(clip, sr, frame_ms=20.0)
    thresh = max(0.008, speech_threshold(env) * 0.50) if env.size else 0.02
    out: list[DialogueSegment] = []
    next_idx = 0
    for seg in segments:
        if not seg.is_dubbed:
            cloned = DialogueSegment.from_dict(seg.to_dict())
            out.append(cloned)
            next_idx += 1
            continue
        pieces = _speech_pieces_in_window(env, hop_s, thresh, float(seg.start), float(seg.end), gap_s)
        if len(pieces) <= 1:
            cloned = DialogueSegment.from_dict(seg.to_dict())
            if pieces:
                cloned.start, cloned.end = pieces[0]
            out.append(cloned)
            next_idx += 1
            continue
        words = [w for w in (seg.words or []) if w.get("start") is not None]
        for i, (start, end) in enumerate(pieces):
            piece = DialogueSegment.from_dict(seg.to_dict())
            piece.id = f"seg_{next_idx:04d}"
            piece.start = start
            piece.end = end
            if words:
                owned = [
                    w
                    for w in words
                    if start - 0.04 <= float(w.get("start") or 0.0) <= end + 0.04
                ]
                if owned:
                    piece.words = owned
                    piece.text = " ".join(str(w.get("word") or "").strip() for w in owned).strip() or seg.text
            out.append(piece)
            next_idx += 1
    ids = [s.id for s in out]
    if len(set(ids)) != len(ids):
        # A split minted ids that collide with later unsplit segments; renumber in time order.
        out.sort(key=lambda s: (s.start, s.end))
        for i, seg in enumerate(out):
            seg.id = f"seg_{i:04d}"
    return out


def _speech_pieces_in_window(env, hop_s: float, thresh: float, start: float, end: float, gap_s: float):
    import numpy as np

    a = max(0, int(round(start / max(hop_s, 1e-4))))
    b = min(len(env), int(round(end / max(hop_s, 1e-4))))
    if b <= a:
        return [(start, end)]
    voiced = env[a:b] >= thresh
    min_gap = max(1, int(round(gap_s / max(hop_s, 1e-4))))
    pieces: list[tuple[float, float]] = []
    run_start: int | None = None
    silent_run = 0
    for i, flag in enumerate(list(voiced) + [False]):
        if flag:
            if run_start is None:
                run_start = i
            silent_run = 0
            continue
        if run_start is None:
            continue
        silent_run += 1
        if silent_run >= min_gap or i == len(voiced):
            piece_end = i - silent_run + 1
            abs_start = start + run_start * hop_s if a == 0 else (a + run_start) * hop_s
            abs_end = (a + piece_end) * hop_s
            if abs_end - abs_start >= 0.08:
                pieces.append((max(start, abs_start), min(end, max(abs_start + 0.08, abs_end))))
            run_start = None
            silent_run = 0
    return pieces or [(start, end)]


def _separate_overlaps(
    segments: list[DialogueSegment],
    *,
    min_gap_s: float,
    duration: float,
) -> tuple[list[DialogueSegment], list[tuple[float, float]]]:
    """Split contested padding between neighbours; return (segments, contested).

    ``contested`` records every original overlap span so downstream overlap
    handling (``overlap_audio``, ``engine.allow_overlap``) still sees the
    evidence this function erases from the boundaries (ISSUE-106).
    """
    contested: list[tuple[float, float]] = []
    dubbed = sorted([s for s in segments if s.is_dubbed], key=lambda s: (s.start, s.end))
    for i in range(1, len(dubbed)):
        prev = dubbed[i - 1]
        curr = dubbed[i]
        if curr.start >= prev.end + min_gap_s:
            continue
        if prev.end > curr.start:
            contested.append((float(curr.start), float(prev.end)))
        # Split the contested padding at the midpoint so windows never overlap.
        mid = 0.5 * (prev.end + curr.start)
        prev.end = max(prev.start + 0.08, mid - 0.5 * min_gap_s)
        curr.start = min(curr.end - 0.08, mid + 0.5 * min_gap_s)
        if curr.start < prev.end + min_gap_s:
            curr.start = min(curr.end - 0.08, prev.end + min_gap_s)
        prev.end = min(duration, prev.end)
        curr.start = max(0.0, curr.start)
    return segments, contested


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
