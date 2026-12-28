"""Recover dialogue that primary ASR dropped in long speech gaps."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.vad import detect_speech_regions, uncovered_speech_regions
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

GAP_MIN_S = 1.5
MIN_RECOVER_S = 0.45
MAX_CANDIDATE_S = 12.0


def speech_gaps(
    segments: list[DialogueSegment],
    duration: float,
    *,
    min_gap_s: float = GAP_MIN_S,
) -> list[tuple[float, float]]:
    dubbed = sorted((s for s in segments if s.is_dubbed), key=lambda s: s.start)
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for seg in dubbed:
        if float(seg.start) - cursor >= min_gap_s:
            gaps.append((cursor, float(seg.start)))
        cursor = max(cursor, float(seg.end))
    if duration - cursor >= min_gap_s:
        gaps.append((cursor, duration))
    return gaps


def voiced_pieces(mono: np.ndarray, sr: int, start: float, end: float) -> list[tuple[float, float]]:
    """Speech-band VAD inside [start, end), shifted back onto the episode timeline."""
    if end - start < MIN_RECOVER_S or sr <= 0:
        return []
    a = max(0, int(round(start * sr)))
    b = min(len(mono), int(round(end * sr)))
    if b <= a:
        return []
    regions = detect_speech_regions(mono[a:b], sr, pad_s=0.0)
    pieces = []
    for region in regions:
        lo = start + region.start
        hi = start + region.end
        if hi - lo >= MIN_RECOVER_S:
            pieces.append((lo, min(hi, lo + MAX_CANDIDATE_S)))
    return pieces


def recover_speech_gaps(
    segments: list[DialogueSegment],
    vocals_path: Path,
    *,
    audio_path: Path | None = None,
    transcribe_slice=None,
    min_gap_s: float = GAP_MIN_S,
) -> list[DialogueSegment]:
    """Re-transcribe uncovered speech gaps so real dialogue is not left silent.

    ``transcribe_slice(wav_path, offset_s)`` returns DialogueSegments on the episode
    timeline. When it is omitted, a conservative energy stub is used (tests / CPU).
    """
    vocals_path = Path(vocals_path)
    if not vocals_path.exists():
        return segments
    audio, sr = load_wav(vocals_path)
    mono = to_mono(audio)
    duration = len(mono) / float(sr) if sr else 0.0
    raw_mono = None
    raw_sr = sr
    if audio_path and Path(audio_path).exists():
        raw, raw_sr = load_wav(audio_path)
        raw_mono = to_mono(raw)

    windows = [(float(s.start), float(s.end)) for s in segments if s.is_dubbed]
    regions = detect_speech_regions(mono, sr, pad_s=0.0)
    uncovered = uncovered_speech_regions(regions, windows, min_uncovered_s=MIN_RECOVER_S)
    raw_uncovered = []
    if raw_mono is not None and raw_sr:
        raw_regions = detect_speech_regions(raw_mono, raw_sr, pad_s=0.0)
        raw_uncovered = uncovered_speech_regions(raw_regions, windows, min_uncovered_s=MIN_RECOVER_S)
    candidates: list[tuple[float, float, np.ndarray, int, str]] = []
    for gap_start, gap_end in speech_gaps(segments, duration, min_gap_s=min_gap_s):
        vocal_hits = [
            (max(gap_start, r.start), min(gap_end, r.end))
            for r in uncovered
            if r.end > gap_start and r.start < gap_end
        ]
        raw_hits = [
            (max(gap_start, r.start), min(gap_end, r.end))
            for r in raw_uncovered
            if r.end > gap_start and r.start < gap_end and not any(a < r.end and r.start < b for a, b in vocal_hits)
        ]
        for start, end in vocal_hits:
            if end - start < MIN_RECOVER_S:
                continue
            end = min(end, start + MAX_CANDIDATE_S)
            candidates.append((start, end, mono, sr, "vocals.wav"))
        for start, end in raw_hits:
            # Raw mix only where vocals VAD missed a voiced region. Steady music
            # without a speech-like VAD region is not a candidate.
            if end - start < MIN_RECOVER_S or raw_mono is None:
                continue
            end = min(end, start + MAX_CANDIDATE_S)
            if not voiced_pieces(raw_mono, raw_sr, start, end):
                continue
            candidates.append((start, end, raw_mono, raw_sr, "audio.wav"))

    if not candidates:
        return segments

    recovered: list[DialogueSegment] = []
    work = vocals_path.parent / "_gap_recovery"
    work.mkdir(parents=True, exist_ok=True)
    try:
        for index, (start, end, src_mono, src_sr, label) in enumerate(candidates):
            slice_path = work / f"gap_{index:03d}.wav"
            a = max(0, int(round(start * src_sr)))
            b = min(len(src_mono), int(round(end * src_sr)))
            save_wav(slice_path, src_mono[a:b], src_sr)
            new_segs: list[DialogueSegment] = []
            if transcribe_slice is not None:
                try:
                    new_segs = list(transcribe_slice(slice_path, start) or [])
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Gap re-transcribe failed for %.2f-%.2fs (%s)", start, end, exc)
                    new_segs = []
            if not new_segs:
                continue
            for seg in new_segs:
                if not (seg.text or "").strip():
                    continue
                cloned = DialogueSegment.from_dict(seg.to_dict())
                cloned.start = max(start, float(cloned.start))
                cloned.end = min(end, max(cloned.start + 0.08, float(cloned.end)))
                recovered.append(cloned)
            logger.info(
                "Recovered speech gap %.2f-%.2fs from %s (%s line(s))",
                start,
                end,
                label,
                len(new_segs),
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    if not recovered:
        return segments
    merged = list(segments) + recovered
    merged.sort(key=lambda s: (s.start, s.end))
    for i, seg in enumerate(merged):
        seg.id = f"seg_{i:04d}"
    return merged
