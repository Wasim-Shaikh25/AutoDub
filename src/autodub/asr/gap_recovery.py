"""Recover dialogue that primary ASR dropped in long speech gaps."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.vad import detect_speech_regions, uncovered_speech_regions
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

GAP_MIN_S = 1.5
SPEECH_FLOOR_DB = -28.0
MIN_RECOVER_S = 0.45


def _db(rms: float) -> float:
    return 20.0 * float(np.log10(max(rms, 1e-8)))


def _slice_rms(mono: np.ndarray, sr: int, start: float, end: float) -> float:
    a = max(0, int(round(start * sr)))
    b = min(len(mono), int(round(end * sr)))
    if b <= a:
        return 0.0
    clip = mono[a:b]
    return float(np.sqrt(np.mean(np.square(clip)))) if clip.size else 0.0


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


def gap_has_speech(
    mono: np.ndarray,
    sr: int,
    start: float,
    end: float,
    *,
    floor_db: float = SPEECH_FLOOR_DB,
) -> bool:
    if end - start < MIN_RECOVER_S:
        return False
    rms = _slice_rms(mono, sr, start, end)
    if _db(rms) >= floor_db:
        return True
    regions = detect_speech_regions(mono[max(0, int(start * sr)) : int(end * sr)], sr, pad_s=0.0)
    voiced = sum(r.duration for r in regions)
    return voiced >= MIN_RECOVER_S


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
    candidates: list[tuple[float, float]] = []
    for gap_start, gap_end in speech_gaps(segments, duration, min_gap_s=min_gap_s):
        pieces = [
            (max(gap_start, r.start), min(gap_end, r.end))
            for r in uncovered
            if r.end > gap_start and r.start < gap_end
        ]
        if not pieces:
            pieces = [(gap_start, gap_end)]
        for start, end in pieces:
            if end - start < MIN_RECOVER_S:
                continue
            vocals_speech = gap_has_speech(mono, sr, start, end)
            raw_speech = bool(raw_mono is not None and gap_has_speech(raw_mono, raw_sr, start, end, floor_db=-26.0))
            if vocals_speech or raw_speech:
                candidates.append((start, end))

    if not candidates:
        return segments

    recovered: list[DialogueSegment] = []
    work = vocals_path.parent / "_gap_recovery"
    work.mkdir(parents=True, exist_ok=True)
    for index, (start, end) in enumerate(candidates):
        source = vocals_path
        use_raw = False
        if not gap_has_speech(mono, sr, start, end) and raw_mono is not None and audio_path:
            source = Path(audio_path)
            use_raw = True
        slice_path = work / f"gap_{index:03d}.wav"
        src_audio, src_sr = load_wav(source)
        src_mono = to_mono(src_audio)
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
            "audio.wav" if use_raw else "vocals.wav",
            len(new_segs),
        )

    if not recovered:
        return segments
    merged = list(segments) + recovered
    merged.sort(key=lambda s: (s.start, s.end))
    for i, seg in enumerate(merged):
        seg.id = f"seg_{i:04d}"
    return merged
