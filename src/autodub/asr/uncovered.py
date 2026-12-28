"""Uncovered-speech gap-fill: mask subtitle windows, ASR the rest, classify layers."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from autodub.asr.hallucination import is_hallucinated_segment
from autodub.audio.gating import _looks_like_laugh_or_murmur
from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.vad import detect_speech_regions, frame_rms_envelope, uncovered_speech_regions
from autodub.models import LAYER_AMBIENT_BED, DialogueSegment

logger = logging.getLogger(__name__)

DEFAULT_PAD_S = 0.25
MIN_GAP_S = 0.35
MAX_GAP_S = 12.0
CLEAR_MIN_LOGPROB = -1.0
CLEAR_MAX_NO_SPEECH = 0.55


def _snap_slice_end(
    mono: np.ndarray,
    sr: int,
    start: float,
    preferred_end: float,
    region_end: float,
    *,
    search_s: float = 0.8,
) -> float:
    """Move a slice edge onto a nearby low-energy point so a word is not split."""
    lo = max(start + MIN_GAP_S, preferred_end - search_s)
    hi = min(region_end, preferred_end)
    if hi - lo < 0.04 or sr <= 0:
        return preferred_end
    a = max(0, int(round(lo * sr)))
    b = min(len(mono), int(round(hi * sr)))
    if b - a < 8:
        return preferred_end
    env, hop_s = frame_rms_envelope(mono[a:b], sr)
    if env.size == 0:
        return preferred_end
    index = int(np.argmin(env))
    snapped = lo + (index + 0.5) * hop_s
    return min(region_end, max(start + MIN_GAP_S, snapped))


def subtitle_cover_windows(
    segments: list[DialogueSegment],
    *,
    pad_s: float = DEFAULT_PAD_S,
    duration: float | None = None,
) -> list[tuple[float, float]]:
    """Windows already owned by the subtitle / primary dialogue layer."""
    windows: list[tuple[float, float]] = []
    for seg in segments:
        if not (seg.is_dubbed or (getattr(seg, "origin", "") == "subtitle")):
            continue
        start = max(0.0, float(seg.start) - float(pad_s))
        end = float(seg.end) + float(pad_s)
        if duration is not None:
            end = min(float(duration), end)
        if end > start:
            windows.append((start, end))
    return _merge(windows)


def mask_covered_windows(
    mono: np.ndarray,
    sr: int,
    windows: list[tuple[float, float]],
) -> np.ndarray:
    """Mute subtitle-covered samples so gap ASR cannot re-hear main lines."""
    masked = np.array(mono, dtype=np.float32, copy=True)
    n = masked.size
    for start, end in windows:
        a = max(0, int(round(float(start) * sr)))
        b = min(n, int(round(float(end) * sr)))
        if b > a:
            masked[a:b] = 0.0
    return masked


def gap_is_clear_speech(seg: DialogueSegment) -> bool:
    text = (seg.text or "").strip()
    if not text:
        return False
    if _looks_like_laugh_or_murmur(seg):
        return False
    if is_hallucinated_segment(
        seg,
        max_no_speech=CLEAR_MAX_NO_SPEECH,
        min_logprob=CLEAR_MIN_LOGPROB,
    ):
        return False
    if seg.no_speech_prob and seg.no_speech_prob >= CLEAR_MAX_NO_SPEECH:
        return False
    if seg.avg_logprob and seg.avg_logprob < CLEAR_MIN_LOGPROB:
        return False
    tokens = [tok for tok in text.replace("…", " ").split() if tok.strip(".,!?;:\"'")]
    if not tokens and len(text) < 2:
        return False
    # CJK lines often have no spaces; a short intelligible string still counts.
    if not tokens:
        return len(text) >= 2
    return True


def fill_uncovered_speech(
    segments: list[DialogueSegment],
    vocals_path: Path,
    *,
    transcribe_slice=None,
    pad_s: float = DEFAULT_PAD_S,
    work_dir: Path | None = None,
) -> list[DialogueSegment]:
    """ASR speech that subtitles never covered, without duplicating main lines.

    Clear intelligible gaps become dubbed segments tagged ``origin=uncovered``.
    Murmur, laughs, and low-confidence chatter stay as ambient-bed segments so
    the mix can keep a soft crowd texture instead of dead silence.
    """
    vocals_path = Path(vocals_path)
    if not vocals_path.exists():
        return segments
    audio, sr = load_wav(vocals_path)
    mono = to_mono(audio)
    duration = len(mono) / float(sr) if sr else 0.0
    windows = subtitle_cover_windows(segments, pad_s=pad_s, duration=duration)
    masked = mask_covered_windows(mono, sr, windows)
    regions = detect_speech_regions(masked, sr, pad_s=0.0)
    uncovered = uncovered_speech_regions(regions, windows, min_uncovered_s=MIN_GAP_S)
    if not uncovered:
        return segments

    work = Path(work_dir) if work_dir else vocals_path.parent / "_uncovered_fill"
    work.mkdir(parents=True, exist_ok=True)
    recovered: list[DialogueSegment] = []
    try:
        masked_path = work / "vocals_masked.wav"
        save_wav(masked_path, masked, sr)
        slice_index = 0
        for region in uncovered:
            cursor = float(region.start)
            region_end = float(region.end)
            while cursor < region_end - 1e-3:
                start = cursor
                end = min(region_end, start + MAX_GAP_S)
                if region_end - end < MIN_GAP_S:
                    end = region_end
                elif end < region_end - 1e-3:
                    end = _snap_slice_end(masked, sr, start, end, region_end)
                cursor = end
                if end - start < MIN_GAP_S:
                    recovered.append(_ambient_placeholder(start, end, slice_index))
                    slice_index += 1
                    continue
                slice_path = work / f"gap_{slice_index:03d}.wav"
                a = max(0, int(round(start * sr)))
                b = min(len(masked), int(round(end * sr)))
                save_wav(slice_path, masked[a:b], sr)
                new_segs: list[DialogueSegment] = []
                if transcribe_slice is not None:
                    try:
                        new_segs = list(transcribe_slice(slice_path, start) or [])
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Uncovered-speech ASR failed for %.2f-%.2fs (%s)", start, end, exc)
                        new_segs = []
                if not new_segs:
                    recovered.append(_ambient_placeholder(start, end, slice_index))
                    slice_index += 1
                    continue
                for seg in new_segs:
                    cloned = DialogueSegment.from_dict(seg.to_dict())
                    cloned.start = max(start, float(cloned.start))
                    cloned.end = min(end, max(cloned.start + 0.08, float(cloned.end)))
                    cloned.origin = "uncovered"
                    if gap_is_clear_speech(cloned):
                        cloned.layer = cloned.layer or "foreground"
                        cloned.role = cloned.layer
                    else:
                        cloned.layer = LAYER_AMBIENT_BED
                        cloned.role = LAYER_AMBIENT_BED
                        cloned.translated = ""
                    recovered.append(cloned)
                logger.info(
                    "Uncovered speech %.2f-%.2fs -> %s segment(s)",
                    start,
                    end,
                    len(new_segs),
                )
                slice_index += 1
    finally:
        if work_dir is None:
            shutil.rmtree(work, ignore_errors=True)

    if not recovered:
        return segments
    merged = list(segments) + recovered
    merged.sort(key=lambda s: (s.start, s.end, s.id))
    for i, seg in enumerate(merged):
        seg.id = f"seg_{i:04d}"
    _write_fill_report(work_dir or vocals_path.parent, windows, recovered)
    return merged


def apply_uncovered_loudness(segments: list[DialogueSegment]) -> list[DialogueSegment]:
    """Keep uncovered dubbed lines at their measured original RMS."""
    out: list[DialogueSegment] = []
    for seg in segments:
        updated = DialogueSegment.from_dict(seg.to_dict())
        if getattr(updated, "origin", "") == "uncovered" and updated.is_dubbed:
            measured = float(updated.original_db or updated.rms_db or updated.target_db or -22.0)
            updated.target_db = measured
        out.append(updated)
    return out


def _ambient_placeholder(start: float, end: float, index: int) -> DialogueSegment:
    return DialogueSegment(
        id=f"unc_{index:04d}",
        start=round(start, 3),
        end=round(end, 3),
        text="",
        speaker="SPEAKER_00",
        layer=LAYER_AMBIENT_BED,
        role=LAYER_AMBIENT_BED,
        origin="uncovered",
        avg_logprob=-1.6,
        no_speech_prob=0.9,
    )


def _merge(windows: list[tuple[float, float]], gap_s: float = 0.02) -> list[tuple[float, float]]:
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


def _write_fill_report(
    work_dir: Path | None,
    windows: list[tuple[float, float]],
    recovered: list[DialogueSegment],
) -> None:
    if work_dir is None:
        return
    path = Path(work_dir) / "uncovered_speech.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cover_windows": [{"start": a, "end": b} for a, b in windows],
            "recovered": [
                {
                    "id": seg.id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "layer": seg.layer,
                    "origin": getattr(seg, "origin", "uncovered"),
                }
                for seg in recovered
            ],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        return
