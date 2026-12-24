"""Energy / onset VAD used to snap dialogue windows onto real vocal activity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autodub.audio.io import to_mono


@dataclass(frozen=True)
class SpeechRegion:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def overlap(self, start: float, end: float) -> float:
        return max(0.0, min(self.end, end) - max(self.start, start))


def frame_rms_envelope(
    mono: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 20.0,
) -> tuple[np.ndarray, float]:
    """Return per-frame RMS and hop duration in seconds."""
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    if clip.size == 0:
        return np.zeros(0, dtype=np.float32), hop / float(sr)
    n_frames = int(np.ceil(clip.size / hop))
    padded = np.zeros(n_frames * hop, dtype=np.float32)
    padded[: clip.size] = clip
    frames = padded.reshape(n_frames, hop)
    # Zero-pad the tail so a short last hop is not over-weighted.
    counts = np.full(n_frames, hop, dtype=np.float32)
    tail = clip.size - (n_frames - 1) * hop
    if 0 < tail < hop:
        counts[-1] = float(tail)
    env = np.sqrt(np.sum(np.square(frames), axis=1) / np.maximum(counts, 1.0)).astype(np.float32)
    return env, hop / float(sr)


def speech_threshold(envelope: np.ndarray) -> float:
    if envelope.size == 0:
        return 0.02
    floor = float(np.percentile(envelope, 18))
    peak = float(np.percentile(envelope, 92))
    adaptive = max(0.012, floor * 3.4, peak * 0.12)
    return float(adaptive)


def detect_speech_regions(
    mono: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 20.0,
    min_speech_s: float = 0.10,
    min_silence_s: float = 0.10,
    pad_s: float = 0.0,
    threshold: float | None = None,
) -> list[SpeechRegion]:
    """Detect contiguous voiced regions from a mono vocal stem."""
    env, hop_s = frame_rms_envelope(mono, sr, frame_ms=frame_ms)
    if env.size == 0:
        return []
    thresh = float(threshold) if threshold is not None else speech_threshold(env)
    voiced = env >= thresh
    # Close tiny holes so a brief dip inside a syllable does not split a line.
    min_silence_frames = max(1, int(round(min_silence_s / hop_s)))
    voiced = _close_short_gaps(voiced, min_silence_frames)
    regions: list[SpeechRegion] = []
    start_idx: int | None = None
    duration = len(to_mono(np.asarray(mono))) / float(sr)
    for i, flag in enumerate(list(voiced) + [False]):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            start = start_idx * hop_s
            end = min(duration, i * hop_s)
            if end - start >= min_speech_s:
                regions.append(
                    SpeechRegion(
                        start=max(0.0, start - pad_s),
                        end=min(duration, end + pad_s),
                    )
                )
            start_idx = None
    return _merge_regions(regions, gap_s=min_silence_s)


def onset_offset_in_window(
    mono: np.ndarray,
    sr: int,
    start: float,
    end: float,
    *,
    search_s: float = 0.70,
    frame_ms: float = 10.0,
) -> tuple[float, float]:
    """Find the true acoustic onset/offset near a subtitle or ASR window.

    Searches ``search_s`` before the labelled start and after the labelled end so
    late/early cues snap onto the real Korean speech in ``vocals.wav``.
    """
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    duration = clip.size / float(sr) if sr else 0.0
    if clip.size == 0 or duration <= 0:
        return start, end
    look_start = max(0.0, start - search_s)
    look_end = min(duration, end + search_s)
    a = int(look_start * sr)
    b = min(clip.size, int(look_end * sr))
    window = clip[a:b]
    env, hop_s = frame_rms_envelope(window, sr, frame_ms=frame_ms)
    if env.size == 0:
        return start, end
    thresh = speech_threshold(env)
    labelled_a = max(0, int(round((start - look_start) / hop_s)))
    labelled_b = min(env.size, int(round((end - look_start) / hop_s)))
    voiced = env >= thresh
    if not np.any(voiced):
        return start, end

    # Stay on the voiced run that belongs to this cue. Expanding across a
    # silence gap would steal the neighbouring line.
    overlap = np.flatnonzero(voiced[labelled_a:labelled_b]) if labelled_b > labelled_a else np.array([], dtype=int)
    if overlap.size:
        onset_idx = labelled_a + int(overlap[0])
        offset_idx = labelled_a + int(overlap[-1])
        while onset_idx > 0 and voiced[onset_idx - 1]:
            onset_idx -= 1
        while offset_idx + 1 < voiced.size and voiced[offset_idx + 1]:
            offset_idx += 1
    else:
        onset_idx = _first_voiced(voiced, prefer_from=labelled_a)
        offset_idx = _last_voiced(voiced, prefer_until=labelled_b)
        if onset_idx is None or offset_idx is None:
            return start, end
        # Cue missed the speech entirely: take the nearest voiced island only.
        while onset_idx > 0 and voiced[onset_idx - 1]:
            onset_idx -= 1
        while offset_idx + 1 < voiced.size and voiced[offset_idx + 1]:
            offset_idx += 1
    if offset_idx < onset_idx:
        return start, end
    acoustic_start = look_start + onset_idx * hop_s
    acoustic_end = min(duration, look_start + (offset_idx + 1) * hop_s)
    # Keep a tiny floor so a one-frame blip cannot collapse the line.
    if acoustic_end - acoustic_start < 0.08:
        return start, end
    return float(acoustic_start), float(acoustic_end)


def uncovered_speech_regions(
    regions: list[SpeechRegion],
    windows: list[tuple[float, float]],
    *,
    min_uncovered_s: float = 0.20,
    cover_ratio: float = 0.45,
) -> list[SpeechRegion]:
    """Return uncovered speech pieces after subtracting dialogue windows.

    Partially covered regions are not dropped wholesale: only the covered
    sub-intervals are removed, and leftover speech >= ``min_uncovered_s`` is
    kept so original vocals cannot leak into the mix.
    """
    leftover: list[SpeechRegion] = []
    cover = _merge_windows_local(windows)
    for region in regions:
        if region.duration <= 1e-6:
            continue
        pieces = _subtract_windows(region.start, region.end, cover)
        for start, end in pieces:
            if end - start >= min_uncovered_s:
                leftover.append(SpeechRegion(start, end))
        _ = cover_ratio  # retained for call-site compatibility
    return leftover


def _merge_windows_local(
    windows: list[tuple[float, float]],
    gap_s: float = 0.02,
) -> list[tuple[float, float]]:
    if not windows:
        return []
    ordered = sorted((float(a), float(b)) for a, b in windows if b > a)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + gap_s:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _subtract_windows(
    start: float,
    end: float,
    windows: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    pieces = [(float(start), float(end))]
    for cov_s, cov_e in windows:
        next_pieces: list[tuple[float, float]] = []
        for a, b in pieces:
            if cov_e <= a or cov_s >= b:
                next_pieces.append((a, b))
                continue
            if cov_s > a:
                next_pieces.append((a, min(b, cov_s)))
            if cov_e < b:
                next_pieces.append((max(a, cov_e), b))
        pieces = [(a, b) for a, b in next_pieces if b - a > 1e-4]
        if not pieces:
            break
    return pieces


def _close_short_gaps(voiced: np.ndarray, max_gap: int) -> np.ndarray:
    flags = np.asarray(voiced, dtype=bool).copy()
    if flags.size == 0 or max_gap <= 0:
        return flags
    n = flags.size
    i = 0
    while i < n:
        if flags[i]:
            i += 1
            continue
        j = i
        while j < n and not flags[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            flags[i:j] = True
        i = j
    return flags


def _merge_regions(regions: list[SpeechRegion], *, gap_s: float) -> list[SpeechRegion]:
    if not regions:
        return []
    ordered = sorted(regions, key=lambda r: r.start)
    merged = [ordered[0]]
    for region in ordered[1:]:
        prev = merged[-1]
        if region.start <= prev.end + gap_s:
            merged[-1] = SpeechRegion(prev.start, max(prev.end, region.end))
        else:
            merged.append(region)
    return merged


def _first_voiced(voiced: np.ndarray, *, prefer_from: int) -> int | None:
    idxs = np.flatnonzero(voiced)
    if idxs.size == 0:
        return None
    # Prefer the first voiced frame at or before the labelled start, else the
    # earliest voiced frame in the search window.
    before = idxs[idxs <= max(0, prefer_from)]
    if before.size:
        # Walk backward through a contiguous voiced run that reaches the label.
        run_start = int(before[-1])
        while run_start > 0 and voiced[run_start - 1]:
            run_start -= 1
        return run_start
    return int(idxs[0])


def _last_voiced(voiced: np.ndarray, *, prefer_until: int) -> int | None:
    idxs = np.flatnonzero(voiced)
    if idxs.size == 0:
        return None
    after = idxs[idxs >= min(voiced.size - 1, max(0, prefer_until - 1))]
    if after.size:
        run_end = int(after[0])
        while run_end + 1 < voiced.size and voiced[run_end + 1]:
            run_end += 1
        return run_end
    return int(idxs[-1])
