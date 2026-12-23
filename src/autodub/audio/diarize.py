"""Ungated acoustic speaker clustering and F0 gender guards.

Works with zero HF_TOKEN: voiced median F0, MFCC statistics, and spectral
proxies are enough to keep male, female, and child voices on distinct
speaker IDs when pyannote is unavailable or collapses to one speaker.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, to_mono
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

GENDER_MALE = "male"
GENDER_FEMALE = "female"
GENDER_CHILD = "child"
GENDER_UNKNOWN = "unknown"
KNOWN_GENDERS = {GENDER_MALE, GENDER_FEMALE, GENDER_CHILD, GENDER_UNKNOWN}

# Classification bands (Hz). Ambiguous 160–175 stays unknown.
MALE_MAX_HZ = 160.0
FEMALE_MIN_HZ = 175.0
CHILD_MIN_HZ = 255.0

# Hard split bands: never keep clearly male and clearly female in one cluster.
CLEAR_MALE_MAX_HZ = 155.0
CLEAR_FEMALE_MIN_HZ = 180.0

MIN_VOICED_S = 0.18
MIN_VOICED_FRAMES = 4
F0_MIN_HZ = 70.0
F0_MAX_HZ = 400.0
YIN_THRESHOLD = 0.15

# Within-gender agglomerative merge threshold on L2-normalised features.
WITHIN_GENDER_MERGE = 0.42


@dataclass
class SegmentAcoustics:
    median_f0_hz: float = 0.0
    f0_p10: float = 0.0
    f0_p90: float = 0.0
    f0_std: float = 0.0
    gender: str = GENDER_UNKNOWN
    voiced_frames: int = 0
    duration_s: float = 0.0
    spectral_centroid_hz: float = 0.0
    mfcc_mean: np.ndarray = field(default_factory=lambda: np.zeros(13, dtype=np.float32))
    mfcc_std: np.ndarray = field(default_factory=lambda: np.zeros(13, dtype=np.float32))
    feature: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=np.float32))


def classify_gender(
    median_f0_hz: float,
    *,
    duration_s: float = 1.0,
    voiced_frames: int = 8,
    f0_std: float = 0.0,
) -> str:
    """Map voiced median F0 to male / female / child / unknown."""
    f0 = float(median_f0_hz or 0.0)
    if f0 <= 0.0 or duration_s < MIN_VOICED_S or voiced_frames < MIN_VOICED_FRAMES:
        return GENDER_UNKNOWN
    # Very unstable tracks on short/noisy clips stay unknown.
    if f0_std > 90.0 and duration_s < 0.45:
        return GENDER_UNKNOWN
    if f0 <= MALE_MAX_HZ:
        return GENDER_MALE
    if f0 >= CHILD_MIN_HZ:
        return GENDER_CHILD
    if f0 >= FEMALE_MIN_HZ:
        return GENDER_FEMALE
    return GENDER_UNKNOWN


def genders_conflict(a: str, b: str) -> bool:
    """True when two labels are distinct known voice classes."""
    left = _norm_gender(a)
    right = _norm_gender(b)
    if left == GENDER_UNKNOWN or right == GENDER_UNKNOWN:
        return False
    return left != right


def estimate_clip_acoustics(clip: np.ndarray, sr: int) -> SegmentAcoustics:
    mono = to_mono(np.asarray(clip, dtype=np.float32))
    duration = float(mono.size) / float(sr) if sr else 0.0
    contour = yin_f0_contour(mono, sr)
    voiced = np.array([v for v in contour if v > 0.0], dtype=np.float32)
    median = float(np.median(voiced)) if voiced.size else 0.0
    p10 = float(np.percentile(voiced, 10)) if voiced.size else 0.0
    p90 = float(np.percentile(voiced, 90)) if voiced.size else 0.0
    std = float(np.std(voiced)) if voiced.size else 0.0
    gender = classify_gender(median, duration_s=duration, voiced_frames=int(voiced.size), f0_std=std)
    mfcc_mean, mfcc_std = _mfcc_stats(mono, sr)
    centroid = _spectral_centroid(mono, sr)
    feat = _feature_vector(median, p10, p90, std, centroid, mfcc_mean, mfcc_std)
    return SegmentAcoustics(
        median_f0_hz=median,
        f0_p10=p10,
        f0_p90=p90,
        f0_std=std,
        gender=gender,
        voiced_frames=int(voiced.size),
        duration_s=duration,
        spectral_centroid_hz=centroid,
        mfcc_mean=mfcc_mean,
        mfcc_std=mfcc_std,
        feature=feat,
    )


def estimate_wav_gender(path: Path | str) -> tuple[str, float]:
    try:
        audio, sr = load_wav(path)
        acoustics = estimate_clip_acoustics(to_mono(audio), sr)
        return acoustics.gender, acoustics.median_f0_hz
    except Exception:
        return GENDER_UNKNOWN, 0.0


def yin_f0_contour(
    mono: np.ndarray,
    sr: int,
    *,
    hop_s: float = 0.02,
    win_s: float = 0.04,
    fmin: float = F0_MIN_HZ,
    fmax: float = F0_MAX_HZ,
) -> list[float]:
    """YIN F0 tracker. Unvoiced frames are 0. Falls back to autocorrelation."""
    clip = to_mono(np.asarray(mono, dtype=np.float32))
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop * 2, int(round(win_s * sr)))
    if clip.size < win or sr <= 0:
        return [0.0]
    min_lag = max(2, int(sr / fmax))
    max_lag = min(win - 2, int(sr / fmin))
    if max_lag <= min_lag:
        return [0.0]
    contour: list[float] = []
    for start in range(0, max(1, clip.size - win + 1), hop):
        frame = clip[start : start + win]
        f0 = _yin_frame(frame, sr, min_lag, max_lag)
        if f0 <= 0.0:
            f0 = _autocorr_frame(frame, sr, min_lag, max_lag)
        contour.append(f0)
    return contour or [0.0]


def annotate_segment_genders(
    segments: list[DialogueSegment],
    mono: np.ndarray,
    sr: int,
) -> dict[str, SegmentAcoustics]:
    acoustics: dict[str, SegmentAcoustics] = {}
    for seg in segments:
        clip = _slice(mono, sr, seg.start, seg.end)
        info = estimate_clip_acoustics(clip, sr)
        acoustics[seg.id] = info
        if seg.is_dubbed:
            seg.median_f0_hz = round(float(info.median_f0_hz), 2)
            seg.gender = info.gender
        else:
            if not getattr(seg, "gender", None):
                seg.gender = GENDER_UNKNOWN
    return acoustics


def assign_speakers(
    segments: list[DialogueSegment],
    vocals_path: Path | str,
    *,
    collapsed_hint: bool | None = None,
) -> list[DialogueSegment]:
    """Annotate gender/F0 and keep male, female, and child on distinct speakers.

    Reclusters when pyannote is missing or produced a single speaker on audio
    with clearly distinct pitch bands. Always splits mixed-gender clusters.
    """
    path = Path(vocals_path)
    if not path.exists() or not segments:
        return segments
    audio, sr = load_wav(path)
    mono = to_mono(audio)
    acoustics = annotate_segment_genders(segments, mono, sr)
    dubbed = [s for s in segments if s.is_dubbed]
    if not dubbed:
        return segments

    unique = {s.speaker or "SPEAKER_00" for s in dubbed}
    collapsed = bool(collapsed_hint) if collapsed_hint is not None else len(unique) <= 1
    distinct_bands = _distinct_pitch_bands(dubbed)

    if collapsed and (distinct_bands or _feature_spread(dubbed, acoustics) > 0.55):
        logger.info(
            "Acoustic speaker clustering fallback: %s dubbed lines, unique_speakers=%s, distinct_pitch_bands=%s",
            len(dubbed),
            len(unique),
            distinct_bands,
        )
        _cluster_from_scratch(dubbed, acoustics)
    elif collapsed:
        # Single-gender / unvoiced material can stay on one speaker.
        for seg in dubbed:
            if not seg.speaker:
                seg.speaker = "SPEAKER_00"

    _split_mixed_gender_clusters(dubbed, acoustics)
    _attach_unknowns(dubbed, acoustics)
    _relabel_stable(dubbed)
    return segments


def speaker_summary(segments: list[DialogueSegment]) -> list[dict]:
    groups: dict[str, list[DialogueSegment]] = defaultdict(list)
    for seg in segments:
        if seg.is_dubbed:
            groups[seg.speaker or "SPEAKER_00"].append(seg)
    rows: list[dict] = []
    for speaker in sorted(groups):
        segs = groups[speaker]
        f0s = [float(s.median_f0_hz) for s in segs if float(s.median_f0_hz or 0.0) > 0.0]
        genders = [s.gender for s in segs if s.gender and s.gender != GENDER_UNKNOWN]
        gender = _majority(genders) if genders else GENDER_UNKNOWN
        rows.append(
            {
                "speaker": speaker,
                "gender": gender,
                "median_f0_hz": round(float(np.median(f0s)), 2) if f0s else 0.0,
                "lines": len(segs),
            }
        )
    return rows


def log_speaker_summary(segments: list[DialogueSegment]) -> list[dict]:
    rows = speaker_summary(segments)
    logger.info("Stage 3 speakers: %s found", len(rows))
    for row in rows:
        logger.info(
            "  %s gender=%s median_f0=%.1f Hz lines=%s",
            row["speaker"],
            row["gender"],
            float(row["median_f0_hz"]),
            row["lines"],
        )
    return rows


def gender_pure_segments(
    segs: list[DialogueSegment],
    speaker_gender: str | None = None,
) -> list[DialogueSegment]:
    """Keep clips that match the speaker gender / F0 band; drop outliers."""
    if not segs:
        return []
    gender = _norm_gender(speaker_gender) if speaker_gender else _majority(
        [s.gender for s in segs if s.gender and s.gender != GENDER_UNKNOWN]
    )
    f0s = [float(s.median_f0_hz) for s in segs if float(s.median_f0_hz or 0.0) > 0.0]
    median = float(np.median(f0s)) if f0s else 0.0
    kept: list[DialogueSegment] = []
    for seg in segs:
        g = _norm_gender(seg.gender)
        f0 = float(seg.median_f0_hz or 0.0)
        if gender != GENDER_UNKNOWN and g != GENDER_UNKNOWN and genders_conflict(gender, g):
            continue
        if gender == GENDER_MALE and f0 >= CLEAR_FEMALE_MIN_HZ:
            continue
        if gender in {GENDER_FEMALE, GENDER_CHILD} and 0.0 < f0 <= CLEAR_MALE_MAX_HZ:
            continue
        if gender == GENDER_FEMALE and f0 >= CHILD_MIN_HZ + 15.0:
            continue
        if gender == GENDER_CHILD and FEMALE_MIN_HZ <= f0 < CHILD_MIN_HZ - 20.0:
            continue
        if median > 0.0 and f0 > 0.0 and abs(f0 - median) > 55.0:
            continue
        kept.append(seg)
    return kept or [s for s in segs if not genders_conflict(gender, s.gender)] or list(segs)


def same_gender_ref_ok(line_gender: str, ref_gender: str) -> bool:
    return not genders_conflict(line_gender, ref_gender)


def _cluster_from_scratch(dubbed: list[DialogueSegment], acoustics: dict[str, SegmentAcoustics]) -> None:
    buckets: dict[str, list[DialogueSegment]] = defaultdict(list)
    for seg in dubbed:
        buckets[_norm_gender(seg.gender)].append(seg)

    next_id = 0
    assigned: dict[str, str] = {}
    # Known voice classes first so male/female/child never share an ID.
    for gender in (GENDER_MALE, GENDER_FEMALE, GENDER_CHILD):
        members = buckets.get(gender) or []
        if not members:
            continue
        for cluster in _cluster_within_gender(members, acoustics):
            speaker = f"SPEAKER_{next_id:02d}"
            next_id += 1
            for seg in cluster:
                assigned[seg.id] = speaker

    unknown = buckets.get(GENDER_UNKNOWN) or []
    known_centroids = _centroids_by_speaker(dubbed, acoustics, assigned)
    for seg in unknown:
        speaker = _nearest_speaker(seg, acoustics, known_centroids, allow_any=True)
        if speaker is None:
            speaker = f"SPEAKER_{next_id:02d}"
            next_id += 1
            known_centroids[speaker] = acoustics[seg.id].feature
        assigned[seg.id] = speaker

    for seg in dubbed:
        seg.speaker = assigned.get(seg.id, seg.speaker or "SPEAKER_00")


def _split_mixed_gender_clusters(
    dubbed: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
) -> None:
    by_speaker: dict[str, list[DialogueSegment]] = defaultdict(list)
    for seg in dubbed:
        by_speaker[seg.speaker or "SPEAKER_00"].append(seg)

    used = set(by_speaker)
    next_idx = _next_speaker_index(used)

    for speaker, segs in list(by_speaker.items()):
        buckets: dict[str, list[DialogueSegment]] = defaultdict(list)
        for seg in segs:
            buckets[_split_bucket(seg)].append(seg)
        present = [g for g in (GENDER_MALE, GENDER_FEMALE, GENDER_CHILD) if buckets.get(g)]
        if len(present) <= 1:
            continue
        logger.warning(
            "Gender guard: splitting mixed cluster %s into %s",
            speaker,
            ", ".join(present),
        )
        # Keep the original ID for the majority class; mint new IDs for the rest.
        majority = max(present, key=lambda g: (len(buckets[g]), -present.index(g)))
        suffix = {"male": "M", "female": "F", "child": "C"}
        for gender in present:
            if gender == majority:
                target = speaker
            else:
                candidate = f"{speaker}_{suffix[gender]}"
                if candidate in used:
                    candidate = f"SPEAKER_{next_idx:02d}"
                    next_idx += 1
                target = candidate
                used.add(target)
            for seg in buckets[gender]:
                seg.speaker = target
        # Ambiguous / unknown lines stay with the nearest gender-pure sibling.
        for seg in buckets.get(GENDER_UNKNOWN) or []:
            nearest = _nearest_among(seg, [s for s in segs if s.gender != GENDER_UNKNOWN], acoustics)
            if nearest is not None:
                seg.speaker = nearest.speaker


def _attach_unknowns(dubbed: list[DialogueSegment], acoustics: dict[str, SegmentAcoustics]) -> None:
    labeled = [s for s in dubbed if _norm_gender(s.gender) != GENDER_UNKNOWN]
    if not labeled:
        return
    centroids = _centroids_by_speaker(labeled, acoustics, {s.id: s.speaker for s in labeled})
    for seg in dubbed:
        if _norm_gender(seg.gender) != GENDER_UNKNOWN:
            continue
        speaker = _nearest_speaker(seg, acoustics, centroids, allow_any=True)
        if speaker:
            seg.speaker = speaker


def _relabel_stable(dubbed: list[DialogueSegment]) -> None:
    """Keep existing IDs when they are already gender-pure; only fill blanks."""
    for seg in dubbed:
        if not seg.speaker:
            seg.speaker = "SPEAKER_00"
        seg.gender = _norm_gender(seg.gender)


def _cluster_within_gender(
    members: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
) -> list[list[DialogueSegment]]:
    if len(members) <= 1:
        return [members]
    # Agglomerative clustering with average linkage; never crosses gender
    # because the caller already bucketed by gender.
    clusters: list[list[DialogueSegment]] = [[m] for m in members]
    feats = {m.id: acoustics[m.id].feature for m in members}

    def cluster_feat(cluster: list[DialogueSegment]) -> np.ndarray:
        stacked = np.stack([feats[s.id] for s in cluster], axis=0)
        vec = np.mean(stacked, axis=0)
        norm = float(np.linalg.norm(vec)) or 1.0
        return (vec / norm).astype(np.float32)

    while len(clusters) > 1:
        best = None
        best_d = 1e9
        for i in range(len(clusters)):
            fi = cluster_feat(clusters[i])
            for j in range(i + 1, len(clusters)):
                d = float(np.linalg.norm(fi - cluster_feat(clusters[j])))
                if d < best_d:
                    best_d = d
                    best = (i, j)
        if best is None or best_d > WITHIN_GENDER_MERGE:
            break
        i, j = best
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    clusters.sort(key=lambda c: min(s.start for s in c))
    return clusters


def _distinct_pitch_bands(dubbed: list[DialogueSegment]) -> bool:
    genders = {_norm_gender(s.gender) for s in dubbed}
    known = genders & {GENDER_MALE, GENDER_FEMALE, GENDER_CHILD}
    if len(known) >= 2:
        return True
    f0s = [float(s.median_f0_hz) for s in dubbed if float(s.median_f0_hz or 0.0) > 0.0]
    if len(f0s) < 2:
        return False
    return (max(f0s) - min(f0s)) >= 50.0 and min(f0s) <= MALE_MAX_HZ and max(f0s) >= FEMALE_MIN_HZ


def _feature_spread(dubbed: list[DialogueSegment], acoustics: dict[str, SegmentAcoustics]) -> float:
    feats = [acoustics[s.id].feature for s in dubbed if s.id in acoustics]
    if len(feats) < 2:
        return 0.0
    stacked = np.stack(feats, axis=0)
    centroid = np.mean(stacked, axis=0)
    return float(np.mean(np.linalg.norm(stacked - centroid, axis=1)))


def _split_bucket(seg: DialogueSegment) -> str:
    gender = _norm_gender(seg.gender)
    f0 = float(seg.median_f0_hz or 0.0)
    if gender == GENDER_MALE or (0.0 < f0 <= CLEAR_MALE_MAX_HZ):
        return GENDER_MALE
    if gender == GENDER_CHILD or f0 >= CHILD_MIN_HZ:
        return GENDER_CHILD
    if gender == GENDER_FEMALE or f0 >= CLEAR_FEMALE_MIN_HZ:
        return GENDER_FEMALE
    return GENDER_UNKNOWN


def _centroids_by_speaker(
    segs: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
    assigned: dict[str, str],
) -> dict[str, np.ndarray]:
    buckets: dict[str, list[np.ndarray]] = defaultdict(list)
    for seg in segs:
        speaker = assigned.get(seg.id, seg.speaker)
        if speaker and seg.id in acoustics:
            buckets[speaker].append(acoustics[seg.id].feature)
    out: dict[str, np.ndarray] = {}
    for speaker, feats in buckets.items():
        vec = np.mean(np.stack(feats, axis=0), axis=0)
        norm = float(np.linalg.norm(vec)) or 1.0
        out[speaker] = (vec / norm).astype(np.float32)
    return out


def _nearest_speaker(
    seg: DialogueSegment,
    acoustics: dict[str, SegmentAcoustics],
    centroids: dict[str, np.ndarray],
    *,
    allow_any: bool,
) -> str | None:
    feat = acoustics.get(seg.id)
    if feat is None or not centroids:
        return None
    best = None
    best_d = 1e9
    for speaker, centroid in centroids.items():
        d = float(np.linalg.norm(feat.feature - centroid))
        if d < best_d:
            best_d = d
            best = speaker
    if best is None:
        return None
    if allow_any or best_d < 0.85:
        return best
    return None


def _nearest_among(
    seg: DialogueSegment,
    candidates: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
) -> DialogueSegment | None:
    feat = acoustics.get(seg.id)
    if feat is None or not candidates:
        return None
    best = None
    best_d = 1e9
    for other in candidates:
        info = acoustics.get(other.id)
        if info is None:
            continue
        d = float(np.linalg.norm(feat.feature - info.feature))
        if d < best_d:
            best_d = d
            best = other
    return best


def _next_speaker_index(used: set[str]) -> int:
    highest = -1
    for name in used:
        if name.startswith("SPEAKER_"):
            tail = name.split("_")[1] if "_" in name else ""
            digits = "".join(ch for ch in tail if ch.isdigit())
            if digits:
                highest = max(highest, int(digits))
    return highest + 1


def _yin_frame(frame: np.ndarray, sr: int, min_lag: int, max_lag: int) -> float:
    if frame.size < max_lag + 2:
        return 0.0
    windowed = frame.astype(np.float32)
    windowed = windowed - float(np.mean(windowed))
    energy = float(np.dot(windowed, windowed))
    if energy < 1e-6:
        return 0.0
    # Difference function d(tau).
    max_lag = min(max_lag, windowed.size - 1)
    d = np.zeros(max_lag + 1, dtype=np.float64)
    for tau in range(1, max_lag + 1):
        delta = windowed[: windowed.size - tau] - windowed[tau:]
        d[tau] = float(np.dot(delta, delta))
    # Cumulative mean normalised difference.
    cmnd = np.ones_like(d)
    running = 0.0
    for tau in range(1, max_lag + 1):
        running += d[tau]
        cmnd[tau] = d[tau] * tau / (running + 1e-12)
    tau = None
    for candidate in range(min_lag, max_lag + 1):
        if cmnd[candidate] < YIN_THRESHOLD:
            while candidate + 1 <= max_lag and cmnd[candidate + 1] < cmnd[candidate]:
                candidate += 1
            tau = candidate
            break
    if tau is None:
        region = cmnd[min_lag : max_lag + 1]
        if region.size == 0:
            return 0.0
        rel = int(np.argmin(region))
        if float(region[rel]) > 0.45:
            return 0.0
        tau = min_lag + rel
    # Parabolic interpolation around tau.
    if 1 <= tau < max_lag:
        s0, s1, s2 = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = 2.0 * (2.0 * s1 - s2 - s0)
        if abs(denom) > 1e-12:
            tau = tau + (s2 - s0) / denom
    if tau <= 0:
        return 0.0
    f0 = float(sr) / float(tau)
    if f0 < F0_MIN_HZ or f0 > F0_MAX_HZ:
        return 0.0
    return f0


def _autocorr_frame(frame: np.ndarray, sr: int, min_lag: int, max_lag: int) -> float:
    if frame.size < max_lag + 2:
        return 0.0
    windowed = frame * np.hanning(frame.size).astype(np.float32)
    windowed = windowed - float(np.mean(windowed))
    energy = float(np.dot(windowed, windowed))
    if energy < 1e-6:
        return 0.0
    corr = np.correlate(windowed, windowed, mode="full")[frame.size - 1 :]
    corr = corr / (corr[0] + 1e-8)
    region = corr[min_lag : max_lag + 1]
    if region.size == 0:
        return 0.0
    peak_i = int(np.argmax(region))
    if float(region[peak_i]) < 0.35:
        return 0.0
    lag = min_lag + peak_i
    if lag <= 0:
        return 0.0
    f0 = float(sr) / float(lag)
    if f0 < F0_MIN_HZ or f0 > F0_MAX_HZ:
        return 0.0
    return f0


def _mfcc_stats(mono: np.ndarray, sr: int, n_mfcc: int = 13, n_mels: int = 26) -> tuple[np.ndarray, np.ndarray]:
    zeros = np.zeros(n_mfcc, dtype=np.float32)
    if mono.size < 64 or sr <= 0:
        return zeros, zeros
    n_fft = 512 if sr >= 16000 else 256
    hop = max(1, int(0.02 * sr))
    win = min(n_fft, max(hop * 2, int(0.04 * sr)))
    frames = []
    for start in range(0, max(1, mono.size - win + 1), hop):
        frame = mono[start : start + win]
        if frame.size < win:
            frame = np.pad(frame, (0, win - frame.size))
        frames.append(frame * np.hanning(win).astype(np.float32))
        if len(frames) >= 80:
            break
    if not frames:
        return zeros, zeros
    spec = np.abs(np.fft.rfft(np.stack(frames, axis=0), n=n_fft)) ** 2
    mel = _mel_filterbank(sr, n_fft, n_mels) @ spec.T
    log_mel = np.log(mel + 1e-8)
    mfcc = _dct(log_mel, n_mfcc)
    return mfcc.mean(axis=1).astype(np.float32), mfcc.std(axis=1).astype(np.float32)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    mels = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz = np.array([mel_to_hz(m) for m in mels], dtype=np.float32)
    bins = np.clip(np.floor((n_fft + 1) * hz / sr).astype(int), 0, n_freqs - 1)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        if center == left:
            center += 1
        if right == center:
            right += 1
        for j in range(left, min(center, n_freqs)):
            fb[i, j] = (j - left) / max(1, center - left)
        for j in range(center, min(right, n_freqs)):
            fb[i, j] = (right - j) / max(1, right - center)
    return fb


def _dct(log_mel: np.ndarray, n_mfcc: int) -> np.ndarray:
    n_mels = log_mel.shape[0]
    n = np.arange(n_mels, dtype=np.float32)
    basis = np.cos(np.pi / n_mels * np.outer(np.arange(n_mfcc, dtype=np.float32), n + 0.5))
    return basis @ log_mel


def _spectral_centroid(mono: np.ndarray, sr: int) -> float:
    if mono.size < 32 or sr <= 0:
        return 0.0
    window = mono[: min(mono.size, sr * 2)].astype(np.float32)
    spec = np.abs(np.fft.rfft(window * np.hanning(window.size).astype(np.float32)))
    freqs = np.fft.rfftfreq(window.size, d=1.0 / sr)
    denom = float(np.sum(spec)) or 1.0
    return float(np.sum(freqs * spec) / denom)


def _feature_vector(
    median: float,
    p10: float,
    p90: float,
    std: float,
    centroid: float,
    mfcc_mean: np.ndarray,
    mfcc_std: np.ndarray,
) -> np.ndarray:
    parts = [
        np.array(
            [
                median / 400.0,
                p10 / 400.0,
                p90 / 400.0,
                std / 80.0,
                centroid / 4000.0,
            ],
            dtype=np.float32,
        ),
        (mfcc_mean / 40.0).astype(np.float32),
        (mfcc_std / 20.0).astype(np.float32),
    ]
    vec = np.concatenate(parts)
    # Emphasise pitch so male/female bands stay far apart even before the
    # hard gender partition.
    vec[0:3] *= 2.4
    norm = float(np.linalg.norm(vec)) or 1.0
    return (vec / norm).astype(np.float32)


def _slice(mono: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    return mono[a:b].copy()


def _norm_gender(value: str | None) -> str:
    gender = str(value or GENDER_UNKNOWN).strip().lower()
    return gender if gender in KNOWN_GENDERS else GENDER_UNKNOWN


def _majority(values: list[str]) -> str:
    if not values:
        return GENDER_UNKNOWN
    counts: dict[str, int] = defaultdict(int)
    for item in values:
        counts[_norm_gender(item)] += 1
    return max(counts, key=lambda k: (counts[k], k != GENDER_UNKNOWN))
