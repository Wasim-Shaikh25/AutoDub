"""Ungated acoustic speaker clustering and F0 gender guards.

Works with zero HF_TOKEN: voiced median F0, MFCC statistics, and spectral
proxies are enough to keep male, female, and child voices on distinct
speaker IDs when pyannote is unavailable or collapses to one speaker.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, to_mono
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

# Gender / F0 only needs a short voiced window. Cluster refs are 6–12s; analysing
# the full clip with a Python YIN loop is what stalled Stage 5.
ANALYSIS_MAX_S = 2.5
ANALYSIS_TARGET_SR = 16000

GENDER_MALE = "male"
GENDER_FEMALE = "female"
GENDER_CHILD = "child"
GENDER_UNKNOWN = "unknown"
KNOWN_GENDERS = {GENDER_MALE, GENDER_FEMALE, GENDER_CHILD, GENDER_UNKNOWN}

# Classification bands (Hz). Ambiguous 160–175 stays unknown.
MALE_MAX_HZ = 160.0
FEMALE_MIN_HZ = 175.0
# Adult high-pitched female speech often sits at 255–290 Hz. Child is only
# assigned when F0 is consistently very high AND spectral cues support it.
CHILD_MIN_HZ = 300.0
CHILD_F0_P10_MIN_HZ = 280.0
CHILD_CENTROID_MIN_HZ = 1700.0
CHILD_HIGHBAND_MIN = 0.08
CHILD_HIGHBAND_HZ = 3000.0

# Hard split bands: never keep clearly male and clearly female in one cluster.
CLEAR_MALE_MAX_HZ = 155.0
CLEAR_FEMALE_MIN_HZ = 180.0

# Minority gender class needs this much speech before it may split a speaker cluster.
MIN_SPLIT_MINORITY_S = 1.5
MIN_SPLIT_SINGLE_LINE_S = 2.0
MIN_VOICED_S = 0.18
MIN_VOICED_FRAMES = 4
# Short shouts do not carry enough clean speech to lock gender or identity.
GENDER_LOCK_MIN_S = 0.90
FRAGMENT_SPEAKER_MAX_S = 2.4
FRAGMENT_SPEAKER_MAX_LINES = 2
TARGET_SPEAKER_MIN = 6
TARGET_SPEAKER_MAX = 10
CONSOLIDATE_FEATURE_DIST = 0.42
CONSOLIDATE_F0_GAP_HZ = 38.0
F0_MIN_HZ = 70.0
F0_MAX_HZ = 400.0
YIN_THRESHOLD = 0.15

# Within-gender agglomerative merge threshold on L2-normalised features.
# Tight enough that distinct same-gender actors stay in separate clusters.
WITHIN_GENDER_MERGE = 0.26
WITHIN_GENDER_F0_GAP_HZ = 32.0

_WAV_CACHE_LOCK = threading.Lock()
_WAV_GENDER_CACHE: dict[tuple[str, int, int], tuple[str, float]] = {}
_WAV_ACOUSTICS_CACHE: dict[tuple[str, int, int], "SegmentAcoustics"] = {}
_GENDER_COMPUTE_COUNT = 0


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
    highband_ratio: float = 0.0
    mfcc_mean: np.ndarray = field(default_factory=lambda: np.zeros(13, dtype=np.float32))
    mfcc_std: np.ndarray = field(default_factory=lambda: np.zeros(13, dtype=np.float32))
    feature: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=np.float32))


def classify_gender(
    median_f0_hz: float,
    *,
    duration_s: float = 1.0,
    voiced_frames: int = 8,
    f0_std: float = 0.0,
    f0_p10: float = 0.0,
    spectral_centroid_hz: float = 0.0,
    highband_ratio: float = 0.0,
) -> str:
    """Map voiced median F0 to male / female / child / unknown.

    High F0 alone is not enough for ``child``: adult female speech often sits
    at or above 255 Hz, so child needs more than 300 Hz. Child requires consistently very high F0 plus
    formant / spectral-centroid support.
    """
    f0 = float(median_f0_hz or 0.0)
    if f0 <= 0.0 or duration_s < MIN_VOICED_S or voiced_frames < MIN_VOICED_FRAMES:
        return GENDER_UNKNOWN
    # Very unstable tracks on short/noisy clips stay unknown.
    if f0_std > 90.0 and duration_s < 0.45:
        return GENDER_UNKNOWN
    if f0 <= MALE_MAX_HZ:
        return GENDER_MALE
    if f0 >= FEMALE_MIN_HZ:
        if _is_child_voice(
            f0,
            f0_p10=f0_p10,
            spectral_centroid_hz=spectral_centroid_hz,
            highband_ratio=highband_ratio,
        ):
            return GENDER_CHILD
        return GENDER_FEMALE
    return GENDER_UNKNOWN


def _is_child_voice(
    median_f0_hz: float,
    *,
    f0_p10: float = 0.0,
    spectral_centroid_hz: float = 0.0,
    highband_ratio: float = 0.0,
) -> bool:
    if float(median_f0_hz) < CHILD_MIN_HZ:
        return False
    p10 = float(f0_p10 or 0.0)
    if p10 > 0.0 and p10 < CHILD_F0_P10_MIN_HZ:
        return False
    centroid_ok = float(spectral_centroid_hz or 0.0) >= CHILD_CENTROID_MIN_HZ
    band_ok = float(highband_ratio or 0.0) >= CHILD_HIGHBAND_MIN
    return bool(centroid_ok and band_ok)


def genders_conflict(a: str, b: str) -> bool:
    """True when two labels are distinct known voice classes."""
    left = _norm_gender(a)
    right = _norm_gender(b)
    if left == GENDER_UNKNOWN or right == GENDER_UNKNOWN:
        return False
    return left != right


def estimate_clip_acoustics(clip: np.ndarray, sr: int) -> SegmentAcoustics:
    mono, sr = prepare_analysis_audio(clip, sr)
    duration = float(mono.size) / float(sr) if sr else 0.0
    contour = yin_f0_contour(mono, sr)
    voiced = np.array([v for v in contour if v > 0.0], dtype=np.float32)
    median = float(np.median(voiced)) if voiced.size else 0.0
    p10 = float(np.percentile(voiced, 10)) if voiced.size else 0.0
    p90 = float(np.percentile(voiced, 90)) if voiced.size else 0.0
    std = float(np.std(voiced)) if voiced.size else 0.0
    mfcc_mean, mfcc_std = _mfcc_stats(mono, sr)
    centroid = _spectral_centroid(mono, sr)
    highband = _highband_ratio(mono, sr)
    gender = classify_gender(
        median,
        duration_s=duration,
        voiced_frames=int(voiced.size),
        f0_std=std,
        f0_p10=p10,
        spectral_centroid_hz=centroid,
        highband_ratio=highband,
    )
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
        highband_ratio=highband,
        mfcc_mean=mfcc_mean,
        mfcc_std=mfcc_std,
        feature=feat,
    )


def wav_cache_key(path: Path | str) -> tuple[str, int, int] | None:
    try:
        resolved = Path(path).resolve()
        stat = resolved.stat()
        mtime_ns = int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)))
        return str(resolved), mtime_ns, int(stat.st_size)
    except OSError:
        return None


def clear_wav_analysis_cache() -> None:
    global _GENDER_COMPUTE_COUNT
    with _WAV_CACHE_LOCK:
        _WAV_GENDER_CACHE.clear()
        _WAV_ACOUSTICS_CACHE.clear()
        _GENDER_COMPUTE_COUNT = 0


def gender_compute_count() -> int:
    with _WAV_CACHE_LOCK:
        return int(_GENDER_COMPUTE_COUNT)


def estimate_wav_acoustics(path: Path | str) -> SegmentAcoustics:
    global _GENDER_COMPUTE_COUNT
    key = wav_cache_key(path)
    if key is not None:
        with _WAV_CACHE_LOCK:
            cached = _WAV_ACOUSTICS_CACHE.get(key)
        if cached is not None:
            return cached
    audio, sr = load_wav(path)
    acoustics = estimate_clip_acoustics(to_mono(audio), sr)
    with _WAV_CACHE_LOCK:
        _GENDER_COMPUTE_COUNT += 1
        if key is not None:
            _WAV_ACOUSTICS_CACHE[key] = acoustics
            _WAV_GENDER_CACHE[key] = (acoustics.gender, acoustics.median_f0_hz)
    return acoustics


def estimate_wav_gender(path: Path | str) -> tuple[str, float]:
    global _GENDER_COMPUTE_COUNT
    key = wav_cache_key(path)
    if key is not None:
        with _WAV_CACHE_LOCK:
            cached = _WAV_GENDER_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        acoustics = estimate_wav_acoustics(path)
        return acoustics.gender, acoustics.median_f0_hz
    except Exception:
        result = (GENDER_UNKNOWN, 0.0)
        with _WAV_CACHE_LOCK:
            _GENDER_COMPUTE_COUNT += 1
            if key is not None:
                _WAV_GENDER_CACHE[key] = result
        return result


def warm_wav_analysis_cache(paths: list[Path | str]) -> None:
    """Analyse each unique reference clip once before a parallel Stage 5 prep."""
    seen: set[str] = set()
    for path in paths:
        if path is None:
            continue
        resolved = str(Path(path))
        if resolved in seen:
            continue
        seen.add(resolved)
        if Path(path).exists():
            estimate_wav_gender(path)


def prepare_analysis_audio(
    clip: np.ndarray,
    sr: int,
    *,
    max_s: float = ANALYSIS_MAX_S,
    target_sr: int = ANALYSIS_TARGET_SR,
) -> tuple[np.ndarray, int]:
    """Cap the analysis window and downsample so F0/MFCC stay cheap on 44.1 kHz refs."""
    mono = to_mono(np.asarray(clip, dtype=np.float32))
    if sr <= 0 or mono.size == 0:
        return mono, max(1, int(sr or target_sr))
    max_n = max(1, int(round(float(max_s) * sr)))
    if mono.size > max_n:
        mono = _loudest_window(mono, max_n)
    if sr != int(target_sr):
        mono = _resample_linear(mono, sr, int(target_sr))
        sr = int(target_sr)
    return mono.astype(np.float32), int(sr)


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
    cuda_contour = _cuda_yin_f0_contour(clip, sr, hop, win, min_lag, max_lag)
    if cuda_contour is not None:
        return cuda_contour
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
    if not segments:
        return acoustics

    def _one(seg: DialogueSegment) -> tuple[str, SegmentAcoustics]:
        clip = _slice(mono, sr, seg.start, seg.end)
        return seg.id, estimate_clip_acoustics(clip, sr)

    workers = 1
    try:
        from autodub.gpu import cpu_prep_workers

        workers = cpu_prep_workers(pending=len(segments))
    except Exception:
        workers = 1
    if workers == 1 or len(segments) == 1:
        rows = [_one(seg) for seg in segments]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage3-f0") as pool:
            rows = list(pool.map(_one, segments))
    by_id = {seg.id: seg for seg in segments}
    for seg_id, info in rows:
        acoustics[seg_id] = info
        seg = by_id[seg_id]
        if seg.is_dubbed:
            seg.median_f0_hz = round(float(info.median_f0_hz), 2)
            # 0.5s shouts stay unknown so they cannot mint a new speaker ID.
            if float(seg.duration) < GENDER_LOCK_MIN_S:
                seg.gender = GENDER_UNKNOWN
            else:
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
    evidence_out: dict | None = None,
    estimate_age: bool = True,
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

    if collapsed:
        logger.info(
            "Acoustic speaker clustering fallback: %s dubbed lines, unique_speakers=%s, distinct_pitch_bands=%s",
            len(dubbed),
            len(unique),
            distinct_bands,
        )
        _cluster_from_scratch(dubbed, acoustics)

    _split_mixed_gender_clusters(dubbed, acoustics)
    _split_same_gender_clusters(dubbed, acoustics)
    _attach_unknowns(dubbed, acoustics)
    _reattach_short_fragments(dubbed)
    consolidate_fragmented_speakers(dubbed, acoustics)
    lock_speaker_genders(dubbed, acoustics, mono, sr)
    locked = _confident_f0_locks(dubbed)
    _fuse_genders(dubbed, mono, sr, evidence_out, estimate_age=estimate_age)
    preserve_f0_gender_locks(dubbed, locked, evidence=evidence_out)
    _relabel_stable(dubbed)
    return segments


def _fuse_genders(
    dubbed: list[DialogueSegment],
    mono: np.ndarray,
    sr: int,
    evidence_out: dict | None,
    *,
    estimate_age: bool = True,
) -> None:
    """Cross-check the pitch-only gender with formant and text evidence per speaker."""
    from autodub.audio.speaker_evidence import fuse_all_speakers

    groups = _speaker_groups(dubbed)
    f0_by_speaker: dict[str, tuple[str, float]] = {}
    for speaker, segs in groups.items():
        known = [_norm_gender(s.gender) for s in segs if _norm_gender(s.gender) != GENDER_UNKNOWN]
        f0s = [float(s.median_f0_hz) for s in segs if float(s.median_f0_hz or 0.0) > 0.0]
        f0_by_speaker[speaker] = (_majority(known) if known else GENDER_UNKNOWN, float(np.median(f0s)) if f0s else 0.0)
    decisions = fuse_all_speakers(groups, mono, sr, f0_by_speaker=f0_by_speaker)
    if evidence_out is not None:
        evidence_out.update({speaker: d.to_dict() for speaker, d in decisions.items()})
    if not estimate_age:
        # "Off" means off: also clear any age left on the segments by an earlier run.
        for seg in dubbed:
            seg.age_group = "unknown"
        return
    from autodub.audio.speaker_age import fuse_all_ages

    ages = fuse_all_ages(groups, mono, sr)
    if evidence_out is not None:
        for speaker, decision in ages.items():
            evidence_out.setdefault(speaker, {})["age"] = decision.to_dict()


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


def _reattach_short_fragments(dubbed: list[DialogueSegment], *, neighbor_s: float = 1.6) -> None:
    """Give 0.5s shouts the speaker of a nearby longer line instead of a new ID."""
    ordered = sorted(dubbed, key=lambda seg: seg.start)
    for seg in ordered:
        if float(seg.duration) >= GENDER_LOCK_MIN_S:
            continue
        neighbors = [
            other
            for other in ordered
            if other.id != seg.id
            and float(other.duration) >= GENDER_LOCK_MIN_S
            and min(abs(other.end - seg.start), abs(seg.end - other.start), abs(other.start - seg.start)) <= neighbor_s
        ]
        if not neighbors:
            continue
        nearest = min(
            neighbors,
            key=lambda other: min(abs(other.end - seg.start), abs(seg.end - other.start), abs(other.start - seg.start)),
        )
        seg.speaker = nearest.speaker
        if _norm_gender(nearest.gender) != GENDER_UNKNOWN:
            seg.gender = nearest.gender


def consolidate_fragmented_speakers(
    dubbed: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
    *,
    max_speakers: int = TARGET_SPEAKER_MAX,
) -> None:
    """Merge 1–2s fragment clusters into nearby same-gender characters.

    Over-split diarization (dozens of IDs on a 10-minute clip) leaves too
    little clean speech to lock gender or clone a stable voice. Tiny clusters
    are absorbed into the nearest same-gender speaker that has longer speech.
    """
    if len(dubbed) < 2:
        return
    changed = True
    guard = 0
    while changed and guard < 8:
        guard += 1
        changed = False
        groups = _speaker_groups(dubbed)
        if len(groups) <= 1:
            break
        stats = {speaker: _cluster_stats(segs, acoustics) for speaker, segs in groups.items()}
        # Absorb fragment clusters first, then collapse toward a realistic cast
        # size when same-gender centroids are still close.
        for speaker, segs in list(groups.items()):
            info = stats[speaker]
            fragment = (
                info["duration_s"] <= FRAGMENT_SPEAKER_MAX_S
                or info["lines"] <= FRAGMENT_SPEAKER_MAX_LINES
                and info["duration_s"] < 4.0
            )
            if not fragment:
                continue
            target = _nearest_consolidatable_speaker(speaker, stats, allow_any_size=True)
            if target is None or target == speaker:
                continue
            # Only absorb into a neighbour with more clean speech so two
            # fragments cannot swap IDs and undo each other in one pass.
            if stats[target]["duration_s"] + 1e-6 < info["duration_s"]:
                continue
            if (
                abs(stats[target]["duration_s"] - info["duration_s"]) <= 1e-6
                and target > speaker
            ):
                continue
            logger.info(
                "Consolidating fragment speaker %s (%s lines, %.2fs) into %s",
                speaker,
                info["lines"],
                info["duration_s"],
                target,
            )
            for seg in segs:
                seg.speaker = target
            changed = True
            break
        if changed:
            continue
        groups = _speaker_groups(dubbed)
        if len(groups) <= int(max_speakers):
            break
        stats = {speaker: _cluster_stats(segs, acoustics) for speaker, segs in groups.items()}
        # Merge the closest same-gender pair until we are near a TV-cast size.
        best_pair = None
        best_d = 1e9
        speakers = list(stats)
        for i, left in enumerate(speakers):
            for right in speakers[i + 1 :]:
                if genders_conflict(stats[left]["gender"], stats[right]["gender"]):
                    continue
                dist = _centroid_distance(stats[left], stats[right])
                if dist < best_d:
                    best_d = dist
                    best_pair = (left, right)
        if best_pair is None or best_d > CONSOLIDATE_FEATURE_DIST * 1.35:
            break
        keep, drop = best_pair
        if stats[drop]["duration_s"] > stats[keep]["duration_s"]:
            keep, drop = drop, keep
        logger.info(
            "Consolidating speaker %s into %s (cast size %s, dist=%.3f)",
            drop,
            keep,
            len(groups),
            best_d,
        )
        for seg in groups[drop]:
            seg.speaker = keep
        changed = True


def _confident_f0_locks(dubbed: list[DialogueSegment]) -> dict[str, str]:
    """Speakers whose median F0 clearly sits in the female or male band."""
    locks: dict[str, str] = {}
    for speaker, segs in _speaker_groups(dubbed).items():
        f0s = [float(s.median_f0_hz) for s in segs if float(s.median_f0_hz or 0.0) > 0.0]
        if not f0s:
            continue
        median = float(np.median(f0s))
        child_lines = sum(1 for s in segs if (s.gender or "") == "child")
        if child_lines and child_lines >= max(1, (len(segs) + 1) // 2):
            locks[speaker] = "child"
        elif median >= 185.0:
            locks[speaker] = "female"
        elif 0.0 < median <= 150.0:
            locks[speaker] = "male"
    return locks


def preserve_f0_gender_locks(
    segments: list[DialogueSegment],
    locks: dict[str, str] | None = None,
    evidence: dict | None = None,
) -> None:
    """Restore an F0 lock only when fusion is unsure or already agrees with it."""
    chosen = locks if locks is not None else _confident_f0_locks([s for s in segments if s.is_dubbed])
    applied: dict[str, str] = {}
    for speaker, gender in chosen.items():
        info = (evidence or {}).get(speaker) or {}
        fused = str(info.get("gender") or "").strip().lower()
        confidence = float(info.get("confidence") or 0.0)
        if fused and fused != gender and confidence >= 0.8 and not info.get("review"):
            logger.info(
                "Keeping fused gender %s for %s; F0 lock %s was not applied (confidence %.2f)",
                fused,
                speaker,
                gender,
                confidence,
            )
            continue
        if fused and fused != gender:
            logger.info("F0 lock overrode low-confidence fusion for %s: %s -> %s", speaker, fused, gender)
            if evidence is not None:
                updated = dict(info)
                updated["gender"] = gender
                updated["f0_lock"] = gender
                evidence[speaker] = updated
        applied[speaker] = gender
    for seg in segments:
        gender = applied.get(seg.speaker or "")
        if not gender or not seg.is_dubbed:
            continue
        if (seg.gender or "") == "child" and gender == "female":
            continue
        seg.gender = gender


def lock_speaker_genders(
    dubbed: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
    mono: np.ndarray,
    sr: int,
) -> None:
    """Lock one gender per speaker from that speaker's longer clean speech."""
    groups = _speaker_groups(dubbed)
    for speaker, segs in groups.items():
        clean = [seg for seg in segs if float(seg.duration) >= GENDER_LOCK_MIN_S]
        source = clean or segs
        pieces: list[np.ndarray] = []
        total = 0.0
        for seg in sorted(source, key=lambda item: item.duration, reverse=True):
            clip = _slice(mono, sr, seg.start, seg.end)
            if clip.size == 0:
                continue
            pieces.append(clip)
            total += float(clip.size) / float(sr or 1)
            if total >= 6.0:
                break
        gender = GENDER_UNKNOWN
        median_f0 = 0.0
        if pieces:
            joined = np.concatenate(pieces)
            info = estimate_clip_acoustics(joined, sr)
            gender = info.gender
            median_f0 = float(info.median_f0_hz)
        if gender == GENDER_UNKNOWN:
            known = [
                _norm_gender(seg.gender)
                for seg in source
                if _norm_gender(seg.gender) != GENDER_UNKNOWN
            ]
            gender = _majority(known) if known else GENDER_UNKNOWN
        for seg in segs:
            if gender != GENDER_UNKNOWN:
                # Keep a clearly conflicting long line from being rewritten;
                # short fragments inherit the locked speaker gender.
                if (
                    float(seg.duration) >= GENDER_LOCK_MIN_S
                    and genders_conflict(seg.gender, gender)
                    and float(seg.duration) >= 1.6
                ):
                    continue
                seg.gender = gender
            if median_f0 > 0.0 and (float(seg.median_f0_hz or 0.0) <= 0.0 or float(seg.duration) < GENDER_LOCK_MIN_S):
                seg.median_f0_hz = round(median_f0, 2)
        logger.info(
            "Gender lock %s -> %s (clean_lines=%s, f0=%.1f Hz)",
            speaker,
            gender,
            len(clean),
            median_f0,
        )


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
        if gender == GENDER_FEMALE and f0 >= CHILD_MIN_HZ + 20.0:
            continue
        if gender == GENDER_CHILD and FEMALE_MIN_HZ <= f0 < CHILD_MIN_HZ - 15.0:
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
        # A shouted or whispered line must not mint a new speaker: only split off a
        # minority class that has real evidence (several lines or several seconds).
        if len(present) > 1:
            major = max(present, key=lambda g: sum(x.duration for x in buckets[g]))
            keep = [major]
            for g in present:
                if g == major:
                    continue
                lines = buckets[g]
                seconds = float(sum(x.duration for x in lines))
                if (len(lines) >= 2 and seconds >= MIN_SPLIT_MINORITY_S) or seconds >= MIN_SPLIT_SINGLE_LINE_S:
                    keep.append(g)
                else:
                    logger.info(
                        "Gender guard: %s has %s weak %s line(s) (%.1fs); keeping them in the cluster",
                        speaker, len(lines), g, seconds,
                    )
                    buckets[major].extend(lines)
                    buckets[g] = []
            present = [g for g in present if g in keep]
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


def _split_same_gender_clusters(
    dubbed: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
) -> None:
    """Split a same-gender cluster when it actually contains distinct actors."""
    by_speaker: dict[str, list[DialogueSegment]] = defaultdict(list)
    for seg in dubbed:
        by_speaker[seg.speaker or "SPEAKER_00"].append(seg)
    used = set(by_speaker)
    next_idx = _next_speaker_index(used)
    for speaker, segs in list(by_speaker.items()):
        known = [s for s in segs if s.id in acoustics]
        if len(known) < 2:
            continue
        genders = {_norm_gender(s.gender) for s in known} - {GENDER_UNKNOWN}
        if len(genders) > 1:
            continue
        clusters = _cluster_within_gender(known, acoustics)
        if len(clusters) <= 1:
            continue
        clusters.sort(key=lambda c: min(s.start for s in c))
        for i, cluster in enumerate(clusters):
            if i == 0:
                target = speaker
            else:
                target = f"SPEAKER_{next_idx:02d}"
                next_idx += 1
                used.add(target)
            for seg in cluster:
                seg.speaker = target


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


def _speaker_groups(dubbed: list[DialogueSegment]) -> dict[str, list[DialogueSegment]]:
    groups: dict[str, list[DialogueSegment]] = defaultdict(list)
    for seg in dubbed:
        groups[seg.speaker or "SPEAKER_00"].append(seg)
    return groups


def _cluster_stats(segs: list[DialogueSegment], acoustics: dict[str, SegmentAcoustics]) -> dict:
    duration = float(sum(max(0.0, seg.duration) for seg in segs))
    genders = [_norm_gender(seg.gender) for seg in segs if _norm_gender(seg.gender) != GENDER_UNKNOWN]
    gender = _majority(genders) if genders else GENDER_UNKNOWN
    f0s = [float(seg.median_f0_hz) for seg in segs if float(seg.median_f0_hz or 0.0) > 0.0]
    feats = [acoustics[seg.id].feature for seg in segs if seg.id in acoustics]
    centroid = np.mean(np.stack(feats, axis=0), axis=0) if feats else np.zeros(32, dtype=np.float32)
    norm = float(np.linalg.norm(centroid)) or 1.0
    return {
        "lines": len(segs),
        "duration_s": duration,
        "gender": gender,
        "median_f0_hz": float(np.median(f0s)) if f0s else 0.0,
        "centroid": (centroid / norm).astype(np.float32),
        "clean_s": float(sum(seg.duration for seg in segs if seg.duration >= GENDER_LOCK_MIN_S)),
    }


def _centroid_distance(left: dict, right: dict) -> float:
    dist = float(np.linalg.norm(left["centroid"] - right["centroid"]))
    f0_gap = abs(float(left.get("median_f0_hz") or 0.0) - float(right.get("median_f0_hz") or 0.0))
    if left.get("median_f0_hz") and right.get("median_f0_hz") and f0_gap > CONSOLIDATE_F0_GAP_HZ:
        dist += 0.25
    return dist


def _nearest_consolidatable_speaker(
    speaker: str,
    stats: dict[str, dict],
    *,
    allow_any_size: bool,
) -> str | None:
    source = stats.get(speaker)
    if source is None:
        return None
    best = None
    best_d = 1e9
    for other, info in stats.items():
        if other == speaker:
            continue
        if genders_conflict(source["gender"], info["gender"]):
            continue
        if not allow_any_size and info["duration_s"] < source["duration_s"]:
            continue
        # Prefer a neighbour that actually has clean speech for cloning.
        if info["clean_s"] < 0.8 and info["duration_s"] < FRAGMENT_SPEAKER_MAX_S:
            continue
        dist = _centroid_distance(source, info)
        if dist < best_d:
            best_d = dist
            best = other
    if best is None:
        return None
    if best_d <= CONSOLIDATE_FEATURE_DIST or source["duration_s"] <= FRAGMENT_SPEAKER_MAX_S:
        return best
    return None


def _cluster_within_gender(
    members: list[DialogueSegment],
    acoustics: dict[str, SegmentAcoustics],
) -> list[list[DialogueSegment]]:
    if len(members) <= 1:
        return [members]
    feats = np.stack([acoustics[m.id].feature for m in members], axis=0).astype(np.float32)
    f0s = np.array([float(acoustics[m.id].median_f0_hz or 0.0) for m in members], dtype=np.float32)
    labels = _average_linkage_labels(feats, f0s, WITHIN_GENDER_MERGE, WITHIN_GENDER_F0_GAP_HZ)
    grouped: dict[int, list[DialogueSegment]] = defaultdict(list)
    for member, label in zip(members, labels):
        grouped[int(label)].append(member)
    clusters = list(grouped.values())
    clusters.sort(key=lambda c: min(s.start for s in c))
    return clusters


def _average_linkage_labels(
    feats: np.ndarray,
    f0s: np.ndarray,
    threshold: float,
    f0_gap_hz: float,
) -> np.ndarray:
    """Vectorized average-linkage clustering. O(n^2) memory, fast for 400–1000 lines."""
    n = int(feats.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.int32)
    dots = feats @ feats.T
    sq = np.clip(np.diag(dots), 0.0, None)
    dist = np.sqrt(np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * dots)).astype(np.float64)
    np.fill_diagonal(dist, np.inf)
    f0 = np.asarray(f0s, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    sizes = np.ones(n, dtype=np.float64)
    median_f0 = f0.copy()
    parent = np.arange(n, dtype=np.int32)
    members: list[list[int]] = [[i] for i in range(n)]

    while True:
        idx = np.flatnonzero(active)
        if idx.size <= 1:
            break
        sub = dist[np.ix_(idx, idx)].copy()
        med = median_f0[idx]
        gap = np.abs(med[:, None] - med[None, :])
        blocked = (gap > float(f0_gap_hz)) & (med[:, None] > 0.0) & (med[None, :] > 0.0)
        sub[blocked] = np.inf
        np.fill_diagonal(sub, np.inf)
        flat = int(np.argmin(sub))
        i_sub, j_sub = divmod(flat, int(idx.size))
        best_d = float(sub[i_sub, j_sub])
        if not np.isfinite(best_d) or best_d > float(threshold):
            break
        i = int(idx[min(i_sub, j_sub)])
        j = int(idx[max(i_sub, j_sub)])
        ni, nj = float(sizes[i]), float(sizes[j])
        dist[i, :] = (ni * dist[i, :] + nj * dist[j, :]) / (ni + nj)
        dist[:, i] = dist[i, :]
        dist[i, i] = np.inf
        dist[j, :] = np.inf
        dist[:, j] = np.inf
        sizes[i] = ni + nj
        members[i] = members[i] + members[j]
        members[j] = []
        active[j] = False
        voiced = f0[members[i]]
        voiced = voiced[voiced > 0.0]
        median_f0[i] = float(np.median(voiced)) if voiced.size else 0.0
        for child in members[i]:
            parent[child] = i

    labels = np.zeros(n, dtype=np.int32)
    remap: dict[int, int] = {}
    next_id = 0
    for i in range(n):
        root = int(parent[i])
        while int(parent[root]) != root:
            root = int(parent[root])
        parent[i] = root
        if root not in remap:
            remap[root] = next_id
            next_id += 1
        labels[i] = remap[root]
    return labels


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
    if gender == GENDER_CHILD:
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
    windowed = np.asarray(frame, dtype=np.float64)
    windowed = windowed - float(np.mean(windowed))
    energy = float(np.dot(windowed, windowed))
    if energy < 1e-6:
        return 0.0
    max_lag = min(max_lag, windowed.size - 1)
    d = _yin_difference(windowed, max_lag)
    cmnd = np.ones_like(d)
    running = np.cumsum(d)
    taus = np.arange(1, max_lag + 1)
    cmnd[1:] = d[1:] * taus / (running[1:] + 1e-12)
    tau = None
    for candidate in range(min_lag, max_lag + 1):
        if cmnd[candidate] < YIN_THRESHOLD:
            while candidate + 1 <= max_lag and cmnd[candidate + 1] < cmnd[candidate]:
                candidate += 1
            tau = float(candidate)
            break
    if tau is None:
        region = cmnd[min_lag : max_lag + 1]
        if region.size == 0:
            return 0.0
        rel = int(np.argmin(region))
        if float(region[rel]) > 0.45:
            return 0.0
        tau = float(min_lag + rel)
    tau_i = int(round(tau))
    if 1 <= tau_i < max_lag:
        s0, s1, s2 = cmnd[tau_i - 1], cmnd[tau_i], cmnd[tau_i + 1]
        denom = 2.0 * (2.0 * s1 - s2 - s0)
        if abs(denom) > 1e-12:
            tau = tau_i + (s2 - s0) / denom
    if tau <= 0:
        return 0.0
    f0 = float(sr) / float(tau)
    if f0 < F0_MIN_HZ or f0 > F0_MAX_HZ:
        return 0.0
    return f0


def _yin_difference(windowed: np.ndarray, max_lag: int) -> np.ndarray:
    """Vectorized YIN difference d(tau) via prefix energy + FFT autocorrelation."""
    n = int(windowed.size)
    d = np.zeros(max_lag + 1, dtype=np.float64)
    sq = windowed * windowed
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(windowed, nfft)
    acf = np.fft.irfft(spec * np.conjugate(spec), nfft)[: max_lag + 1]
    taus = np.arange(1, max_lag + 1)
    left = csum[n - taus] - csum[0]
    right = csum[n] - csum[taus]
    d[1:] = left + right - 2.0 * acf[1:]
    return d


def _cuda_yin_f0_contour(
    clip: np.ndarray,
    sr: int,
    hop: int,
    win: int,
    min_lag: int,
    max_lag: int,
) -> list[float] | None:
    """Batched YIN on CUDA when torch is present; otherwise None (CPU fallback)."""
    try:
        import torch
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        device = torch.device("cuda")
        wav = torch.as_tensor(np.asarray(clip, dtype=np.float32), device=device)
        if wav.numel() < win:
            return [0.0]
        frames = wav.unfold(0, win, hop)
        if frames.numel() == 0:
            return [0.0]
        frames = frames - frames.mean(dim=1, keepdim=True)
        energy = (frames * frames).sum(dim=1)
        n = int(frames.shape[1])
        n_frames = int(frames.shape[0])
        nfft = 1 << (2 * n - 1).bit_length()
        spec = torch.fft.rfft(frames, n=nfft)
        acf = torch.fft.irfft(spec * spec.conj(), n=nfft)[:, : max_lag + 1]
        sq = frames * frames
        csum = torch.cumsum(sq, dim=1)
        zeros = torch.zeros((n_frames, 1), device=device, dtype=csum.dtype)
        csum = torch.cat([zeros, csum], dim=1)
        taus = torch.arange(1, max_lag + 1, device=device)
        left = csum[:, n - taus] - csum[:, :1]
        right = csum[:, n:] - csum[:, taus]
        d = torch.zeros((n_frames, max_lag + 1), device=device, dtype=frames.dtype)
        d[:, 1:] = left + right - 2.0 * acf[:, 1:]
        running = torch.cumsum(d, dim=1)
        cmnd = torch.ones_like(d)
        cmnd[:, 1:] = d[:, 1:] * taus.to(dtype=d.dtype) / (running[:, 1:] + 1e-12)
        contour: list[float] = []
        cmnd_cpu = cmnd.detach().cpu().numpy()
        energy_cpu = energy.detach().cpu().numpy()
        for i in range(n_frames):
            if float(energy_cpu[i]) < 1e-6:
                contour.append(0.0)
                continue
            contour.append(_f0_from_cmnd(cmnd_cpu[i], sr, min_lag, max_lag))
        return contour or [0.0]
    except Exception as exc:  # noqa: BLE001 — CUDA is optional
        logger.info("CUDA F0 unavailable (%s); using CPU YIN", exc)
        return None


def _f0_from_cmnd(cmnd: np.ndarray, sr: int, min_lag: int, max_lag: int) -> float:
    tau = None
    for candidate in range(min_lag, max_lag + 1):
        if cmnd[candidate] < YIN_THRESHOLD:
            while candidate + 1 <= max_lag and cmnd[candidate + 1] < cmnd[candidate]:
                candidate += 1
            tau = float(candidate)
            break
    if tau is None:
        region = cmnd[min_lag : max_lag + 1]
        if region.size == 0:
            return 0.0
        rel = int(np.argmin(region))
        if float(region[rel]) > 0.45:
            return 0.0
        tau = float(min_lag + rel)
    tau_i = int(round(tau))
    if 1 <= tau_i < max_lag:
        s0, s1, s2 = float(cmnd[tau_i - 1]), float(cmnd[tau_i]), float(cmnd[tau_i + 1])
        denom = 2.0 * (2.0 * s1 - s2 - s0)
        if abs(denom) > 1e-12:
            tau = tau_i + (s2 - s0) / denom
    if tau <= 0:
        return 0.0
    f0 = float(sr) / float(tau)
    if f0 < F0_MIN_HZ or f0 > F0_MAX_HZ:
        return 0.0
    return f0


def _loudest_window(mono: np.ndarray, max_n: int) -> np.ndarray:
    if mono.size <= max_n:
        return mono
    hop = max(1, max_n // 4)
    best_start = 0
    best_energy = -1.0
    for start in range(0, mono.size - max_n + 1, hop):
        window = mono[start : start + max_n]
        energy = float(np.dot(window, window))
        if energy > best_energy:
            best_energy = energy
            best_start = start
    return mono[best_start : best_start + max_n]


def _resample_linear(mono: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr <= 0 or target_sr <= 0 or mono.size == 0 or sr == target_sr:
        return mono.astype(np.float32)
    duration = mono.size / float(sr)
    n = max(1, int(round(duration * target_sr)))
    if mono.size == 1:
        return np.full(n, float(mono[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.interp(x_new, x_old, mono.astype(np.float64)).astype(np.float32)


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


def _highband_ratio(mono: np.ndarray, sr: int, cut_hz: float = CHILD_HIGHBAND_HZ) -> float:
    if mono.size < 32 or sr <= 0:
        return 0.0
    window = mono[: min(mono.size, sr * 2)].astype(np.float32)
    spec = np.abs(np.fft.rfft(window * np.hanning(window.size).astype(np.float32)))
    freqs = np.fft.rfftfreq(window.size, d=1.0 / sr)
    denom = float(np.sum(spec)) or 1.0
    return float(np.sum(spec[freqs >= float(cut_hz)]) / denom)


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
