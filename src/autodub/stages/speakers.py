"""Stage 3 — extract 6–12s speaker reference clips and optional season voice bank."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from autodub.audio.diarize import (
    GENDER_UNKNOWN,
    assign_speakers,
    estimate_clip_acoustics,
    estimate_wav_gender,
    gender_pure_segments,
    genders_conflict,
    log_speaker_summary,
    speaker_summary,
)
from autodub.audio.io import load_wav, rms, save_wav, to_mono
from autodub.audio.speaker_age import norm_age_group
from autodub.audio.speaker_evidence import (
    EVIDENCE_FILENAME,
    OVERRIDES_FILENAME,
    apply_speaker_overrides,
    load_overrides,
)
from concurrent.futures import ThreadPoolExecutor

from autodub.config import Settings
from autodub.gpu import cpu_prep_workers
from autodub.models import DialogueSegment
from autodub.stages.transcribe import load_segments, save_segments

logger = logging.getLogger(__name__)

MIN_REF_S = 6.0
MAX_REF_S = 12.0
TARGET_REF_S = 8.0


def run_speaker_refs(
    work_dir: Path,
    settings: Settings,
    voice_bank_dir: Path | None = None,
) -> dict[str, str]:
    vocals = work_dir / "stage1" / "vocals.wav"
    segments = load_segments(work_dir)
    from autodub.audio.diarize import preserve_f0_gender_locks

    evidence_path = work_dir / "stage2" / EVIDENCE_FILENAME
    evidence = {}
    if evidence_path.exists():
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    preserve_f0_gender_locks(segments, evidence=evidence)
    if evidence_path.exists() and evidence:
        evidence_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    stage_dir = work_dir / "stage3"
    stage_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = load_wav(vocals)
    mono = to_mono(audio)

    evidence_path = work_dir / "stage2" / EVIDENCE_FILENAME
    if evidence_path.exists():
        # Stage 2 already clustered and fused gender once; re-running would reshuffle IDs.
        logger.info("Stage 3 reuses Stage 2 speaker assignment (no second clustering pass)")
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    else:
        unique_before = {s.speaker for s in segments if s.is_dubbed}
        evidence = {}
        segments = assign_speakers(
            segments,
            vocals,
            collapsed_hint=len(unique_before) <= 1,
            evidence_out=evidence,
            estimate_age=bool(settings.age_estimation),
        )
    overrides = load_overrides(
        settings.speaker_overrides if settings.speaker_overrides else work_dir / OVERRIDES_FILENAME
    )
    forced = apply_speaker_overrides(segments, overrides)
    for speaker, decision in forced.items():
        age_part = (evidence.get(speaker) or {}).get("age")
        evidence[speaker] = decision.to_dict()
        if age_part:
            evidence[speaker]["age"] = age_part
    age_forced = {
        name for name, spec in overrides.items()
        if name != "merge" and isinstance(spec, dict)
        and norm_age_group(spec.get("age") or spec.get("age_group")) != "unknown"
    }
    save_segments(work_dir, segments)
    summary = log_speaker_summary(segments)
    seg_age = {s.speaker: s.age_group for s in segments if s.is_dubbed and s.age_group != "unknown"}
    for row in summary:
        info = evidence.get(row["speaker"])
        if row["speaker"] in age_forced and row["speaker"] in seg_age:
            # A human set this: do not show the fused confidence/review/votes next to it.
            row["age_group"] = seg_age[row["speaker"]]
            row["age_source"] = "override"
        if info:
            age_info = info.get("age") or {}
            if age_info and row["speaker"] not in age_forced:
                row["age_group"] = age_info.get("group", "unknown")
                row["age_source"] = "fusion"
                row["age_confidence"] = age_info.get("confidence")
                row["age_review"] = bool(age_info.get("review"))
                row["age_votes"] = age_info.get("votes") or []
            row["gender_confidence"] = info.get("confidence")
            row["gender_review"] = bool(info.get("review"))
            row["gender_votes"] = info.get("votes") or []
        if row["speaker"] in forced:
            row["gender"] = forced[row["speaker"]].gender
    (stage_dir / "speakers.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    flagged = speakers_needing_review(work_dir)
    if flagged:
        logger.warning(
            "Check these speakers (low-confidence gender/age): %s. "
            "Set the right values in speaker_overrides.json next to the video and rerun to correct them.",
            ", ".join(f"{r['speaker']} ({r['gender']}/{r.get('age_group', 'unknown')})" for r in flagged),
        )

    by_speaker: dict[str, list[DialogueSegment]] = defaultdict(list)
    speaker_gender: dict[str, str] = {row["speaker"]: row["gender"] for row in summary}
    for seg in segments:
        if not seg.is_dubbed:
            continue
        by_speaker[seg.speaker].append(seg)

    bg_segs = [s for s in segments if s.is_background_speech]
    if bg_segs:
        secondary = _best_reference(mono, sr, bg_segs)
        save_wav(stage_dir / "secondary.wav", secondary, sr)

    refs: dict[str, str] = {}
    bank = VoiceBank(voice_bank_dir) if voice_bank_dir else None

    for speaker, segs in by_speaker.items():
        gender = speaker_gender.get(speaker, GENDER_UNKNOWN)
        pure = gender_pure_segments(segs, gender)
        if len(pure) < len(segs):
            logger.info(
                "Speaker %s reference purity: kept %s/%s same-gender lines",
                speaker,
                len(pure),
                len(segs),
            )
        clip = _best_reference(mono, sr, pure)
        ref_path = stage_dir / f"{speaker}.wav"
        save_wav(ref_path, clip, sr)
        if bank:
            reused = bank.match(clip, sr, gender=gender)
            if reused:
                reused_gender, _reused_f0 = estimate_wav_gender(reused)
                if genders_conflict(gender, reused_gender):
                    logger.warning(
                        "Ignoring voice-bank match %s for %s: gender %s conflicts with %s",
                        reused,
                        speaker,
                        reused_gender,
                        gender,
                    )
                else:
                    logger.info("Reusing voice-bank clip for %s -> %s", speaker, reused)
                    refs[speaker] = str(reused)
                    continue
            bank.put(speaker, ref_path, clip, sr, gender=gender)
            named = Path(voice_bank_dir) / f"{speaker}.wav"
            if not named.exists():
                named.write_bytes(ref_path.read_bytes())
        refs[speaker] = str(ref_path)

    lines_dir = stage_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    dubbed_segs = [seg for seg in segments if seg.is_dubbed]

    def _write_line(seg: DialogueSegment) -> None:
        clip = _slice(mono, sr, seg.start, seg.end)
        if clip.size == 0:
            clip = np.zeros(int(0.4 * sr), dtype=np.float32)
        save_wav(lines_dir / f"{seg.id}.wav", clip, sr)

    workers = cpu_prep_workers(pending=len(dubbed_segs) or 1)
    if workers == 1 or len(dubbed_segs) <= 1:
        for seg in dubbed_segs:
            _write_line(seg)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage3-lines") as pool:
            list(pool.map(_write_line, dubbed_segs))

    (stage_dir / "refs.json").write_text(json.dumps(refs, indent=2), encoding="utf-8")
    return refs


def speakers_needing_review(work_dir: Path, *, only: set[str] | None = None) -> list[dict]:
    """Speakers whose gender or age the evidence could not settle (a human override is never listed).

    ``only`` limits the list to speakers who actually speak in this work folder; a chunk seeded from the
    prepare pass carries the whole episode's speakers.json.
    """
    path = Path(work_dir) / "stage3" / "speakers.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        {
            "speaker": r.get("speaker"),
            "gender": r.get("gender"),
            "age_group": r.get("age_group", "unknown"),
            "gender_confidence": r.get("gender_confidence"),
            "age_confidence": r.get("age_confidence"),
            "gender_review": bool(r.get("gender_review")),
            "age_review": bool(r.get("age_review")),
        }
        for r in rows
        if isinstance(r, dict) and (r.get("gender_review") or r.get("age_review")) and (only is None or r.get("speaker") in only)
    ]


def line_emotion_ref(work_dir: Path, segment_id: str) -> Path | None:
    path = Path(work_dir) / "stage3" / "lines" / f"{segment_id}.wav"
    return path if path.exists() else None


def load_refs(work_dir: Path) -> dict[str, str]:
    path = work_dir / "stage3" / "refs.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _best_reference(mono: np.ndarray, sr: int, segs: list[DialogueSegment]) -> np.ndarray:
    # Prefer a single clean 6–12s turn; otherwise concatenate nearby lines.
    candidates: list[tuple[float, np.ndarray]] = []
    for seg in segs:
        clip = _slice(mono, sr, seg.start, seg.end)
        dur = len(clip) / sr
        if dur <= 0.2:
            continue
        score = _expressiveness(clip, sr) - abs(dur - TARGET_REF_S) * 0.01
        candidates.append((score, clip))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0][1]
        if len(best) / sr >= MIN_REF_S:
            return _trim(best, sr, MAX_REF_S)

    pieces: list[np.ndarray] = []
    total = 0.0
    for seg in segs:
        clip = _slice(mono, sr, seg.start, seg.end)
        if clip.size == 0:
            continue
        pieces.append(clip)
        total += len(clip) / sr
        if total >= MIN_REF_S:
            break
    if not pieces:
        n = int(TARGET_REF_S * sr)
        return np.zeros(n, dtype=np.float32)
    joined = np.concatenate(pieces)
    if len(joined) / sr < MIN_REF_S:
        pad = int(MIN_REF_S * sr) - len(joined)
        joined = np.pad(joined, (0, max(0, pad)))
    return _trim(joined, sr, MAX_REF_S)


def _expressiveness(clip: np.ndarray, sr: int) -> float:
    """Prefer clean, dynamic, emotionally varied turns over flat monotone clips."""
    if clip.size == 0:
        return 0.0
    hop = max(1, int(0.02 * sr))
    frames = [clip[i : i + hop] for i in range(0, len(clip), hop) if clip[i : i + hop].size]
    if not frames:
        return rms(clip)
    energies = np.array([rms(f) for f in frames], dtype=np.float32)
    dynamics = float(np.std(energies) / (np.mean(energies) + 1e-6))
    # Spectral flux: more movement usually means a more expressive read.
    flux = 0.0
    prev = None
    for frame in frames[::2]:
        spec = np.abs(np.fft.rfft(frame.astype(np.float32)))
        if prev is not None and spec.size == prev.size:
            flux += float(np.mean(np.abs(spec - prev)))
        prev = spec
    flux = flux / max(1, len(frames) // 2)
    return float(rms(clip) + 0.35 * dynamics + 0.05 * flux)


def _slice(mono: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    return mono[a:b].copy()


def _trim(clip: np.ndarray, sr: int, max_s: float) -> np.ndarray:
    max_n = int(max_s * sr)
    if len(clip) > max_n:
        return clip[:max_n]
    return clip


class VoiceBank:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.index = self._load()

    def _load(self) -> dict:
        if self.index_path.exists():
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        return {"speakers": []}

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=2), encoding="utf-8")

    def match(
        self,
        clip: np.ndarray,
        sr: int,
        threshold: float = 0.94,
        gender: str | None = None,
    ) -> Path | None:
        acoustics = estimate_clip_acoustics(to_mono(clip), sr)
        query_gender = (gender or acoustics.gender or GENDER_UNKNOWN).strip().lower()
        fingerprint = _voice_embedding(acoustics)
        best = None
        best_score = threshold
        for entry in self.index.get("speakers") or []:
            entry_gender = str(entry.get("gender") or GENDER_UNKNOWN).strip().lower()
            if genders_conflict(query_gender, entry_gender):
                continue
            if (
                query_gender not in {"", GENDER_UNKNOWN}
                and entry_gender not in {"", GENDER_UNKNOWN}
                and query_gender != entry_gender
            ):
                continue
            stored = np.array(entry.get("fingerprint") or [], dtype=np.float32)
            if stored.size != fingerprint.size:
                continue
            entry_f0 = float(entry.get("median_f0_hz") or 0.0)
            if acoustics.median_f0_hz > 0 and entry_f0 > 0 and abs(acoustics.median_f0_hz - entry_f0) > 28.0:
                continue
            score = _cosine(fingerprint, stored)
            if score > best_score:
                best_score = score
                best = self.root / entry["file"]
        return best if best and best.exists() else None

    def put(self, speaker: str, ref_path: Path, clip: np.ndarray, sr: int, gender: str | None = None) -> None:
        dest = self.root / f"{speaker}_{len(self.index.get('speakers') or []):03d}.wav"
        dest.write_bytes(Path(ref_path).read_bytes())
        acoustics = estimate_clip_acoustics(to_mono(clip), sr)
        speakers = list(self.index.get("speakers") or [])
        speakers.append(
            {
                "speaker": speaker,
                "file": dest.name,
                "gender": (gender or acoustics.gender or GENDER_UNKNOWN),
                "median_f0_hz": float(acoustics.median_f0_hz),
                "fingerprint": _voice_embedding(acoustics).tolist(),
            }
        )
        self.index["speakers"] = speakers
        self._save()


def _voice_embedding(acoustics) -> np.ndarray:
    f0_iqr = max(0.0, float(acoustics.f0_p90) - float(acoustics.f0_p10))
    parts = [
        np.array(
            [
                float(acoustics.median_f0_hz) / 400.0,
                f0_iqr / 80.0,
                float(acoustics.f0_std) / 80.0,
                float(acoustics.spectral_centroid_hz) / 4000.0,
            ],
            dtype=np.float32,
        ),
        (np.asarray(acoustics.mfcc_mean, dtype=np.float32) / 40.0),
        (np.asarray(acoustics.mfcc_std, dtype=np.float32) / 20.0),
    ]
    vec = np.concatenate(parts)
    vec[0] *= 2.2
    norm = float(np.linalg.norm(vec)) or 1.0
    return (vec / norm).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)
