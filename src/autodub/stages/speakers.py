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
    estimate_wav_gender,
    gender_pure_segments,
    genders_conflict,
    log_speaker_summary,
    speaker_summary,
)
from autodub.audio.io import load_wav, rms, save_wav, to_mono
from autodub.config import Settings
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
    stage_dir = work_dir / "stage3"
    stage_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = load_wav(vocals)
    mono = to_mono(audio)

    unique_before = {s.speaker for s in segments if s.is_dubbed}
    segments = assign_speakers(
        segments,
        vocals,
        collapsed_hint=len(unique_before) <= 1,
    )
    save_segments(work_dir, segments)
    summary = log_speaker_summary(segments)
    (stage_dir / "speakers.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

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
        shared = _shared_bank_clip(voice_bank_dir, speaker)
        if shared is not None:
            shared_gender, _shared_f0 = estimate_wav_gender(shared)
            if genders_conflict(gender, shared_gender):
                logger.warning(
                    "Skipping voice-bank clip %s for %s: gender %s conflicts with speaker gender %s",
                    shared,
                    speaker,
                    shared_gender,
                    gender,
                )
            else:
                logger.info("Using shared voice-bank clip for %s -> %s", speaker, shared)
                refs[speaker] = str(shared)
                continue
        clip = _best_reference(mono, sr, pure)
        ref_path = stage_dir / f"{speaker}.wav"
        save_wav(ref_path, clip, sr)
        if bank:
            reused = bank.match(clip, sr)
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
            bank.put(speaker, ref_path, clip, sr)
            named = Path(voice_bank_dir) / f"{speaker}.wav"
            if not named.exists():
                named.write_bytes(ref_path.read_bytes())
        refs[speaker] = str(ref_path)

    lines_dir = stage_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    for seg in segments:
        if not seg.is_dubbed:
            continue
        clip = _slice(mono, sr, seg.start, seg.end)
        if clip.size == 0:
            clip = np.zeros(int(0.4 * sr), dtype=np.float32)
        save_wav(lines_dir / f"{seg.id}.wav", clip, sr)

    (stage_dir / "refs.json").write_text(json.dumps(refs, indent=2), encoding="utf-8")
    return refs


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


def _shared_bank_clip(voice_bank_dir: Path | None, speaker: str) -> Path | None:
    if not voice_bank_dir:
        return None
    root = Path(voice_bank_dir)
    for name in (f"{speaker}.wav", f"{speaker}_ref.wav"):
        path = root / name
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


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

    def match(self, clip: np.ndarray, sr: int, threshold: float = 0.92) -> Path | None:
        fingerprint = _fingerprint(clip, sr)
        best = None
        best_score = threshold
        for entry in self.index.get("speakers") or []:
            score = _cosine(fingerprint, np.array(entry["fingerprint"], dtype=np.float32))
            if score > best_score:
                best_score = score
                best = self.root / entry["file"]
        return best if best and best.exists() else None

    def put(self, speaker: str, ref_path: Path, clip: np.ndarray, sr: int) -> None:
        dest = self.root / f"{speaker}_{len(self.index.get('speakers') or []):03d}.wav"
        dest.write_bytes(Path(ref_path).read_bytes())
        speakers = list(self.index.get("speakers") or [])
        speakers.append(
            {
                "speaker": speaker,
                "file": dest.name,
                "fingerprint": _fingerprint(clip, sr).tolist(),
            }
        )
        self.index["speakers"] = speakers
        self._save()


def _fingerprint(clip: np.ndarray, sr: int) -> np.ndarray:
    mono = clip.astype(np.float32)
    if mono.size == 0:
        return np.zeros(16, dtype=np.float32)
    # Cheap spectral envelope so season batches can reuse a similar voice.
    window = np.abs(np.fft.rfft(mono[: min(len(mono), sr * 4)]))
    if window.size < 16:
        window = np.pad(window, (0, 16 - window.size))
    bins = np.array_split(window, 16)
    feat = np.array([float(np.mean(b)) for b in bins], dtype=np.float32)
    norm = np.linalg.norm(feat) or 1.0
    return feat / norm


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)
