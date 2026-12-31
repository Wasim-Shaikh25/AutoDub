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
from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.speaker_age import norm_age_group
from autodub.audio.speaker_evidence import (
    EVIDENCE_FILENAME,
    OVERRIDES_FILENAME,
    apply_speaker_overrides,
    load_overrides,
)
from autodub.audio.voice_identity import VoiceIdentityRegistry
from autodub.audio.voice_reference import best_reference
from concurrent.futures import ThreadPoolExecutor

from autodub.config import Settings
from autodub.gpu import cpu_prep_workers
from autodub.models import DialogueSegment
from autodub.stages.transcribe import load_segments, save_segments

logger = logging.getLogger(__name__)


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

    evidence_path = work_dir / "stage2" / EVIDENCE_FILENAME
    if evidence_path.exists():
        # Stage 2 already clustered and fused gender once; re-running would reshuffle IDs.
        logger.info("Stage 3 reuses Stage 2 speaker assignment (no second clustering pass)")
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    else:
        unique_before = {s.speaker for s in segments if s.is_dubbed}
        evidence = {}
        from autodub.translate.llm_adapter import build_llm_adapter

        segments = assign_speakers(
            segments,
            vocals,
            collapsed_hint=len(unique_before) <= 1,
            evidence_out=evidence,
            estimate_age=bool(settings.age_estimation),
            llm_adapter=build_llm_adapter(settings) if settings.age_estimation else None,
            source_lang=settings.source_lang,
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
        secondary = best_reference(mono, sr, bg_segs)
        save_wav(stage_dir / "secondary.wav", secondary, sr)

    refs: dict[str, str] = {}
    registry = VoiceIdentityRegistry(voice_bank_dir, match_threshold=settings.voice_identity_match_cos) if voice_bank_dir else None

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
        clip = best_reference(mono, sr, pure)
        ref_path = stage_dir / f"{speaker}.wav"
        save_wav(ref_path, clip, sr)
        if registry:
            reused = registry.match(clip, sr, gender=gender)
            if reused:
                reused_gender, _reused_f0 = estimate_wav_gender(reused)
                if genders_conflict(gender, reused_gender):
                    logger.warning(
                        "Ignoring voice-identity-registry match %s for %s: gender %s conflicts with %s",
                        reused,
                        speaker,
                        reused_gender,
                        gender,
                    )
                else:
                    logger.info("Reusing voice-identity-registry clip for %s -> %s", speaker, reused)
                    refs[speaker] = str(reused)
                    continue
            registry.put(speaker, ref_path, clip, sr, gender=gender)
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


# best_reference()/expressiveness() (previously private _best_reference/_expressiveness here) and
# the VoiceBank class (previously here, MFCC+F0 fingerprint, hard-coded threshold=0.94) have both
# moved: reference scoring to audio/voice_reference.best_reference, and the voice-identity
# registry to audio/voice_identity.VoiceIdentityRegistry (WavLM-SV embeddings, replacing
# VoiceBank's hand-built MFCC vector; see that module's docstring for the recalibration caveat on
# the match threshold). _slice below is kept as a small local helper for per-line clip extraction.


def _slice(mono: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * sr))
    b = min(len(mono), int(end * sr))
    return mono[a:b].copy()
