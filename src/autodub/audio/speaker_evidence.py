"""Independent evidence for speaker gender, plus human overrides.

Pitch alone (``classify_gender``) is wrong for shouted male lines, low female
voices and whispers, and every downstream "gender guard" used the same
estimator, so they all agreed with each other. This module fuses separate
signals per speaker cluster and records every vote so a person can review it:

* F0 (existing estimator), weighted by clean speech duration
* formant spacing (LPC F3), a vocal-tract-length proxy that does not depend on pitch
* source-language text address terms -- currently abstains (0 votes) on every language;
  the static Korean-only term table was removed, see ``text_gender_votes`` and
  ``ISSUES/ISSUE-104`` for the planned LLM-based replacement
* a human ``speaker_overrides.json`` that always wins

More voters (a neural age/gender model, face gender from video) can be added
with :func:`register_voter`. A neural voice classifier and an InsightFace face voter
ship as optional voters (``neural_gender.py``, ``face_gender.py``); they abstain when
their model or package is missing.
"""

from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from autodub.audio.diarize import (
    GENDER_CHILD,
    GENDER_FEMALE,
    GENDER_MALE,
    GENDER_UNKNOWN,
    _norm_gender,
)
from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

OVERRIDES_FILENAME = "speaker_overrides.json"
EVIDENCE_FILENAME = "speaker_evidence.json"

# A voter gets (speaker, lines, mono, sr) and returns a Vote or None to abstain.
Voter = Callable[[str, list[DialogueSegment], np.ndarray, int], "Vote | None"]
_EXTRA_VOTERS: list[Voter] = []


@dataclass
class Vote:
    name: str
    gender: str  # male | female | child
    weight: float
    detail: str = ""


@dataclass
class GenderDecision:
    speaker: str
    gender: str
    confidence: float
    review: bool
    votes: list[Vote] = field(default_factory=list)
    source: str = "fusion"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["votes"] = [asdict(v) for v in self.votes]
        return data


def register_voter(voter: Voter) -> None:
    _EXTRA_VOTERS.append(voter)


@contextmanager
def temporary_voters(voters: list):
    """Use extra voters for one block only, so settings never leak between runs."""
    from autodub.audio import speaker_age

    before = list(_EXTRA_VOTERS)
    before_age = list(speaker_age._AGE_VOTERS)
    for v in voters:
        if v is None:
            continue
        (speaker_age._AGE_VOTERS if getattr(v, "is_age_voter", False) else _EXTRA_VOTERS).append(v)
    try:
        yield
    finally:
        _EXTRA_VOTERS[:] = before
        speaker_age._AGE_VOTERS[:] = before_age


def build_optional_voters(settings, video=None) -> list:
    """Neural and face voters allowed by settings; each abstains if its model is missing."""
    if getattr(settings, "backend", "auto") == "stub":
        return []
    voters: list = []
    if getattr(settings, "neural_gender", False):
        from autodub.audio.neural_gender import load_hf_classifier, make_neural_voter

        from autodub.device import resolve_device

        classify = load_hf_classifier(
            settings.neural_gender_model,
            device=resolve_device(str(getattr(settings, "device", "auto") or "auto")),
            cache_dir=str(settings.models_dir / "hf"),
        )
        if classify is not None:
            voters.append(make_neural_voter(classify))
    if getattr(settings, "face_gender", False) and video is not None:
        from autodub.audio.face_gender import load_insightface_probe, make_face_voter

        probe = load_insightface_probe(video)
        if probe is not None:
            voters.append(make_face_voter(probe))
            if getattr(settings, "age_estimation", True):
                from autodub.audio.speaker_age import make_face_age_voter

                voters.append(make_face_age_voter(probe))
    age_model = str(getattr(settings, "neural_age_model", "") or "")
    if age_model and getattr(settings, "age_estimation", True):
        from autodub.audio.speaker_age import load_hf_age_classifier, make_neural_age_voter
        from autodub.device import resolve_device

        classify = load_hf_age_classifier(
            age_model,
            device=resolve_device(str(getattr(settings, "device", "auto") or "auto")),
            cache_dir=str(settings.models_dir / "hf"),
        )
        if classify is not None:
            voters.append(make_neural_age_voter(classify))
    return voters


# --- text evidence -------------------------------------------------------------

def text_gender_votes(texts: list[str], *, lang: str = "", adapter=None) -> tuple[int, int]:
    """Count (female_hits, male_hits) from the speaker's own lines via the LLM.

    With no adapter the voter abstains. No kinship-term table is consulted.
    """
    from autodub.lang_llm import current_language_adapter, llm_text_gender_votes

    adapter = current_language_adapter() if adapter is None else adapter
    votes = llm_text_gender_votes(texts, lang, adapter)
    return int(votes.get("female") or 0), int(votes.get("male") or 0)


# --- formant evidence ----------------------------------------------------------

FORMANT_FEMALE_F3_HZ = 2900.0
FORMANT_MALE_F3_HZ = 2650.0


def _levinson(r: np.ndarray, order: int) -> np.ndarray:
    """Levinson-Durbin recursion: LPC polynomial coefficients from autocorrelation."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0]) + 1e-9
    for i in range(1, order + 1):
        acc = float(r[i]) + float(np.dot(a[1:i], r[i - 1 : 0 : -1]))
        k = -acc / err
        updated = a.copy()
        updated[1:i] = a[1:i] + k * a[i - 1 : 0 : -1]
        updated[i] = k
        a = updated
        err *= max(1e-12, 1.0 - k * k)
    return a


def _resample_lowpass(clip: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Band-limit to ``target_sr / 2`` in the frequency domain, then resample (no aliasing above Nyquist)."""
    n_out = max(1, int(round(clip.size * target_sr / sr)))
    spectrum = np.fft.rfft(clip.astype(np.float64))
    keep = n_out // 2 + 1
    cut = np.zeros(keep, dtype=np.complex128)
    take = min(keep, spectrum.size)
    cut[:take] = spectrum[:take]
    out = np.fft.irfft(cut, n=n_out) * (n_out / clip.size)
    return out.astype(np.float32)


def estimate_formants(mono: np.ndarray, sr: int, *, max_s: float = 8.0) -> dict[str, float]:
    """Median F1-F3 over loud voiced frames using LPC. Empty dict when unusable."""
    clip = np.asarray(mono, dtype=np.float32).reshape(-1)
    if clip.size == 0 or sr <= 0:
        return {}
    # Keep at most max_s of audio and low-pass before decimating. np.interp alone aliased energy above the
    # new Nyquist (5 kHz) into the F2/F3 range the gender rule depends on.
    clip = clip[: int(max_s * sr)]
    target_sr = 10000 if sr >= 10000 else sr
    if sr != target_sr:
        clip = _resample_lowpass(clip, sr, target_sr)
        sr = target_sr
    pre = np.append(clip[0], clip[1:] - 0.97 * clip[:-1]).astype(np.float64)
    win = int(0.025 * sr)
    hop = int(0.010 * sr)
    if pre.size < win * 2:
        return {}
    window = np.hamming(win)
    energies = np.array([float(np.sqrt(np.mean(pre[i : i + win] ** 2))) for i in range(0, pre.size - win, hop)])
    if energies.size == 0 or float(np.max(energies)) <= 1e-6:
        return {}
    gate = max(float(np.percentile(energies, 60)), 0.2 * float(np.max(energies)))
    order = int(sr / 1000) + 2
    rows: list[list[float]] = []
    for n, i in enumerate(range(0, pre.size - win, hop)):
        if energies[n] < gate:
            continue
        frame = pre[i : i + win] * window
        r = np.correlate(frame, frame, mode="full")[win - 1 : win + order]
        if r[0] <= 1e-9:
            continue
        a = _levinson(r, order)
        roots = [z for z in np.roots(a) if np.imag(z) > 0.01]
        found = []
        for z in roots:
            freq = float(np.angle(z) * sr / (2.0 * np.pi))
            bw = float(-np.log(max(abs(z), 1e-9)) * sr / np.pi)
            if 150.0 < freq < 4800.0 and bw < 400.0:
                found.append(freq)
        found.sort()
        if len(found) >= 3:
            rows.append(found[:3])
    if len(rows) < 8:
        return {}
    arr = np.asarray(rows, dtype=np.float64)
    return {"f1": float(np.median(arr[:, 0])), "f2": float(np.median(arr[:, 1])), "f3": float(np.median(arr[:, 2])), "frames": float(len(rows))}


def formant_vote(mono: np.ndarray, sr: int) -> Vote | None:
    formants = estimate_formants(mono, sr)
    if not formants:
        return None
    f3 = formants["f3"]
    if f3 >= FORMANT_FEMALE_F3_HZ:
        return Vote("formant", GENDER_FEMALE, 0.8, f"F3={f3:.0f}Hz")
    if f3 <= FORMANT_MALE_F3_HZ:
        return Vote("formant", GENDER_MALE, 0.8, f"F3={f3:.0f}Hz")
    return None


# --- fusion --------------------------------------------------------------------


def _adult_class(gender: str) -> str:
    return GENDER_FEMALE if gender in {GENDER_FEMALE, GENDER_CHILD} else gender


def _speaker_audio(segs: list[DialogueSegment], mono: np.ndarray, sr: int, *, max_s: float = 8.0) -> np.ndarray:
    pieces: list[np.ndarray] = []
    total = 0.0
    for seg in sorted(segs, key=lambda s: s.duration, reverse=True):
        a = max(0, int(seg.start * sr))
        b = min(mono.size, int(seg.end * sr))
        if b <= a:
            continue
        pieces.append(mono[a:b])
        total += (b - a) / float(sr)
        if total >= max_s:
            break
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def fuse_speaker_gender(
    speaker: str,
    segs: list[DialogueSegment],
    mono: np.ndarray,
    sr: int,
    *,
    f0_gender: str,
    f0_hz: float,
    source_lang: str = "",
    llm_adapter=None,
) -> GenderDecision:
    votes: list[Vote] = []
    clean_s = float(sum(s.duration for s in segs if s.duration >= 0.9)) or float(sum(s.duration for s in segs))
    f0_gender = _norm_gender(f0_gender)
    if f0_gender != GENDER_UNKNOWN:
        margin = 1.0 if (f0_hz <= 145.0 or f0_hz >= 195.0) else 0.5
        weight = float(np.clip(clean_s / 3.0, 0.5, 2.0)) * margin
        votes.append(Vote("f0", f0_gender, weight, f"median_f0={f0_hz:.0f}Hz clean={clean_s:.1f}s"))
    audio = _speaker_audio(segs, mono, sr)
    fv = formant_vote(audio, sr) if audio.size else None
    if fv is not None:
        votes.append(fv)
    female_hits, male_hits = text_gender_votes([s.text for s in segs], lang=source_lang, adapter=llm_adapter)
    if female_hits:
        votes.append(Vote("text", GENDER_FEMALE, min(3.0, float(female_hits)), f"{female_hits} female address term(s)"))
    if male_hits:
        votes.append(Vote("text", GENDER_MALE, min(3.0, float(male_hits)), f"{male_hits} male address term(s)"))
    for voter in _EXTRA_VOTERS:
        try:
            extra = voter(speaker, segs, mono, sr)
        except Exception as exc:  # noqa: BLE001 - a broken optional voter must not stop dubbing
            logger.warning("Gender voter failed for %s: %s", speaker, exc)
            continue
        if extra is not None:
            votes.append(extra)

    tally = {GENDER_MALE: 0.0, GENDER_FEMALE: 0.0}
    for vote in votes:
        cls = _adult_class(_norm_gender(vote.gender))
        if cls in tally:
            tally[cls] += vote.weight
    total = tally[GENDER_MALE] + tally[GENDER_FEMALE]
    if total <= 0.0:
        return GenderDecision(speaker, GENDER_UNKNOWN, 0.0, True, votes)
    winner = GENDER_MALE if tally[GENDER_MALE] > tally[GENDER_FEMALE] else GENDER_FEMALE
    loser = GENDER_FEMALE if winner == GENDER_MALE else GENDER_MALE
    confidence = tally[winner] / total
    review = tally[loser] >= 0.8 and confidence < 0.8
    final = winner
    # Child only ever comes from the F0/spectral rule; keep it when the adult class is female.
    if winner == GENDER_FEMALE and f0_gender == GENDER_CHILD:
        final = GENDER_CHILD
    return GenderDecision(speaker, final, round(confidence, 3), review, votes)


def fuse_all_speakers(
    groups: dict[str, list[DialogueSegment]],
    mono: np.ndarray,
    sr: int,
    *,
    f0_by_speaker: dict[str, tuple[str, float]],
    source_lang: str = "",
    llm_adapter=None,
) -> dict[str, GenderDecision]:
    decisions: dict[str, GenderDecision] = {}
    for speaker, segs in groups.items():
        f0_gender, f0_hz = f0_by_speaker.get(speaker, (GENDER_UNKNOWN, 0.0))
        decision = fuse_speaker_gender(
            speaker, segs, mono, sr, f0_gender=f0_gender, f0_hz=f0_hz, source_lang=source_lang, llm_adapter=llm_adapter
        )
        decisions[speaker] = decision
        if decision.gender != GENDER_UNKNOWN:
            for seg in segs:
                seg.gender = decision.gender
        if decision.review:
            logger.warning(
                "Gender review needed for %s: fused=%s confidence=%.2f votes=%s",
                speaker,
                decision.gender,
                decision.confidence,
                [(v.name, v.gender, round(v.weight, 2)) for v in decision.votes],
            )
        else:
            logger.info("Gender fusion %s -> %s (confidence %.2f)", speaker, decision.gender, decision.confidence)
    return decisions


# --- overrides -----------------------------------------------------------------


def load_overrides(path: Path | str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable speaker overrides %s: %s", p, exc)
        return {}
    return data if isinstance(data, dict) else {}


def apply_speaker_overrides(segments: list[DialogueSegment], overrides: dict) -> dict[str, GenderDecision]:
    """Apply ``{"merge": {"SPEAKER_07": "SPEAKER_02"}, "SPEAKER_03": {"gender": "female"}}``.

    Merges run first so a gender set on the surviving ID covers the merged lines.
    Returns a decision per speaker whose gender was forced.
    """
    forced: dict[str, GenderDecision] = {}
    if not overrides:
        return forced
    merges = overrides.get("merge") or {}
    if isinstance(merges, dict):
        for src, dst in merges.items():
            moved = 0
            for seg in segments:
                if seg.speaker == src:
                    seg.speaker = str(dst)
                    moved += 1
            if moved:
                logger.info("Speaker override: merged %s into %s (%s lines)", src, dst, moved)
    for speaker, spec in overrides.items():
        if speaker == "merge" or not isinstance(spec, dict):
            continue
        from autodub.audio.speaker_age import AGE_UNKNOWN, norm_age_group

        age = norm_age_group(spec.get("age") or spec.get("age_group"))
        if age != AGE_UNKNOWN:
            for seg in segments:
                if seg.speaker == speaker and seg.is_dubbed:
                    seg.age_group = age
            logger.info("Speaker override: %s age forced to %s", speaker, age)
        gender = _norm_gender(str(spec.get("gender") or ""))
        if gender == GENDER_UNKNOWN:
            continue
        for seg in segments:
            if seg.speaker == speaker and seg.is_dubbed:
                seg.gender = gender
        forced[speaker] = GenderDecision(
            speaker, gender, 1.0, False, [Vote("override", gender, 99.0, "speaker_overrides.json")], source="override"
        )
        logger.info("Speaker override: %s forced to %s", speaker, gender)
    return forced
