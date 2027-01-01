"""Promote unsubtitled vocal regions into real, dubbed background-speech dialogue lines.

Ported from the deleted ``layer_pipeline`` tree's ``v3.x/v3.5.3/emotion_and_chunking.py``
(``discover_unsubtitled_bg_speech``) and ``v3.x/v3.5.3/multi_character_fixes.py``
(``filter_bg_candidates``), per ``UNIFICATION_PLAN.md`` section 1.1 / ISSUES.md item 44.

``src/autodub``'s own gap, stated plainly in the plan: ``audio/align.py:align_segments_to_vocals``
already finds real, uncovered vocal activity outside every subtitled/ASR'd window (the
``unsubtitled`` return value) -- but today those regions are only used to widen the bleed-mask
windows; they are never re-transcribed or promoted into dialogue a character actually speaks.
This module is the missing other half: given those same regions, re-ASR each one and decide
whether it is real, worth-dubbing background speech.

**Decoupled from the LLM dependency the original had.** layer_pipeline's version called an LLM
inline to translate each kept candidate before returning it. That coupling is not structural --
this module returns source-language candidates only; translation happens the normal way, through
``stages/translate.py``, once a candidate is promoted into a ``DialogueSegment`` (see
``promote_to_segments``).

**Deliberately NOT ported here: non-verbal-vocalization classification.** The original
``filter_bg_candidates`` called ``multi_character_fixes.py``'s own
``classify_line_nonverbal_v353``/``nonverbal_detector_v353`` (a third, Korean-lexical-specific
nonverbal check, distinct from -- but answering the same underlying question as --
``nonverbal_gate.py``'s ``classify``/``split_mixed``, the pair ISSUES.md item 56 flags as a
deliberately unresolved two-classifier ambiguity, see ``discovery/nonverbal.py`` and
``ISSUES/ISSUE-56/``). Silently porting a third implementation of "is this nonverbal" into this
module would just add a *third* unreconciled answer to the same open question. Instead, this
module's own quality gate (``_asr_text_quality``) only answers the strictly narrower, uncontroversial
question "is there enough real, non-garbled ASR text here to be worth dubbing at all", and the
nonverbal question itself is routed through ``discovery.nonverbal.classify`` -- today an inert
pass-through, so no candidate is dropped on nonverbal grounds until ISSUE-56 is resolved.

**Also not ported:** embedding-based speaker-distinctness filtering (layer_pipeline's
``embed_fn``/``separate_fn``/``distinct_cos_max``). That needs the voice-identity embeddings
Stage 3 (``audio/voice_identity.py``) produces, which are not available at Stage 2 where this
module runs; a future caller may re-run ``filter_bg_candidates``'s overlap-duplicate check with
real embeddings once Stage 3 has run, but that is out of this phase's scope.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

import numpy as np

from autodub.audio.intensity import slice_db
from autodub.audio.vad import SpeechRegion
from autodub.discovery import nonverbal as nonverbal_gate
from autodub.models import LAYER_FOREGROUND, DialogueSegment

__all__ = [
    "AsrResult",
    "BackgroundCandidate",
    "BackgroundDecision",
    "TranscribeFn",
    "discover_unsubtitled_bg_speech",
    "filter_bg_candidates",
    "promote_to_segments",
    "discover_and_filter",
]

# A candidate span must be at least this long to be worth a dedicated re-ASR pass.
MIN_SPAN_S = 0.45
# Below this RMS level a span is almost certainly room tone / noise floor, not speech.
MIN_SPEECH_DB = -40.0
# Ported from multi_character_fixes.py's BG_* constants (ISSUES.md item 44's fix history,
# items 59/64 included); generalized from the original's hangul-only character count to any
# script (Latin/Hangul/Hiragana-Katakana/CJK), since this module is not Korean-source-only.
MAX_NO_SPEECH_PROB = 0.50
MIN_AVG_LOGPROB = -1.0
LOWCONF_LOGPROB = -1.8
MIN_SRC_CHARS = 4
# A candidate overlapping an existing dialogue line whose re-ASR text matches that line's own
# text at or above this token-Jaccard similarity is almost certainly the same speech picked up
# twice (bleed/echo), not a second, distinct background speaker.
OVERLAP_DUPLICATE_JACCARD = 0.45

# Word-run matcher (token/Jaccard comparison): contiguous word-character spans, any
# script. Was Latin+Hangul+kana+Han-only, which scored 0 word-chars for ar/ru/hi/th
# candidates and so rejected ALL background speech in those languages via MIN_SRC_CHARS.
_WORD_CHARS_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Single-character matcher (ported from multi_character_fixes.py's `_hangul_count`, generalized
# off Korean-only, then off the Latin+Hangul+kana+Han allowlist to any script): counts
# actual word characters, not runs, for the length floor below.
_WORD_CHAR_RE = re.compile(r"[^\W_]", re.UNICODE)


@dataclass
class AsrResult:
    """What a ``TranscribeFn`` returns for one re-ASR'd span."""

    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    no_asr_segments: bool = False
    compression_ratio: float = 0.0


class TranscribeFn(Protocol):
    """Duck-typed re-ASR callback: a short mono clip in, an :class:`AsrResult` out.

    Decoupled from any specific ASR backend so this module stays testable without loading a real
    model; production callers (``stages/transcribe.py``) supply one built from whichever backend
    Stage 2 already used.
    """

    def __call__(self, mono: np.ndarray, sr: int) -> AsrResult: ...


@dataclass
class BackgroundCandidate:
    """One re-ASR'd unsubtitled span, not yet accepted or rejected."""

    start: float
    end: float
    src_text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    no_asr_segments: bool = False
    compression_ratio: float = 0.0
    rms_db: float = 0.0
    is_overlapping: bool = False
    overlap_segment_id: str | None = None


@dataclass
class BackgroundDecision:
    """A ``keep``/reject verdict for one candidate, with the reason -- always recorded, even for
    kept candidates, so a caller can log the full decision trail (same discipline as the
    ported original's own ``decisions`` list)."""

    candidate: BackgroundCandidate
    keep: bool
    reason: str = ""


def discover_unsubtitled_bg_speech(
    vocals_mono: np.ndarray,
    sr: int,
    unsubtitled_regions: Iterable[SpeechRegion],
    transcribe_fn: TranscribeFn,
    *,
    dialogues: list[DialogueSegment] | None = None,
    min_span_s: float = MIN_SPAN_S,
    min_speech_db: float = MIN_SPEECH_DB,
) -> list[BackgroundCandidate]:
    """Re-ASR each unsubtitled vocal region ``align_segments_to_vocals`` already found.

    This is the natural integration seam the unification plan calls for: rather than re-running
    VAD from scratch like layer_pipeline's original did (operating before any subtitle windows
    existed), this operates directly on the ``unsubtitled`` regions Stage 2 already computes --
    no duplicate VAD pass, no duplicate span-splitting-around-existing-dialogue logic.
    """
    dialogues = dialogues or []
    candidates: list[BackgroundCandidate] = []
    for region in unsubtitled_regions:
        st, en = float(region.start), float(region.end)
        if en - st < min_span_s:
            continue
        a, b = int(st * sr), int(en * sr)
        clip = vocals_mono[a:b]
        if clip.size == 0:
            continue
        db = slice_db(vocals_mono, sr, st, en)
        if db < min_speech_db:
            continue
        result = transcribe_fn(clip, sr)
        text = (result.text or "").strip()
        if not text:
            continue

        is_overlapping = False
        overlap_id: str | None = None
        for d in dialogues:
            if not d.is_dubbed:
                continue
            overlap_s = min(en, d.end) - max(st, d.start)
            if overlap_s > 0.10:
                is_overlapping = True
                overlap_id = d.id
                if _token_jaccard(text, d.text) >= OVERLAP_DUPLICATE_JACCARD:
                    text = ""  # same speech the foreground line already covers, not a second speaker
                break
        if not text:
            continue

        candidates.append(
            BackgroundCandidate(
                start=round(st, 3),
                end=round(en, 3),
                src_text=text,
                avg_logprob=float(result.avg_logprob),
                no_speech_prob=float(result.no_speech_prob),
                no_asr_segments=bool(result.no_asr_segments),
                compression_ratio=float(result.compression_ratio),
                rms_db=round(db, 1),
                is_overlapping=is_overlapping,
                overlap_segment_id=overlap_id,
            )
        )
    return candidates


def _token_jaccard(a: str, b: str) -> float:
    tokens_a = set(_WORD_CHARS_RE.findall(a.lower()))
    tokens_b = set(_WORD_CHARS_RE.findall(b.lower()))
    if not tokens_a:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / max(1, len(union))


def _asr_text_quality(
    text: str,
    avg_logprob: float | None,
    compression_ratio: float | None,
    *,
    min_src_chars: int = MIN_SRC_CHARS,
    max_compression: float = 2.4,
) -> tuple[bool, str]:
    """Is the re-transcribed text real enough ASR output to be worth dubbing at all?

    Ported from ``multi_character_fixes.py:bg_text_quality_v353``, minus its nonverbal-
    classification call (see module docstring) -- strictly the garbled-text/low-confidence
    checks, generalized off Korean-only character counting.
    """
    text = (text or "").strip()
    if not text:
        return False, "no_asr_text"
    chars = len(_WORD_CHAR_RE.findall(text))
    if chars < min_src_chars:
        return False, f"source_too_short({chars} word chars: '{text}')"
    core = re.sub(r"[\s.,!?]", "", text)
    if len(core) >= 6:
        for n in (1, 2, 3):
            unit = core[:n]
            if core.count(unit) >= 3 and core.count(unit) * n >= 0.75 * len(core):
                return False, "repeated_syllable_loop"
    if compression_ratio is not None and float(compression_ratio) > max_compression:
        return False, f"repetitive_asr(compression_ratio={float(compression_ratio):.2f})"
    if avg_logprob is not None and float(avg_logprob) < LOWCONF_LOGPROB:
        return False, f"low_asr_confidence(avg_logprob={float(avg_logprob):.2f})"
    return True, "ok"


def filter_bg_candidates(
    candidates: list[BackgroundCandidate],
    *,
    max_no_speech: float = MAX_NO_SPEECH_PROB,
    min_avg_logprob: float = MIN_AVG_LOGPROB,
    max_compression: float = 2.4,
) -> tuple[list[BackgroundCandidate], list[BackgroundDecision]]:
    """Decide which discovered background candidates may actually be dubbed.

    Ported from ``multi_character_fixes.py:filter_bg_candidates``, minus the nonverbal-burst and
    embedding-distinctness gates (see module docstring). Returns ``(kept, decisions)`` -- every
    candidate gets a decision record with its reason, kept or not.
    """
    kept: list[BackgroundCandidate] = []
    decisions: list[BackgroundDecision] = []
    for candidate in candidates:
        nv = nonverbal_gate.classify(candidate.src_text)
        if nv.checked and nv.nonverbal:
            decisions.append(BackgroundDecision(candidate, keep=False, reason=nv.reason))
            continue
        if candidate.no_asr_segments:
            decisions.append(
                BackgroundDecision(candidate, keep=False, reason="retranscription_empty(no_asr_segments)")
            )
            continue
        if candidate.no_speech_prob > max_no_speech:
            decisions.append(
                BackgroundDecision(
                    candidate,
                    keep=False,
                    reason=f"low_asr_confidence(no_speech_prob={candidate.no_speech_prob:.2f})",
                )
            )
            continue
        ok, why = _asr_text_quality(
            candidate.src_text,
            candidate.avg_logprob,
            candidate.compression_ratio,
            max_compression=max_compression,
        )
        if not ok:
            decisions.append(BackgroundDecision(candidate, keep=False, reason=why))
            continue
        if candidate.avg_logprob < min_avg_logprob and candidate.is_overlapping:
            decisions.append(
                BackgroundDecision(
                    candidate,
                    keep=False,
                    reason=(
                        "moderate_asr_confidence_on_overlapping_candidate"
                        f"(avg_logprob={candidate.avg_logprob:.2f})"
                    ),
                )
            )
            continue
        kept.append(candidate)
        decisions.append(BackgroundDecision(candidate, keep=True, reason="ok"))
    return kept, decisions


def promote_to_segments(
    kept: list[BackgroundCandidate],
    *,
    id_prefix: str = "bg",
    start_index: int = 1,
) -> list[DialogueSegment]:
    """Turn accepted candidates into real ``DialogueSegment``s.

    New segments start life as ``LAYER_FOREGROUND`` (``is_dubbed`` True) with no translation yet
    -- the caller re-runs ``audio.gating.classify_vocal_layers`` afterwards, exactly like every
    other segment, so the acoustic classifier (not this module) decides whether each one lands as
    foreground or background speech. ``translated`` stays empty so Stage 4 actually translates it,
    and ``speaker`` is a placeholder Stage 2's later speaker-assignment pass reassigns like any
    other segment.
    """
    out: list[DialogueSegment] = []
    for i, candidate in enumerate(kept, start=start_index):
        out.append(
            DialogueSegment(
                id=f"{id_prefix}_{i:04d}",
                start=candidate.start,
                end=candidate.end,
                text=candidate.src_text,
                speaker="SPEAKER_BG",
                layer=LAYER_FOREGROUND,
                role=LAYER_FOREGROUND,
                avg_logprob=candidate.avg_logprob,
                no_speech_prob=candidate.no_speech_prob,
                compression_ratio=candidate.compression_ratio,
                rms_db=candidate.rms_db,
            )
        )
    return out


def discover_and_filter(
    vocals_mono: np.ndarray,
    sr: int,
    unsubtitled_regions: Iterable[SpeechRegion],
    transcribe_fn: TranscribeFn,
    *,
    dialogues: list[DialogueSegment] | None = None,
    existing_ids: Iterable[str] = (),
    id_prefix: str = "bg",
    max_compression: float = 2.4,
) -> tuple[list[DialogueSegment], list[BackgroundDecision], list[SpeechRegion]]:
    """Convenience wrapper: discover -> filter -> promote.

    Returns ``(new_segments, decisions, consumed_regions)``. ``consumed_regions`` are the spans
    that became real dialogue lines -- the caller should drop them from its own ``unsubtitled``
    bookkeeping (``audio/align.py``'s bleed-window computation) so a promoted line's own span is
    not *also* treated as an unsubtitled bleed region.
    """
    candidates = discover_unsubtitled_bg_speech(
        vocals_mono, sr, unsubtitled_regions, transcribe_fn, dialogues=dialogues
    )
    kept, decisions = filter_bg_candidates(candidates, max_compression=max_compression)
    existing = set(existing_ids)
    next_index = 1
    while f"{id_prefix}_{next_index:04d}" in existing:
        next_index += 1
    segments = promote_to_segments(kept, id_prefix=id_prefix, start_index=next_index)
    consumed = [SpeechRegion(c.start, c.end) for c in kept]
    return segments, decisions, consumed
