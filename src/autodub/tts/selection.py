"""Multi-gate best-take selection for Stage 5 TTS candidates.

This is a genuine merge, not an append: before this module, ``tts/guard.py`` ranked candidate
takes on ONE axis only (duration/runaway-ness, via ``TakeScore.rank``). Ported from
the deleted ``layer_pipeline`` tree's ``v3.x/v3.6/tts_backends.py`` (item 49), ``select_best_of_n()``
ranks candidates through a 4-gate waterfall -- timing -> back-ASR -> identity ->
expression-rank -- where each gate narrows the candidate pool (or leaves it unchanged if the
gate would reject everyone) before the next gate runs.

This module keeps ``guard.py``'s ``TakeScore``/``is_runaway_clip``/``pick_best_take``/
``tighter_tts_params``/``MAX_GUARD_RETRIES`` as gate 1 (callers that only have duration/runaway
data keep getting exactly today's behavior via ``pick_best_take``), and layers the missing
gates 2-4 on top as new, optional data on each candidate:

* Gate 2 (back-ASR) reuses this repo's own real back-ASR module, ``audio/intelligibility.py``
  (``check_intelligibility``) -- layer_pipeline's own back-ASR gate was a word-overlap/noun
  check with no src/autodub equivalent to merge against; this repo already has a more complete,
  real (non-stub) one, so gate 2 here is "does this candidate already pass it", not a reimplementation.
* Gate 3 (identity) reuses ``tts/identity_gate.py`` (Phase B) / ``audio/voice_identity.py``
  (Phase A): own-vs-other cosine margin.
* Gate 4 (expression rank) is an optional hook (``expr_score: float | None``) for a future
  expression-quality scorer; src/autodub has no such model today (layer_pipeline's own was
  "merged-unverified-on-GPU"), so when nobody has a score this gate falls back to gate 1's
  existing duration/runaway rank -- the same tie-break ``pick_best_take`` already uses, not a
  new fabricated metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from autodub.tts.guard import TakeScore, pick_best_take

__all__ = [
    "CandidateScore",
    "gate1_timing",
    "gate2_back_asr",
    "gate3_identity",
    "select_best_of_n",
]


@dataclass
class CandidateScore:
    """One TTS candidate take, with every gate's data it has available.

    ``take`` (gate 1, always present) comes straight from ``tts/guard.py:score_take``.
    The rest are optional: a caller that only ran the duration guard leaves them ``None``, and
    ``select_best_of_n`` degrades gate-by-gate exactly like layer_pipeline's original did when a
    gate's data (e.g. an expression score) wasn't available for anyone.
    """

    take: TakeScore
    intelligibility_ok: Optional[bool] = None  # gate 2: audio/intelligibility.check_intelligibility(...).ok
    identity_cos_own: Optional[float] = None  # gate 3
    identity_cos_other: Optional[float] = None  # gate 3
    identity_margin_ok: Optional[bool] = None  # gate 3: pre-computed verdict (see gate3_identity)
    expr_score: Optional[float] = None  # gate 4, 0-100-ish; None if no scorer ran


def gate1_timing(c: CandidateScore) -> bool:
    """Not-runaway, per the existing duration/runaway guard."""
    return not c.take.runaway


def gate2_back_asr(c: CandidateScore) -> bool:
    """No intelligibility data -> don't block on it (same "missing data doesn't fail the gate"
    rule layer_pipeline's gate3_identity used); otherwise require a pass."""
    return c.intelligibility_ok is None or bool(c.intelligibility_ok)


def gate3_identity(c: CandidateScore) -> bool:
    """No identity data -> don't block on it; otherwise require the precomputed margin verdict."""
    return c.identity_margin_ok is None or bool(c.identity_margin_ok)


def select_best_of_n(candidates: list[CandidateScore]) -> tuple[Optional[CandidateScore], str]:
    """4-gate waterfall: timing -> back-ASR -> identity -> expression-rank.

    At each gate, candidates failing that gate are dropped UNLESS that would empty the pool, in
    which case the whole pool survives to the next gate (same "don't throw away every take just
    because none is perfect" rule layer_pipeline's own selector used).

    Returns ``(winner_or_None, reason)``; ``winner is None`` only when ``candidates`` is empty.
    """
    if not candidates:
        return None, "no_candidates"

    stages: list[str] = []

    g1 = [c for c in candidates if gate1_timing(c)]
    stages.append("gate1_timing" if g1 else "gate1_timing_all_failed")
    pool = g1 if g1 else candidates

    g2 = [c for c in pool if gate2_back_asr(c)]
    stages.append("gate2_back_asr" if g2 else "gate2_back_asr_all_failed")
    pool = g2 if g2 else pool

    g3 = [c for c in pool if gate3_identity(c)]
    stages.append("gate3_identity" if g3 else "gate3_identity_all_failed")
    pool = g3 if g3 else pool

    scored = [c for c in pool if c.expr_score is not None]
    if scored:
        winner = max(scored, key=lambda c: c.expr_score)
        stages.append("gate4_expression_rank")
        return winner, "+".join(stages)

    # No expression score available for anyone left in the pool: fall back to gate 1's existing
    # duration/runaway rank (the same tie-break pick_best_take already uses in production).
    winner_take = pick_best_take([c.take for c in pool])
    winner = next(c for c in pool if c.take is winner_take)
    stages.append("gate4_expression_unavailable_fallback_ranking")
    return winner, "+".join(stages)
