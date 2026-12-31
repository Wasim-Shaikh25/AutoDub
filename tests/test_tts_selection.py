from __future__ import annotations

from autodub.tts.guard import TakeScore
from autodub.tts.selection import CandidateScore, select_best_of_n


def _take(path: str, *, duration: float, runaway: bool, window: float = 2.0) -> TakeScore:
    return TakeScore(path=path, duration=duration, runaway=runaway, expected=1.8, window=window, text="hello there")


def test_select_best_of_n_empty_returns_none():
    winner, reason = select_best_of_n([])
    assert winner is None
    assert reason == "no_candidates"


def test_select_best_of_n_prefers_non_runaway_over_runaway():
    candidates = [
        CandidateScore(take=_take("a.wav", duration=5.0, runaway=True)),
        CandidateScore(take=_take("b.wav", duration=2.1, runaway=False)),
    ]
    winner, reason = select_best_of_n(candidates)
    assert winner.take.path == "b.wav"
    assert "gate1_timing" in reason


def test_select_best_of_n_drops_intelligibility_failures():
    candidates = [
        CandidateScore(take=_take("a.wav", duration=2.0, runaway=False), intelligibility_ok=False),
        CandidateScore(take=_take("b.wav", duration=2.2, runaway=False), intelligibility_ok=True),
    ]
    winner, reason = select_best_of_n(candidates)
    assert winner.take.path == "b.wav"
    assert "gate2_back_asr" in reason


def test_select_best_of_n_drops_identity_mismatch():
    candidates = [
        CandidateScore(take=_take("a.wav", duration=2.0, runaway=False), identity_margin_ok=False),
        CandidateScore(take=_take("b.wav", duration=2.2, runaway=False), identity_margin_ok=True),
    ]
    winner, reason = select_best_of_n(candidates)
    assert winner.take.path == "b.wav"
    assert "gate3_identity" in reason


def test_select_best_of_n_uses_expression_rank_when_available():
    candidates = [
        CandidateScore(take=_take("a.wav", duration=2.0, runaway=False), expr_score=40.0),
        CandidateScore(take=_take("b.wav", duration=2.2, runaway=False), expr_score=70.0),
    ]
    winner, reason = select_best_of_n(candidates)
    assert winner.take.path == "b.wav"
    assert "gate4_expression_rank" in reason


def test_select_best_of_n_falls_back_to_duration_rank_without_expression_scores():
    candidates = [
        CandidateScore(take=_take("a.wav", duration=4.0, runaway=False, window=2.0)),
        CandidateScore(take=_take("b.wav", duration=2.1, runaway=False, window=2.0)),
    ]
    winner, reason = select_best_of_n(candidates)
    assert winner.take.path == "b.wav"
    assert "gate4_expression_unavailable_fallback_ranking" in reason


def test_select_best_of_n_never_empties_pool_when_all_fail_a_gate():
    """If every candidate fails gate 2, the whole pool survives to gate 3/4 rather than
    returning no winner at all."""
    candidates = [
        CandidateScore(take=_take("a.wav", duration=2.0, runaway=False), intelligibility_ok=False, expr_score=10.0),
        CandidateScore(take=_take("b.wav", duration=2.2, runaway=False), intelligibility_ok=False, expr_score=90.0),
    ]
    winner, reason = select_best_of_n(candidates)
    assert winner is not None
    assert winner.take.path == "b.wav"
    assert "gate2_back_asr_all_failed" in reason
