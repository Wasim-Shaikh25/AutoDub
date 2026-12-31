"""
Unit tests for v3.6 item 49 (IndexTTS-2.5 alternative TTS backend).

All tests run on CPU with no real model weights and no network access --
they mock the heavy model calls and verify only the plumbing this task was
scoped to deliver: backend dispatch, best-of-N gate/ranking logic, and the
fallback-to-Chatterbox path. See tts_backends.py's module docstring for
exactly what is real vs. stubbed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tts_backends as t


# --------------------------------------------------------------------
# Backend dispatch
# --------------------------------------------------------------------

def test_build_backend_chatterbox():
    model = object()
    synth_fn = mock.Mock(return_value=np.zeros(100, dtype=np.float32))
    b = t.build_backend("chatterbox", model=model, tts_kind="ChatterboxTTS", sample_rate=24000, synth_fn=synth_fn)
    assert isinstance(b, t.ChatterboxBackend)
    assert b.is_available() is True
    wav, sr = b.synthesize("hello", "ref.wav")
    assert sr == 24000
    synth_fn.assert_called_once()


def test_chatterbox_backend_unavailable_when_model_is_none():
    b = t.ChatterboxBackend(model=None, tts_kind="ChatterboxTTS", sample_rate=24000, synth_fn=mock.Mock())
    assert b.is_available() is False
    with pytest.raises(t.BackendUnavailableError):
        b.synthesize("hello", "ref.wav")


def test_chatterbox_backend_uses_rng_guard_when_seed_given():
    synth_fn = mock.Mock(return_value=np.zeros(10, dtype=np.float32))
    rng_run = mock.Mock(side_effect=lambda seed, fn, *a: fn(*a))
    b = t.ChatterboxBackend(model=object(), tts_kind="ChatterboxTTS", sample_rate=24000,
                             synth_fn=synth_fn, rng_run_fn=rng_run)
    b.synthesize("hello", "ref.wav", seed=42)
    rng_run.assert_called_once()
    assert rng_run.call_args[0][0] == 42
    synth_fn.assert_called_once()


def test_build_backend_rejects_unknown_name():
    with pytest.raises(ValueError):
        t.build_backend("totally-made-up-engine")


# --------------------------------------------------------------------
# IndexTTS-2.5: honest unavailability on this machine
# --------------------------------------------------------------------

def test_indextts25_is_unavailable_without_the_real_package():
    b = t.IndexTTS25Backend()
    # This machine has no `indextts` package installed (not on PyPI; see
    # scripts/install_indextts2.sh) and no GPU, so this must be False.
    assert b.is_available() is False


def test_indextts25_synthesize_raises_backend_unavailable():
    b = t.IndexTTS25Backend()
    with pytest.raises(t.BackendUnavailableError):
        b.synthesize("hello", "ref.wav")


def test_indextts25_available_when_import_succeeds(monkeypatch):
    """If the real package WERE importable, is_available() must say so.
    We fake the import via sys.modules rather than claiming anything about
    real inference."""
    fake_indextts = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "indextts", fake_indextts)
    b = t.IndexTTS25Backend()
    assert b.is_available() is True


def test_indextts25_synthesize_calls_infer_with_dual_prompt_when_loadable(monkeypatch):
    """Verify the dual-prompt call shape (speaker prompt + emotion prompt +
    emo_alpha) WITHOUT needing the real model: patch `_load` to return a
    mock model."""
    b = t.IndexTTS25Backend()
    fake_model = mock.Mock()
    fake_model.infer = mock.Mock(return_value=np.zeros(1000, dtype=np.float32))
    fake_model.sr = 22050
    monkeypatch.setattr(b, "_load", lambda: fake_model)
    emo_ref = np.ones(500, dtype=np.float32)
    wav, sr = b.synthesize(
        "hello world", "spk_ref.wav", emo_ref_wav=emo_ref, emo_alpha=0.7, seed=5,
    )
    assert sr == 22050
    fake_model.infer.assert_called_once()
    kwargs = fake_model.infer.call_args.kwargs
    assert kwargs["spk_audio_prompt"] == "spk_ref.wav"
    assert kwargs["emo_audio_prompt"] is emo_ref
    assert kwargs["emo_alpha"] == 0.7
    assert kwargs["seed"] == 5


# --------------------------------------------------------------------
# Dry-run stub: deterministic, duration scales with text, never silent-zero
# --------------------------------------------------------------------

def test_dryrun_backend_is_always_available_and_deterministic():
    b = t.DryRunIndexTTS25Backend()
    assert b.is_available() is True
    wav1, sr1 = b.synthesize("a short line", "ref.wav", seed=7)
    wav2, sr2 = b.synthesize("a short line", "ref.wav", seed=7)
    np.testing.assert_array_equal(wav1, wav2)
    assert sr1 == sr2 == 24000
    assert wav1.size > 0


def test_dryrun_backend_duration_grows_with_text_length():
    b = t.DryRunIndexTTS25Backend()
    short_wav, _ = b.synthesize("hi", "ref.wav", seed=1)
    long_wav, _ = b.synthesize(" ".join(["word"] * 40), "ref.wav", seed=1)
    assert long_wav.size > short_wav.size


# --------------------------------------------------------------------
# Best-of-N selection (the "pick-the-best-of-N" item 49 requirement)
# --------------------------------------------------------------------

def _metrics(**kw):
    base = dict(candidate_id="x", late_ms=0.0, crosses_next=False, trunc_s=0.0,
                word_overlap=0.95, noun_ok=True, has_repetition=False)
    base.update(kw)
    return t.CandidateMetrics(**base)


def test_select_best_of_n_empty_returns_none():
    winner, reason = t.select_best_of_n([])
    assert winner is None
    assert reason == "no_candidates"


def test_select_best_of_n_picks_highest_expression_among_gate_passers():
    good_but_dull = _metrics(candidate_id="dull", expr_score=30.0)
    good_and_expressive = _metrics(candidate_id="expressive", expr_score=70.0)
    fails_timing = _metrics(candidate_id="late", late_ms=5000.0, expr_score=99.0)
    winner, reason = t.select_best_of_n([good_but_dull, good_and_expressive, fails_timing])
    assert winner.candidate_id == "expressive"
    assert "gate4_expression_rank" in reason


def test_select_best_of_n_excludes_timing_failures_when_a_pass_exists():
    passes = _metrics(candidate_id="passes", late_ms=10.0, expr_score=10.0)
    fails_timing = _metrics(candidate_id="too_late", late_ms=9999.0, expr_score=100.0)
    winner, _ = t.select_best_of_n([passes, fails_timing])
    assert winner.candidate_id == "passes"


def test_select_best_of_n_falls_back_to_best_available_when_all_fail_timing():
    """Gate 1 failing for everyone must not return None -- it should keep
    going with the full pool so the line never gets dropped outright."""
    a = _metrics(candidate_id="a", late_ms=5000.0, word_overlap=0.95)
    b = _metrics(candidate_id="b", late_ms=6000.0, word_overlap=0.80)
    winner, reason = t.select_best_of_n([a, b])
    assert winner is not None
    assert winner.candidate_id == "a"  # higher word_overlap wins the fallback tie-break
    assert "gate1_timing_all_failed" in reason


def test_select_best_of_n_rejects_back_asr_failures():
    good_asr = _metrics(candidate_id="good", word_overlap=0.90, noun_ok=True, expr_score=10.0)
    bad_asr = _metrics(candidate_id="bad", word_overlap=0.40, noun_ok=False, expr_score=100.0)
    winner, reason = t.select_best_of_n([good_asr, bad_asr])
    assert winner.candidate_id == "good"
    assert "gate2_back_asr" in reason


def test_select_best_of_n_without_any_expression_scores_uses_fallback_ranking():
    a = _metrics(candidate_id="a", word_overlap=0.90, late_ms=10.0)
    b = _metrics(candidate_id="b", word_overlap=0.99, late_ms=10.0)
    winner, reason = t.select_best_of_n([a, b])
    assert winner.candidate_id == "b"
    assert "gate4_expression_unavailable_fallback_ranking" in reason


def test_gate3_identity_blocks_wrong_speaker():
    wrong_voice = _metrics(candidate_id="wrong", spk_cos_to_ref=0.50, expr_score=99.0)
    right_voice = _metrics(candidate_id="right", spk_cos_to_ref=0.85, expr_score=1.0)
    winner, reason = t.select_best_of_n([wrong_voice, right_voice])
    assert winner.candidate_id == "right"
    assert "gate3_identity" in reason


def test_gate3_identity_blocks_ambiguous_speaker_margin():
    ambiguous = _metrics(candidate_id="ambiguous", spk_cos_to_ref=0.80, other_char_cos=0.78, expr_score=99.0)
    clear = _metrics(candidate_id="clear", spk_cos_to_ref=0.80, other_char_cos=0.40, expr_score=1.0)
    winner, _ = t.select_best_of_n([ambiguous, clear])
    assert winner.candidate_id == "clear"


# --------------------------------------------------------------------
# Energy envelope transfer: real numeric behaviour, no mocks
# --------------------------------------------------------------------

def test_energy_envelope_transfer_preserves_duration():
    sr = 16000
    src = (np.random.default_rng(0).standard_normal(sr) * 0.5).astype(np.float32)
    dub = (np.random.default_rng(1).standard_normal(sr // 2) * 0.01).astype(np.float32)
    out = t.energy_envelope_transfer(src, dub, strength=0.65)
    assert out.shape == dub.shape


def test_energy_envelope_transfer_raises_loudness_of_quiet_dub_toward_loud_src():
    sr = 16000
    loud_src = (np.sin(2 * np.pi * 220 * np.arange(sr) / sr) * 0.8).astype(np.float32)
    quiet_dub = (np.sin(2 * np.pi * 220 * np.arange(sr) / sr) * 0.01).astype(np.float32)
    out = t.energy_envelope_transfer(loud_src, quiet_dub, strength=1.0)
    rms_before = np.sqrt(np.mean(quiet_dub.astype(np.float64) ** 2))
    rms_after = np.sqrt(np.mean(out.astype(np.float64) ** 2))
    assert rms_after > rms_before * 5  # pulled substantially louder, not time/pitch shifted
    assert out.shape == quiet_dub.shape


def test_energy_envelope_transfer_handles_empty_input_gracefully():
    out = t.energy_envelope_transfer(np.array([], dtype=np.float32), np.ones(10, dtype=np.float32))
    assert out.shape == (10,)
    out2 = t.energy_envelope_transfer(np.ones(10, dtype=np.float32), np.array([], dtype=np.float32))
    assert out2.size == 0


def test_energy_envelope_transfer_never_clips_above_unity():
    sr = 8000
    src = np.ones(sr, dtype=np.float32) * 0.99
    dub = np.ones(sr, dtype=np.float32) * 0.5
    out = t.energy_envelope_transfer(src, dub, strength=1.0)
    assert np.max(np.abs(out)) <= 0.981
