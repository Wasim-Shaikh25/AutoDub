from __future__ import annotations

import numpy as np

from autodub.tts.identity_gate import tts_identity_gate


def _fake_embed(wav: np.ndarray, sr: int) -> np.ndarray:
    """Deterministic 1-D "embedding": just the clip's mean, broadcast to a 2-vector so cosine
    similarity behaves like a real embedding comparison without needing WavLM/torch in tests."""
    mean = float(np.mean(wav)) if wav.size else 0.0
    return np.asarray([mean, 1.0 - abs(mean)], dtype=np.float32)


def test_identity_gate_passes_when_own_fingerprint_is_closest():
    own_fp = _fake_embed(np.full(100, 0.9, dtype=np.float32), 16000)
    other_fps = {"char_b": _fake_embed(np.full(100, 0.1, dtype=np.float32), 16000)}
    dub_wav = np.full(1000, 0.9, dtype=np.float32)

    result = tts_identity_gate(
        _fake_embed,
        dub_wav,
        16000,
        own_fp,
        other_fps,
        available_window_s=2.0,
        own_source_duration_s=1.9,
    )
    assert result.status == "PASS"
    assert not result.replaced
    assert result.ledger["voice_identity_gate"] == "PASS"


def test_identity_gate_rerenders_on_mismatch_and_accepts_fixed_take():
    own_fp = _fake_embed(np.full(100, 0.9, dtype=np.float32), 16000)
    other_fps = {"char_b": _fake_embed(np.full(100, 0.1, dtype=np.float32), 16000)}
    # Mismatched take: closer to char_b than to its own character.
    mismatched = np.full(1000, 0.1, dtype=np.float32)
    fixed = np.full(1000, 0.9, dtype=np.float32)
    calls = []

    def rerender(attempt: int):
        calls.append(attempt)
        return fixed

    result = tts_identity_gate(
        _fake_embed,
        mismatched,
        16000,
        own_fp,
        other_fps,
        available_window_s=2.0,
        own_source_duration_s=1.9,
        rerender=rerender,
        max_retries=2,
    )
    assert calls == [1]
    assert result.status == "PASS"
    assert result.replaced
    assert np.array_equal(result.wav, fixed)


def test_identity_gate_rejects_rerender_that_violates_late_line_timing():
    """A rerender that fixes identity but overruns the available window/late-tolerance is
    rejected: the mandatory timing_guard wrapper must win over the identity fix."""
    own_fp = _fake_embed(np.full(100, 0.9, dtype=np.float32), 16000)
    other_fps = {"char_b": _fake_embed(np.full(100, 0.1, dtype=np.float32), 16000)}
    mismatched = np.full(1000, 0.1, dtype=np.float32)
    sr = 16000
    # This "fixed" take is identity-correct but ~3s long against a 2s window -- must be rejected.
    too_long = np.full(int(3.0 * sr), 0.9, dtype=np.float32)

    def rerender(attempt: int):
        return too_long

    result = tts_identity_gate(
        _fake_embed,
        mismatched,
        sr,
        own_fp,
        other_fps,
        available_window_s=2.0,
        own_source_duration_s=1.9,
        rerender=rerender,
        max_retries=2,
    )
    assert result.status == "FLAG"
    assert not result.replaced
    assert np.array_equal(result.wav, mismatched)
    assert result.ledger["history"][-1]["verdict"] == "rerender_rejected_timing"


def test_identity_gate_flags_after_exhausting_retries():
    own_fp = _fake_embed(np.full(100, 0.9, dtype=np.float32), 16000)
    other_fps = {"char_b": _fake_embed(np.full(100, 0.1, dtype=np.float32), 16000)}
    mismatched = np.full(1000, 0.1, dtype=np.float32)

    def rerender(attempt: int):
        return mismatched  # never fixes it

    result = tts_identity_gate(
        _fake_embed,
        mismatched,
        16000,
        own_fp,
        other_fps,
        available_window_s=2.0,
        own_source_duration_s=1.9,
        rerender=rerender,
        max_retries=2,
    )
    assert result.status == "FLAG"
    assert result.ledger["rerenders"] == 2


def test_identity_gate_with_no_own_fingerprint_is_not_measured():
    other_fps = {"char_b": _fake_embed(np.full(100, 0.1, dtype=np.float32), 16000)}
    dub_wav = np.full(1000, 0.9, dtype=np.float32)
    result = tts_identity_gate(
        _fake_embed,
        dub_wav,
        16000,
        None,
        other_fps,
        available_window_s=2.0,
        own_source_duration_s=1.9,
    )
    assert result.status == "not_measured"
