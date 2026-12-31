"""Tests for autodub.audio.emotion_dims, ported from the deleted layer_pipeline tree's
v3.x/v3.5.3/emotion_and_chunking.py (load_emo_dim_model / predict_emo_dim).
"""

from __future__ import annotations

import numpy as np

from autodub.audio.emotion_dims import load_emo_dim_model, predict_emo_dim

SR = 16000


def test_load_emo_dim_model_never_raises_on_missing_dependency():
    # transformers/huggingface_hub may or may not be installed in this environment; either way
    # the loader must never raise, and must return a (None, None) pair on any failure.
    try:
        proc, model = load_emo_dim_model("cpu")
    except Exception as exc:  # pragma: no cover - this is exactly what must never happen
        raise AssertionError(f"load_emo_dim_model must never raise, got {exc!r}")
    assert (proc is None) == (model is None)


def test_predict_emo_dim_returns_neutral_fallback_without_model():
    wav = (0.1 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)).astype(np.float32)
    result = predict_emo_dim(None, None, wav, SR, "cpu", resample_fn=lambda w, a, b: w)
    assert result == {"arousal": 0.50, "dominance": 0.50, "valence": 0.50, "emo_emb": None}


def test_predict_emo_dim_returns_neutral_fallback_for_too_short_clip():
    proc, model = load_emo_dim_model("cpu")
    tiny_wav = np.zeros(10, dtype=np.float32)  # far under the 150ms floor at any real sample rate
    result = predict_emo_dim(proc, model, tiny_wav, SR, "cpu", resample_fn=lambda w, a, b: w)
    assert result["emo_emb"] is None
    assert result["arousal"] == 0.50
