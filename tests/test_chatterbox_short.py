from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.tts.chatterbox import ChatterboxTTSBackend, is_short_utterance, utterance_candidates


def test_short_utterance_candidates_include_emphasis_variants():
    assert is_short_utterance("What?")
    assert is_short_utterance("And...")
    assert is_short_utterance("What")
    assert not is_short_utterance("Hello there.")
    variants = utterance_candidates("What?")
    assert variants[0] == "What?"
    assert any(v.endswith("!") or "?!" in v or v.endswith("...") for v in variants[1:])
    assert any("Well" in v or "," in v for v in variants)


def test_chatterbox_one_word_crash_falls_back_to_variant(tmp_path: Path):
    class ShortCrash:
        sr = 24000

        def __init__(self) -> None:
            self.calls: list[str] = []

        def generate(self, text, language_id=None, **kwargs):
            self.calls.append(text)
            tokens = [tok for tok in text.replace("?", " ").replace("!", " ").split() if tok]
            if len(tokens) <= 1 and "?!" not in text and not text.endswith("!"):
                raise RuntimeError("max(): Expected reduction dim 1 to have non-zero size")
            return np.zeros(2400, dtype=np.float32)

    backend = ChatterboxTTSBackend(device="cpu")
    backend._model = ShortCrash()
    backend._multilingual = True
    out = tmp_path / "what.wav"
    backend.synthesize("What?", out, language="en")
    assert out.exists()
    assert backend._model.calls[0] == "What?"
    assert any(call != "What?" for call in backend._model.calls)


def test_chatterbox_and_ellipsis_line_recovers(tmp_path: Path):
    class AlwaysEmptyOnBare:
        sr = 24000

        def generate(self, text, language_id=None, **kwargs):
            if text.strip() in {"And", "And...", "And."}:
                raise RuntimeError("max(): Expected reduction dim 1 to have non-zero size")
            return np.ones(1800, dtype=np.float32) * 0.01

    backend = ChatterboxTTSBackend(device="cpu")
    backend._model = AlwaysEmptyOnBare()
    backend._multilingual = True
    out = tmp_path / "and.wav"
    backend.synthesize("And...", out, language="en")
    assert out.exists()
    assert out.stat().st_size > 0
