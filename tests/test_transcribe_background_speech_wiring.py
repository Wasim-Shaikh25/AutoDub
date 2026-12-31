from __future__ import annotations

from pathlib import Path

import pytest

from autodub.audio.io import save_wav
from autodub.audio.vad import SpeechRegion
from autodub.config import get_settings
from autodub.discovery.background_speech import AsrResult
from autodub.models import DialogueSegment
from autodub.stages import transcribe as transcribe_mod


def _write_vocals(path: Path, sr: int = 16000, duration_s: float = 6.0) -> None:
    import numpy as np

    n = int(duration_s * sr)
    audio = 0.2 * np.ones(n, dtype=np.float32)
    save_wav(path, audio, sr)


def test_discover_background_speech_wires_into_transcribe_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The real integration point: Stage 2's own helper, called with Stage 2's own data shapes
    (segments, unsubtitled regions, a vocals.wav path, settings), actually promotes a new
    background-speech candidate into the segment list, using discovery/background_speech.py."""
    vocals = tmp_path / "vocals.wav"
    _write_vocals(vocals)

    def _fake_bg_transcribe_fn(settings, source_lang):
        def _fn(mono, sr) -> AsrResult:
            return AsrResult(text="someone else speaking quietly here", avg_logprob=-0.3, no_speech_prob=0.1)

        return _fn

    monkeypatch.setattr(transcribe_mod, "_bg_transcribe_fn", _fake_bg_transcribe_fn)

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", discover_background_speech=True)
    existing = [DialogueSegment(id="seg_0000", start=0.0, end=0.5, text="hi", speaker="SPEAKER_00")]
    unsubtitled = [SpeechRegion(2.0, 3.0)]

    new_segments, remaining, meta = transcribe_mod._discover_background_speech(
        existing, unsubtitled, vocals, settings, "ko"
    )

    assert meta["enabled"] is True
    assert meta["kept"] == 1
    assert len(new_segments) == 2
    promoted = [s for s in new_segments if s.id != "seg_0000"][0]
    assert promoted.text == "someone else speaking quietly here"
    assert promoted.is_dubbed
    assert remaining == []  # the one unsubtitled region was consumed by the promoted line


def test_discover_background_speech_disabled_by_default():
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    assert settings.discover_background_speech is False


def test_discover_background_speech_is_a_noop_when_asr_finds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    vocals = tmp_path / "vocals.wav"
    _write_vocals(vocals)

    def _fake_bg_transcribe_fn(settings, source_lang):
        def _fn(mono, sr) -> AsrResult:
            return AsrResult(text="", no_asr_segments=True)

        return _fn

    monkeypatch.setattr(transcribe_mod, "_bg_transcribe_fn", _fake_bg_transcribe_fn)

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", discover_background_speech=True)
    existing = [DialogueSegment(id="seg_0000", start=0.0, end=0.5, text="hi", speaker="SPEAKER_00")]
    unsubtitled = [SpeechRegion(2.0, 3.0)]

    new_segments, remaining, meta = transcribe_mod._discover_background_speech(
        existing, unsubtitled, vocals, settings, "ko"
    )
    assert new_segments == existing
    assert remaining == unsubtitled
    assert meta["kept"] == 0
