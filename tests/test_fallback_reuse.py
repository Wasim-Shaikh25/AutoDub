from __future__ import annotations

from pathlib import Path

from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.synthesize import (
    _guard_unintelligible_takes,
    release_stage5_models,
    reset_stage5_model_load_counts,
)
from autodub.tts.stub import StubTTS
from tests.conftest import write_tone


def test_intelligibility_loop_loads_tts_once(tmp_path: Path, monkeypatch):
    release_stage5_models()
    reset_stage5_model_load_counts()
    loads = {"n": 0}

    class CountingTTS(StubTTS):
        def __init__(self, *args, **kwargs):
            loads["n"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("autodub.stages.synthesize.build_tts", lambda settings: CountingTTS())

    prepared = []
    for i in range(3):
        raw = tmp_path / f"seg_{i:04d}.wav"
        write_tone(raw, 0.6)
        prepared.append(
            {
                "seg": DialogueSegment(f"seg_{i:04d}", 0.0, 1.0, "Hi", translated="Don't go please."),
                "text": "Don't go please.",
                "raw_path": raw,
                "mapped": {},
                "speaker_ref": None,
                "emotion_ref": None,
            }
        )

    def fake_transcribe(path: Path) -> str:
        return "mmm blah"

    settings = get_settings(
        backend="stub",
        tts="stub",
        translator="stub",
        device="cpu",
        verify_tts_intelligibility="all",
    )
    _guard_unintelligible_takes(
        prepared,
        settings,
        set(),
        {item["seg"].id: 1.0 for item in prepared},
        None,
        workers=1,
        faults=[],
        transcribe_fn=fake_transcribe,
    )
    # One load for the retry loop, not one load per flagged line.
    assert loads["n"] == 1
