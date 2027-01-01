from __future__ import annotations

from pathlib import Path

from autodub.stages.synthesize import take_gender_conflicts


def test_take_gender_gate_flags_a_conflict(monkeypatch, tmp_path: Path):
    wav = tmp_path / "take.wav"
    wav.write_bytes(b"RIFF")

    monkeypatch.setattr(
        "autodub.stages.synthesize.estimate_wav_gender",
        lambda path: ("male", 120.0),
    )
    assert take_gender_conflicts(wav, "female") is True
    assert take_gender_conflicts(wav, "male") is False
    assert take_gender_conflicts(wav, "unknown") is False
