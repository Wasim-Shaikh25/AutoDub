from __future__ import annotations

from pathlib import Path

from autodub.audio.loudness import LOUDNESS_FLOOR_LUFS, measure_integrated_lufs, resolve_target_lufs
from tests.conftest import write_tone


def test_measure_and_match_original_loudness(tmp_path: Path):
    wav = write_tone(tmp_path / "src.wav", duration=3.0, freq=220, amp=0.2)
    measured = measure_integrated_lufs(wav)
    assert measured is not None
    assert -40.0 < measured < 0.0
    matched = resolve_target_lufs(wav, mode="match", fallback_lufs=-23.0)
    assert abs(matched - measured) < 0.2


def test_fixed_loudness_and_fallback(tmp_path: Path):
    missing = tmp_path / "missing.wav"
    assert resolve_target_lufs(missing, mode="match", fallback_lufs=-23.0) == -23.0
    wav = write_tone(tmp_path / "src.wav", duration=2.0, amp=0.2)
    assert resolve_target_lufs(wav, mode="fixed", fallback_lufs=-23.0, explicit_lufs=-16.0) == -16.0


def test_quiet_source_is_lifted_to_loudness_floor(tmp_path: Path):
    wav = write_tone(tmp_path / "quiet.wav", duration=3.0, freq=180, amp=0.01)
    measured = measure_integrated_lufs(wav)
    assert measured is not None
    assert measured < LOUDNESS_FLOOR_LUFS
    target = resolve_target_lufs(wav, mode="match", fallback_lufs=-23.0)
    assert target == LOUDNESS_FLOOR_LUFS
