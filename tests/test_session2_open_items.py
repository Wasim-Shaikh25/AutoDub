from __future__ import annotations

from pathlib import Path

from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.transcribe import drop_repeated_short_lines
from autodub.sync.engine import SyncConfig, TimedClip, plan_placements


def test_repeated_short_cue_is_not_dubbed_again():
    segments = [
        DialogueSegment("seg_0027", 73.72, 80.40, "same sentence"),
        DialogueSegment("seg_0028", 82.40, 82.58, "same sentence"),
    ]
    kept = drop_repeated_short_lines(segments)
    assert kept[0].is_dubbed
    assert not kept[1].is_dubbed


def test_short_line_keeps_its_own_acoustic_window():
    clips = [
        TimedClip("a", "SPEAKER_00", 1.0, 2.4, 3.2, 0),
        TimedClip("b", "SPEAKER_00", 2.5, 2.7, 0.2, 0),
    ]
    decisions = plan_placements(clips, media_duration=4.0, config=SyncConfig(mode="natural"))
    second = next(item for item in decisions if item.segment_id == "b")
    assert second.placed_end - second.placed_start >= 0.18


def test_mixer_stops_a_line_before_the_next_timestamp(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from autodub.audio.mix import _place_clips

    sr = 16000
    first = tmp_path / "a.wav"
    second = tmp_path / "b.wav"
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    sf.write(first, tone, sr)
    sf.write(second, tone[: sr // 4], sr)
    dest = np.zeros((sr * 2, 2), dtype=np.float32)
    mask = np.zeros(sr * 2, dtype=np.float32)
    _place_clips([(0.0, first), (0.4, second)], dest, mask, tmp_path, sr, sr * 2, fade_ms=4)
    # The first 1 s tone must not continue after the second line has ended.
    assert float(np.max(np.abs(dest[int(0.70 * sr) : int(0.95 * sr), 0]))) < 0.05


def test_llm_env_overrides_reach_settings(monkeypatch):
    monkeypatch.setenv("AUTODUB_LLM_MODEL", "example/local-model")
    monkeypatch.setenv("AUTODUB_LLM_4BIT", "0")
    settings = get_settings()
    assert settings.llm_model == "example/local-model"
    assert settings.llm_4bit is False


def test_v32_defaults_keep_stretch_and_pitch_off():
    settings = get_settings()
    assert settings.max_stretch_pct == 0.0
    assert settings.dialogue_pitch_semitones == 0.0
    assert settings.max_rewrite_attempts == 3
    assert settings.max_borrow_before_ms == 0


def test_dialogue_stem_stops_before_the_next_timestamp(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from autodub.audio.io import load_wav
    from autodub.audio.mix import render_dialogue_stem

    sr = 16000
    first = tmp_path / "a.wav"
    second = tmp_path / "b.wav"
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    sf.write(first, tone, sr)
    sf.write(second, tone[: sr // 4], sr)
    stem = tmp_path / "fg.wav"
    render_dialogue_stem([(0.0, first), (0.4, second)], stem, sample_rate=sr, media_duration=2.0)
    audio, out_sr = load_wav(stem)
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    assert out_sr == sr
    assert float(np.max(np.abs(mono[int(0.70 * sr) : int(0.95 * sr)]))) < 0.05
