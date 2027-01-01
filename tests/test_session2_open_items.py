from __future__ import annotations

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


def test_llm_env_overrides_reach_settings(monkeypatch):
    monkeypatch.setenv("AUTODUB_LLM_MODEL", "example/local-model")
    monkeypatch.setenv("AUTODUB_LLM_4BIT", "0")
    settings = get_settings()
    assert settings.llm_model == "example/local-model"
    assert settings.llm_4bit is False
