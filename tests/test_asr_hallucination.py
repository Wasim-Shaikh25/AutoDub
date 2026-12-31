from __future__ import annotations

import json
from pathlib import Path

from autodub.asr.hallucination import (
    drop_hallucinated_segments,
    filter_hallucinated_segments,
    is_hallucinated_segment,
    is_hallucinated_text,
)
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.transcribe import run_transcribe
from tests.conftest import write_dialogue_bed


def test_confidence_gates_drop_low_quality_whisper_segments():
    noisy = DialogueSegment("n", 0.0, 1.0, "Hello there", no_speech_prob=0.66, avg_logprob=-0.2)
    quiet = DialogueSegment("q", 1.0, 2.0, "Stay with me", no_speech_prob=0.1, avg_logprob=-1.21)
    packed = DialogueSegment("p", 2.0, 3.0, "repeat loop", no_speech_prob=0.1, avg_logprob=-0.2, compression_ratio=2.41)
    clean = DialogueSegment("c", 3.0, 4.0, "사랑합니다.", no_speech_prob=0.65, avg_logprob=-1.2, compression_ratio=2.4)
    assert is_hallucinated_segment(noisy)
    assert is_hallucinated_segment(quiet)
    assert is_hallucinated_segment(packed)
    assert not is_hallucinated_segment(clean)
    kept, dropped = filter_hallucinated_segments([noisy, quiet, packed, clean])
    assert [seg.id for seg in kept] == ["c"]
    assert {seg.id for seg in dropped} == {"n", "q", "p"}


def test_repeated_phrase_and_credit_spam_are_hallucinations():
    assert is_hallucinated_text("thank you thank you thank you")
    # Single-occurrence KO/EN phrase matches and the subtitle-credit regex were
    # removed (ISSUE-104, LLM replacement) -- structural loops still caught below.
    assert not is_hallucinated_text("MBC 뉴스")
    assert is_hallucinated_text("MBC 뉴스 MBC 뉴스 MBC 뉴스")
    assert not is_hallucinated_text("Subtitles by Amara.org")
    assert is_hallucinated_text("아아아아")
    assert is_hallucinated_text("la la la la")
    assert not is_hallucinated_text("Thank you.")
    assert not is_hallucinated_text("Don't go, please.")
    kept = drop_hallucinated_segments(
        [
            DialogueSegment("a", 0.0, 1.0, "thank you thank you thank you", avg_logprob=-0.2),
            DialogueSegment("b", 1.0, 2.0, "Please wait.", avg_logprob=-0.2, no_speech_prob=0.04),
        ]
    )
    assert [seg.id for seg in kept] == ["b"]


def test_stage2_logs_dropped_hallucination_count(tmp_path: Path):
    work = tmp_path / "work"
    vocals = work / "stage1" / "vocals.wav"
    write_dialogue_bed(vocals)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    # Inject happens inside stub transcribe; telemetry still records the drop pass.
    segments = run_transcribe(work, settings, "ko")
    telemetry = json.loads((work / "stage2" / "asr_telemetry.json").read_text(encoding="utf-8"))
    assert "hallucinated_dropped" in telemetry
    assert telemetry["asr_segments_kept"] == len(segments)
    assert telemetry["max_no_speech"] == 0.65
    assert telemetry["min_logprob"] == -1.2
    assert telemetry["max_compression"] == 2.4
