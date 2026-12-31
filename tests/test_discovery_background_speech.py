from __future__ import annotations

import numpy as np

from autodub.audio.vad import SpeechRegion
from autodub.discovery import nonverbal
from autodub.discovery.background_speech import (
    AsrResult,
    BackgroundCandidate,
    discover_and_filter,
    discover_unsubtitled_bg_speech,
    filter_bg_candidates,
    promote_to_segments,
)
from autodub.models import DialogueSegment, LAYER_FOREGROUND


SR = 16000


def _tone(duration_s: float, amplitude: float = 0.2) -> np.ndarray:
    n = int(duration_s * SR)
    return (amplitude * np.ones(n, dtype=np.float32))


def _vocals(total_s: float = 10.0) -> np.ndarray:
    return _tone(total_s, amplitude=0.15)


def _stub_asr(text: str, *, avg_logprob: float = -0.3, no_speech_prob: float = 0.1, no_asr_segments: bool = False, compression_ratio: float = 1.2):
    def _fn(mono: np.ndarray, sr: int) -> AsrResult:
        return AsrResult(
            text=text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            no_asr_segments=no_asr_segments,
            compression_ratio=compression_ratio,
        )

    return _fn


def test_nonverbal_interface_is_inert_passthrough():
    decision = nonverbal.classify("some text")
    assert decision.nonverbal is False
    assert decision.checked is False


def test_discover_skips_short_regions():
    vocals = _vocals()
    regions = [SpeechRegion(1.0, 1.2)]  # 0.2s, below MIN_SPAN_S
    candidates = discover_unsubtitled_bg_speech(vocals, SR, regions, _stub_asr("hello there"))
    assert candidates == []


def test_discover_skips_quiet_regions():
    vocals = np.zeros(int(10 * SR), dtype=np.float32)  # silence everywhere
    regions = [SpeechRegion(1.0, 2.0)]
    candidates = discover_unsubtitled_bg_speech(vocals, SR, regions, _stub_asr("hello there"))
    assert candidates == []


def test_discover_skips_empty_transcription():
    vocals = _vocals()
    regions = [SpeechRegion(1.0, 2.0)]
    candidates = discover_unsubtitled_bg_speech(vocals, SR, regions, _stub_asr(""))
    assert candidates == []


def test_discover_keeps_real_candidate():
    vocals = _vocals()
    regions = [SpeechRegion(1.0, 2.0)]
    candidates = discover_unsubtitled_bg_speech(vocals, SR, regions, _stub_asr("hello there friend"))
    assert len(candidates) == 1
    assert candidates[0].src_text == "hello there friend"
    assert not candidates[0].is_overlapping


def test_discover_drops_overlap_duplicate_of_foreground_line():
    vocals = _vocals()
    regions = [SpeechRegion(1.0, 2.0)]
    fg = DialogueSegment(id="seg_0000", start=0.9, end=2.1, text="hello there friend", layer=LAYER_FOREGROUND)
    candidates = discover_unsubtitled_bg_speech(
        vocals, SR, regions, _stub_asr("hello there friend"), dialogues=[fg]
    )
    assert candidates == []  # near-identical text to the overlapping foreground line -> dropped


def test_discover_keeps_distinct_overlap_candidate():
    vocals = _vocals()
    regions = [SpeechRegion(1.0, 2.0)]
    fg = DialogueSegment(id="seg_0000", start=0.9, end=2.1, text="completely different words", layer=LAYER_FOREGROUND)
    candidates = discover_unsubtitled_bg_speech(
        vocals, SR, regions, _stub_asr("something else entirely said here"), dialogues=[fg]
    )
    assert len(candidates) == 1
    assert candidates[0].is_overlapping
    assert candidates[0].overlap_segment_id == "seg_0000"


def test_filter_bg_candidates_rejects_short_text():
    candidates = [BackgroundCandidate(start=1.0, end=2.0, src_text="hi")]
    kept, decisions = filter_bg_candidates(candidates)
    assert kept == []
    assert decisions[0].keep is False
    assert "source_too_short" in decisions[0].reason


def test_filter_bg_candidates_rejects_no_asr_segments():
    candidates = [BackgroundCandidate(start=1.0, end=2.0, src_text="whatever", no_asr_segments=True)]
    kept, decisions = filter_bg_candidates(candidates)
    assert kept == []
    assert decisions[0].reason == "retranscription_empty(no_asr_segments)"


def test_filter_bg_candidates_rejects_high_no_speech_prob():
    candidates = [BackgroundCandidate(start=1.0, end=2.0, src_text="some real words here", no_speech_prob=0.9)]
    kept, decisions = filter_bg_candidates(candidates)
    assert kept == []
    assert "low_asr_confidence" in decisions[0].reason


def test_filter_bg_candidates_rejects_repeated_syllable_loop():
    candidates = [BackgroundCandidate(start=1.0, end=2.0, src_text="hahahahahaha")]
    kept, decisions = filter_bg_candidates(candidates)
    assert kept == []
    assert decisions[0].reason == "repeated_syllable_loop"


def test_filter_bg_candidates_keeps_good_candidate():
    candidates = [BackgroundCandidate(start=1.0, end=2.0, src_text="someone laughed loudly over there")]
    kept, decisions = filter_bg_candidates(candidates)
    assert len(kept) == 1
    assert decisions[0].keep is True


def test_filter_bg_candidates_rejects_moderate_confidence_overlap():
    candidates = [
        BackgroundCandidate(
            start=1.0, end=2.0, src_text="someone laughed loudly over there",
            avg_logprob=-1.5, is_overlapping=True,
        )
    ]
    kept, decisions = filter_bg_candidates(candidates)
    assert kept == []
    assert "moderate_asr_confidence_on_overlapping_candidate" in decisions[0].reason


def test_promote_to_segments_builds_dubbed_foreground_segments():
    candidates = [BackgroundCandidate(start=1.0, end=2.0, src_text="someone laughed loudly over there")]
    kept, _decisions = filter_bg_candidates(candidates)
    segments = promote_to_segments(kept, start_index=1)
    assert len(segments) == 1
    seg = segments[0]
    assert seg.id == "bg_0001"
    assert seg.layer == LAYER_FOREGROUND
    assert seg.is_dubbed
    assert seg.translated == ""
    assert seg.text == "someone laughed loudly over there"


def test_promote_to_segments_avoids_id_collisions():
    vocals = _vocals()
    regions = [SpeechRegion(1.0, 2.0), SpeechRegion(5.0, 6.0)]
    segments, decisions, consumed = discover_and_filter(
        vocals, SR, regions, _stub_asr("some real speech words here"),
        existing_ids={"bg_0001"},
    )
    assert len(segments) == 2
    assert segments[0].id == "bg_0002"
    assert segments[1].id == "bg_0003"
    assert len(consumed) == 2
    assert len(decisions) == 2
