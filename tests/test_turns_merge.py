from __future__ import annotations

from autodub.models import DialogueSegment
from autodub.sync.turns import is_continuation_cue, merge_speaker_turns, spoken_text


def _cue(idx: int, start: float, end: float, text: str, speaker: str) -> DialogueSegment:
    return DialogueSegment(
        id=f"seg_{idx:04d}",
        start=start,
        end=end,
        text=text,
        translated=text,
        speaker=speaker,
    )


def test_mid_sentence_cues_do_not_merge_across_speaker_ids():
    segs = [
        _cue(9, 10.0, 12.4, "Um, since we're on the topic of you being a supportive wife,", "SPEAKER_13"),
        _cue(10, 12.5, 14.2, "some people say that your husband's success", "SPEAKER_14"),
        _cue(11, 14.3, 16.1, "is greatly benefited by his in-laws?", "SPEAKER_43"),
        _cue(12, 17.0, 18.0, "His in-laws?", "SPEAKER_43"),
    ]
    turns, mapping = merge_speaker_turns(segs)
    # Different speaker IDs stay split. The two SPEAKER_43 cues are 0.9 s apart,
    # so they may merge under the 1.0 s same-speaker river-flow gap.
    assert len(turns) == 3
    assert turns[0].cue_ids == ["seg_0009"]
    assert mapping["seg_0010"] == turns[1].id
    assert turns[1].speaker == "SPEAKER_14"
    assert turns[2].speaker == "SPEAKER_43"
    assert "His in-laws?" in turns[2].translated


def test_short_continuation_fragment_stays_with_same_speaker_only():
    segs = [
        _cue(16, 20.0, 24.5, "And it's true that JB Group is the most powerful conglomerate", "SPEAKER_14"),
        _cue(17, 24.6, 25.4, "in this country.", "SPEAKER_19"),
    ]
    assert not is_continuation_cue(segs[0], segs[1])
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 2


def test_complete_short_shouts_stay_separate():
    segs = [
        _cue(4, 1.0, 1.6, "Call 911!", "SPEAKER_00"),
        _cue(5, 1.8, 2.4, "It's unlocked!", "SPEAKER_01"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 2
    assert spoken_text(segs[0]) == "Call 911!"


def test_long_pause_does_not_merge_even_without_period():
    segs = [
        _cue(0, 0.0, 1.2, "Wait for me", "SPEAKER_00"),
        _cue(1, 3.0, 4.2, "please come back", "SPEAKER_00"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 2


def test_same_speaker_short_pause_merges_finished_sentences():
    segs = [
        _cue(20, 30.0, 31.4, "We should leave now.", "SPEAKER_02"),
        _cue(21, 31.7, 33.1, "The car is already waiting.", "SPEAKER_02"),
        _cue(22, 33.4, 34.2, "Come on.", "SPEAKER_02"),
    ]
    turns, mapping = merge_speaker_turns(segs)
    assert len(turns) == 1
    assert turns[0].cue_ids == ["seg_0020", "seg_0021", "seg_0022"]
    assert "car is already waiting" in turns[0].translated
    assert mapping["seg_0021"] == turns[0].id


def test_same_speaker_gap_up_to_one_second_merges():
    segs = [
        _cue(40, 50.0, 51.2, "We should leave now.", "SPEAKER_02"),
        _cue(41, 52.1, 53.4, "The car is already waiting.", "SPEAKER_02"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 1
    assert turns[0].cue_ids == ["seg_0040", "seg_0041"]


def test_same_speaker_dramatic_silence_stays_split():
    segs = [
        _cue(30, 40.0, 41.2, "I trusted you.", "SPEAKER_04"),
        _cue(31, 43.0, 44.4, "How could you do this?", "SPEAKER_04"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 2


def test_merge_refused_when_start_would_drift():
    segs = [
        _cue(1, 0.0, 1.0, "Wait here now and please listen", "SPEAKER_00"),
        _cue(2, 1.1, 2.0, "to every single word I say", "SPEAKER_00"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 2


def test_merge_refused_when_combined_window_would_overrun():
    segs = [
        _cue(12, 10.0, 12.2, "I sold more than Park Wang-yeol and everyone knows it.", "SPEAKER_00"),
        _cue(13, 12.4, 14.4, "The system he built was heavily organized and nobody stopped it.", "SPEAKER_00"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 2
