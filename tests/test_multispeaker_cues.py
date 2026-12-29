from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.models import DialogueSegment
from autodub.subtitles.multispeaker import (
    assign_multispeaker_voices,
    energy_split_windows,
    refine_multispeaker_segments,
    remerge_speaker_turns,
)
from autodub.subtitles.parse import parse_subtitle_file, split_dash_dialogue
from autodub.sync.turns import merge_speaker_turns


DASH_SRT = """1
00:00:01,000 --> 00:00:05,000
-Is she the daughter of Ume Hye-rin?
-What's the relationship with Ume Hye-rin?
"""


def _two_speaker_vocals(path: Path, sr: int = 16000) -> Path:
    duration = 6.0
    n = int(duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    # Speaker A: lower pitch, 1.05-2.55s
    a0, a1 = int(1.05 * sr), int(2.55 * sr)
    audio[a0:a1] = 0.35 * np.sin(2 * np.pi * 120 * t[a0:a1])
    # Pause 2.55-2.85
    # Speaker B: higher pitch, 2.85-4.70s
    b0, b1 = int(2.85 * sr), int(4.70 * sr)
    audio[b0:b1] = 0.32 * np.sin(2 * np.pi * 220 * t[b0:b1])
    sf.write(str(path), audio, sr)
    return path


def test_tight_dash_cue_splits_into_two_speakers(tmp_path: Path):
    path = tmp_path / "multi.srt"
    path.write_text(DASH_SRT, encoding="utf-8")
    cues = parse_subtitle_file(path)
    assert [c.text for c in cues] == [
        "Is she the daughter of Ume Hye-rin?",
        "What's the relationship with Ume Hye-rin?",
    ]
    assert cues[0].split_group and cues[0].split_group == cues[1].split_group
    assert cues[0].end <= cues[1].start + 1e-6
    assert cues[0].start == 1.0
    assert abs(cues[1].end - 5.0) < 1e-6
    assert split_dash_dialogue(["-Is she the daughter of Ume Hye-rin?", "-What's the relationship with Ume Hye-rin?"])


def test_energy_split_uses_pause_between_speakers(tmp_path: Path):
    vocals = _two_speaker_vocals(tmp_path / "vocals.wav")
    audio, sr = sf.read(str(vocals), dtype="float32")
    windows = energy_split_windows(1.0, 5.0, 2, mono=audio, sr=sr, weights=[34, 38])
    assert len(windows) == 2
    cut = windows[0][1]
    assert 2.50 <= cut <= 2.90
    assert windows[0][0] == 1.0
    assert windows[1][1] == 5.0
    assert windows[0][1] <= windows[1][0] + 1e-6


def test_continuous_speech_falls_back_to_proportional_split():
    sr = 16000
    t = np.arange(int(4.0 * sr), dtype=np.float32) / sr
    mono = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    windows = energy_split_windows(0.0, 4.0, 2, mono=mono, sr=sr, weights=[1, 3])
    assert len(windows) == 2
    # Continuous tone has no pause, so the longer second line gets more time.
    assert windows[1][1] - windows[1][0] > windows[0][1] - windows[0][0]
    assert windows[0][1] <= windows[1][0] + 1e-6


def test_refine_and_voice_assignment_keep_speakers_independent(tmp_path: Path):
    vocals = _two_speaker_vocals(tmp_path / "vocals.wav")
    audio, sr = sf.read(str(vocals), dtype="float32")
    segs = [
        DialogueSegment(
            "seg_0000",
            1.0,
            3.0,
            "Is she the daughter of Ume Hye-rin?",
            speaker="SPEAKER_00",
            origin="subtitle",
            split_group="ms_1_5",
        ),
        DialogueSegment(
            "seg_0001",
            3.0,
            5.0,
            "What's the relationship with Ume Hye-rin?",
            speaker="SPEAKER_00",
            origin="subtitle",
            split_group="ms_1_5",
        ),
    ]
    refined = refine_multispeaker_segments(segs, mono=audio, sr=sr)
    assert refined[0].end <= refined[1].start + 1e-6
    voiced = assign_multispeaker_voices(refined, mono=audio, sr=sr)
    assert voiced[0].speaker != voiced[1].speaker
    assert voiced[0].gender in {"male", "unknown", "female", "child"}
    assert voiced[1].gender in {"male", "unknown", "female", "child"}
    turns, mapping = merge_speaker_turns(voiced)
    assert len(turns) == 2
    assert turns[0].speaker != turns[1].speaker
    assert mapping["seg_0000"] != mapping["seg_0001"]


def test_remerge_keeps_original_order_and_zero_overlap():
    rows = [
        {
            "segment_id": "b",
            "placed_start": 2.7,
            "placed_end": 5.2,
            "original_start": 2.85,
            "original_end": 4.70,
            "split_group": "ms_1_5",
        },
        {
            "segment_id": "a",
            "placed_start": 0.9,
            "placed_end": 2.9,
            "original_start": 1.05,
            "original_end": 2.55,
            "split_group": "ms_1_5",
        },
    ]
    merged = remerge_speaker_turns(rows)
    assert [r["segment_id"] for r in merged] == ["a", "b"]
    assert merged[0]["placed_start"] == 1.05
    assert merged[0]["placed_end"] == 2.55
    assert merged[1]["placed_start"] == 2.85
    assert merged[1]["placed_end"] == 4.70
    assert merged[0]["placed_end"] <= merged[1]["placed_start"]


def test_remerge_trims_a_long_line_that_an_interjection_left_under_a_split_turn():
    rows = [
        {
            "segment_id": "long",
            "placed_start": 1.0,
            "placed_end": 4.0,
            "original_start": 1.0,
            "original_end": 4.0,
        },
        {
            "segment_id": "interjection",
            "placed_start": 2.0,
            "placed_end": 2.4,
            "original_start": 2.0,
            "original_end": 2.4,
        },
        {
            "segment_id": "dash",
            "placed_start": 3.0,
            "placed_end": 4.5,
            "original_start": 3.0,
            "original_end": 4.5,
            "split_group": "ms",
        },
    ]
    merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["long"]["placed_end"] <= 3.0
    assert merged["long"].get("remerge_trimmed") is True
    assert merged["interjection"]["placed_end"] == 2.4
    assert merged["dash"]["placed_start"] == 3.0

    rows[2]["placed_start"] = 2.2
    rows[2]["original_start"] = 2.2
    merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["long"]["placed_end"] <= 2.2
    assert merged["interjection"]["placed_end"] <= 2.2
    assert merged["dash"]["placed_start"] == 2.2


def test_remerge_does_not_crush_a_line_that_starts_after_a_split_turns_original_start():
    rows = [
        {
            "segment_id": "ordinary",
            "placed_start": 3.1,
            "placed_end": 3.8,
            "original_start": 3.1,
            "original_end": 3.8,
        },
        {
            "segment_id": "dash",
            "placed_start": 3.2,
            "placed_end": 4.4,
            "original_start": 3.0,
            "original_end": 4.4,
            "split_group": "ms",
        },
    ]
    merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["ordinary"]["placed_end"] - merged["ordinary"]["placed_start"] >= 0.6
    assert merged["ordinary"]["placed_start"] == 3.1
    assert merged["dash"]["placed_end"] - merged["dash"]["placed_start"] >= 0.6
    assert merged["dash"]["placed_start"] >= merged["ordinary"]["placed_end"]


def test_remerge_keeps_a_split_turn_when_the_later_line_ends_past_its_window():
    rows = [
        {
            "segment_id": "ordinary",
            "placed_start": 3.1,
            "placed_end": 4.6,
            "original_start": 3.1,
            "original_end": 4.6,
        },
        {
            "segment_id": "dash",
            "placed_start": 3.2,
            "placed_end": 4.4,
            "original_start": 3.0,
            "original_end": 4.4,
            "split_group": "ms",
        },
    ]
    merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["dash"]["placed_start"] == 3.0
    assert merged["dash"]["placed_end"] == 4.4
    assert merged["dash"]["placed_end"] - merged["dash"]["placed_start"] >= 0.3
    assert merged["ordinary"]["placed_start"] >= merged["dash"]["placed_end"]
    assert merged["ordinary"]["placed_end"] <= 4.6 + 1e-6
    assert merged["ordinary"]["placed_start"] < merged["ordinary"]["placed_end"]


def test_remerge_does_not_shift_a_later_ordinary_line_past_its_window():
    rows = [
        {
            "segment_id": "ordinary",
            "placed_start": 3.1,
            "placed_end": 4.6,
            "original_start": 3.1,
            "original_end": 4.6,
        },
        {
            "segment_id": "dash",
            "placed_start": 3.2,
            "placed_end": 4.4,
            "original_start": 3.0,
            "original_end": 4.4,
            "split_group": "ms",
        },
        {
            "segment_id": "later",
            "placed_start": 4.0,
            "placed_end": 4.5,
            "original_start": 4.0,
            "original_end": 4.5,
        },
    ]
    merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["later"]["placed_end"] <= 4.5 + 1e-6
    assert merged["later"]["placed_start"] >= 4.0 - 1e-6
    assert merged["later"]["placed_end"] - merged["later"]["placed_start"] <= 0.5 + 1e-6
    assert merged["dash"]["placed_end"] <= 4.4 + 1e-6
    assert merged["ordinary"]["placed_end"] <= 4.6 + 1e-6


def test_remerge_does_not_drop_an_ordinary_line_inside_a_split_window(caplog):
    rows = [
        {
            "segment_id": "ordinary",
            "placed_start": 3.1,
            "placed_end": 4.3,
            "original_start": 3.1,
            "original_end": 4.3,
        },
        {
            "segment_id": "dash",
            "placed_start": 3.2,
            "placed_end": 4.4,
            "original_start": 3.0,
            "original_end": 4.4,
            "split_group": "ms",
        },
    ]
    with caplog.at_level("WARNING", logger="autodub.subtitles.multispeaker"):
        merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["ordinary"]["placed_start"] == 3.1
    assert merged["ordinary"]["placed_end"] == 4.3
    assert merged["ordinary"]["placed_end"] <= merged["ordinary"]["original_end"] + 1e-6
    assert merged["dash"]["placed_start"] == 3.0
    assert merged["dash"]["placed_end"] == 4.4
    assert merged["ordinary"]["placed_start"] < merged["dash"]["placed_end"]
    assert merged["dash"]["placed_start"] < merged["ordinary"]["placed_end"]
    assert "would drop the line" in caplog.text


def test_remerge_trims_the_end_of_a_line_that_starts_before_a_pushed_split_turn():
    rows = [
        {
            "segment_id": "short",
            "placed_start": 3.1,
            "placed_end": 3.5,
            "original_start": 3.1,
            "original_end": 3.5,
        },
        {
            "segment_id": "dash",
            "placed_start": 3.2,
            "placed_end": 4.4,
            "original_start": 3.0,
            "original_end": 4.4,
            "split_group": "ms",
        },
        {
            "segment_id": "overlap",
            "placed_start": 3.4,
            "placed_end": 3.9,
            "original_start": 3.4,
            "original_end": 3.9,
        },
    ]
    merged = {row["segment_id"]: row for row in remerge_speaker_turns(rows)}
    assert merged["dash"]["placed_start"] >= 3.5 - 1e-6
    assert merged["overlap"]["placed_start"] == 3.4
    assert merged["overlap"]["placed_end"] <= merged["dash"]["placed_start"] + 1e-6
    assert merged["overlap"]["placed_end"] <= 3.9 + 1e-6
    assert merged["overlap"]["placed_end"] - merged["overlap"]["placed_start"] > 0.04


def test_remerge_leaves_ordinary_overlapping_lines_untrimmed():
    rows = [
        {
            "segment_id": "long",
            "placed_start": 1.0,
            "placed_end": 4.0,
            "original_start": 1.0,
            "original_end": 4.0,
        },
        {
            "segment_id": "interjection",
            "placed_start": 2.0,
            "placed_end": 2.4,
            "original_start": 2.0,
            "original_end": 2.4,
        },
    ]
    merged = remerge_speaker_turns(rows)
    assert merged[0]["placed_end"] == 4.0
    assert merged[1]["placed_start"] == 2.0
    assert not merged[0].get("remerge_trimmed")


def test_remerge_trims_a_normal_previous_turn_that_overruns():
    rows = [
        {
            "segment_id": "plain",
            "placed_start": 0.4,
            "placed_end": 2.8,
            "original_start": 0.4,
            "original_end": 2.8,
        },
        {
            "segment_id": "dash",
            "placed_start": 2.5,
            "placed_end": 4.0,
            "original_start": 2.5,
            "original_end": 4.0,
            "split_group": "ms",
        },
    ]
    merged = remerge_speaker_turns(rows)
    assert merged[0]["placed_end"] <= merged[1]["placed_start"]
    assert merged[1]["placed_start"] == 2.5


def test_remerge_trims_an_overrunning_previous_turn():
    rows = [
        {
            "segment_id": "a",
            "placed_start": 1.0,
            "placed_end": 3.2,
            "original_start": 1.0,
            "original_end": 2.4,
            "split_group": "ms",
        },
        {
            "segment_id": "b",
            "placed_start": 2.5,
            "placed_end": 4.0,
            "original_start": 2.5,
            "original_end": 4.0,
            "split_group": "ms",
        },
    ]
    merged = remerge_speaker_turns(rows)
    assert merged[0]["placed_end"] <= merged[1]["placed_start"]
    assert merged[1]["placed_end"] <= 4.0 + 1e-6
    assert merged[1]["placed_start"] == 2.5
