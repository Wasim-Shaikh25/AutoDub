from __future__ import annotations

from autodub.models import DialogueSegment
from autodub.sync.engine import (
    SyncConfig,
    TimedClip,
    available_window,
    compute_slacks,
    decisions_overlap,
    needs_rewrite,
    plan_placements,
    sanitize_segments,
)
from autodub.sync.pauses import split_on_internal_pauses
from autodub.sync.rewrite import pick_closest, rewrite_direction, RewriteCandidate
from autodub.translate.base import compress_english, expand_english
from autodub.tts.stub import StubTTS


def _clips(rows):
    clips = []
    for row in rows:
        if len(row) == 6:
            clips.append(TimedClip(*row))
        else:
            clips.append(TimedClip(*row))
    return clips


def test_sanitize_repairs_same_speaker_overlaps():
    segs = [
        DialogueSegment("a", 0.0, 1.2, "one", "SPEAKER_00"),
        DialogueSegment("b", 1.0, 2.0, "two", "SPEAKER_00"),
    ]
    cleaned = sanitize_segments(segs)
    assert cleaned[1].start >= cleaned[0].end


def test_sanitize_allows_distinct_speaker_overlap():
    segs = [
        DialogueSegment("a", 0.0, 1.2, "one", "SPEAKER_00"),
        DialogueSegment("b", 1.0, 2.0, "two", "SPEAKER_01"),
    ]
    cleaned = sanitize_segments(segs)
    assert abs(cleaned[1].start - 1.0) < 1e-9


def test_polish_band_allows_eight_percent():
    clips = _clips([("s1", "SPEAKER_00", 0.0, 2.0, 2.16, 0)])  # 8%
    decisions = plan_placements(clips, media_duration=4.0, config=SyncConfig(mode="exact"))
    d = decisions[0]
    assert d.status == "polish"
    assert d.speed_factor <= 1.08 + 1e-6
    assert abs(d.placed_end - 2.0) < 1e-3


def test_rewrite_triggered_outside_polish_band():
    config = SyncConfig(mode="exact")
    clip = TimedClip("s1", "SPEAKER_00", 0.0, 2.0, 2.60, 0)
    assert needs_rewrite(clip.tts_duration, 2.0, config)
    assert rewrite_direction(2.60, 2.0) == "shorter"
    assert rewrite_direction(1.20, 2.0) == "fuller"
    assert rewrite_direction(2.05, 2.0) == "ok"


def test_too_long_is_hard_capped_after_rewrites():
    clips = _clips([("s1", "SPEAKER_00", 0.0, 5.0, 7.0, 3)])
    decisions = plan_placements(clips, media_duration=8.0, config=SyncConfig(mode="exact"))
    d = decisions[0]
    assert d.status == "capped"
    assert d.rewrite_count == 3
    assert d.speed_factor <= 1.08 + 1e-6
    assert d.speed_factor >= 1.0


def test_too_short_does_not_force_heavy_slowdown():
    clips = _clips([("s1", "SPEAKER_00", 1.0, 6.0, 3.0, 3)])
    decisions = plan_placements(clips, media_duration=8.0, config=SyncConfig(mode="exact"))
    d = decisions[0]
    assert d.speed_factor >= 0.92 - 1e-6
    assert d.target_duration < 5.0
    assert d.placed_end < 6.0


def test_natural_mode_borrows_silence_before_stretching():
    clips = _clips(
        [
            ("s1", "SPEAKER_00", 0.0, 2.0, 2.30, 0),
            ("s2", "SPEAKER_01", 2.80, 4.00, 1.00, 0),
        ]
    )
    config = SyncConfig(mode="natural", min_gap_ms=150)
    slacks = compute_slacks(clips, media_duration=5.0, config=config)
    window = available_window(clips[0], slacks[0][0], slacks[0][1], config)
    assert window > 2.0
    decisions = plan_placements(clips, media_duration=5.0, config=config)
    d = decisions[0]
    assert d.borrowed_after > 0
    assert d.status in {"natural_extend", "ok", "polish"}
    assert d.speed_factor <= 1.08 + 1e-6
    assert d.placed_end <= clips[1].start - 0.15 + 1e-6


def test_exact_mode_does_not_borrow_silence():
    clips = _clips(
        [
            ("s1", "SPEAKER_00", 0.0, 2.0, 2.16, 0),
            ("s2", "SPEAKER_01", 2.80, 4.00, 1.00, 0),
        ]
    )
    decisions = plan_placements(clips, media_duration=5.0, config=SyncConfig(mode="exact"))
    d = decisions[0]
    assert d.borrowed_after == 0
    assert d.placed_end <= 2.0 + 1e-6
    assert d.status == "polish"


def test_rewrite_loop_shortens_long_line(tmp_path):
    tts = StubTTS(seconds_per_word=0.40)
    config = SyncConfig(mode="exact", max_rewrite_attempts=3)
    text = "I really just actually want you to stay here with me tonight please"
    raw = tmp_path / "line.wav"
    tts.synthesize(text, raw, language="en")
    from autodub.audio.io import duration_seconds, load_wav

    audio, sr = load_wav(raw)
    duration = duration_seconds(audio, sr)
    window = 2.0
    attempts = 0
    while needs_rewrite(duration, window, config) and attempts < config.max_rewrite_attempts:
        attempts += 1
        text = compress_english(text, window)
        tts.synthesize(text, raw, language="en")
        audio, sr = load_wav(raw)
        duration = duration_seconds(audio, sr)
    assert attempts >= 1
    assert duration < 0.40 * 14


def test_rewrite_loop_lengthens_short_line(tmp_path):
    tts = StubTTS(seconds_per_word=0.40)
    text = "Hello."
    raw = tmp_path / "short.wav"
    tts.synthesize(text, raw, language="en")
    from autodub.audio.io import duration_seconds, load_wav

    audio, sr = load_wav(raw)
    duration = duration_seconds(audio, sr)
    window = 2.0
    assert rewrite_direction(duration, window) == "fuller"
    fuller = expand_english(text, window)
    assert fuller != text
    tts.synthesize(fuller, raw, language="en")
    audio, sr = load_wav(raw)
    longer = duration_seconds(audio, sr)
    assert longer > duration


def test_pick_closest_candidate():
    chosen = pick_closest(
        [
            RewriteCandidate("long", 7.0, 0),
            RewriteCandidate("mid", 5.4, 1),
            RewriteCandidate("best", 5.05, 2),
        ],
        5.0,
    )
    assert chosen.text == "best"


def test_inter_speaker_gap_and_zero_overlap():
    clips = _clips(
        [
            ("s1", "SPEAKER_00", 0.0, 1.5, 1.55, 0),
            ("s2", "SPEAKER_01", 1.7, 3.0, 1.2, 0),
        ]
    )
    config = SyncConfig(mode="natural", min_gap_ms=150)
    decisions = plan_placements(clips, media_duration=4.0, config=config)
    assert not decisions_overlap(decisions, gap=0.0)
    gap = decisions[1].placed_start - decisions[0].placed_end
    assert gap >= 0.15 - 1e-3


def test_pause_split_on_long_internal_gap():
    seg = DialogueSegment(
        "seg_0000",
        0.0,
        4.0,
        "hello there friend",
        words=[
            {"word": "hello", "start": 0.0, "end": 0.4},
            {"word": "there", "start": 0.45, "end": 0.9},
            {"word": "friend", "start": 2.2, "end": 2.7},
        ],
    )
    parts = split_on_internal_pauses([seg], pause_s=1.0)
    assert len(parts) == 2
    assert parts[0].text.startswith("hello")
    assert parts[1].text == "friend"
    assert parts[1].start >= 2.2


def test_natural_vs_exact_window_difference():
    clip = TimedClip("s1", "A", 1.0, 2.0, 1.0, 0)
    natural = available_window(clip, 0.3, 0.4, SyncConfig(mode="natural"))
    exact = available_window(clip, 0.3, 0.4, SyncConfig(mode="exact"))
    assert exact == 1.0
    assert abs(natural - 1.7) < 1e-9
