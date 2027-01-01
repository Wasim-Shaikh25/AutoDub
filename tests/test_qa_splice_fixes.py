from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.align import split_segments_on_internal_gaps
from autodub.audio.bleed import speech_band_energy, suppress_vocal_bleed
from autodub.audio.buses import recover_nonspeech_vocals
from autodub.audio.io import load_wav, to_mono
from autodub.audio.mix import mix_timeline
from autodub.audio.pitch import apply_dialogue_pitch, combined_pitch_semitones, is_child_voice
from autodub.audio.prosody import detect_internal_pauses
from autodub.audio.qa import translation_sanity
from autodub.audio.roomtone import has_digital_zero_hole, room_tone_pause
from autodub.audio.splice import splice_repaired_clip
from autodub.audio.vad import frame_rms_envelope
from autodub.models import DialogueSegment
from autodub.subtitles.align import meaning_mismatch, snap_cues_to_vocals, split_window_on_cues
from autodub.subtitles.models import SubtitleCue, SubtitleDiscovery
from autodub.sync.engine import SyncConfig, TimedClip, plan_placements
from autodub.sync.turns import merge_speaker_turns
from autodub.sync.variants import (
    generate_rule_variants,
    pick_best_fitted_variant,
    top_variants_for_tts,
)
from autodub.tts.beats import insert_pauses_into_take
from autodub.audio.prosody import PauseBeat
from tests.conftest import write_tone


def _write(path: Path, audio: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    sf.write(str(path), data, sr)
    return path


def test_qa_splice_clears_full_span_and_leaves_no_tail():
    sr = 44100
    n = int(3.0 * sr)
    fg = np.zeros((n, 2), dtype=np.float32)
    mixed = np.zeros((n, 2), dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    # Old take occupies 0.50–1.70s.
    a, b = int(0.50 * sr), int(1.70 * sr)
    old = 0.35 * np.sin(2 * np.pi * 220 * t[a:b])
    fg[a:b, 0] = old
    fg[a:b, 1] = old
    mixed[a:b] = fg[a:b]
    # Shorter repaired take: 0.70s instead of 1.20s.
    repair = 0.30 * np.sin(2 * np.pi * 330 * np.arange(int(0.70 * sr)) / sr).astype(np.float32)
    repair_st = np.stack([repair, repair], axis=1)
    info = splice_repaired_clip(
        fg,
        mixed,
        repair_st,
        start=0.50,
        original_end=1.70,
        sr=sr,
        next_start=2.10,
        room_source=mixed,
    )
    assert info["rejected_overlap"] is False
    tail = fg[int(1.30 * sr) : int(1.65 * sr)]
    # Old 220 Hz tail must be gone after the shorter repair.
    assert float(np.max(np.abs(tail))) < 0.08
    body = fg[int(0.60 * sr) : int(1.10 * sr)]
    assert float(np.max(np.abs(body))) > 0.10


def test_qa_splice_rejects_repair_that_overlaps_next_line():
    sr = 16000
    n = int(2.0 * sr)
    fg = np.zeros((n, 2), dtype=np.float32)
    mixed = np.zeros((n, 2), dtype=np.float32)
    repair = np.ones((int(1.2 * sr), 2), dtype=np.float32) * 0.2
    info = splice_repaired_clip(
        fg,
        mixed,
        repair,
        start=0.40,
        original_end=0.90,
        sr=sr,
        next_start=1.00,
        min_gap_s=0.15,
    )
    assert info["rejected_overlap"] is True


def test_internal_gap_split_and_no_digital_zero_pause(tmp_path: Path):
    sr = 16000
    duration = 4.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    audio = np.zeros(n, dtype=np.float32)
    audio[int(0.20 * sr) : int(0.90 * sr)] = 0.25 * np.sin(2 * np.pi * 220 * t[int(0.20 * sr) : int(0.90 * sr)])
    # 1.4 s hole, then more speech — must split, not stay one 3s window.
    audio[int(2.30 * sr) : int(3.10 * sr)] = 0.25 * np.sin(2 * np.pi * 240 * t[int(2.30 * sr) : int(3.10 * sr)])
    segs = [DialogueSegment("seg_0087", 0.10, 3.20, "wide window", speaker="SPEAKER_00")]
    split = split_segments_on_internal_gaps(segs, audio, sr, gap_s=0.90)
    dubbed = [s for s in split if s.is_dubbed]
    assert len(dubbed) >= 2
    assert dubbed[0].end < 1.4
    assert dubbed[1].start > 2.0

    env, hop = frame_rms_envelope(audio, sr)
    pauses = detect_internal_pauses(env, hop, pause_s=0.25)
    assert all(p.duration <= 0.60 + 1e-6 for p in pauses)

    src = tmp_path / "take.wav"
    write_tone(src, duration=1.2, freq=330, sr=sr, amp=0.2)
    out = tmp_path / "paused.wav"
    insert_pauses_into_take(src, [PauseBeat(0.40, 0.85)], 1.2, out)
    paused, psr = load_wav(out)
    assert not has_digital_zero_hole(paused, psr, min_hole_s=0.08)
    tone = room_tone_pause(int(0.3 * sr), sr)
    assert float(np.max(np.abs(tone))) > 0.0


def test_same_speaker_merge_and_no_cross_speaker():
    segs = [
        DialogueSegment("a", 0.0, 1.0, "Hello there.", translated="Hello there.", speaker="SPEAKER_00"),
        DialogueSegment("b", 1.9, 2.8, "Stay with me.", translated="Stay with me.", speaker="SPEAKER_00"),
        DialogueSegment("c", 3.0, 3.6, "Now.", translated="Now.", speaker="SPEAKER_01"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 3
    assert turns[0].cue_ids == ["a"]
    assert turns[1].cue_ids == ["b"]
    assert turns[2].speaker == "SPEAKER_01"


def test_daw_mix_never_leaks_raw_korean_and_keeps_sfx(tmp_path: Path):
    sr = 44100
    duration = 4.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    bgm = 0.06 * np.sin(2 * np.pi * 110 * t)
    vocals = np.zeros(n, dtype=np.float32)
    # Loud Korean speech in a between-line gap at 1.6–2.1s.
    vocals[int(1.60 * sr) : int(2.10 * sr)] = 0.32 * np.sin(2 * np.pi * 210 * t[int(1.60 * sr) : int(2.10 * sr)])
    # Sharp SFX hit outside speech windows.
    hit = int(2.80 * sr)
    vocals[hit : hit + int(0.03 * sr)] = 0.55
    # Quiet laugh.
    vocals[int(3.20 * sr) : int(3.55 * sr)] = 0.03 * np.sin(2 * np.pi * 180 * t[int(3.20 * sr) : int(3.55 * sr)])
    fg = 0.35 * np.sin(2 * np.pi * 440 * np.arange(int(0.8 * sr)) / sr)
    bgm_path = _write(tmp_path / "bgm.wav", bgm, sr)
    voc_path = _write(tmp_path / "vocals.wav", vocals, sr)
    fg_path = _write(tmp_path / "fg.wav", fg.astype(np.float32), sr)
    out = tmp_path / "mix.wav"
    mix_timeline(
        bgm_path,
        [(0.40, fg_path)],
        out,
        loudness_lufs=None,
        media_duration=duration,
        vocals_path=voc_path,
        preserve_bg_vocals=True,
        preserve_ambient_bed=True,
        foreground_clips=[(0.40, fg_path)],
        background_clips=[],
        speech_windows=[(0.35, 1.30)],
        duck_db=4.5,
    )
    mixed, msr = load_wav(out)
    mono = to_mono(mixed)
    leak = mono[int(1.70 * msr) : int(2.00 * msr)]
    leak_rms = float(np.sqrt(np.mean(np.square(leak))))
    # Raw Korean in the gap must not sit near the original 0.32 amplitude.
    assert leak_rms < 0.08
    sfx = mono[hit : hit + int(0.03 * msr)]
    assert float(np.max(np.abs(sfx))) > 0.08
    recovered = recover_nonspeech_vocals(
        np.stack([vocals, vocals], axis=1),
        sr,
        [(0.35, 1.30)],
    )
    rec_mono = to_mono(recovered)
    assert float(np.max(np.abs(rec_mono[int(1.70 * sr) : int(2.00 * sr)]))) < 0.08
    assert float(np.max(np.abs(rec_mono[hit : hit + int(0.03 * sr)]))) > 0.20


def test_gentle_bleed_gate_does_not_carve_a_30db_hole(tmp_path: Path):
    sr = 16000
    duration = 2.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    vocals = np.zeros(n, dtype=np.float32)
    a, b = int(0.40 * sr), int(1.40 * sr)
    vocals[a:b] = 0.30 * np.sin(2 * np.pi * 330 * t[a:b])
    music = 0.10 * np.sin(2 * np.pi * 110 * t)
    bgm = music.copy()
    bgm[a:b] += 0.18 * np.sin(2 * np.pi * 330 * t[a:b])
    voc_path = tmp_path / "vocals.wav"
    bgm_path = tmp_path / "bgm.wav"
    out_path = tmp_path / "clean.wav"
    sf.write(str(voc_path), vocals, sr)
    sf.write(str(bgm_path), bgm, sr)
    before = speech_band_energy(bgm, sr, 0.50, 1.30)
    suppress_vocal_bleed(bgm_path, voc_path, [(0.35, 1.45)], out_path)
    cleaned, _ = load_wav(out_path)
    after = speech_band_energy(cleaned, sr, 0.50, 1.30)
    assert after < before * 0.75
    # Stronger in-window gate, still not a -30 dB hole.
    assert after > before * 0.04
    outside = to_mono(cleaned)[int(1.60 * sr) : int(1.95 * sr)]
    assert float(np.sqrt(np.mean(np.square(outside)))) > 0.02


def test_zero_cascade_foreground_anchors_and_ignores_background():
    clips = [
        TimedClip("bg", "SPEAKER_09", 0.20, 1.80, 2.40, 0, "background_speech"),
        TimedClip("s1", "SPEAKER_00", 1.00, 2.40, 3.40, 0, "foreground"),
        TimedClip("s2", "SPEAKER_01", 2.70, 3.80, 1.00, 0, "foreground"),
        TimedClip("s3", "SPEAKER_00", 4.10, 5.00, 0.80, 0, "foreground"),
    ]
    decisions = plan_placements(clips, media_duration=6.0, config=SyncConfig(mode="natural", min_gap_ms=150))
    by_id = {d.segment_id: d for d in decisions}
    assert abs(by_id["s2"].placed_start - 2.70) < 1e-6
    assert abs(by_id["s3"].placed_start - 4.10) < 1e-6
    assert abs(by_id["bg"].placed_start - 0.20) < 1e-6
    # A long first foreground line must not push s2 late (v8 +1.87 s cascade).
    assert by_id["s2"].placed_start <= 2.70 + 1e-6
    assert by_id["s1"].placed_end <= 2.70 - 0.15 + 1e-3


def test_subtitle_split_uses_cue_times_not_equal_slices():
    cues = [
        SubtitleCue(start=0.20, end=0.90, text="Hello there"),
        SubtitleCue(start=1.60, end=2.40, text="Don't go"),
    ]
    windows = split_window_on_cues(0.10, 2.50, cues)
    assert len(windows) == 2
    # Equal split would cut at 1.30. Cue-aligned split sits near the cue gap.
    assert 1.10 <= windows[0][1] <= 1.70
    assert windows[1][0] >= windows[0][1] - 1e-6
    vocals = [
        DialogueSegment("v0", 0.10, 2.50, "안녕", speaker="SPEAKER_00"),
    ]
    discovery = SubtitleDiscovery(mode="embedded_target", cues=cues, language="en")
    snapped = snap_cues_to_vocals(discovery, vocals, subtitle_first=True)
    dubbed = [s for s in snapped if s.is_dubbed]
    assert len(dubbed) == 2
    assert dubbed[0].translated == "Hello there"
    assert dubbed[1].translated == "Don't go"
    assert dubbed[1].start > dubbed[0].end - 0.05
    # Meaning guard catches a cue whose midpoint is far from the assigned window.
    far = SubtitleCue(start=8.0, end=8.6, text="Too late")
    assert meaning_mismatch(far, 0.10, 0.90, vocals[0])


def test_multi_variant_fitting_prefers_duration_and_avoids_stock_tails():
    variants = generate_rule_variants(
        "I do not want you to leave right now.", window_s=1.4, target_lang="en"
    )
    # Rewrite tables removed (ISSUE-104): rule variants collapse to the standard
    # line after dedup; LLM variants are the real fitting path.
    assert len(variants) >= 1
    top = top_variants_for_tts(variants, limit=2)
    assert 1 <= len(top) <= 2
    chosen = pick_best_fitted_variant(
        [
            {"kind": "expanded", "text": "Listen, I do not want you to leave.", "duration": 2.4, "path": "a"},
            {"kind": "tight", "text": "Don't leave.", "duration": 1.35, "path": "b"},
            {"kind": "standard", "text": "I don't want you to leave.", "duration": 1.9, "path": "c"},
        ],
        window=1.4,
        original_text="I do not want you to leave.",
    )
    assert chosen["kind"] == "tight"
    joined = " ".join(v.text.lower() for v in variants)
    assert "over here" not in joined


def test_pitch_lift_and_child_f0_correction(tmp_path: Path):
    assert is_child_voice(gender="child", median_f0_hz=180.0)
    assert is_child_voice(gender="female", median_f0_hz=266.6)
    adult = combined_pitch_semitones(
        global_semitones=0.8,
        original_f0_hz=120.0,
        dubbed_f0_hz=114.0,
        gender="male",
    )
    # Adult correction clamps at ±2 plus the +0.8 global lift.
    assert 0.8 <= adult <= 2.8 + 1e-6
    child = combined_pitch_semitones(
        global_semitones=0.8,
        original_f0_hz=266.6,
        dubbed_f0_hz=178.8,
        gender="child",
    )
    assert child >= 6.0
    src = tmp_path / "line.wav"
    dst = tmp_path / "pitched.wav"
    write_tone(src, duration=0.6, freq=180, amp=0.25)
    info = apply_dialogue_pitch(src, dst, global_semitones=0.8, original_f0_hz=266.6, gender="child")
    assert dst.exists()
    assert info["child"] is True
    assert info["semitones"] >= 6.0
    audio, sr = load_wav(dst)
    assert audio.size > 0
    # 0.0 disables the global lift when F0 already matches.
    zero = combined_pitch_semitones(global_semitones=0.0, original_f0_hz=200.0, dubbed_f0_hz=200.0, gender="female")
    assert abs(zero) < 1e-6
    _ = translation_sanity("Hello there.", source_text="안녕", source_lang="ko", target_lang="en", duration_s=1.0)
