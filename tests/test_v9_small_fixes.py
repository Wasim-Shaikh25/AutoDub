from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from autodub.audio.mix import _sidechain_duck
from autodub.config import get_settings
from autodub.pipeline import _checkpoint_dirname
from autodub.subtitles.align import snap_cues_to_vocals
from autodub.models import DialogueSegment
from autodub.subtitles.models import SubtitleCue, SubtitleDiscovery


def _settings(**kw):
    return get_settings(backend="stub", tts="stub", translator="stub", device="cpu", **kw)


def test_checkpoint_dir_changes_with_translation_inputs(tmp_path: Path):
    video = tmp_path / "ep.mp4"
    base = _checkpoint_dirname(video, _settings())
    assert _checkpoint_dirname(video, _settings()) == base
    assert _checkpoint_dirname(video, _settings(source_lang="ja")) != base
    assert _checkpoint_dirname(video, _settings(llm_verify=False)) != base
    assert _checkpoint_dirname(video, _settings(dialogue_pitch_semitones=0.8)) != base
    sub = tmp_path / "a.srt"
    sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    with_sub = _checkpoint_dirname(video, _settings(subtitle_path=sub))
    assert with_sub != base
    sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello there\n", encoding="utf-8")
    assert _checkpoint_dirname(video, _settings(subtitle_path=sub)) != with_sub


def test_snap_cues_splits_at_energy_minimum_when_audio_given():
    sr = 16000
    t = np.arange(int(4.0 * sr)) / sr
    mono = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    mono[int(2.1 * sr) : int(2.2 * sr)] = 0.0  # real pause at 2.1-2.2 s
    vocal = DialogueSegment(id="seg_0000", start=0.0, end=4.0, text="x", speaker="SPEAKER_00")
    cues = [
        SubtitleCue(start=0.0, end=1.95, text="First part", raw_text="First part", index=1),
        SubtitleCue(start=2.3, end=4.0, text="Second part", raw_text="Second part", index=2),
    ]
    disc = SubtitleDiscovery(mode="external_target", language="en", cues=cues)
    out = snap_cues_to_vocals(disc, [vocal], subtitle_first=True, vocals_mono=mono, sample_rate=sr)
    first = [s for s in out if s.translated == "First part"][0]
    # Midpoint would be 2.125; the energy minimum search must land inside the silence.
    assert 2.09 <= first.end <= 2.21


def test_ducker_hold_is_fast_and_holds_after_speech():
    sr = 16000
    n = sr * 120
    bed = np.full((n, 2), 0.2, dtype=np.float32)
    speech = np.zeros((n, 2), dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    a, b = sr * 10, sr * 12
    speech[a:b] = 0.3
    mask[a:b] = 1.0
    start = time.perf_counter()
    out = _sidechain_duck(
        bed, speech, mask, sr, base_duck_db=6.0, fade_ms=80, min_smr_db=10.0,
        attack_ms=100.0, release_ms=300.0, hold_ms=160.0, max_duck_db=6.0,
    )
    assert time.perf_counter() - start < 5.0
    assert out.shape == bed.shape
    assert float(np.mean(out[a:b, 0])) < 0.2 * 0.8  # ducked during speech
    assert float(np.mean(out[: sr * 5, 0])) > 0.19  # untouched far from speech


def test_two_pass_loudnorm_hits_target_without_dynamic_pumping(tmp_path):
    import shutil

    import pytest
    import soundfile as sf

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    from autodub.audio.ffmpeg import apply_loudnorm_two_pass
    from autodub.audio.loudness import measure_integrated_lufs

    sr = 44100
    t = np.arange(sr * 8) / sr
    sig = 0.05 * np.sin(2 * np.pi * 220 * t) * (1.0 + 3.0 * (t > 4))  # quiet half, louder half
    src = tmp_path / "in.wav"
    sf.write(src, sig.astype(np.float32), sr)
    out = tmp_path / "out.wav"
    apply_loudnorm_two_pass(src, out, lufs=-23.0)
    assert abs(measure_integrated_lufs(out) - (-23.0)) < 1.5
    a, _ = sf.read(src)
    b, _ = sf.read(out)
    ratio_in = np.sqrt(np.mean(a[sr * 5 :] ** 2)) / np.sqrt(np.mean(a[: sr * 3] ** 2))
    ratio_out = np.sqrt(np.mean(b[sr * 5 :] ** 2)) / np.sqrt(np.mean(b[: sr * 3] ** 2))
    assert abs(ratio_out / ratio_in - 1.0) < 0.05  # linear gain keeps the balance


def test_dialogue_anchor_lifts_quiet_dialogue_but_keeps_dynamics():
    from autodub.audio.mix import _anchor_dialogue

    sr = 16000
    layer = np.zeros((sr * 6, 2), dtype=np.float32)
    mask = np.zeros(sr * 6, dtype=np.float32)
    layer[sr : 2 * sr] = 0.02
    layer[3 * sr : 4 * sr] = 0.04  # a louder line
    mask[sr : 2 * sr] = 1.0
    mask[3 * sr : 4 * sr] = 1.0
    out = _anchor_dialogue(layer, mask, sr, -26.0, max_lift_db=6.0)
    assert out[sr : 2 * sr].mean() > layer[sr : 2 * sr].mean()
    assert abs(out[3 * sr : 4 * sr].mean() / out[sr : 2 * sr].mean() - 2.0) < 0.05
    same = _anchor_dialogue(layer, mask, sr, -60.0, max_lift_db=6.0)
    assert np.allclose(same, layer)


def test_flow_report_flags_quiet_minute_and_clicks(tmp_path):
    import soundfile as sf

    from autodub.audio.flow import build_flow_report

    sr = 16000
    t = np.arange(sr * 190) / sr
    tone = 0.2 * np.sin(2 * np.pi * 220 * t).astype("float32")
    fg = np.zeros_like(tone)
    rows = []
    for i, start in enumerate((5.0, 65.0, 125.0)):
        a, b = int(start * sr), int((start + 20.0) * sr)
        fg[a:b] = tone[a:b] * (0.1 if i == 1 else 1.0)  # second minute is 20 dB quieter
        rows.append({"placed_start": start, "placed_end": start + 20.0, "original_start": start + 0.1,
                     "original_end": start + 20.0, "speaker": "A" if i != 2 else "B", "start_frame": 1})
    mixed = fg.copy()
    mixed[int(5.0 * sr) : int(5.0 * sr) + 2] = 0.9  # a click at a clip edge
    for name, data in (("m.wav", mixed), ("fg.wav", fg), ("bgm.wav", 0.01 * tone)):
        sf.write(tmp_path / name, data, sr)
    flow = build_flow_report(tmp_path / "m.wav", tmp_path / "fg.wav", tmp_path / "bgm.wav", rows)
    assert flow["voice"]["switches"] == 1
    assert flow["dialogue_level_spread_db"] > 15
    assert 60.0 in flow["quiet_dialogue_minutes"]
    assert flow["clicks"] and flow["ok"] is False
    assert flow["timing"]["frame_aligned_lines"] == 3


# --- review fixes for PR 21 -----------------------------------------------------


def _dec(i, start, end, tts, status="polish"):
    from autodub.models import SyncDecision

    return SyncDecision(
        segment_id=f"s{i}", speaker="A", original_start=start, original_end=end,
        original_duration=end - start, tts_duration=tts, placed_start=start,
        placed_end=start + tts, target_duration=tts, stretch_ratio=1.0, speed_factor=1.0,
        rewrite_count=0, borrowed_before=0.0, borrowed_after=0.0, sync_mode="natural", status=status,
    )


def test_frame_snap_never_pulls_start_into_previous_line():
    from autodub.sync.frames import snap_decisions_to_frames

    fps = 10.0  # 0.1 s frames
    a = _dec(0, 1.0, 2.0, 1.0)
    b = _dec(1, 2.04, 3.0, 0.9)  # 2.04 would round down to 2.0 == a.placed_end
    snap_decisions_to_frames([a, b], fps, min_speed=0.92, max_speed=1.08, gap_s=0.03, media_duration=10.0)
    assert b.placed_start >= a.placed_end + 0.03 - 1e-6


def test_frame_snap_does_not_restretch_unstretched_lines_by_more_than_a_few_percent():
    from autodub.sync.frames import snap_decisions_to_frames

    d = _dec(0, 1.0, 1.3, 0.3, status="ok")  # 0.3 s at 10 fps; nearest frames: 3 -> same
    d.placed_end = 1.0 + 0.34  # unsnapped window 0.34 s
    d.target_duration = 0.34
    snap_decisions_to_frames([d], 10.0, min_speed=0.92, max_speed=1.08, gap_s=0.0, media_duration=10.0)
    assert abs(d.tts_duration / d.target_duration - d.speed_factor) < 1e-6
    assert d.tts_duration / d.target_duration <= 1.08 + 1e-6


def test_fingerprint_changes_with_overrides_glossary_model_and_threshold(tmp_path):
    from autodub.config import Settings
    from autodub.pipeline import _settings_fingerprint

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    ov = tmp_path / "ov.json"
    ov.write_text("{}", encoding="utf-8")
    gl = tmp_path / "gl.json"
    gl.write_text("{}", encoding="utf-8")
    base = Settings(speaker_overrides=ov, glossary_path=gl)
    fp = _settings_fingerprint(video, base)
    ov.write_text('{"SPEAKER_01": {"gender": "male"}}', encoding="utf-8")
    assert _settings_fingerprint(video, base) != fp
    fp2 = _settings_fingerprint(video, base)
    gl.write_text('{"a": "b"}', encoding="utf-8")
    assert _settings_fingerprint(video, base) != fp2
    assert _settings_fingerprint(video, Settings(speaker_overrides=ov, glossary_path=gl, scene_cut_threshold=0.2)) != _settings_fingerprint(video, base)
    assert _settings_fingerprint(video, Settings(speaker_overrides=ov, glossary_path=gl, neural_gender_model="x/y")) != _settings_fingerprint(video, base)


def test_scene_cut_cache_is_ignored_when_threshold_changes(tmp_path, monkeypatch):
    import json

    from autodub.sync import scenes

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    cache = tmp_path / "cuts.json"
    calls = []

    class P:
        returncode = 0
        stderr = "pts_time:1.5 pts_time:3.25"

    monkeypatch.setattr(scenes.shutil, "which", lambda _n: "ffmpeg")
    monkeypatch.setattr(scenes, "run_capture", lambda *a, **k: calls.append(1) or P())
    assert scenes.detect_scene_cuts(video, threshold=0.4, cache=cache) == [1.5, 3.25]
    assert scenes.detect_scene_cuts(video, threshold=0.4, cache=cache) == [1.5, 3.25]
    assert len(calls) == 1
    scenes.detect_scene_cuts(video, threshold=0.2, cache=cache)
    assert len(calls) == 2
    assert json.loads(cache.read_text())["threshold"] == 0.2


def test_loudness_and_peak_from_one_pass(tmp_path):
    import soundfile as sf

    from autodub.audio.loudness import measure_loudness_and_peak

    sr = 16000
    t = np.arange(sr * 3) / sr
    wav = tmp_path / "t.wav"
    sf.write(wav, (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)
    lufs, peak = measure_loudness_and_peak(wav)
    assert lufs is not None and peak is not None
    assert -8.0 < peak < -4.5
