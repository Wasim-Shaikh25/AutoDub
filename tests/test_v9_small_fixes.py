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
    assert _checkpoint_dirname(video, _settings(llm_verify=True)) != base
    assert _checkpoint_dirname(video, _settings(dialogue_pitch_semitones=0.0)) != base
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
