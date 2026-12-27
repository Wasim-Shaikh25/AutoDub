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
