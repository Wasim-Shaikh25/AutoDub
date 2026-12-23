from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.dynamics import compress_vocals, rms_db, soft_limit
from autodub.audio.intensity import rms_to_db
from autodub.audio.io import load_wav
from autodub.audio.mix import mix_timeline
from tests.conftest import write_tone


def _region_db(mono: np.ndarray, sr: int, start: float, end: float) -> float:
    sl = mono[int(start * sr) : int(end * sr)]
    return rms_to_db(float(np.sqrt(np.mean(np.square(sl))))) if sl.size else -120.0


def test_vocal_compression_and_limiter_tame_peaks_without_silencing():
    sr = 44100
    t = np.arange(int(1.0 * sr), dtype=np.float32) / sr
    quiet = 0.04 * np.sin(2 * np.pi * 220 * t)
    loud = 0.95 * np.sin(2 * np.pi * 220 * t)
    compressed_quiet = compress_vocals(quiet.astype(np.float32), sr)
    limited_loud = soft_limit(loud.astype(np.float32), ceiling=0.89)
    assert rms_db(compressed_quiet) > rms_db(quiet) - 0.5
    assert float(np.max(np.abs(limited_loud))) <= 0.90
    assert rms_db(limited_loud) > -12.0


def test_sidechain_keeps_clarity_margin_on_quiet_and_loud_scenes(tmp_path: Path):
    quiet_bgm = write_tone(tmp_path / "quiet_bgm.wav", duration=3.0, freq=110, amp=0.04)
    loud_bgm = write_tone(tmp_path / "loud_bgm.wav", duration=3.0, freq=110, amp=0.22)
    quiet_line = write_tone(tmp_path / "quiet_line.wav", duration=0.8, freq=440, amp=0.05)
    loud_line = write_tone(tmp_path / "loud_line.wav", duration=0.8, freq=440, amp=0.55)

    quiet_out = tmp_path / "quiet_mix.wav"
    loud_out = tmp_path / "loud_mix.wav"
    mix_timeline(
        quiet_bgm,
        [(0.8, quiet_line)],
        quiet_out,
        duck_db=8.0,
        loudness_lufs=None,
        media_duration=3.0,
        foreground_clips=[(0.8, quiet_line)],
        background_clips=[],
        preserve_bg_vocals=False,
        preserve_ambient_bed=False,
        duck_attack_ms=100.0,
        duck_release_ms=280.0,
    )
    mix_timeline(
        loud_bgm,
        [(0.8, loud_line)],
        loud_out,
        duck_db=8.0,
        loudness_lufs=None,
        media_duration=3.0,
        foreground_clips=[(0.8, loud_line)],
        background_clips=[],
        preserve_bg_vocals=False,
        preserve_ambient_bed=False,
        duck_attack_ms=100.0,
        duck_release_ms=280.0,
    )

    for path, bgm_path in ((quiet_out, quiet_bgm), (loud_out, loud_bgm)):
        mixed, sr = load_wav(path)
        bgm, _ = load_wav(bgm_path)
        mono = mixed.mean(axis=1)
        speech_db = _region_db(mono, sr, 0.90, 1.45)
        gap_db = _region_db(mono, sr, 0.10, 0.55)
        bgm_speech = _region_db(bgm.mean(axis=1) if bgm.ndim == 2 else bgm, sr, 0.90, 1.45)
        # Dialogue stays clearly above the (possibly ducked) bed, and the gap
        # keeps musical presence instead of collapsing to silence.
        assert speech_db >= bgm_speech - 1.0
        assert speech_db > gap_db + 2.0
        assert gap_db > -42.0
        # Peak never clips.
        assert float(np.max(np.abs(mono))) <= 0.99


def test_background_layer_stays_below_foreground_but_audible(tmp_path: Path):
    bgm = write_tone(tmp_path / "bgm.wav", duration=4.0, freq=110, amp=0.08)
    fg = write_tone(tmp_path / "fg.wav", duration=0.8, freq=500, amp=0.35)
    bg = write_tone(tmp_path / "bg.wav", duration=0.8, freq=520, amp=0.30)
    out = tmp_path / "layers.wav"
    mix_timeline(
        bgm,
        [(0.4, fg)],
        out,
        duck_db=8.0,
        loudness_lufs=None,
        media_duration=4.0,
        foreground_clips=[(0.4, fg)],
        background_clips=[(2.2, bg)],
        preserve_bg_vocals=False,
        preserve_ambient_bed=False,
        bg_below_fg_db=8.5,
    )
    audio, sr = load_wav(out)
    mono = audio.mean(axis=1)
    fg_db = _region_db(mono, sr, 0.50, 1.05)
    bg_db = _region_db(mono, sr, 2.30, 2.85)
    gap_db = _region_db(mono, sr, 1.40, 1.90)
    assert fg_db > bg_db + 5.0
    assert bg_db > gap_db + 1.5
    assert bg_db > -34.0
    assert fg_db - bg_db < 14.0


def test_sidechain_release_is_smooth_not_a_hard_jump(tmp_path: Path):
    bgm = write_tone(tmp_path / "bgm.wav", duration=3.0, freq=110, amp=0.16)
    line = write_tone(tmp_path / "line.wav", duration=0.6, freq=440, amp=0.40)
    out = tmp_path / "smooth.wav"
    mix_timeline(
        bgm,
        [(0.8, line)],
        out,
        duck_db=10.0,
        loudness_lufs=None,
        media_duration=3.0,
        foreground_clips=[(0.8, line)],
        background_clips=[],
        preserve_bg_vocals=False,
        preserve_ambient_bed=False,
        duck_attack_ms=100.0,
        duck_release_ms=280.0,
    )
    audio, sr = load_wav(out)
    mono = audio.mean(axis=1)
    # Sample 40 ms windows around speech offset; gain should recover gradually.
    post = [
        _region_db(mono, sr, 1.40 + i * 0.04, 1.44 + i * 0.04)
        for i in range(6)
    ]
    jumps = [abs(post[i + 1] - post[i]) for i in range(len(post) - 1)]
    assert max(jumps) < 6.0
