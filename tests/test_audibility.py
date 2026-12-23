from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.gating import classify_vocal_layers
from autodub.audio.intensity import (
    active_speech_db,
    active_speech_rms,
    dialogue_target_db,
    match_intensity,
    rms_to_db,
)
from autodub.audio.io import load_wav, rms, to_mono
from autodub.audio.mix import mix_timeline
from autodub.models import DialogueSegment
from tests.conftest import write_tone


def _write_sparse_window(path: Path, sr: int = 44100) -> Path:
    """Two-second window with only 280 ms of real speech in the middle."""
    n = int(2.0 * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    a, b = int(0.80 * sr), int(1.08 * sr)
    audio[a:b] = 0.22 * np.sin(2 * np.pi * 330 * t[a:b])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack([audio, audio], axis=1), sr)
    return path


def test_active_speech_rms_ignores_silence_padding(tmp_path: Path):
    wav = _write_sparse_window(tmp_path / "sparse.wav")
    audio, sr = load_wav(wav)
    mono = to_mono(audio)
    whole = rms_to_db(rms(audio))
    active = active_speech_db(mono, sr)
    # Whole-window RMS is diluted by the silent padding; active speech is not.
    assert whole < active - 6.0
    speech = mono[int(0.80 * sr) : int(1.08 * sr)]
    assert abs(active - rms_to_db(float(np.sqrt(np.mean(np.square(speech)))))) < 2.5


def test_sparse_original_window_cannot_set_inaudible_target(tmp_path: Path):
    vocals = _write_sparse_window(tmp_path / "vocals.wav")
    segs = [
        DialogueSegment("fg", 0.0, 2.0, "Hello there", avg_logprob=-0.2, no_speech_prob=0.05),
    ]
    labeled = classify_vocal_layers(segs, vocals)
    line = labeled[0]
    whole, sr = load_wav(vocals)
    diluted = rms_to_db(rms(whole))
    assert line.original_db > diluted + 5.0
    assert line.target_db >= -22.0 - 1e-6
    assert dialogue_target_db("foreground", -48.0) >= -22.0
    assert dialogue_target_db("background_speech", -51.0) >= -30.0
    assert dialogue_target_db("background_speech", -51.0) < dialogue_target_db("foreground", -48.0)


def test_quiet_original_cannot_crush_foreground_tts(tmp_path: Path):
    src = write_tone(tmp_path / "tts.wav", duration=0.7, freq=440, amp=0.35)
    dst = tmp_path / "fitted.wav"
    crushed_db = -46.0
    target = dialogue_target_db("foreground", crushed_db, bed_db=-25.0)
    _out_rms, out_db = match_intensity(src, dst, target_db=target)
    assert target >= -22.0
    assert target >= -25.0 + 6.0 - 1e-6
    assert out_db > -24.0
    assert out_db > crushed_db + 15.0


def test_mix_keeps_foreground_above_loud_accompaniment(tmp_path: Path):
    # Music bed around -18 dB, buried TTS around -42 dB: the live-run failure mode.
    bgm = write_tone(tmp_path / "bgm.wav", duration=3.0, freq=110, amp=0.18)
    buried = write_tone(tmp_path / "fg.wav", duration=0.8, freq=440, amp=0.012)
    out = tmp_path / "mixed.wav"
    mix_timeline(
        bgm,
        [(0.8, buried)],
        out,
        duck_db=8.0,
        loudness_lufs=None,
        media_duration=3.0,
        foreground_clips=[(0.8, buried)],
        background_clips=[],
        preserve_bg_vocals=False,
        preserve_ambient_bed=False,
    )
    audio, sr = load_wav(out)
    mono = audio.mean(axis=1)
    speech = mono[int(0.90 * sr) : int(1.45 * sr)]
    bed = mono[int(0.10 * sr) : int(0.55 * sr)]
    speech_db = rms_to_db(float(np.sqrt(np.mean(np.square(speech)))))
    bed_db = rms_to_db(float(np.sqrt(np.mean(np.square(bed)))))
    buried_db = rms_to_db(rms(load_wav(buried)[0]))
    assert buried_db < -35.0
    # Foreground must be clearly audible above the local bed, never crushed to silence.
    assert speech_db > -26.0
    assert speech_db >= bed_db + 3.0


def test_background_speech_stays_audible_but_below_foreground(tmp_path: Path):
    bgm = write_tone(tmp_path / "bgm.wav", duration=4.0, freq=110, amp=0.12)
    fg = write_tone(tmp_path / "fg.wav", duration=0.8, freq=500, amp=0.01)
    bg = write_tone(tmp_path / "bg.wav", duration=0.8, freq=520, amp=0.004)
    out = tmp_path / "mixed.wav"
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
    )
    audio, sr = load_wav(out)
    mono = audio.mean(axis=1)
    fg_region = mono[int(0.50 * sr) : int(1.05 * sr)]
    bg_region = mono[int(2.30 * sr) : int(2.85 * sr)]
    fg_db = rms_to_db(float(np.sqrt(np.mean(np.square(fg_region)))))
    bg_db = rms_to_db(float(np.sqrt(np.mean(np.square(bg_region)))))
    assert fg_db > -26.0
    assert bg_db > -34.0  # never the live-run -50 dB silence
    assert bg_db < fg_db + 0.5
