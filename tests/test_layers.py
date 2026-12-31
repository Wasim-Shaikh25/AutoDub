from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.gating import classify_vocal_layers
from autodub.audio.intensity import match_intensity, rms_to_db
from autodub.audio.io import load_wav, rms
from autodub.audio.mix import mix_timeline, render_dialogue_stem
from autodub.models import DialogueSegment
from tests.conftest import write_tone


def _write_three_layer_vocals(path: Path, sr: int = 44100) -> Path:
    duration = 6.0
    n = int(duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    # Layer 1 loud foreground
    a, b = int(0.4 * sr), int(1.5 * sr)
    audio[a:b] = 0.40 * np.sin(2 * np.pi * 330 * t[a:b])
    # Layer 2 quieter intelligible speech (~14 dB down)
    a, b = int(2.3 * sr), int(3.4 * sr)
    audio[a:b] = 0.08 * np.sin(2 * np.pi * 392 * t[a:b])
    # Layer 3 laugh / murmur
    a, b = int(4.2 * sr), int(5.0 * sr)
    audio[a:b] = 0.03 * np.sin(2 * np.pi * 180 * t[a:b])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack([audio, audio], axis=1), sr)
    return path


def test_three_layer_classification(tmp_path: Path):
    vocals = _write_three_layer_vocals(tmp_path / "vocals.wav")
    segs = [
        DialogueSegment("fg", 0.4, 1.5, "안녕하세요", avg_logprob=-0.2, no_speech_prob=0.04),
        DialogueSegment("bg", 2.3, 3.4, "저기 사람 많다", avg_logprob=-0.3, no_speech_prob=0.08),
        DialogueSegment("amb", 4.2, 5.0, "haha", avg_logprob=-0.2, no_speech_prob=0.1),
        DialogueSegment("murmur", 5.2, 5.8, "", avg_logprob=-1.8, no_speech_prob=0.9),
    ]
    labeled = classify_vocal_layers(segs, vocals, fg_snr_db=8.0, bg_speech_snr_db=3.0)
    by_id = {s.id: s for s in labeled}
    assert by_id["fg"].layer == "foreground"
    assert by_id["bg"].layer == "background_speech"
    # "haha" is no longer gated by an English-only word list (ISSUES/ISSUE-104):
    # with decent ASR confidence it now falls through to the same acoustic-SNR
    # path as any other quiet, intelligible line and lands in background_speech.
    assert by_id["amb"].layer == "background_speech"
    assert by_id["murmur"].layer == "ambient_bed"
    assert by_id["bg"].original_db < by_id["fg"].original_db - 6.0
    # Loud fixture foreground stays at the measured active-speech level.
    assert abs(by_id["fg"].target_db - by_id["fg"].original_db) < 1e-6
    assert by_id["fg"].target_db >= -22.0 - 1e-6


def test_intensity_match_preserves_quiet_background(tmp_path: Path):
    src = write_tone(tmp_path / "tts.wav", duration=0.6, freq=440, amp=0.4)
    dst = tmp_path / "quiet.wav"
    target_db = -28.0
    _rms, out_db = match_intensity(src, dst, target_db=target_db)
    assert abs(out_db - target_db) < 1.5
    audio, _sr = load_wav(dst)
    assert rms_to_db(rms(audio)) < -20.0


def test_three_layer_mix_keeps_ambient_and_quiet_bg(tmp_path: Path):
    bgm = write_tone(tmp_path / "bgm.wav", duration=4.0, freq=110, amp=0.05)
    vocals = _write_three_layer_vocals(tmp_path / "vocals.wav")
    fg = write_tone(tmp_path / "fg.wav", duration=1.0, freq=500, amp=0.40)
    bg = write_tone(tmp_path / "bg.wav", duration=1.0, freq=520, amp=0.08)
    out = tmp_path / "mixed.wav"
    mix_timeline(
        bgm,
        [(0.4, fg)],
        out,
        duck_db=6.0,
        loudness_lufs=None,
        media_duration=6.0,
        vocals_path=vocals,
        preserve_bg_vocals=True,
        preserve_ambient_bed=True,
        vocal_fade_ms=80,
        foreground_clips=[(0.4, fg)],
        background_clips=[(2.3, bg)],
    )
    audio, sr = load_wav(out)
    mono = audio.mean(axis=1)
    laugh = float(np.sqrt(np.mean(np.square(mono[int(4.3 * sr) : int(4.9 * sr)]))))
    gap = float(np.sqrt(np.mean(np.square(mono[int(1.7 * sr) : int(2.1 * sr)]))))
    bg_region = float(np.sqrt(np.mean(np.square(mono[int(2.4 * sr) : int(3.2 * sr)]))))
    fg_region = float(np.sqrt(np.mean(np.square(mono[int(0.5 * sr) : int(1.3 * sr)]))))
    assert laugh > gap * 0.8
    assert fg_region > bg_region
    stem = tmp_path / "fg_stem.wav"
    render_dialogue_stem([(0.4, fg)], stem, media_duration=6.0)
    stem_audio, stem_sr = load_wav(stem)
    stem_mono = stem_audio.mean(axis=1)
    silent = float(np.sqrt(np.mean(np.square(stem_mono[int(4.3 * stem_sr) : int(4.9 * stem_sr)]))))
    spoken = float(np.sqrt(np.mean(np.square(stem_mono[int(0.5 * stem_sr) : int(1.3 * stem_sr)]))))
    assert spoken > 0.05
    assert silent < 0.01
