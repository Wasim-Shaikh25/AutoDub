from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.envelope import transfer_intensity_envelope
from autodub.audio.io import load_wav, to_mono
from autodub.audio.prosody import (
    extract_prosody,
    map_prosody_to_tts_params,
    split_target_text_on_pauses,
)
from autodub.tts.beats import insert_pauses_into_take
from autodub.tts.stub import StubTTS


def _tone(freq: float, duration: float, sr: int, amp: float) -> np.ndarray:
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_prosody_extracts_intensity_f0_and_internal_pauses():
    sr = 16000
    whisper = _tone(180, 0.45, sr, 0.02)
    pause = np.zeros(int(0.32 * sr), dtype=np.float32)
    shout = _tone(320, 0.50, sr, 0.32)
    clip = np.concatenate([whisper, pause, shout])
    feat = extract_prosody(clip, sr, pause_s=0.25)
    assert feat.rms_envelope
    assert feat.intensity_peak > feat.intensity_mean
    assert feat.pauses, "expected an internal pause longer than 250ms"
    assert feat.pauses[0].duration >= 0.25
    assert feat.f0_contour
    voiced = [v for v in feat.f0_contour if v > 0]
    assert voiced
    assert feat.tone in {"high", "mid", "low"}
    assert feat.intensity_class in {"whisper", "soft", "normal", "loud", "shout"}


def test_high_tone_and_low_tone_are_distinguished():
    sr = 16000
    high = extract_prosody(_tone(280, 0.6, sr, 0.18), sr)
    low = extract_prosody(_tone(110, 0.6, sr, 0.18), sr)
    assert high.f0_median > low.f0_median
    assert high.tone in {"high", "mid"}
    assert low.tone in {"low", "mid"}
    assert high.f0_median >= 220
    assert low.f0_median <= 150


def test_tts_parameter_mapping_follows_measured_intensity():
    sr = 16000
    quiet = extract_prosody(_tone(160, 0.5, sr, 0.015), sr)
    loud = extract_prosody(_tone(300, 0.5, sr, 0.30), sr)
    quiet_map = map_prosody_to_tts_params(quiet, "neutral", 0.4)
    loud_map = map_prosody_to_tts_params(loud, "neutral", 0.4)
    assert quiet_map["emotion"] == "whisper" or quiet.intensity_class in {"whisper", "soft"}
    assert float(loud_map["exaggeration"]) > float(quiet_map["exaggeration"])
    assert float(loud_map["cfg_weight"]) <= float(quiet_map["cfg_weight"]) + 0.05
    assert 0.0 <= float(loud_map["emotion_intensity"]) <= 1.0
    assert len(loud_map["indextts_vector"]) == 8


def test_split_english_on_internal_pauses():
    from autodub.audio.prosody import PauseBeat

    beats = split_target_text_on_pauses(
        "Wait, don't go yet.",
        [PauseBeat(0.40, 0.72)],
        duration=1.4,
    )
    assert len(beats) == 2
    assert "Wait" in beats[0]
    joined = " ".join(beats)
    assert "don't" in joined or "go" in joined


def test_envelope_transfer_tracks_reference_contour_without_clipping(tmp_path: Path):
    sr = 16000
    tts = _tone(220, 1.0, sr, 0.20)
    # Quiet then loud original contour.
    ref = np.concatenate([_tone(220, 0.5, sr, 0.04), _tone(220, 0.5, sr, 0.28)])
    src = tmp_path / "tts.wav"
    dst = tmp_path / "shaped.wav"
    sf.write(str(src), tts, sr)
    transfer_intensity_envelope(src, ref, sr, dst)
    shaped, _ = load_wav(dst)
    mono = to_mono(shaped)
    first = float(np.sqrt(np.mean(np.square(mono[: int(0.4 * sr)]))))
    second = float(np.sqrt(np.mean(np.square(mono[int(0.6 * sr) :]))))
    assert second > first * 1.15
    assert float(np.max(np.abs(mono))) <= 0.99
    assert first > 0.01


def test_pause_insert_preserves_duration_order(tmp_path: Path):
    from autodub.audio.prosody import PauseBeat

    tts = StubTTS(sample_rate=16000)
    src = tmp_path / "line.wav"
    tts.synthesize("Wait don't go", src, language="en")
    out = tmp_path / "paused.wav"
    insert_pauses_into_take(src, [PauseBeat(0.30, 0.62)], line_duration=0.9, output_path=out)
    audio, sr = load_wav(out)
    original, _ = load_wav(src)
    assert audio.shape[0] > original.shape[0]
    # Inserted pause is room tone, never a digital-zero hole.
    mono = to_mono(audio)
    hop = int(0.02 * sr)
    quiet = 0
    digital_zero = 0
    for i in range(0, len(mono) - hop, hop):
        rms = float(np.sqrt(np.mean(np.square(mono[i : i + hop]))))
        if rms < 0.02:
            quiet += 1
        if rms < 1e-7:
            digital_zero += 1
    assert quiet >= 5
    assert digital_zero == 0
