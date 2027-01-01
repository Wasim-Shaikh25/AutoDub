from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.align import align_segments_to_vocals, speech_windows_for_bleed
from autodub.audio.bleed import speech_band_energy, suppress_vocal_bleed
from autodub.audio.io import load_wav, to_mono
from autodub.audio.vad import detect_speech_regions, onset_offset_in_window, uncovered_speech_regions
from autodub.models import DialogueSegment


def _write_lagged_vocals(path: Path, sr: int = 16000) -> Path:
    """Speech actually starts at 0.50s, but a late cue will claim 0.85s."""
    duration = 3.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    audio = np.zeros(n, dtype=np.float32)
    a, b = int(0.50 * sr), int(1.40 * sr)
    audio[a:b] = 0.28 * np.sin(2 * np.pi * 220 * t[a:b])
    c, d = int(2.10 * sr), int(2.55 * sr)
    audio[c:d] = 0.22 * np.sin(2 * np.pi * 260 * t[c:d])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
    return path


def test_vad_detects_true_onset_before_late_cue(tmp_path: Path):
    wav = _write_lagged_vocals(tmp_path / "vocals.wav")
    audio, sr = load_wav(wav)
    mono = to_mono(audio)
    onset, offset = onset_offset_in_window(mono, sr, start=0.85, end=1.20, search_s=0.70)
    assert onset <= 0.58
    assert offset >= 1.32
    regions = detect_speech_regions(mono, sr)
    assert len(regions) >= 2
    assert regions[0].start <= 0.58


def test_align_expands_dialogue_window_with_padding(tmp_path: Path):
    wav = _write_lagged_vocals(tmp_path / "vocals.wav")
    segments = [
        DialogueSegment("seg_0000", 0.85, 1.20, "늦은 자막", speaker="SPEAKER_00"),
    ]
    aligned, regions, unsubtitled, _contested = align_segments_to_vocals(segments, wav, pad_s=0.35, search_s=0.70)
    line = aligned[0]
    # True speech is ~0.50–1.40. Placement stays on those acoustic bounds.
    assert 0.45 <= line.start <= 0.58
    assert 1.32 <= line.end <= 1.50
    leftover = uncovered_speech_regions(regions, [(line.start, line.end)])
    # The second burst at 2.10s was never subtitled.
    assert leftover or unsubtitled
    windows = speech_windows_for_bleed(aligned, unsubtitled, pad_s=0.35)
    assert any(start <= 2.15 <= end or start <= 2.30 <= end for start, end in windows)
    # Bleed masks still receive the 0.35s pad.
    assert any(start <= line.start - 0.30 for start, _end in windows)


def test_bleed_suppression_removes_vocal_band_from_bgm(tmp_path: Path):
    sr = 16000
    duration = 2.0
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    vocals = np.zeros(n, dtype=np.float32)
    a, b = int(0.40 * sr), int(1.40 * sr)
    speech = 0.30 * np.sin(2 * np.pi * 330 * t[a:b])
    vocals[a:b] = speech
    music = 0.08 * np.sin(2 * np.pi * 110 * t)
    # Demucs-style residual: Korean vocal leaked into the BGM stem.
    bgm = music.copy()
    bgm[a:b] += 0.18 * np.sin(2 * np.pi * 330 * t[a:b])
    voc_path = tmp_path / "vocals.wav"
    bgm_path = tmp_path / "bgm.wav"
    out_path = tmp_path / "bgm_clean.wav"
    sf.write(str(voc_path), vocals, sr)
    sf.write(str(bgm_path), bgm, sr)

    before = speech_band_energy(bgm, sr, 0.50, 1.30)
    suppress_vocal_bleed(bgm_path, voc_path, [(0.35, 1.45)], out_path)
    cleaned, _ = load_wav(out_path)
    cleaned_mono = to_mono(cleaned)
    after = speech_band_energy(cleaned, sr, 0.50, 1.30)
    outside = cleaned_mono[int(1.60 * sr) : int(1.95 * sr)]
    outside_rms = float(np.sqrt(np.mean(np.square(outside)))) if outside.size else 0.0
    assert after < before * 0.45
    # Music outside the speech window stays present.
    assert outside_rms > 0.02
