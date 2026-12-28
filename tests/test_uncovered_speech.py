from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.stages.transcribe import _subtract_ambient_windows
from autodub.audio.vad import SpeechRegion
from autodub.asr.uncovered import (
    apply_uncovered_loudness,
    fill_uncovered_speech,
    gap_is_clear_speech,
    mask_covered_windows,
    subtitle_cover_windows,
)
from autodub.models import DialogueSegment
from autodub.stages.transcribe import _stub_gap_slice


def _vocals(path: Path, sr: int = 16000) -> Path:
    duration = 6.0
    n = int(duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    # Subtitle-covered main line
    audio[int(0.4 * sr) : int(1.5 * sr)] = 0.35 * np.sin(2 * np.pi * 220 * t[int(0.4 * sr) : int(1.5 * sr)])
    # Uncovered side-character line
    audio[int(2.6 * sr) : int(3.7 * sr)] = 0.32 * np.sin(2 * np.pi * 330 * t[int(2.6 * sr) : int(3.7 * sr)])
    # Quiet uncovered murmur
    audio[int(4.6 * sr) : int(5.4 * sr)] = 0.04 * np.sin(2 * np.pi * 180 * t[int(4.6 * sr) : int(5.4 * sr)])
    sf.write(str(path), audio, sr)
    return path


def test_mask_mutes_subtitle_windows_with_padding():
    sr = 100
    mono = np.ones(600, dtype=np.float32)
    windows = subtitle_cover_windows(
        [DialogueSegment("s", 1.0, 2.0, "hello", origin="subtitle")],
        pad_s=0.25,
        duration=6.0,
    )
    assert windows[0][0] == 0.75
    assert windows[0][1] == 2.25
    masked = mask_covered_windows(mono, sr, windows)
    assert float(np.max(np.abs(masked[80:220]))) == 0.0
    assert float(masked[10]) == 1.0
    assert float(masked[400]) == 1.0


def test_clear_speech_vs_murmur_classification():
    clear = DialogueSegment("a", 0.0, 1.0, "wait for me", avg_logprob=-0.2, no_speech_prob=0.05)
    murmur = DialogueSegment("b", 0.0, 1.0, "haha", avg_logprob=-0.2, no_speech_prob=0.1)
    weak = DialogueSegment("c", 0.0, 1.0, "mmm hmm", avg_logprob=-1.8, no_speech_prob=0.9)
    assert gap_is_clear_speech(clear)
    assert not gap_is_clear_speech(murmur)
    assert not gap_is_clear_speech(weak)


def test_fill_uncovered_speech_adds_gap_lines_without_duplicating_subs(tmp_path: Path):
    vocals = _vocals(tmp_path / "vocals.wav")
    subs = [
        DialogueSegment("seg_0000", 0.4, 1.5, "main line", origin="subtitle", avg_logprob=-0.2, no_speech_prob=0.05),
    ]
    filled = fill_uncovered_speech(
        subs,
        vocals,
        transcribe_slice=_stub_gap_slice,
        pad_s=0.25,
        work_dir=tmp_path / "stage2",
    )
    origins = {getattr(seg, "origin", "asr") for seg in filled}
    assert "subtitle" in origins
    assert "uncovered" in origins
    subtitle_windows = [(0.15, 1.75)]
    for seg in filled:
        if seg.origin != "uncovered":
            continue
        mid = 0.5 * (seg.start + seg.end)
        assert not any(a <= mid <= b for a, b in subtitle_windows)
    report = tmp_path / "stage2" / "uncovered_speech.json"
    assert report.exists()


def test_long_uncovered_region_is_sliced_past_twelve_seconds(tmp_path: Path):
    sr = 16000
    duration = 20.0
    n = int(duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    for start_s in np.arange(1.0, 18.0, 1.2):
        a = int(start_s * sr)
        b = min(n, int((start_s + 0.8) * sr))
        audio[a:b] = 0.32 * np.sin(2 * np.pi * 330 * t[a:b])
    vocals = tmp_path / "vocals.wav"
    sf.write(str(vocals), audio, sr)
    seen: list[tuple[float, float]] = []

    def capture(path, offset):
        seen.append((offset, offset + 12.0))
        return _stub_gap_slice(path, offset)

    fill_uncovered_speech([], vocals, transcribe_slice=capture, work_dir=tmp_path / "stage2")
    assert seen
    assert max(start for start, _end in seen) >= 12.0


def test_uncovered_loudness_keeps_measured_rms():
    segs = [
        DialogueSegment("u", 0.0, 1.0, "hello", origin="uncovered", original_db=-27.5, target_db=-16.0),
        DialogueSegment("s", 1.0, 2.0, "main", origin="subtitle", original_db=-18.0, target_db=-18.0),
    ]
    out = apply_uncovered_loudness(segs)
    by_id = {s.id: s for s in out}
    assert by_id["u"].target_db == -27.5
    assert by_id["s"].target_db == -18.0


def test_ambient_filter_subtracts_only_the_murmur_interval():
    regions = [SpeechRegion(1.0, 5.0)]
    kept = _subtract_ambient_windows(regions, [(2.0, 3.0)])
    assert [(round(r.start, 2), round(r.end, 2)) for r in kept] == [(1.0, 2.0), (3.0, 5.0)]
