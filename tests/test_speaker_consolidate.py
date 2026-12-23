from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.diarize import assign_speakers, consolidate_fragmented_speakers
from autodub.models import DialogueSegment

SR = 16000


def _sawtooth(freq: float, duration: float, sr: int = SR, amp: float = 0.4) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    wave = 2.0 * (t * freq - np.floor(0.5 + t * freq))
    return (amp * wave).astype(np.float32)


def test_short_shout_does_not_lock_gender_or_mint_fragment_speakers(tmp_path: Path):
    duration = 8.0
    audio = np.zeros(int(duration * SR), dtype=np.float32)
    spans = [
        (0.20, 2.40, 118.0, "male-long-a", "SPEAKER_00"),
        (2.60, 3.05, 210.0, "male-shout", "SPEAKER_01"),
        (3.30, 5.50, 122.0, "male-long-b", "SPEAKER_02"),
        (5.80, 7.70, 225.0, "female-long", "SPEAKER_03"),
    ]
    segs = []
    for i, (start, end, freq, text, speaker) in enumerate(spans):
        a, b = int(start * SR), int(end * SR)
        audio[a:b] = _sawtooth(freq, (b - a) / SR)
        segs.append(DialogueSegment(f"seg_{i:04d}", start, end, text, speaker=speaker))
    vocals = tmp_path / "vocals.wav"
    sf.write(str(vocals), audio, SR)

    assign_speakers(segs, vocals, collapsed_hint=False)
    shout = segs[1]
    assert shout.duration < 0.9
    males = [s for s in segs if s.text.startswith("male")]
    assert len({s.speaker for s in males}) == 1
    assert segs[0].speaker != segs[3].speaker
    assert segs[0].gender == "male"
    assert segs[3].gender == "female"
    # The short shout inherits the locked male identity instead of flipping.
    assert shout.speaker == segs[0].speaker
    assert shout.gender in {"male", "unknown"}


def test_overfragmented_same_gender_clusters_collapse(tmp_path: Path):
    segs = []
    acoustics = {}
    from autodub.audio.diarize import SegmentAcoustics

    for i in range(12):
        speaker = f"SPEAKER_{i:02d}"
        start = float(i) * 1.1
        segs.append(
            DialogueSegment(
                f"seg_{i:04d}",
                start,
                start + 0.7,
                f"line-{i}",
                speaker=speaker,
                gender="female",
                median_f0_hz=220.0 + (i % 3),
            )
        )
        feat = np.zeros(32, dtype=np.float32)
        feat[0] = 0.2
        feat[4] = 0.8
        acoustics[f"seg_{i:04d}"] = SegmentAcoustics(
            median_f0_hz=220.0,
            gender="female",
            feature=feat / (np.linalg.norm(feat) or 1.0),
        )
    consolidate_fragmented_speakers(segs, acoustics, max_speakers=10)
    speakers = {s.speaker for s in segs}
    assert len(speakers) <= 10
    assert len(speakers) < 12
