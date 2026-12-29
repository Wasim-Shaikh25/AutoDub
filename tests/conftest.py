from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.audio.ffmpeg import run_ffmpeg


@pytest.fixture()
def tmp_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    models = tmp_path / "models"
    media = tmp_path / "media"
    data.mkdir()
    models.mkdir()
    media.mkdir()
    monkeypatch.setenv("AUTODUB_DATA_DIR", str(data))
    monkeypatch.setenv("AUTODUB_MODELS_DIR", str(models))
    monkeypatch.setenv("AUTODUB_MEDIA_ROOT", str(media))
    monkeypatch.setenv("AUTODUB_BACKEND", "stub")
    monkeypatch.setenv("AUTODUB_DEVICE", "cpu")
    monkeypatch.setenv("AUTODUB_SHOW_DIR", str(tmp_path / "shows"))
    monkeypatch.setenv("AUTODUB_SHOW_ID", "test-show")
    return tmp_path


def write_tone(path: Path, duration: float, freq: float = 440.0, sr: int = 44100, amp: float = 0.3) -> Path:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    audio = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
    return path


def write_dialogue_bed(path: Path, sr: int = 44100) -> Path:
    """Six-second stereo bed with three spoken-like tone bursts and silence gaps."""
    duration = 6.0
    n = int(duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    bursts = [(0.40, 1.50, 330.0), (2.30, 3.40, 392.0), (4.20, 5.40, 494.0)]
    t = np.arange(n, dtype=np.float32) / sr
    for start, end, freq in bursts:
        a, b = int(start * sr), int(end * sr)
        audio[a:b] = 0.35 * np.sin(2 * np.pi * freq * t[a:b])
    stereo = np.stack([audio, audio], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr)
    return path


@pytest.fixture()
def synth_video(tmp_path: Path) -> Path:
    wav = write_dialogue_bed(tmp_path / "bed.wav")
    video = tmp_path / "episode.mp4"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=6",
            "-i",
            str(wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ]
    )
    return video
