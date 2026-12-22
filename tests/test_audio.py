from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.ffmpeg import mux_video, probe_duration
from autodub.audio.io import duration_seconds, load_wav
from autodub.audio.mix import mix_timeline
from autodub.audio.stretch import time_stretch_to_duration
from tests.conftest import write_tone


def test_rubberband_or_atempo_stretch(tmp_path: Path):
    src = write_tone(tmp_path / "src.wav", duration=1.0, freq=440)
    dst = tmp_path / "stretched.wav"
    time_stretch_to_duration(src, dst, target_duration=0.85)
    audio, sr = load_wav(dst)
    stretched = duration_seconds(audio, sr)
    assert abs(stretched - 0.85) < 0.08


def test_timeline_mix_with_bgm(tmp_path: Path):
    bgm = write_tone(tmp_path / "bgm.wav", duration=3.0, freq=110, amp=0.1)
    line = write_tone(tmp_path / "line.wav", duration=0.6, freq=440, amp=0.4)
    out = tmp_path / "mixed.wav"
    mix_timeline(bgm, [(0.5, line)], out, duck_db=8.0, loudness_lufs=None, media_duration=3.0)
    audio, sr = load_wav(out)
    assert duration_seconds(audio, sr) >= 2.9
    # Speech region should carry more energy than a silent lead-in on the mixed track.
    mono = audio.mean(axis=1)
    lead = float(np.sqrt(np.mean(np.square(mono[: int(0.3 * sr)]))))
    spoken = float(np.sqrt(np.mean(np.square(mono[int(0.55 * sr) : int(1.0 * sr)]))))
    assert spoken > lead


def test_mux_copies_video_stream(tmp_path: Path, synth_video: Path):
    wav = write_tone(tmp_path / "dub.wav", duration=6.0, freq=220)
    out = tmp_path / "muxed.mp4"
    mux_video(synth_video, wav, out)
    assert out.exists()
    assert probe_duration(out) >= 5.5
    # Confirm a video stream is present.
    import json
    import subprocess

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "json", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(probe.stdout)
    assert data["streams"][0]["codec_name"] in {"h264", "mpeg4"}
