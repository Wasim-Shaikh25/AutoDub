from __future__ import annotations

from pathlib import Path

from autodub.config import get_settings
from autodub.lipsync.faces import FaceBox, FaceTrack, select_speaking_face
from autodub.lipsync.timing import blend_weights, parse_fps, time_to_frame, window_frame_range
from autodub.pipeline import DubPipeline


def test_parse_fractional_fps():
    assert abs(parse_fps("24000/1001") - 23.976023976) < 1e-6
    assert abs(parse_fps("30000/1001") - 29.97002997) < 1e-6
    assert parse_fps("25/1") == 25.0


def test_timestamp_lock_to_frames():
    fps = parse_fps("24000/1001")
    start_f, end_f = window_frame_range(1.0, 2.0, fps)
    assert start_f == time_to_frame(1.0, fps)
    assert end_f > start_f
    weights = blend_weights(20, 4)
    assert weights[0] < weights[5]
    assert weights[-1] < weights[10]


def test_active_speaker_uses_mouth_motion():
    speaker = FaceTrack(
        track_id=1,
        boxes=[FaceBox(10, 10, 120, 120, frontal=0.9, track_id=1)],
        mouth_series=[0.1, 0.8, 0.2, 0.9, 0.15, 0.85],
    )
    listener = FaceTrack(
        track_id=2,
        boxes=[FaceBox(200, 12, 118, 118, frontal=0.9, track_id=2)],
        mouth_series=[0.20, 0.21, 0.19, 0.20, 0.22, 0.20],
    )
    tiny = FaceTrack(
        track_id=3,
        boxes=[FaceBox(40, 40, 40, 40, frontal=0.9, track_id=3)],
        mouth_series=[0.1, 0.9, 0.1, 0.9],
    )
    chosen = select_speaking_face([speaker, listener, tiny], min_face_px=80)
    assert chosen is not None
    assert chosen.track_id == 1


def test_default_lipsync_is_musetalk():
    settings = get_settings()
    assert settings.lipsync == "musetalk"
    assert settings.lipsync_batch_size == 16
    assert settings.lipsync_half is True
    assert settings.min_face_px == 80


def test_stub_pipeline_runs_lipsync_stage(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="musetalk")
    out = tmp_data / "lip_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    assert Path(outputs["video"]).exists()
    assert Path(outputs["dubbed_fg_vocals"]).exists()
    report = Path(outputs["lipsync_report"])
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "dubbed_fg_vocals" in text
    assert '"fps"' in text


# --- Audio-visual sync correlation guard -------------------------------------------

import numpy as np
import soundfile as sf

from autodub.lipsync.faces import av_sync_correlation, vocal_envelope_for_window


def _speech_like(n: int, seed: int = 0) -> list[float]:
    """Aperiodic syllable-like envelope (smoothed random bursts), values around 0.1-0.9."""
    rng = np.random.default_rng(seed)
    raw = rng.random(n + 4)
    smooth = np.convolve(raw, np.array([0.15, 0.35, 0.35, 0.15]), mode="valid")[:n]
    smooth = (smooth - smooth.min()) / (np.ptp(smooth) + 1e-9)
    return [float(0.1 + 0.8 * v) for v in smooth]


def _track(track_id: int, series: list[float], x: int = 10, size: int = 120) -> FaceTrack:
    return FaceTrack(
        track_id=track_id,
        boxes=[FaceBox(x, 10, size, size, frontal=0.9, track_id=track_id)],
        mouth_series=series,
    )


def test_av_sync_correlation_in_sync_and_out_of_sync():
    env = _speech_like(48, seed=1)
    mouth = [v + 0.01 for v in env]
    assert av_sync_correlation(mouth, env) > 0.9
    shifted = list(np.roll(np.asarray(env), 12))
    assert av_sync_correlation(shifted, env) < 0.25
    anti = [float(-v) for v in env]
    assert av_sync_correlation(anti, env) < 0.25
    assert av_sync_correlation([1.0] * 48, env) == 0.0
    assert av_sync_correlation(mouth, [0.3] * 48) == 0.0


def test_in_sync_speaker_is_selected():
    env = _speech_like(48, seed=2)
    speaker = _track(1, [0.4 + 0.5 * v for v in env])
    other = _track(2, list(np.roll(np.asarray(_speech_like(48, seed=5)), 9)), x=300)
    chosen = select_speaking_face([speaker, other], min_face_px=80, vocal_envelope=env)
    assert chosen is not None
    assert chosen.track_id == 1


def test_out_of_sync_montage_narration_is_skipped():
    narrator_env = _speech_like(48, seed=3)
    # Actor's lips move (high motion) but to different words than the narrator's voice.
    montage_actor = _track(1, list(np.roll(np.asarray(_speech_like(48, seed=8)), 11)))
    assert select_speaking_face([montage_actor], min_face_px=80) is not None  # motion gate alone passes
    assert select_speaking_face([montage_actor], min_face_px=80, vocal_envelope=narrator_env) is None
    anti_actor = _track(2, [float(-v) for v in narrator_env])
    assert select_speaking_face([anti_actor], min_face_px=80, vocal_envelope=narrator_env) is None


def test_silent_single_face_is_skipped():
    env = _speech_like(48, seed=4)
    silent = _track(1, [0.5] * 48)
    assert select_speaking_face([silent], min_face_px=80) is None
    assert select_speaking_face([silent], min_face_px=80, vocal_envelope=env) is None


def test_flat_vocal_envelope_falls_back_to_motion():
    moving = _track(1, _speech_like(48, seed=6))
    chosen = select_speaking_face([moving], min_face_px=80, vocal_envelope=[0.0] * 48)
    assert chosen is not None and chosen.track_id == 1


def test_vocal_envelope_for_window_is_frame_aligned(tmp_path: Path):
    sr = 16000
    t = np.arange(sr * 2) / sr
    amp = np.where(t < 1.0, 0.05, 0.5)
    audio = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    wav = tmp_path / "vocals.wav"
    sf.write(str(wav), audio, sr)
    env = vocal_envelope_for_window(wav, 0.0, 2.0, 48)
    assert len(env) == 48
    assert np.mean(env[30:]) > 5 * np.mean(env[:18])
    assert vocal_envelope_for_window(tmp_path / "missing.wav", 0.0, 2.0, 48) == []
