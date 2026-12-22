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
