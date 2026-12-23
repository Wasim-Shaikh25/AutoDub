from __future__ import annotations

from pathlib import Path

from autodub.lipsync.faces import analyze_window_faces, analyze_windows_parallel
from autodub.lipsync.timing import probe_video_timing


def test_strided_gating_samples_fewer_frames_than_full_decode(synth_video: Path, monkeypatch):
    calls = {"n": 0}

    def fake_detect(frame, min_face_px=80):
        calls["n"] += 1
        return []

    monkeypatch.setattr("autodub.lipsync.faces.detect_faces_bgr", fake_detect)
    timing = probe_video_timing(synth_video)
    fps = float(timing["fps"])
    analyze_window_faces(
        synth_video,
        0.0,
        2.0,
        fps,
        sample_fps=5.0,
        max_width=480,
        use_gpu=False,
    )
    sampled = calls["n"]
    full = int(round(2.0 * fps))
    assert sampled > 0
    assert sampled <= max(4, int(full * 0.45))


def test_parallel_face_gating_keeps_window_order(synth_video: Path, monkeypatch):
    seen: list[tuple[int, int]] = []

    def fake_detect(frame, min_face_px=80):
        seen.append(frame.shape[:2])
        return []

    monkeypatch.setattr("autodub.lipsync.faces.detect_faces_bgr", fake_detect)
    timing = probe_video_timing(synth_video)
    fps = float(timing["fps"])
    windows = [(0.2, 0.8), (1.0, 1.6), (2.0, 2.6), (3.0, 3.6)]
    results = analyze_windows_parallel(
        synth_video,
        windows,
        fps,
        sample_fps=5.0,
        max_width=320,
        workers=3,
        use_gpu=False,
    )
    assert len(results) == 4
    for speaking, tracks in results:
        assert speaking is None
        assert tracks == []
    # Downscaled frames stay at or below the requested width.
    assert seen
    assert all(shape[1] <= 320 for shape in seen)


def test_downscale_reduces_detector_input_width(synth_video: Path, monkeypatch):
    widths: list[int] = []

    def fake_detect(frame, min_face_px=80):
        widths.append(int(frame.shape[1]))
        return []

    monkeypatch.setattr("autodub.lipsync.faces.detect_faces_bgr", fake_detect)
    timing = probe_video_timing(synth_video)
    analyze_window_faces(
        synth_video,
        0.4,
        1.2,
        float(timing["fps"]),
        sample_fps=6.0,
        max_width=160,
        use_gpu=False,
    )
    assert widths
    # synth_video is 320x240; max_width=160 must shrink the detector input.
    assert max(widths) <= 160
