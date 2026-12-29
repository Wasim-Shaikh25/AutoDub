from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from autodub.audio.diarize import preserve_f0_gender_locks
from autodub.chunks import make_prepare_seeder
from autodub.config import get_settings
from autodub.gpu import tts_workers_for_gpu
from autodub.models import DialogueSegment
from autodub.stages.transcribe import save_segments
from autodub.stages.translate import run_translate
from autodub.subtitles.meta import save_subtitle_meta
from autodub.tts.chatterbox_turbo import ChatterboxTurboTTSBackend
from autodub.tts.hybrid import HybridExpressiveTTSBackend


def test_auto_tts_workers_stay_at_two_on_24gb_cards():
    assert tts_workers_for_gpu(23.52, backend="chatterbox-turbo") <= 2
    assert tts_workers_for_gpu(24.0, backend="chatterbox-turbo") <= 2
    assert tts_workers_for_gpu(23.56, backend="chatterbox") <= 2


def test_turbo_releases_itself_before_standard_fallback(monkeypatch):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = object()
    released: list[str] = []

    def fake_release() -> None:
        released.append("turbo")
        backend._model = None

    class _FakeStandard:
        def __init__(self, **_kwargs) -> None:
            assert backend._model is None

        def _load(self) -> None:
            released.append("standard")

    monkeypatch.setattr(backend, "_release_turbo", fake_release)
    monkeypatch.setattr("autodub.tts.chatterbox_turbo.ChatterboxTTSBackend", _FakeStandard)
    backend._ensure_line_fallback()
    assert released == ["turbo", "standard"]
    assert backend._model is None


def test_hybrid_unloads_turbo_before_loading_expressive(monkeypatch):
    turbo = ChatterboxTurboTTSBackend(device="cpu")
    turbo._model = object()
    settings = get_settings(backend="stub", tts="stub", device="cpu")
    hybrid = HybridExpressiveTTSBackend(turbo, settings)

    def fake_unload() -> None:
        turbo._model = None

    class _FakeStandard:
        def __init__(self, **_kwargs) -> None:
            assert turbo._model is None

        def _load(self) -> None:
            return None

    monkeypatch.setattr(turbo, "unload", fake_unload)
    monkeypatch.setattr("autodub.tts.hybrid.indextts_checkpoints_available", lambda _settings: False)
    monkeypatch.setattr("autodub.tts.chatterbox.ChatterboxTTSBackend", _FakeStandard)
    hybrid._load_expressive()
    assert turbo._model is None


def test_chunk_zero_reuses_prepare_within_video_start_tolerance(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    (prep / "stage1").mkdir(parents=True)
    (prep / "stage2").mkdir()
    (prep / "stage3").mkdir()
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    (prep / "stage2" / "segments.json").write_text("[]", encoding="utf-8")
    (prep / "voice_bank.json").write_text(
        json.dumps({"video_start": 0.042, "format_start": 0.0}),
        encoding="utf-8",
    )
    sliced = tmp_path / "chunk.mp4"
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda *_a, **_k: None)
    monkeypatch.setattr("autodub.chunks.probe_duration", lambda _path: 58.8)
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("stop after align")))
    seed = make_prepare_seeder(prep, source_video=tmp_path / "src.mp4", sliced_video=sliced, start=0.0, end=58.8)
    try:
        seed(tmp_path / "work", None)
    except RuntimeError as exc:
        assert "stop after align" in str(exc)
    else:
        raise AssertionError("seeder returned before the aligned reuse path")


def test_chunk_seed_drops_segments_with_tiny_overlap(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [
        {"id": "inside", "start": 1.0, "end": 2.0, "text": "hello", "layer": "foreground"},
        {"id": "edge", "start": 58.78, "end": 62.0, "text": "late", "layer": "background_speech"},
        {"id": "straddle", "start": 58.4, "end": 60.4, "text": "across the cut", "layer": "foreground"},
        {"id": "half", "start": 57.8, "end": 59.8, "text": "half", "layer": "foreground"},
        {"id": "hey", "start": 58.7, "end": 58.9, "text": "Hey!", "layer": "foreground"},
    ]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    sliced = tmp_path / "chunk.mp4"
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda *_a, **_k: 0.0)
    monkeypatch.setattr("autodub.chunks.probe_duration", lambda _path: 58.8)
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)
    seed = make_prepare_seeder(prep, source_video=tmp_path / "src.mp4", sliced_video=sliced, start=0.0, end=58.8)
    work = tmp_path / "work"

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    assert seed(work, _Ckpt()) is True
    kept = json.loads((work / "stage2" / "segments.json").read_text(encoding="utf-8"))
    # Midpoint 58.8 belongs to the next chunk's half-open range, so the 50/50 line is kept once.
    assert [row["id"] for row in kept] == ["inside"]


def test_turbo_retries_the_next_line_after_a_one_line_fallback(tmp_path: Path, monkeypatch):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = object()
    calls = {"turbo": 0, "fallback": 0}

    def fake_turbo(text, output_wav, **_kwargs):
        calls["turbo"] += 1
        if calls["turbo"] == 1:
            raise RuntimeError("turbo failed")
        Path(output_wav).write_bytes(b"turbo")
        return output_wav

    class _Fallback:
        def synthesize(self, text, output_wav, **_kwargs):
            calls["fallback"] += 1
            Path(output_wav).write_bytes(b"fallback")
            return output_wav

        def unload(self) -> None:
            return None

    monkeypatch.setattr(backend, "_synthesize_turbo", fake_turbo)
    monkeypatch.setattr(backend, "_ensure_line_fallback", lambda: _Fallback())
    first = tmp_path / "a.wav"
    second = tmp_path / "b.wav"
    backend.synthesize("one", first, language="en")
    assert backend._line_fallback is None
    backend.synthesize("two", second, language="en")
    assert calls == {"turbo": 2, "fallback": 1}
    assert second.read_bytes() == b"turbo"


def test_turbo_switches_to_fallback_after_three_failures(tmp_path: Path, monkeypatch):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = object()
    calls = {"turbo": 0, "fallback": 0, "loads": 0}

    def fake_turbo(text, output_wav, **_kwargs):
        calls["turbo"] += 1
        raise RuntimeError("turbo failed")

    class _Fallback:
        def synthesize(self, text, output_wav, **_kwargs):
            calls["fallback"] += 1
            Path(output_wav).write_bytes(b"fallback")
            return output_wav

        def unload(self) -> None:
            return None

    def fake_activate() -> None:
        calls["loads"] += 1
        backend._model = None
        backend._fallback = _Fallback()

    monkeypatch.setattr(backend, "_synthesize_turbo", fake_turbo)
    monkeypatch.setattr(backend, "_ensure_line_fallback", lambda: _Fallback())
    monkeypatch.setattr(backend, "_activate_fallback", fake_activate)
    for index in range(4):
        backend.synthesize(f"line-{index}", tmp_path / f"{index}.wav", language="en")
    assert calls["turbo"] == 3
    assert calls["loads"] == 1
    assert calls["fallback"] == 4
    assert backend._fallback is not None


def test_failed_fallback_load_resets_the_turbo_failure_counter(monkeypatch):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = object()
    backend._turbo_failures = 2

    def fake_turbo(*_args, **_kwargs):
        raise RuntimeError("turbo failed")

    class _Broken:
        def __init__(self, **_kwargs) -> None:
            return None

        def _load(self) -> None:
            raise RuntimeError("fallback load failed")

    monkeypatch.setattr(backend, "_synthesize_turbo", fake_turbo)
    monkeypatch.setattr("autodub.tts.chatterbox_turbo.ChatterboxTTSBackend", _Broken)
    with pytest.raises(RuntimeError, match="fallback load failed"):
        backend.synthesize("line", Path("/tmp/unused.wav"), language="en")
    assert backend._fallback is None
    assert backend._model is None
    assert backend._turbo_failures == 0


def test_short_slice_logs_a_line_clipped_at_the_slice_end(tmp_path: Path, monkeypatch, caplog):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [{"id": "clip", "start": 57.9, "end": 58.3, "text": "across", "layer": "foreground"}]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    sliced = tmp_path / "chunk.mp4"
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda *_a, **_k: 0.0)
    monkeypatch.setattr("autodub.chunks.probe_duration", lambda _path: 58.05)
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    seed = make_prepare_seeder(
        prep,
        source_video=tmp_path / "src.mp4",
        sliced_video=sliced,
        start=0.0,
        end=58.8,
        next_start=58.8,
        next_end=120.0,
    )
    with caplog.at_level("INFO", logger="autodub.chunks"):
        assert seed(tmp_path / "work", _Ckpt()) is True
    kept = json.loads((tmp_path / "work" / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert kept == []
    assert "goes to the slice that holds more of it" in caplog.text


def test_short_line_fully_inside_a_chunk_is_kept(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [{"id": "hey", "start": 1.0, "end": 1.2, "text": "Hey!", "layer": "foreground"}]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    sliced = tmp_path / "chunk.mp4"
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda *_a, **_k: 0.0)
    monkeypatch.setattr("autodub.chunks.probe_duration", lambda _path: 58.8)
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    seed = make_prepare_seeder(prep, source_video=tmp_path / "src.mp4", sliced_video=sliced, start=0.0, end=58.8)
    assert seed(tmp_path / "work", _Ckpt()) is True
    kept = json.loads((tmp_path / "work" / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in kept] == ["hey"]


def test_each_boundary_line_lands_in_exactly_one_chunk(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [
        {"id": "short", "start": 1.0, "end": 1.2, "text": "No.", "layer": "foreground"},
        {"id": "split", "start": 57.0, "end": 58.4, "text": "across", "layer": "foreground"},
        {"id": "straddle", "start": 59.75, "end": 60.25, "text": "Hey!", "layer": "foreground"},
    ]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    first_slice = tmp_path / "chunk_000.mp4"
    second_slice = tmp_path / "chunk_001.mp4"
    third_slice = tmp_path / "chunk_002.mp4"
    for path in (first_slice, second_slice, third_slice):
        path.write_bytes(b"mp4")

    def fake_key(_video, t, **_k):
        if t < 1:
            return 0.0
        if t < 59:
            return 57.9
        return 60.0

    def fake_duration(path):
        name = Path(path).name
        if name == "chunk_000.mp4":
            return 57.3
        if name == "chunk_001.mp4":
            return 2.1
        return 20.0

    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", fake_key)
    monkeypatch.setattr("autodub.chunks.probe_duration", fake_duration)
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    windows = [
        (0.0, 58.0, first_slice, None, None, 58.0, 60.0, second_slice),
        (58.0, 60.0, second_slice, 0.0, 58.0, 60.0, 80.0, third_slice),
        (60.0, 80.0, third_slice, 58.0, 60.0, None, None, None),
    ]
    seen: list[str] = []
    for index, (start, end, sliced, prev_start, prev_end, next_start, next_end, next_slice) in enumerate(windows):
        seed = make_prepare_seeder(
            prep,
            source_video=tmp_path / "src.mp4",
            sliced_video=sliced,
            start=start,
            end=end,
            prev_start=prev_start,
            prev_end=prev_end,
            prev_sliced_video=first_slice if index == 1 else second_slice if index == 2 else None,
            next_start=next_start,
            next_end=next_end,
            next_sliced_video=next_slice,
        )
        work = tmp_path / f"chunk{index}"
        assert seed(work, _Ckpt()) is True
        kept = json.loads((work / "stage2" / "segments.json").read_text(encoding="utf-8"))
        seen.extend(row["id"] for row in kept)
    assert sorted(seen) == ["short", "split", "straddle"]
    assert len(seen) == len(set(seen))


def test_short_slice_clip_with_nonzero_keyframe_keeps_a_usable_share(tmp_path: Path, monkeypatch, caplog):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [{"id": "clip", "start": 18.6, "end": 19.4, "text": "across", "layer": "foreground"}]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    sliced = tmp_path / "chunk.mp4"
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda *_a, **_k: 9.2)
    monkeypatch.setattr("autodub.chunks.probe_duration", lambda _path: 10.05)
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    seed = make_prepare_seeder(prep, source_video=tmp_path / "src.mp4", sliced_video=sliced, start=10.0, end=20.0)
    with caplog.at_level("WARNING", logger="autodub.chunks"):
        assert seed(tmp_path / "work", _Ckpt()) is True
    kept = json.loads((tmp_path / "work" / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert kept[0]["id"] == "clip"
    assert kept[0]["start"] == pytest.approx(9.4)
    assert kept[0]["end"] == pytest.approx(10.05)
    assert kept[0]["end"] + 9.2 == pytest.approx(19.25)
    assert "clipped to 19.250" in caplog.text


def test_next_chunk_takes_a_line_the_short_slice_kept_only_as_a_sliver(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [{"id": "clip", "start": 57.9, "end": 58.3, "text": "across", "layer": "foreground"}]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    prev_slice = tmp_path / "chunk_000.mp4"
    sliced = tmp_path / "chunk_001.mp4"
    prev_slice.write_bytes(b"mp4")
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda _video, t, **_k: 0.0 if t < 1 else 58.0)
    monkeypatch.setattr(
        "autodub.chunks.probe_duration",
        lambda path: 58.05 if Path(path).name == "chunk_000.mp4" else 62.0,
    )
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    seed = make_prepare_seeder(
        prep,
        source_video=tmp_path / "src.mp4",
        sliced_video=sliced,
        start=58.8,
        end=120.0,
        prev_start=0.0,
        prev_sliced_video=prev_slice,
    )
    work = tmp_path / "chunk1"
    assert seed(work, _Ckpt()) is True
    kept = json.loads((work / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in kept] == ["clip"]
    assert kept[0]["start"] == 0.0
    assert kept[0]["end"] - kept[0]["start"] == pytest.approx(0.3)


def test_next_chunk_adopts_a_line_the_short_previous_slice_could_not_hold(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [
        {"id": "gap", "start": 58.2, "end": 58.5, "text": "late", "layer": "foreground"},
        {"id": "inside", "start": 59.0, "end": 60.0, "text": "next", "layer": "foreground"},
    ]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    prev_slice = tmp_path / "chunk_000.mp4"
    sliced = tmp_path / "chunk_001.mp4"
    prev_slice.write_bytes(b"mp4")
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda _video, t, **_k: 0.0 if t < 1 else 58.0)
    monkeypatch.setattr(
        "autodub.chunks.probe_duration",
        lambda path: 58.05 if Path(path).name == "chunk_000.mp4" else 62.0,
    )
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    first = make_prepare_seeder(prep, source_video=tmp_path / "src.mp4", sliced_video=prev_slice, start=0.0, end=58.8)
    first_work = tmp_path / "chunk0"
    assert first(first_work, _Ckpt()) is True
    kept_first = json.loads((first_work / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in kept_first] == []

    second = make_prepare_seeder(
        prep,
        source_video=tmp_path / "src.mp4",
        sliced_video=sliced,
        start=58.8,
        end=120.0,
        prev_start=0.0,
        prev_sliced_video=prev_slice,
    )
    second_work = tmp_path / "chunk1"
    assert second(second_work, _Ckpt()) is True
    kept_second = json.loads((second_work / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in kept_second] == ["gap", "inside"]


def test_next_chunk_keeps_an_adopted_line_that_starts_before_its_keyframe(tmp_path: Path, monkeypatch):
    prep = tmp_path / "_prepare"
    for name in ("stage1", "stage2", "stage3"):
        (prep / name).mkdir(parents=True)
    (prep / "stage1" / "vocals.wav").write_bytes(b"wav")
    rows = [{"id": "gap", "start": 58.2, "end": 58.7, "text": "late", "layer": "foreground"}]
    (prep / "stage2" / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (prep / "stage3" / "refs.json").write_text("{}", encoding="utf-8")
    (prep / "voice_bank.json").write_text(json.dumps({"video_start": 0.0, "format_start": 0.0}), encoding="utf-8")
    prev_slice = tmp_path / "chunk_000.mp4"
    sliced = tmp_path / "chunk_001.mp4"
    prev_slice.write_bytes(b"mp4")
    sliced.write_bytes(b"mp4")
    monkeypatch.setattr("autodub.chunks.keyframe_at_or_before", lambda _video, t, **_k: 0.0 if t < 1 else 58.4)
    monkeypatch.setattr(
        "autodub.chunks.probe_duration",
        lambda path: 58.05 if Path(path).name == "chunk_000.mp4" else 62.0,
    )
    monkeypatch.setattr("autodub.chunks.load_wav_slice", lambda *_a, **_k: (__import__("numpy").zeros(8), 16000))
    monkeypatch.setattr("autodub.chunks.save_wav", lambda *_a, **_k: None)

    class _Ckpt:
        def mark_complete(self, *_args, **_kwargs) -> None:
            return None

    seed = make_prepare_seeder(
        prep,
        source_video=tmp_path / "src.mp4",
        sliced_video=sliced,
        start=58.8,
        end=120.0,
        prev_start=0.0,
        prev_sliced_video=prev_slice,
    )
    work = tmp_path / "chunk1"
    assert seed(work, _Ckpt()) is True
    kept = json.loads((work / "stage2" / "segments.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in kept] == ["gap"]
    assert kept[0]["start"] == 0.0
    assert kept[0]["end"] == pytest.approx(0.3)


def test_head_trim_fits_the_opening_instead_of_cutting_it(tmp_path: Path):
    from autodub.audio.io import duration_seconds, load_wav, save_wav
    from autodub.stages.synthesize import _trim_fitted_clip

    sr = 16000
    audio = np.zeros(sr, dtype=np.float32)
    audio[: sr // 5] = 0.4
    path = tmp_path / "line.wav"
    save_wav(path, audio, sr)
    _trim_fitted_clip(path, 0.95, head_s=0.2, max_stretch_pct=8.0)
    fitted, fitted_sr = load_wav(path)
    assert duration_seconds(fitted, fitted_sr) == pytest.approx(0.95, abs=0.03)
    assert float(np.max(np.abs(fitted[: int(0.05 * fitted_sr)]))) > 0.05
    assert float(np.max(np.abs(fitted[:8]))) < float(np.max(np.abs(fitted[int(0.02 * fitted_sr) : int(0.05 * fitted_sr)])))


def test_head_trim_does_not_speed_a_clip_past_the_stage5_cap(tmp_path: Path, caplog):
    from autodub.audio.io import duration_seconds, load_wav, save_wav
    from autodub.stages.synthesize import _trim_fitted_clip

    sr = 16000
    audio = np.zeros(sr, dtype=np.float32)
    audio[: sr // 5] = 0.4
    path = tmp_path / "line.wav"
    save_wav(path, audio, sr)
    with caplog.at_level("WARNING", logger="autodub.stages.synthesize"):
        _trim_fitted_clip(path, 0.6, head_s=0.2, max_stretch_pct=8.0)
    fitted, fitted_sr = load_wav(path)
    assert duration_seconds(fitted, fitted_sr) == pytest.approx(0.6, abs=0.03)
    assert float(np.max(np.abs(fitted[: int(0.05 * fitted_sr)]))) < 0.05
    assert "trimming the head instead" in caplog.text


def test_failed_time_fit_falls_back_to_a_head_trim(tmp_path: Path, monkeypatch, caplog):
    from autodub.audio.io import duration_seconds, load_wav, save_wav
    from autodub.stages import synthesize

    sr = 16000
    audio = np.full(sr, 0.3, dtype=np.float32)
    path = tmp_path / "line.wav"
    save_wav(path, audio, sr)

    def boom(*_args, **_kwargs):
        raise RuntimeError("stretch failed")

    monkeypatch.setattr(synthesize, "time_stretch_to_duration", boom)
    with caplog.at_level("WARNING", logger="autodub.stages.synthesize"):
        synthesize._trim_fitted_clip(path, 0.95, head_s=0.2, max_stretch_pct=8.0)
    fitted, fitted_sr = load_wav(path)
    assert duration_seconds(fitted, fitted_sr) == pytest.approx(0.8, abs=0.03)
    assert "could not be time-fitted" in caplog.text


def test_turbo_unloads_line_fallback_before_the_next_turbo_load(monkeypatch):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    state = {"fallback": True, "turbo": False}

    class _Fallback:
        def unload(self) -> None:
            state["fallback"] = False

    backend._line_fallback = _Fallback()
    backend._model = None

    class _Turbo:
        @staticmethod
        def from_pretrained(device="cpu"):
            assert state["fallback"] is False
            state["turbo"] = True
            return object()

    import sys
    import types

    pkg = types.ModuleType("chatterbox")
    turbo_mod = types.ModuleType("chatterbox.tts_turbo")
    turbo_mod.ChatterboxTurboTTS = _Turbo
    monkeypatch.setitem(sys.modules, "chatterbox", pkg)
    monkeypatch.setitem(sys.modules, "chatterbox.tts_turbo", turbo_mod)
    backend._load()
    assert state == {"fallback": False, "turbo": True}
    assert backend._line_fallback is None
    assert backend._model is not None


def test_hybrid_unloads_expressive_before_the_next_calm_line(tmp_path: Path, monkeypatch):
    turbo = ChatterboxTurboTTSBackend(device="cpu")
    settings = get_settings(backend="stub", tts="stub", device="cpu")
    hybrid = HybridExpressiveTTSBackend(turbo, settings)
    resident = {"turbo": True, "expressive": False}

    class _Expressive:
        def unload(self) -> None:
            resident["expressive"] = False

        def synthesize(self, text, output_wav, **_kwargs):
            Path(output_wav).write_bytes(b"wav")
            return output_wav

    def fake_turbo(text, output_wav, **_kwargs):
        assert resident["expressive"] is False
        resident["turbo"] = True
        Path(output_wav).write_bytes(b"wav")
        return output_wav

    def fake_load():
        resident["turbo"] = False
        resident["expressive"] = True
        hybrid._expressive = _Expressive()
        return hybrid._expressive

    monkeypatch.setattr(turbo, "synthesize", fake_turbo)
    monkeypatch.setattr(hybrid, "_load_expressive", fake_load)
    hybrid.synthesize("angry", tmp_path / "a.wav", language="en", emotion="angry", emotion_intensity=0.9)
    assert resident["expressive"] is True
    hybrid.synthesize("calm", tmp_path / "b.wav", language="en", emotion="neutral", emotion_intensity=0.1)
    assert resident["expressive"] is False
    assert hybrid._expressive is None


def test_hybrid_groups_calm_and_angry_lines_into_one_swap():
    from autodub.tts.parallel import _group_jobs_by_emotion

    jobs = [
        {"id": "1", "emotion": "neutral", "emotion_intensity": 0.2},
        {"id": "2", "emotion": "angry", "emotion_intensity": 0.9},
        {"id": "3", "emotion": "neutral", "emotion_intensity": 0.2},
        {"id": "4", "emotion": "angry", "emotion_intensity": 0.9},
    ]
    grouped = [job["id"] for job in _group_jobs_by_emotion(jobs)]
    assert grouped == ["1", "3", "2", "4"]
    routes = ["calm" if job_id in {"1", "3"} else "angry" for job_id in grouped]
    swaps = sum(1 for left, right in zip(routes, routes[1:]) if left != right)
    assert swaps == 1


def test_inprocess_hybrid_results_stay_in_input_order(tmp_path: Path):
    from autodub.tts.parallel import synthesize_jobs_inprocess

    spoken: list[str] = []

    class _TTS:
        def route_name(self, emotion, intensity):
            return "expressive" if emotion == "angry" else "calm"

        def synthesize(self, text, output, **_kwargs):
            spoken.append(text)
            Path(output).write_bytes(text.encode())
            return output

    jobs = [
        {"id": "1", "text": "calm-a", "output": str(tmp_path / "1.wav"), "language": "en", "emotion": "neutral", "emotion_intensity": 0.2},
        {"id": "2", "text": "angry-a", "output": str(tmp_path / "2.wav"), "language": "en", "emotion": "angry", "emotion_intensity": 0.9},
        {"id": "3", "text": "calm-b", "output": str(tmp_path / "3.wav"), "language": "en", "emotion": "neutral", "emotion_intensity": 0.2},
        {"id": "4", "text": "angry-b", "output": str(tmp_path / "4.wav"), "language": "en", "emotion": "angry", "emotion_intensity": 0.9},
    ]
    results = synthesize_jobs_inprocess(jobs, _TTS())
    assert spoken == ["calm-a", "calm-b", "angry-a", "angry-b"]
    assert [row["id"] for row in results] == ["1", "2", "3", "4"]


def test_child_lock_needs_a_majority_of_the_speakers_lines():
    from autodub.audio.diarize import _confident_f0_locks

    mixed = [
        DialogueSegment("a", 0.0, 1.0, "one", speaker="SPEAKER_03", gender="child", median_f0_hz=280.0),
        DialogueSegment("b", 1.0, 2.0, "two", speaker="SPEAKER_03", gender="female", median_f0_hz=220.0),
        DialogueSegment("c", 2.0, 3.0, "three", speaker="SPEAKER_03", gender="female", median_f0_hz=220.0),
    ]
    assert _confident_f0_locks(mixed).get("SPEAKER_03") == "female"
    child = [
        DialogueSegment("d", 0.0, 1.0, "one", speaker="SPEAKER_04", gender="child", median_f0_hz=280.0),
        DialogueSegment("e", 1.0, 2.0, "two", speaker="SPEAKER_04", gender="child", median_f0_hz=275.0),
    ]
    assert _confident_f0_locks(child).get("SPEAKER_04") == "child"


def test_confident_fusion_is_not_overridden_by_f0():
    segments = [
        DialogueSegment("a", 0.0, 1.2, "shout", speaker="SPEAKER_09", gender="male", median_f0_hz=196.0),
    ]
    evidence = {"SPEAKER_09": {"gender": "male", "confidence": 0.91, "review": False}}
    preserve_f0_gender_locks(segments, evidence=evidence)
    assert segments[0].gender == "male"
    assert evidence["SPEAKER_09"]["gender"] == "male"


def test_low_confidence_fusion_yields_to_a_female_f0_lock():
    segments = [
        DialogueSegment("a", 0.0, 1.2, "hello", speaker="SPEAKER_17", gender="male", median_f0_hz=227.2),
    ]
    evidence = {"SPEAKER_17": {"gender": "male", "confidence": 0.55, "review": True}}
    preserve_f0_gender_locks(segments, evidence=evidence)
    assert segments[0].gender == "female"
    assert evidence["SPEAKER_17"]["gender"] == "female"


def test_stage3_keeps_confident_female_f0_locks():
    segments = [
        DialogueSegment("a", 0.0, 1.2, "hello", speaker="SPEAKER_17", gender="male", median_f0_hz=227.2),
        DialogueSegment("b", 1.2, 2.4, "there", speaker="SPEAKER_22", gender="male", median_f0_hz=194.1),
    ]
    preserve_f0_gender_locks(segments)
    assert {seg.gender for seg in segments} == {"female"}


class _JudgeHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        type(self).calls += 1
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verdict": "rewrite",
                                "translation": "South Korea is no longer a drug-free country.",
                            }
                        )
                    }
                }
            ]
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args) -> None:
        return


def test_run_translate_verifies_uncovered_lines_through_real_llm_wiring(tmp_path: Path):
    _JudgeHandler.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JudgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        work = tmp_path / "work"
        save_segments(
            work,
            [
                DialogueSegment(
                    "seg_sub",
                    0.4,
                    2.0,
                    "가지 마",
                    translated="Don't go.",
                    origin="subtitle",
                    layer="foreground",
                ),
                DialogueSegment(
                    "seg_gap",
                    3.0,
                    4.4,
                    "한국도 더 이상 마약청정국이 아닙니다.",
                    translated="South Korea is no longer a drug control agency.",
                    origin="uncovered",
                    layer="background_speech",
                ),
            ],
        )
        save_subtitle_meta(work, {"subtitle_mode": "external_target", "cue_count": 1})
        host, port = server.server_address
        settings = get_settings(
            backend="auto",
            translator="nllb",
            device="cpu",
            source_lang="ko",
            target_lang="en",
            context_translate=False,
            llm_base_url=f"http://{host}:{port}",
            llm_api_key="test",
            llm_model="stub-judge",
        )
        translated = run_translate(work, settings)
        by_id = {seg.id: seg for seg in translated}
        assert _JudgeHandler.calls >= 1
        assert by_id["seg_sub"].translated == "Don't go."
        assert by_id["seg_gap"].translated == "South Korea is no longer a drug-free country."
        assert settings.llm_verify is not True
    finally:
        server.shutdown()
        server.server_close()
