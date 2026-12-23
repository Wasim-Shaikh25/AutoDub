from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.audio.diarize import (
    clear_wav_analysis_cache,
    estimate_wav_gender,
    gender_compute_count,
)
from autodub.audio.ffmpeg import ffmpeg_thread_args, mux_video
from autodub.audio.intelligibility import intelligibility_whisper_device
from autodub.config import get_settings
from autodub.device import resolve_device
from autodub.gpu import CPU_PREP_WORKER_CAP, cpu_prep_workers, ffmpeg_threads
from autodub.models import DialogueSegment
from autodub.stages.synthesize import prepare_stage5_lines
from autodub.tts.factory import build_tts
from autodub.translate.factory import build_translator
from autodub.translate.nllb import NLLBTranslator
from tests.conftest import write_tone


SR = 16000


def _sawtooth(freq: float, duration: float, sr: int = SR, amp: float = 0.4) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    wave = 2.0 * (t * freq - np.floor(0.5 + t * freq))
    return (amp * wave).astype(np.float32)


def test_cpu_prep_workers_never_use_raw_96_core_count(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    assert cpu_prep_workers() == CPU_PREP_WORKER_CAP
    assert cpu_prep_workers(cpu_count=96) <= 8
    assert cpu_prep_workers(pending=119, cpu_count=96) == 8
    assert cpu_prep_workers(pending=3, cpu_count=96) == 3
    assert ffmpeg_threads(cpu_count=96) <= 8
    assert ffmpeg_thread_args()[1] != "96"


def test_stage5_prep_pool_stays_bounded_when_host_has_96_cpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from autodub.stages import synthesize as synth_mod

    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    work, segments, refs, settings, raw_dir = _synthetic_stage5_job(tmp_path, n_lines=12, tts="stub")
    pools: list[int] = []
    real_pool = synth_mod.ThreadPoolExecutor

    class SpyPool(real_pool):
        def __init__(self, *args, **kwargs):
            pools.append(int(kwargs.get("max_workers") or (args[0] if args else 1)))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(synth_mod, "ThreadPoolExecutor", SpyPool)
    prepared, _faults = prepare_stage5_lines(work, segments, refs, settings, raw_dir)
    assert prepared
    assert pools, "Stage 5 prep should use a thread pool for 12 lines"
    assert pools[0] <= 8
    assert pools[0] != 96


def test_speaker_ref_gender_is_computed_once_per_unique_clip(tmp_path: Path):
    clear_wav_analysis_cache()
    male = tmp_path / "SPEAKER_00.wav"
    female = tmp_path / "SPEAKER_01.wav"
    sf.write(str(male), _sawtooth(115.0, 6.0), SR)
    sf.write(str(female), _sawtooth(225.0, 6.0), SR)

    for _ in range(40):
        gender, f0 = estimate_wav_gender(male)
        assert gender == "male"
        assert f0 <= 160.0
        gender, f0 = estimate_wav_gender(female)
        assert gender == "female"
        assert f0 >= 175.0
    assert gender_compute_count() == 2


def test_prepare_119_synthetic_lines_finishes_in_a_few_seconds(tmp_path: Path):
    work, segments, refs, settings, raw_dir = _synthetic_stage5_job(
        tmp_path, n_lines=119, tts="chatterbox-turbo"
    )
    clear_wav_analysis_cache()
    started = time.perf_counter()
    prepared, faults = prepare_stage5_lines(work, segments, refs, settings, raw_dir)
    elapsed = time.perf_counter() - started
    assert not faults
    assert len(prepared) == 119
    assert elapsed < 8.0, f"Stage 5 prep took {elapsed:.2f}s for 119 lines"
    # Cluster refs are reused; unique WAV analysis must stay far below 119 * retries.
    assert gender_compute_count() <= 119 + 8


def test_prepare_119_lines_at_44khz_with_many_speakers_stays_fast(tmp_path: Path):
    """Live pods write 44.1 kHz refs; prep must stay in seconds, not minutes."""
    work = tmp_path / "work"
    (work / "stage1").mkdir(parents=True)
    lines = work / "stage3" / "lines"
    lines.mkdir(parents=True)
    sr = 44100
    n_lines = 119
    n_speakers = 35
    duration = 60.0
    vocals = np.zeros(int(duration * sr), dtype=np.float32)
    refs: dict[str, str] = {}
    segments: list[DialogueSegment] = []
    for i in range(n_speakers):
        freq = 115.0 if i % 2 == 0 else 220.0
        path = work / "stage3" / f"SPEAKER_{i:02d}.wav"
        sf.write(str(path), _sawtooth(freq, 6.0, sr=sr), sr)
        refs[f"SPEAKER_{i:02d}"] = str(path)
    for i in range(n_lines):
        start = i * (duration / n_lines)
        line_dur = 0.7 if i % 3 == 0 else (2.2 if i % 3 == 1 else 4.5)
        end = min(duration - 0.05, start + line_dur)
        speaker_i = i % n_speakers
        gender = "female" if speaker_i % 2 == 0 else "male"
        freq = 220.0 if gender == "female" else 115.0
        a, b = int(start * sr), int(end * sr)
        clip = _sawtooth(freq, max(0.2, (b - a) / sr), sr=sr)
        n = min(clip.size, max(0, b - a), vocals.size - a)
        if n > 0:
            vocals[a : a + n] = clip[:n]
        sf.write(str(lines / f"seg_{i:04d}.wav"), clip, sr)
        segments.append(
            DialogueSegment(
                id=f"seg_{i:04d}",
                start=start,
                end=end,
                text="hola",
                translated="Hello there friend",
                speaker=f"SPEAKER_{speaker_i:02d}",
                gender=gender,
                median_f0_hz=freq,
            )
        )
    sf.write(str(work / "stage1" / "vocals.wav"), vocals, sr)
    clear_wav_analysis_cache()
    settings = get_settings(backend="stub", tts="chatterbox-turbo", translator="stub", device="cpu")
    started = time.perf_counter()
    prepared, _faults = prepare_stage5_lines(work, segments, refs, settings, work / "raw")
    elapsed = time.perf_counter() - started
    assert len(prepared) == n_lines
    assert gender_compute_count() <= n_speakers + n_lines
    assert elapsed < 8.0, f"44.1 kHz Stage 5 prep took {elapsed:.2f}s for 119 lines"


def test_resolve_device_cuda_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("autodub.device.cuda_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda") == "cuda"
    monkeypatch.setattr("autodub.device.cuda_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda") == "cpu"
    assert resolve_device("cpu") == "cpu"


def test_intelligibility_whisper_routes_to_cuda_then_cpu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("autodub.device.cuda_available", lambda: True)
    device, compute = intelligibility_whisper_device("auto")
    assert device == "cuda"
    assert compute == "float16"
    monkeypatch.setattr("autodub.device.cuda_available", lambda: False)
    device, compute = intelligibility_whisper_device("auto")
    assert device == "cpu"
    assert compute == "int8"


def test_tts_and_nllb_factories_follow_resolved_device(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, str] = {}

    class FakeTTS:
        def __init__(self, device: str, **kwargs):
            seen["tts"] = device

    class FakeNLLB:
        def __init__(self, model_name: str, device: str, cache_dir: str | None = None):
            seen["nllb"] = device

    monkeypatch.setattr("autodub.device.cuda_available", lambda: True)
    monkeypatch.setattr("autodub.tts.factory.resolve_device", lambda requested="auto": "cuda")
    monkeypatch.setattr("autodub.translate.factory.resolve_device", lambda requested="auto": "cuda")
    monkeypatch.setattr("autodub.tts.chatterbox.ChatterboxTTSBackend", FakeTTS)
    monkeypatch.setattr("autodub.translate.nllb.NLLBTranslator", FakeNLLB)

    settings = get_settings(backend="auto", tts="chatterbox", translator="nllb", device="cuda")
    tts = build_tts(settings)
    translator = build_translator(settings)
    assert seen["tts"] == "cuda"
    assert seen["nllb"] == "cuda"
    assert tts is not None and translator is not None

    monkeypatch.setattr("autodub.tts.factory.resolve_device", lambda requested="auto": "cpu")
    monkeypatch.setattr("autodub.translate.factory.resolve_device", lambda requested="auto": "cpu")
    settings_cpu = get_settings(backend="auto", tts="chatterbox", translator="nllb", device="cpu")
    build_tts(settings_cpu)
    build_translator(settings_cpu)
    assert seen["tts"] == "cpu"
    assert seen["nllb"] == "cpu"


def test_nllb_exposes_batched_translate():
    assert hasattr(NLLBTranslator, "translate_batch")


def test_mux_copy_still_succeeds_with_bounded_ffmpeg_threads(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    audio = write_tone(tmp_path / "dub.wav", 0.6)
    from autodub.audio.ffmpeg import run_ffmpeg

    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=0.6",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=0.6",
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
    out = tmp_path / "muxed.mp4"
    mux_video(video, audio, out)
    assert out.exists() and out.stat().st_size > 0


def _synthetic_stage5_job(tmp_path: Path, *, n_lines: int, tts: str):
    work = tmp_path / "work"
    stage1 = work / "stage1"
    stage3 = work / "stage3"
    lines = stage3 / "lines"
    raw_dir = work / "stage5" / "raw"
    stage1.mkdir(parents=True)
    lines.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    vocals = np.zeros(int((n_lines * 0.55 + 1.0) * SR), dtype=np.float32)
    segments: list[DialogueSegment] = []
    refs: dict[str, str] = {}
    speakers = [("SPEAKER_00", 115.0, "male"), ("SPEAKER_01", 225.0, "female")]
    for speaker, freq, _gender in speakers:
        ref = stage3 / f"{speaker}.wav"
        sf.write(str(ref), _sawtooth(freq, 6.0), SR)
        refs[speaker] = str(ref)

    for i in range(n_lines):
        speaker, freq, gender = speakers[i % 2]
        start = 0.2 + i * 0.55
        end = start + 0.45
        a, b = int(start * SR), int(end * SR)
        clip = _sawtooth(freq, (b - a) / SR)
        vocals[a:b] = clip[: b - a]
        seg_id = f"seg_{i:04d}"
        sf.write(str(lines / f"{seg_id}.wav"), clip, SR)
        segments.append(
            DialogueSegment(
                id=seg_id,
                start=start,
                end=end,
                text="hello there",
                translated="Hello there.",
                speaker=speaker,
                gender=gender,
                median_f0_hz=freq,
            )
        )
    sf.write(str(stage1 / "vocals.wav"), vocals, SR)
    settings = get_settings(backend="stub", tts=tts, translator="stub", device="cpu")
    return work, segments, refs, settings, raw_dir
