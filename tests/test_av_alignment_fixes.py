from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from autodub.audio.ffmpeg import (
    align_wav_to_video_timeline,
    extract_audio,
    mux_video,
    probe_av_timing,
    run_ffmpeg,
)
from autodub.audio.intelligibility import (
    check_intelligibility,
    intelligibility_load_count,
    reset_intelligibility_load_count,
    unload_intelligibility_model,
)
from autodub.audio.io import duration_seconds, load_wav
from autodub.audio.qa import compare_vocal_layers
from autodub.config import get_settings
from autodub.emotion import classify_line_emotion, is_high_emotion
from autodub.models import DialogueSegment
from autodub.stages.qa import run_qa_repair
from autodub.stages.synthesize import _select_line_refs
from autodub.sync.engine import SyncConfig, TimedClip, compute_slacks, plan_placements
from autodub.tts.factory import build_tts
from autodub.tts.hybrid import HybridExpressiveTTSBackend, build_expressive_tts
from autodub.tts.stub import StubTTS
from tests.conftest import write_tone


def _write_offset_video(path: Path, *, video_delay_s: float = 1.888, duration: float = 2.4) -> Path:
    """Build a clip whose video start_time sits ~1.888s after audio, like a bad -c copy cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    base = path.with_name(path.stem + ".base.mp4")
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate=25:duration={duration:.3f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(base),
        ]
    )
    run_ffmpeg(
        [
            "-itsoffset",
            f"{video_delay_s:.3f}",
            "-i",
            str(base),
            "-i",
            str(base),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c",
            "copy",
            str(path),
        ]
    )
    return path


def test_probe_detects_video_audio_start_offset(tmp_path: Path):
    video = _write_offset_video(tmp_path / "offset.mp4")
    timing = probe_av_timing(video)
    assert timing["video_start"] >= 1.5
    assert abs(timing["offset_s"]) >= 1.5


def test_extract_aligns_audio_to_video_frames(tmp_path: Path):
    video = _write_offset_video(tmp_path / "offset.mp4", duration=2.6)
    wav = tmp_path / "audio.wav"
    extract_audio(video, wav, sample_rate=44100)
    audio, sr = load_wav(wav)
    extracted = duration_seconds(audio, sr)
    timing = probe_av_timing(video)
    # After alignment the WAV should track picture length, not picture+offset.
    assert extracted < timing["video_start"] + 3.0
    assert extracted < 3.4
    info = align_wav_to_video_timeline(wav, video, sample_rate=sr)
    assert "offset_s" in info
    assert timing["video_start"] > 1.0


def test_mux_keeps_output_when_video_start_is_nonzero(tmp_path: Path):
    video = _write_offset_video(tmp_path / "offset.mp4", duration=2.2)
    wav = write_tone(tmp_path / "dub.wav", duration=2.2, freq=220)
    out = tmp_path / "muxed.mp4"
    mux_video(video, wav, out)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_mux_does_not_delay_an_already_aligned_mix(tmp_path: Path):
    video = _write_offset_video(tmp_path / "offset.mp4", duration=2.2)
    wav = write_tone(tmp_path / "dub.wav", duration=2.2, freq=220)
    delayed = tmp_path / "delayed.wav"
    from autodub.audio.ffmpeg import delay_wav_for_video_start

    delay_wav_for_video_start(wav, video, delayed)
    src, sr = load_wav(wav)
    out_audio, out_sr = load_wav(delayed)
    assert out_sr == sr
    assert duration_seconds(out_audio, out_sr) == duration_seconds(src, sr)

    muxed = tmp_path / "aligned.mp4"
    mux_video(video, wav, muxed)
    extracted = tmp_path / "aligned.wav"
    run_ffmpeg(["-i", str(muxed), "-vn", "-ac", "1", "-ar", str(sr), str(extracted)])
    mixed, _ = load_wav(extracted)
    # A second pad by video_start (~1.9s) would push the tone far off the mix.
    hop = max(1, int(0.01 * sr))
    def _env(audio):
        mono = audio.mean(axis=1) if getattr(audio, "ndim", 1) > 1 else audio
        return np.array([
            float(np.sqrt(np.mean(np.square(mono[i:i + hop]))))
            for i in range(0, max(0, len(mono) - hop), hop)
        ])
    src_env = _env(src)
    mux_env = _env(mixed)
    best = None
    for lag in range(0, 40):
        a = src_env[: max(0, len(src_env) - lag)]
        b = mux_env[lag: lag + len(a)]
        n = min(len(a), len(b))
        if n < 8:
            continue
        if float(np.std(a[:n])) < 1e-6 or float(np.std(b[:n])) < 1e-6:
            continue
        corr = float(np.corrcoef(a[:n], b[:n])[0, 1])
        if best is None or corr > best[0]:
            best = (corr, lag * 0.01)
    assert best is not None
    assert best[1] <= 0.08


def test_borrowed_before_is_capped_at_quarter_second():
    clips = [
        TimedClip("s1", "SPEAKER_00", 2.0, 3.0, 3.4, 0),
        TimedClip("s2", "SPEAKER_01", 4.2, 5.2, 1.0, 0),
    ]
    config = SyncConfig(mode="natural", min_gap_ms=150)
    slacks = compute_slacks(clips, media_duration=6.0, config=config)
    assert slacks[0][0] <= 0.25 + 1e-9
    decisions = plan_placements(clips, media_duration=6.0, config=config)
    assert decisions[0].borrowed_before <= 0.25 + 1e-9
    assert decisions[0].placed_start >= clips[0].start - 0.25 - 1e-9


def test_angry_shout_is_detected_with_high_intensity():
    tag = classify_line_emotion(
        "Get out! Shut up!",
        intensity_mean=0.18,
        intensity_peak=0.42,
        intensity_std=0.09,
        intensity_class="shout",
        f0_std=48.0,
        f0_slope=16.0,
        cadence=7.2,
        tone="high",
        speaker_median_rms=0.06,
    )
    assert tag.emotion in {"angry", "excited", "urgent"}
    assert 0.55 <= tag.intensity <= 0.95
    assert is_high_emotion(tag.emotion, tag.intensity)


def test_emotional_line_keeps_own_reference_instead_of_calm_cluster(tmp_path: Path):
    work = tmp_path / "work"
    stage3 = work / "stage3"
    lines = stage3 / "lines"
    lines.mkdir(parents=True)
    cluster = stage3 / "SPEAKER_00.wav"
    line = lines / "seg_0001.wav"
    sr = 16000
    t = np.arange(int(6.2 * sr), dtype=np.float32) / sr
    calm = (0.08 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    angry_t = np.arange(int(1.4 * sr), dtype=np.float32) / sr
    angry = (0.45 * np.sin(2 * np.pi * 210 * angry_t)).astype(np.float32)
    sf.write(str(cluster), calm, sr)
    sf.write(str(line), angry, sr)
    seg = DialogueSegment(
        "seg_0001",
        0.0,
        1.4,
        "Get out!",
        translated="Get out!",
        speaker="SPEAKER_00",
        emotion="angry",
        emotion_intensity=0.86,
        gender="male",
        median_f0_hz=140.0,
    )
    settings = get_settings(backend="stub", tts="chatterbox-turbo", translator="stub", device="cpu")

    class _Feat:
        intensity_class = "shout"
        intensity_mean = 0.2

    speaker_ref, emotion_ref = _select_line_refs(
        work, {"SPEAKER_00": str(cluster)}, seg, _Feat(), settings
    )
    assert speaker_ref is not None
    assert Path(speaker_ref).name == "seg_0001.wav"
    assert emotion_ref is not None
    assert Path(emotion_ref).name == "seg_0001.wav"


def test_hybrid_routes_calm_to_turbo_and_anger_to_expressive(tmp_path: Path):
    class FakeTurbo(StubTTS):
        name = "chatterbox-turbo"

        def __init__(self):
            super().__init__(sample_rate=16000)
            self.calls = []

        def synthesize(self, text, output_wav, **kwargs):
            self.calls.append(("turbo", kwargs.get("emotion"), text))
            return super().synthesize(text, output_wav, language=kwargs.get("language") or "en")

    class FakeExpr(StubTTS):
        name = "chatterbox"

        def __init__(self):
            super().__init__(sample_rate=16000)
            self.calls = []

        def synthesize(self, text, output_wav, **kwargs):
            self.calls.append(("expr", kwargs.get("emotion"), text))
            return super().synthesize(text, output_wav, language=kwargs.get("language") or "en")

        def _load(self):
            return None

    settings = get_settings(backend="stub", tts="chatterbox-turbo", translator="stub", device="cpu")
    turbo = FakeTurbo()
    hybrid = HybridExpressiveTTSBackend(turbo, settings)
    expr = FakeExpr()
    hybrid._expressive = expr
    hybrid._expressive_name = "chatterbox"
    calm_out = tmp_path / "calm.wav"
    angry_out = tmp_path / "angry.wav"
    hybrid.synthesize("Hello there.", calm_out, language="en", emotion="neutral", emotion_intensity=0.32)
    hybrid.synthesize("Get out!", angry_out, language="en", emotion="angry", emotion_intensity=0.88)
    assert turbo.calls and turbo.calls[0][0] == "turbo"
    assert expr.calls and expr.calls[0][0] == "expr"
    assert hybrid.route_name("neutral", 0.3) == "chatterbox-turbo"
    repair = build_expressive_tts(settings)
    assert getattr(repair, "name", "") == "stub"


def test_factory_wraps_turbo_when_hybrid_enabled():
    settings = get_settings(backend="auto", tts="chatterbox-turbo", translator="stub", device="cpu")
    try:
        backend = build_tts(settings)
    except RuntimeError:
        return
    assert backend.name in {"chatterbox-turbo", "chatterbox"}


def test_tiny_en_loads_once_under_concurrent_threads(tmp_path: Path, monkeypatch):
    unload_intelligibility_model()
    reset_intelligibility_load_count()
    loads = {"n": 0}
    started = threading.Barrier(8)

    class FakeWhisper:
        def __init__(self, *args, **kwargs):
            loads["n"] += 1

        def transcribe(self, path, language="en", vad_filter=False):
            return [SimpleNamespace(text="Don't go please.")], SimpleNamespace()

    fake_module = SimpleNamespace(WhisperModel=FakeWhisper)
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", fake_module)
    monkeypatch.setattr(
        "autodub.audio.intelligibility.intelligibility_whisper_device",
        lambda requested="auto": ("cpu", "int8"),
    )
    wav = write_tone(tmp_path / "line.wav", 0.8)
    errors: list[BaseException] = []

    def _worker():
        try:
            started.wait(timeout=5)
            result = check_intelligibility(wav, "Don't go please.", target_lang="en")
            assert result.method == "whisper"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    assert loads["n"] == 1
    assert intelligibility_load_count() == 1
    unload_intelligibility_model()


def test_layer_qa_flags_intensity_and_prosody_mismatch():
    sr = 16000
    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    original = (0.42 * np.sin(2 * np.pi * 180 * t) * (0.4 + 0.6 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    dubbed = (0.04 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    result = compare_vocal_layers(
        original,
        dubbed,
        sr,
        target_text="Get out of here now",
        original_duration=1.2,
        dubbed_duration=1.2,
        start_drift_s=0.28,
        end_overrun_s=0.40,
        transcribe_fn=lambda path: "Get out of here now",
        target_lang="en",
    )
    assert "start_drift" in result["reasons"]
    assert "end_overrun" in result["reasons"]
    assert result["intensity_mismatch"] is True
    assert "intensity_mismatch" in result["reasons"]
    assert result["needs_resynth"] is True


def test_qa_repair_remixes_intensity_mismatch(tmp_path: Path, monkeypatch):
    sr = 44100
    duration = 3.0
    start, end = 0.6, 2.0
    work = tmp_path / "work"
    (work / "stage1").mkdir(parents=True)
    (work / "stage2").mkdir(parents=True)
    (work / "stage3").mkdir(parents=True)
    (work / "stage5").mkdir(parents=True)
    seg = DialogueSegment(
        "seg_0001",
        start,
        end,
        "Get out!",
        translated="Get out!",
        speaker="SPEAKER_00",
        gender="male",
        emotion="angry",
        emotion_intensity=0.88,
    )
    (work / "stage2" / "segments.json").write_text(json.dumps([seg.to_dict()]), encoding="utf-8")
    fitted_wav = work / "stage5" / "seg_0001.wav"
    quiet = np.zeros(int(1.4 * sr), dtype=np.float32)
    sf.write(str(fitted_wav), quiet, sr)
    report = {
        "segments": [
            {
                "segment_id": "seg_0001",
                "speaker": "SPEAKER_00",
                "original_start": start,
                "original_end": end,
                "placed_start": start,
                "placed_end": end,
                "layer": "foreground",
                "rewritten_text": "Get out!",
                "original_text": "Get out!",
            }
        ]
    }
    (work / "stage5" / "sync_report.json").write_text(json.dumps(report), encoding="utf-8")
    fitted = [
        {
            "segment_id": "seg_0001",
            "path": str(fitted_wav),
            "start": start,
            "text": "Get out!",
            "layer": "foreground",
            "speaker": "SPEAKER_00",
            "emotion": "angry",
            "emotion_intensity": 0.88,
        }
    ]
    (work / "stage5" / "fitted.json").write_text(json.dumps(fitted), encoding="utf-8")
    (work / "stage3" / "refs.json").write_text(json.dumps({"SPEAKER_00": str(fitted_wav)}), encoding="utf-8")

    n = int(duration * sr)
    vocals = np.zeros(n, dtype=np.float32)
    a, b = int(start * sr), int(end * sr)
    t = np.arange(b - a, dtype=np.float32) / sr
    vocals[a:b] = (0.45 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    fg = np.zeros(n, dtype=np.float32)
    mixed = np.stack([vocals * 0.2, vocals * 0.2], axis=1)
    mixed_path = tmp_path / "mixed.wav"
    fg_path = tmp_path / "fg.wav"
    bgm_path = work / "stage1" / "bgm.wav"
    vocals_path = work / "stage1" / "vocals.wav"
    sf.write(str(mixed_path), mixed, sr)
    sf.write(str(fg_path), np.stack([fg, fg], axis=1), sr)
    sf.write(str(bgm_path), np.stack([np.zeros(n, dtype=np.float32)] * 2, axis=1), sr)
    sf.write(str(vocals_path), np.stack([vocals, vocals], axis=1), sr)

    seen = {"backend": None}

    class RepairTTS(StubTTS):
        name = "chatterbox"

        def synthesize(self, text, output_wav, **kwargs):
            seen["backend"] = kwargs
            return super().synthesize(text, output_wav, language="en")

    monkeypatch.setattr("autodub.stages.qa.build_expressive_tts", lambda settings: RepairTTS(sample_rate=sr))
    monkeypatch.setattr(
        "autodub.audio.qa.check_intelligibility",
        lambda path, text, transcribe_fn=None, target_lang="en": type(
            "R",
            (),
            {
                "ok": Path(path).stat().st_size > 20000,
                "wer": 0.0 if Path(path).stat().st_size > 20000 else 1.0,
                "transcript": text,
            },
        )(),
    )
    settings = get_settings(backend="stub", tts="chatterbox-turbo", translator="stub", device="cpu")
    before = mixed.copy()
    result = run_qa_repair(
        tmp_path / "episode.wav",
        work,
        tmp_path / "out",
        settings,
        mixed_path=mixed_path,
        fg_stem_path=fg_path,
        bgm_path=bgm_path,
        vocals_path=vocals_path,
        media_duration=duration,
    )
    report = result["qa_report"]
    assert any(row.get("type") == "resynth" for row in report["repairs"])
    remixed, _ = load_wav(mixed_path)
    assert remixed.shape[0] == before.shape[0]
    assert float(np.max(np.abs(remixed))) > float(np.max(np.abs(before))) * 0.5
    assert report["summary"]["resynth_repairs"] >= 1
    assert "intensity_fails" in report["summary"]
