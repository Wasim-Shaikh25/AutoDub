from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from autodub.audio.intelligibility import (
    check_intelligibility,
    intelligibility_load_count,
    reset_intelligibility_load_count,
    unload_intelligibility_model,
)
from autodub.audio.qa import compare_vocal_layers
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.qa import run_qa_repair
from autodub.stages.synthesize import (
    _guard_unintelligible_takes,
    _rewrite_line,
    release_stage5_models,
    reset_stage5_model_load_counts,
    stage5_model_load_counts,
)
from autodub.sync.turns import merge_speaker_turns
from autodub.translate.nllb import NLLBTranslator
from autodub.tts.stub import StubTTS
from tests.conftest import write_tone

ROOT = Path(__file__).resolve().parents[1]


def _cue(idx: int, start: float, end: float, text: str, speaker: str) -> DialogueSegment:
    return DialogueSegment(
        id=f"seg_{idx:04d}",
        start=start,
        end=end,
        text=text,
        translated=text,
        speaker=speaker,
    )


def test_dockerfile_pins_cuda12_cudnn_91():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "nvidia-cudnn-cu12==9.1.0.70" in text
    assert "nvidia-cudnn-cu13" in text
    assert "libcudnn.so.9.1" in text
    assert "torch==2.6.0" in text
    assert "ctranslate2>=4.5.0,<5" in text
    assert "LD_PRELOAD" not in text


def test_tiny_en_loads_once_across_intelligibility_checks(tmp_path: Path, monkeypatch):
    unload_intelligibility_model()
    reset_intelligibility_load_count()
    loads = {"n": 0}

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
    for _ in range(5):
        result = check_intelligibility(wav, "Don't go please.", target_lang="en")
        assert result.method == "whisper"
        assert result.ok
    assert loads["n"] == 1
    assert intelligibility_load_count() == 1
    unload_intelligibility_model()
    check_intelligibility(wav, "Don't go please.", target_lang="en")
    assert loads["n"] == 2
    assert intelligibility_load_count() == 2


def test_fallback_tts_loads_once_across_two_intelligibility_passes(tmp_path: Path, monkeypatch):
    release_stage5_models()
    reset_stage5_model_load_counts()
    loads = {"tts": 0, "fallback": 0}

    class CountingTTS(StubTTS):
        def __init__(self, kind: str):
            loads[kind] += 1
            super().__init__()

    def fake_build(settings):
        kind = "fallback" if settings.tts == "chatterbox" else "tts"
        return CountingTTS(kind)

    monkeypatch.setattr("autodub.stages.synthesize.build_tts", fake_build)

    prepared = []
    for i in range(3):
        raw = tmp_path / f"seg_{i:04d}.wav"
        write_tone(raw, 0.6)
        prepared.append(
            {
                "seg": DialogueSegment(f"seg_{i:04d}", 0.0, 1.0, "Hi", translated="Don't go please."),
                "text": "Don't go please.",
                "raw_path": raw,
                "mapped": {},
                "speaker_ref": None,
                "emotion_ref": None,
            }
        )

    def fake_transcribe(_path: Path) -> str:
        return "mmm blah toaster salad"

    def fake_parallel(jobs, retry_settings, workers, tts=None, on_complete=None):
        StubTTS().synthesize(jobs[0]["text"], Path(jobs[0]["output"]), language="en")
        return [{"id": jobs[0]["id"], "ok": True, "path": jobs[0]["output"]}]

    monkeypatch.setattr("autodub.stages.synthesize.synthesize_jobs_parallel", fake_parallel)
    settings = get_settings(
        backend="stub",
        tts="chatterbox-turbo",
        translator="stub",
        device="cpu",
        verify_tts_intelligibility="all",
    )
    windows = {item["seg"].id: 1.0 for item in prepared}
    _guard_unintelligible_takes(prepared, settings, set(), windows, None, workers=1, faults=[], transcribe_fn=fake_transcribe)
    _guard_unintelligible_takes(prepared, settings, set(), windows, None, workers=1, faults=[], transcribe_fn=fake_transcribe)
    counts = stage5_model_load_counts()
    assert counts["tts"] == 1
    assert counts["fallback"] == 1
    assert loads["tts"] == 1
    assert loads["fallback"] == 1
    release_stage5_models()


def test_verified_subtitle_rewrite_never_invokes_nllb():
    class BoomTranslator:
        def rewrite_concise(self, *args, **kwargs):
            raise AssertionError("verified subtitles must not use translator rewrite")

        def rewrite_fuller(self, *args, **kwargs):
            raise AssertionError("verified subtitles must not use translator rewrite")

        def translate(self, *args, **kwargs):
            raise AssertionError("verified subtitles must not invoke NLLB")

    settings = get_settings(backend="stub", translator="nllb", device="cpu", source_lang="ko", target_lang="en")
    seg = DialogueSegment("seg_0004", 0.0, 1.05, "119에 전화해", translated="Call 911.", speaker="SPEAKER_00")
    rewritten = _rewrite_line(
        BoomTranslator(),
        settings,
        seg,
        "Call 911.",
        direction="shorter",
        tts_duration=2.18,
        window=1.05,
        verified_target=True,
    )
    assert "911" in rewritten
    assert "119" not in rewritten
    assert rewritten.strip()

    nllb = NLLBTranslator("facebook/nllb-200-distilled-600M", "cpu")

    def boom_translate(*_args, **_kwargs):
        raise AssertionError("NLLB source re-translation must not run for an existing English line")

    nllb.translate = boom_translate  # type: ignore[method-assign]
    concise = nllb.rewrite_concise(
        "119에 전화해",
        "Call 911.",
        source_lang="ko",
        target_lang="en",
        duration_s=1.05,
        tts_duration_s=2.18,
    )
    assert concise == "Call 911."
    assert "119" not in concise


def test_same_speaker_turn_merge_collapses_short_pauses():
    segs = [
        _cue(1, 0.0, 1.1, "Listen to me.", "SPEAKER_01"),
        _cue(2, 1.35, 2.4, "We don't have much time.", "SPEAKER_01"),
        _cue(3, 2.7, 3.5, "Move.", "SPEAKER_01"),
        _cue(4, 5.2, 6.0, "Who are you?", "SPEAKER_02"),
    ]
    turns, _ = merge_speaker_turns(segs)
    assert len(turns) == 4
    assert [turn.cue_ids for turn in turns] == [["seg_0001"], ["seg_0002"], ["seg_0003"], ["seg_0004"]]
    assert turns[3].translated == "Who are you?"


def test_stage6_qa_reuses_cached_asr_and_finishes_quickly(tmp_path: Path, monkeypatch):
    sr = 16000
    duration = 8.0
    work = tmp_path / "work"
    (work / "stage1").mkdir(parents=True)
    (work / "stage2").mkdir(parents=True)
    (work / "stage5").mkdir(parents=True)
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    vocals = (0.2 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
    fg = np.zeros(n, dtype=np.float32)
    mixed = np.stack([vocals * 0.35, vocals * 0.35], axis=1)
    segments = []
    fitted = []
    report_segments = []
    intel_rows = []
    for i in range(24):
        start = 0.15 + i * 0.32
        end = start + 0.28
        seg_id = f"seg_{i:04d}"
        text = f"Line number {i} stays clear."
        wav = work / "stage5" / f"{seg_id}.wav"
        a, b = int(start * sr), int(end * sr)
        clip = (0.25 * np.sin(2 * np.pi * 120 * t[a:b])).astype(np.float32)
        sf.write(str(wav), clip, sr)
        fg[a:b] = clip
        segments.append(
            DialogueSegment(seg_id, start, end, text, translated=text, speaker="SPEAKER_00", gender="male").to_dict()
        )
        fitted.append(
            {
                "segment_id": seg_id,
                "path": str(wav),
                "start": start,
                "text": text,
                "layer": "foreground",
                "speaker": "SPEAKER_00",
                "tts_intelligibility": {
                    "segment_id": seg_id,
                    "ok": True,
                    "wer": 0.0,
                    "checked": True,
                    "transcript": text,
                    "text": text,
                },
            }
        )
        report_segments.append(
            {
                "segment_id": seg_id,
                "speaker": "SPEAKER_00",
                "original_start": start,
                "original_end": end,
                "placed_start": start,
                "placed_end": end,
                "layer": "foreground",
                "rewritten_text": text,
                "original_text": text,
            }
        )
        intel_rows.append(fitted[-1]["tts_intelligibility"])

    (work / "stage2" / "segments.json").write_text(json.dumps(segments), encoding="utf-8")
    (work / "stage5" / "fitted.json").write_text(json.dumps(fitted), encoding="utf-8")
    (work / "stage5" / "sync_report.json").write_text(
        json.dumps({"segments": report_segments, "tts_intelligibility": intel_rows, "turn_map": {}}),
        encoding="utf-8",
    )
    mixed_path = tmp_path / "mixed.wav"
    fg_path = tmp_path / "fg.wav"
    bgm_path = work / "stage1" / "bgm.wav"
    vocals_path = work / "stage1" / "vocals.wav"
    sf.write(str(mixed_path), mixed, sr)
    sf.write(str(fg_path), np.stack([fg, fg], axis=1), sr)
    sf.write(str(bgm_path), np.zeros_like(mixed), sr)
    sf.write(str(vocals_path), np.stack([vocals, vocals], axis=1), sr)

    whisper_calls = {"n": 0}

    def boom_intelligibility(*_args, **_kwargs):
        whisper_calls["n"] += 1
        raise AssertionError("Stage 6 QA should reuse cached Stage 5 ASR when it is still valid")

    monkeypatch.setattr("autodub.audio.qa.check_intelligibility", boom_intelligibility)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    started = time.perf_counter()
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
    elapsed = time.perf_counter() - started
    assert whisper_calls["n"] == 0
    assert result["qa_report"]["summary"]["layer_total"] == 24
    assert elapsed < 8.0


def test_cached_intelligibility_skips_whisper_in_layer_compare():
    sr = 16000
    original = (0.3 * np.sin(2 * np.pi * 120 * np.arange(sr) / sr)).astype(np.float32)
    dubbed = (0.3 * np.sin(2 * np.pi * 120 * np.arange(sr) / sr)).astype(np.float32)
    result = compare_vocal_layers(
        original,
        dubbed,
        sr,
        target_text="Please stay with me tonight.",
        original_duration=1.0,
        dubbed_duration=1.0,
        cached_intelligibility={"ok": True, "wer": 0.0, "text": "Please stay with me tonight.", "transcript": "Please stay with me tonight."},
        dubbed_wav=Path("/tmp/does-not-need-to-exist.wav"),
        target_lang="en",
    )
    assert result["intelligibility_ok"] is True
    assert result["transcript"] == "Please stay with me tonight."
