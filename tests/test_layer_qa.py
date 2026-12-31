from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.qa import compare_vocal_layers
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.qa import run_qa_repair
from autodub.tts.stub import StubTTS


def _tone(freq: float, duration: float, sr: int = 16000, amp: float = 0.3) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _saw(freq: float, duration: float, sr: int = 16000, amp: float = 0.35) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    wave = 2.0 * (t * freq - np.floor(0.5 + t * freq))
    return (amp * wave).astype(np.float32)


def test_layer_compare_flags_gender_mismatch_and_rushed_pace():
    sr = 16000
    original = _saw(118.0, 1.6, sr)
    dubbed = _saw(230.0, 0.5, sr)
    result = compare_vocal_layers(
        original,
        dubbed,
        sr,
        target_text="Please stay with me tonight.",
        original_duration=1.6,
        dubbed_duration=0.5,
        start_drift_s=0.0,
        end_overrun_s=0.0,
        transcribe_fn=lambda path: "Please stay with me tonight.",
        target_lang="en",
    )
    assert result["gender_mismatch"] is True
    assert "gender_mismatch" in result["reasons"]
    assert result["rushed"] is True
    assert result["needs_resynth"] is True


def test_layer_compare_flags_missing_words(tmp_path: Path):
    sr = 16000
    wav = tmp_path / "dub.wav"
    sf.write(str(wav), _tone(220.0, 1.0, sr), sr)
    original = _saw(120.0, 1.0, sr)
    dubbed = _tone(220.0, 1.0, sr)
    result = compare_vocal_layers(
        original,
        dubbed,
        sr,
        target_text="Call 911 now",
        original_duration=1.0,
        dubbed_duration=1.0,
        transcribe_fn=lambda path: "",
        dubbed_wav=wav,
        target_lang="en",
    )
    assert result["intelligibility_ok"] is False
    assert "intelligibility" in result["reasons"]
    assert result["needs_resynth"] is True


def test_qa_resynth_repairs_failed_layer(tmp_path: Path, monkeypatch):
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
        "Please stay with me tonight.",
        translated="Please stay with me tonight.",
        speaker="SPEAKER_00",
        gender="male",
    )
    (work / "stage2" / "segments.json").write_text(json.dumps([seg.to_dict()]), encoding="utf-8")
    fitted_wav = work / "stage5" / "seg_0001.wav"
    # Intentionally tiny / silent fitted clip so intelligibility fails.
    sf.write(str(fitted_wav), np.zeros(int(0.2 * sr), dtype=np.float32), sr)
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
                "rewritten_text": "Please stay with me tonight.",
                "original_text": "Please stay with me tonight.",
            }
        ]
    }
    (work / "stage5" / "sync_report.json").write_text(json.dumps(report), encoding="utf-8")
    fitted = [
        {
            "segment_id": "seg_0001",
            "path": str(fitted_wav),
            "start": start,
            "text": "Please stay with me tonight.",
            "layer": "foreground",
            "speaker": "SPEAKER_00",
        }
    ]
    (work / "stage5" / "fitted.json").write_text(json.dumps(fitted), encoding="utf-8")
    (work / "stage3" / "refs.json").write_text(json.dumps({"SPEAKER_00": str(fitted_wav)}), encoding="utf-8")

    n = int(duration * sr)
    vocals = np.zeros(n, dtype=np.float32)
    a, b = int(start * sr), int(end * sr)
    clip = _saw(118.0, (b - a) / sr + 0.01, sr=sr)
    vocals[a:b] = clip[: b - a]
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

    monkeypatch.setattr("autodub.stages.qa.build_tts", lambda settings: StubTTS(sample_rate=sr))
    monkeypatch.setattr(
        "autodub.audio.qa.check_intelligibility",
        lambda path, text, transcribe_fn=None, target_lang="en": type(
            "R",
            (),
            {"ok": "qa_repair" in str(path) or Path(path).stat().st_size > 20000, "wer": 0.0 if Path(path).stat().st_size > 20000 else 1.0, "transcript": text},
        )(),
    )
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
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
    assert "layers" in report
    assert report["layers"]
    assert any(row.get("type") == "resynth" for row in report["repairs"])
    assert report["summary"]["resynth_repairs"] >= 1
    assert "layer_total" in report["summary"]
