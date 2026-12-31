from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.intelligibility import (
    check_intelligibility,
    is_suspect_clip,
    should_verify_clip,
    word_error_rate,
    word_overlap_ratio,
)
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.synthesize import _guard_unintelligible_takes, release_stage5_models
from autodub.tts.stub import StubTTS
from tests.conftest import write_tone


def test_wer_and_overlap_on_garbled_vs_clean_transcripts():
    assert word_error_rate("Don't go please", "Don't go please") == 0.0
    assert word_error_rate("Don't go please", "") == 1.0
    assert word_overlap_ratio("Don't go please", "banana salad toaster") == 0.0
    garbled = word_error_rate("Stay with me tonight", "mmm blah something else")
    assert garbled > 0.55


def test_signal_fallback_fails_silent_and_passes_audible_stub(tmp_path: Path):
    silent = tmp_path / "silent.wav"
    sf.write(str(silent), np.zeros(44100, dtype=np.float32), 44100)
    failed = check_intelligibility(silent, "Don't go please.", target_lang="en")
    assert failed.method == "signal"
    assert not failed.ok
    audible = write_tone(tmp_path / "tone.wav", 0.9)
    passed = check_intelligibility(audible, "Don't go please.", target_lang="en")
    assert passed.ok
    assert passed.method == "signal"


def test_injected_transcriber_flags_blabber_and_suspect_mode(tmp_path: Path):
    wav = write_tone(tmp_path / "line.wav", 0.8)
    result = check_intelligibility(
        wav,
        "Stay with me tonight.",
        transcribe_fn=lambda _path: "mmm mmm mmm mmm",
        target_lang="en",
    )
    assert not result.ok
    assert result.wer > 0.55
    assert is_suspect_clip("Hi.", 0.4, 1.2)
    assert is_suspect_clip("Stay with me tonight please now", 3.5, 1.5)
    assert should_verify_clip("suspect", "Hi.", 0.4, 1.0)
    assert not should_verify_clip("off", "Hi.", 0.4, 1.0)
    assert should_verify_clip("all", "This is a longer spoken line.", 2.0, 2.0)
    assert get_settings().verify_tts_intelligibility == "suspect"


def test_intelligibility_retry_keeps_best_take_and_falls_back_from_turbo(tmp_path: Path, monkeypatch):
    raw = tmp_path / "seg_0000.wav"
    write_tone(raw, 0.7)
    settings = get_settings(
        backend="stub",
        tts="chatterbox-turbo",
        translator="stub",
        device="cpu",
        verify_tts_intelligibility="all",
    )
    calls = {"n": 0, "backends": []}

    def fake_transcribe(path: Path) -> str:
        name = Path(path).name
        if "intel2" in name:
            return "Don't go please."
        return "mmm blah toaster salad"

    def fake_parallel(jobs, retry_settings, workers, tts=None, on_complete=None):
        calls["n"] += 1
        calls["backends"].append(retry_settings.tts)
        StubTTS().synthesize(jobs[0]["text"], Path(jobs[0]["output"]), language="en")
        return [{"id": jobs[0]["id"], "ok": True, "path": jobs[0]["output"]}]

    release_stage5_models()
    monkeypatch.setattr("autodub.stages.synthesize.synthesize_jobs_parallel", fake_parallel)
    item = {
        "seg": DialogueSegment("seg_0000", 0.0, 1.2, "가지 마", translated="Don't go please."),
        "text": "Don't go please.",
        "raw_path": raw,
        "mapped": {"exaggeration": 0.5, "cfg_weight": 0.5, "emotion": "urgent", "emotion_intensity": 0.7},
        "speaker_ref": None,
        "emotion_ref": None,
    }
    _guard_unintelligible_takes(
        [item],
        settings,
        set(),
        {"seg_0000": 1.2},
        None,
        workers=1,
        faults=[],
        transcribe_fn=fake_transcribe,
    )
    assert calls["n"] >= 1
    assert "chatterbox" in calls["backends"]
    assert item["tts_intelligibility"]["chosen_attempt"] >= 1
    assert item["tts_intelligibility"]["ok"] is True
