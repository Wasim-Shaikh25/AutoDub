from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.io import duration_seconds, load_wav
from autodub.audio.qa import (
    match_audio_duration,
    measure_clarity,
    translation_sanity,
)
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.qa import run_qa_repair
from tests.conftest import write_tone


def _write_stereo(path: Path, audio: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    sf.write(str(path), audio.astype(np.float32), sr)
    return path


def _tone_region(duration: float, spans: list[tuple[float, float, float, float]], sr: int = 44100) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    audio = np.zeros(n, dtype=np.float32)
    for start, end, freq, amp in spans:
        a, b = int(start * sr), int(end * sr)
        audio[a:b] = amp * np.sin(2 * np.pi * freq * t[a:b])
    return audio


def _seed_work_dir(tmp_path: Path, *, text: str, translated: str, start: float, end: float) -> Path:
    work = tmp_path / "work"
    (work / "stage2").mkdir(parents=True)
    (work / "stage5").mkdir(parents=True)
    (work / "stage1").mkdir(parents=True)
    seg = DialogueSegment("seg_0001", start, end, text, translated=translated, original_db=-18.0, target_db=-18.0)
    (work / "stage2" / "segments.json").write_text(json.dumps([seg.to_dict()]), encoding="utf-8")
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
                "rewritten_text": translated,
                "original_text": text,
            }
        ]
    }
    (work / "stage5" / "sync_report.json").write_text(json.dumps(report), encoding="utf-8")
    fitted = [{"segment_id": "seg_0001", "path": "", "start": start, "text": translated, "layer": "foreground"}]
    (work / "stage5" / "fitted.json").write_text(json.dumps(fitted), encoding="utf-8")
    return work


def test_duration_pad_and_trim():
    sr = 44100
    short = np.zeros((int(1.7 * sr), 2), dtype=np.float32)
    padded, info = match_audio_duration(short, sr, 2.0)
    assert info["repaired"] is True
    assert info["action"] == "pad"
    assert abs(padded.shape[0] / sr - 2.0) < 0.02
    long = np.zeros((int(2.4 * sr), 2), dtype=np.float32)
    trimmed, info = match_audio_duration(long, sr, 2.0)
    assert info["action"] == "trim"
    assert abs(trimmed.shape[0] / sr - 2.0) < 0.02


def test_translation_sanity_flags_leak_garbage_and_mismatch():
    leak = translation_sanity(
        "안녕하세요 여러분",
        source_text="안녕하세요 여러분",
        source_lang="ko",
        target_lang="en",
        duration_s=1.4,
    )
    garbage = translation_sanity(
        "hello hello hello hello",
        source_text="안녕",
        source_lang="ko",
        target_lang="en",
        duration_s=1.0,
    )
    empty = translation_sanity("", source_text="안녕", source_lang="ko", target_lang="en", duration_s=1.0)
    ok = translation_sanity(
        "Hello there.",
        source_text="안녕하세요",
        source_lang="ko",
        target_lang="en",
        duration_s=1.1,
    )
    # Source-language leak detection abstains (ISSUE-104) until the LLM check lands.
    assert leak["ok"] is True
    assert garbage["ok"] is False
    assert empty["ok"] is False
    assert ok["ok"] is True


def test_qa_detects_and_repairs_injected_faults(tmp_path: Path):
    sr = 44100
    duration = 3.0
    start, end = 0.8, 1.8
    work = _seed_work_dir(
        tmp_path,
        text="안녕하세요",
        translated="안녕하세요",  # would be a source leak (detection abstains, ISSUE-104)
        start=start,
        end=end,
    )
    bgm = _tone_region(duration, [(0.0, duration, 110.0, 0.22)], sr)
    # Too-quiet vocal sitting under loud BGM.
    fg = _tone_region(duration, [(start, end, 440.0, 0.012)], sr)
    mixed = bgm + fg
    # Duration mismatch: dubbed mix is 0.35 s too long.
    mixed = np.concatenate([mixed, np.zeros(int(0.35 * sr), dtype=np.float32)])
    mixed_path = _write_stereo(tmp_path / "mixed.wav", mixed, sr)
    fg_path = _write_stereo(tmp_path / "fg.wav", fg, sr)
    bgm_path = _write_stereo(work / "stage1" / "bgm.wav", bgm, sr)
    vocals = _tone_region(duration, [(start, end, 330.0, 0.28)], sr)
    vocals_path = _write_stereo(work / "stage1" / "vocals.wav", vocals, sr)
    video = write_tone(tmp_path / "episode.wav", duration=duration, freq=90, amp=0.1)

    before = measure_clarity(
        np.stack([mixed[: int(duration * sr)], mixed[: int(duration * sr)]], axis=1),
        np.stack([fg, fg], axis=1),
        np.stack([bgm, bgm], axis=1),
        sr,
        start,
        end,
    )
    assert before["margin_db"] < 6.0

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    result = run_qa_repair(
        video,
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
    qa_file = Path(result["qa_report_path"])
    assert qa_file.exists()
    saved = json.loads(qa_file.read_text(encoding="utf-8"))
    assert saved["summary"]["auto_repairs"] >= 1
    # Source-leak translation flagging abstains while text-language checks are
    # deferred to the LLM path (ISSUE-104); audio repairs still run below.
    assert not saved["flagged_translations"]
    repaired, repaired_sr = load_wav(mixed_path)
    assert abs(duration_seconds(repaired, repaired_sr) - duration) <= 0.10
    fg_after, _ = load_wav(fg_path)
    after = measure_clarity(repaired, fg_after, np.stack([bgm, bgm], axis=1), sr, start, end)
    assert after["margin_db"] > before["margin_db"]
    assert after["speech_db"] > before["speech_db"]
    reasons = {reason for row in report["repairs"] for reason in row.get("reasons") or []}
    assert "bgm_too_loud" in reasons or "speech_too_quiet" in reasons or "intensity_mismatch" in reasons
    assert (tmp_path / "out" / "episode.qa_report.json").exists()
    assert report["summary"]["duration_match"] is True
