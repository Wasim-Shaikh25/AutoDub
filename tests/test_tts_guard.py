from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.io import duration_seconds, load_wav
from autodub.audio.trim import trim_tts_wav
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.synthesize import _guard_runaway_takes, _trim_prepared_takes
from autodub.tts.base import TTSBackend
from autodub.tts.guard import (
    expected_spoken_duration,
    is_runaway_clip,
    pick_best_take,
    score_take,
    tighter_tts_params,
)


def _write_padded_tone(path: Path, *, lead: float, tone: float, tail: float, sr: int = 44100, amp: float = 0.3) -> Path:
    n_lead = int(lead * sr)
    n_tone = int(tone * sr)
    n_tail = int(tail * sr)
    t = np.arange(n_tone, dtype=np.float32) / sr
    audio = np.concatenate(
        [
            np.zeros(n_lead, dtype=np.float32),
            (amp * np.sin(2 * np.pi * 330 * t)).astype(np.float32),
            np.zeros(n_tail, dtype=np.float32),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
    return path


def _write_gapped_tones(path: Path, *, gap: float, sr: int = 44100) -> Path:
    tone_n = int(0.28 * sr)
    gap_n = int(gap * sr)
    t = np.arange(tone_n, dtype=np.float32) / sr
    tone = (0.32 * np.sin(2 * np.pi * 360 * t)).astype(np.float32)
    audio = np.concatenate([tone, np.zeros(gap_n, dtype=np.float32), tone])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
    return path


def test_trim_leading_trailing_silence_keeps_fade_margin(tmp_path: Path):
    src = _write_padded_tone(tmp_path / "raw.wav", lead=0.45, tone=0.50, tail=0.40)
    dst = tmp_path / "trimmed.wav"
    info = trim_tts_wav(src, dst, fade_ms=20)
    audio, sr = load_wav(dst)
    trimmed = duration_seconds(audio, sr)
    assert info["leading_trimmed_s"] > 0.30
    assert info["trailing_trimmed_s"] > 0.25
    # Speech plus a short fade margin on each side; never clip the syllable.
    assert 0.50 <= trimmed <= 0.58
    mono = audio.mean(axis=1)
    assert float(np.max(np.abs(mono[: int(0.01 * sr)]))) < 0.08
    assert float(np.max(np.abs(mono[int(0.04 * sr) : int(0.20 * sr)]))) > 0.15


def test_compress_excessive_internal_silence(tmp_path: Path):
    src = _write_gapped_tones(tmp_path / "gap.wav", gap=0.62)
    dst = tmp_path / "gap_trim.wav"
    info = trim_tts_wav(src, dst, max_internal_silence_s=0.35, target_internal_silence_s=0.20)
    audio, sr = load_wav(dst)
    trimmed = duration_seconds(audio, sr)
    assert info["internal_gaps_compressed"] >= 1
    # Two 0.28 s tones plus ~0.20 s compressed gap.
    assert trimmed < 0.90
    assert trimmed > 0.70


def test_intentional_original_pause_is_kept(tmp_path: Path):
    src = _write_gapped_tones(tmp_path / "pause.wav", gap=0.55)
    dst = tmp_path / "pause_kept.wav"
    info = trim_tts_wav(src, dst, original_pause_s=[0.55])
    audio, sr = load_wav(dst)
    assert info["kept_intentional_pauses"] >= 1
    assert duration_seconds(audio, sr) > 1.00


def test_runaway_detection_matches_k2_failures():
    assert is_runaway_clip(8.08, "Thank you so much for today.", 1.38)
    assert is_runaway_clip(3.32, "Ji-yeon.", 0.70)
    assert not is_runaway_clip(1.20, "Thank you so much for today.", 1.38)
    assert not is_runaway_clip(0.85, "Ji-yeon.", 0.70)
    assert is_runaway_clip(0.056, "No ma'am.", 0.14)
    expected = expected_spoken_duration("Thank you so much for today.")
    assert 1.8 <= expected <= 2.8


def test_retry_params_are_tighter_and_best_take_wins():
    first = tighter_tts_params(exaggeration=0.55, cfg_weight=0.45, attempt=1)
    second = tighter_tts_params(exaggeration=0.55, cfg_weight=0.45, attempt=2)
    assert first["cfg_weight"] > 0.45
    assert first["exaggeration"] < 0.55
    assert second["cfg_weight"] >= first["cfg_weight"]
    assert second["temperature"] <= first["temperature"]
    takes = [
        score_take(path="long.wav", duration=8.08, text="Thank you so much for today.", window=1.38, attempt=0),
        score_take(path="ok.wav", duration=1.42, text="Thank you so much for today.", window=1.38, attempt=1),
        score_take(path="still_long.wav", duration=4.90, text="Thank you so much for today.", window=1.38, attempt=2),
    ]
    chosen = pick_best_take(takes)
    assert chosen.path == "ok.wav"
    assert chosen.runaway is False


class _RunawayThenCleanTTS(TTSBackend):
    name = "guard-stub"

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate
        self.calls: list[dict] = []

    def synthesize(self, text, output_wav, **kwargs):
        self.calls.append({"text": text, **kwargs})
        # First retry still long, second retry clean.
        duration = 1.35 if len(self.calls) >= 2 else 4.80
        n = int(duration * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        audio = 0.25 * np.sin(2 * np.pi * 240 * t).astype(np.float32)
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_wav), audio, self.sample_rate)
        return Path(output_wav)


def test_guard_retries_runaway_clip_and_selects_clean_take(tmp_path: Path):
    raw = tmp_path / "seg_0001.wav"
    _write_padded_tone(raw, lead=0.05, tone=8.00, tail=0.05)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    item = {
        "seg": DialogueSegment("seg_0001", 1.0, 2.38, "고마워", translated="Thank you so much for today."),
        "text": "Thank you so much for today.",
        "raw_path": raw,
        "mapped": {"exaggeration": 0.55, "cfg_weight": 0.45, "emotion": "happy", "emotion_intensity": 0.5},
        "speaker_ref": None,
        "emotion_ref": None,
    }
    tts = _RunawayThenCleanTTS()
    faults: list[dict] = []
    _trim_prepared_takes([item], settings, set())
    _guard_runaway_takes(
        [item],
        settings,
        set(),
        {"seg_0001": 1.38},
        tts,
        workers=1,
        faults=faults,
    )
    audio, sr = load_wav(raw)
    chosen = duration_seconds(audio, sr)
    assert item["tts_guard"]["retries"] >= 1
    assert chosen < 2.2
    assert item["tts_guard"]["runaway"] is False
    assert tts.calls
    assert tts.calls[0]["cfg_weight"] > 0.45
    assert tts.calls[0]["exaggeration"] < 0.55
