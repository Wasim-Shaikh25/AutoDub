"""Tone-based TTS used by tests: duration tracks word count."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import save_wav
from autodub.tts.base import TTSBackend


class StubTTS(TTSBackend):
    name = "stub"

    def __init__(self, sample_rate: int = 44100, seconds_per_word: float = 0.38) -> None:
        self.sample_rate = sample_rate
        self.seconds_per_word = seconds_per_word

    def synthesize(
        self,
        text: str,
        output_wav: Path,
        *,
        language: str,
        speaker_ref: Path | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float | None = None,
        emotion: str = "neutral",
        emotion_intensity: float = 0.4,
        emotion_ref: Path | None = None,
        target_duration: float | None = None,
        temperature: float | None = None,
    ) -> Path:
        words = max(1, len([w for w in text.split() if w]))
        duration = max(0.25, words * self.seconds_per_word)
        n = int(duration * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        freq = 220.0 + (hash(text) % 80)
        audio = 0.2 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        fade = min(int(0.02 * self.sample_rate), n // 4 or 1)
        audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        save_wav(output_wav, audio, self.sample_rate)
        return Path(output_wav)
