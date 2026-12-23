"""Edge-TTS CPU fallback."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from autodub.audio.ffmpeg import convert_to_wav
from autodub.languages import edge_voice_for
from autodub.tts.base import TTSBackend

logger = logging.getLogger(__name__)


class EdgeTTSBackend(TTSBackend):
    name = "edge"

    def __init__(self, voice: str | None = None, sample_rate: int = 44100) -> None:
        self.voice = voice
        self.sample_rate = sample_rate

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
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError("edge-tts is not installed") from exc

        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        mp3_path = output_wav.with_suffix(".mp3")
        voice = edge_voice_for(language, self.voice)

        async def _run() -> None:
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(str(mp3_path))

        from autodub.retry import retry_call

        retry_call(lambda: asyncio.run(_run()), attempts=3, backoff_s=0.4, label="edge-tts")
        convert_to_wav(mp3_path, output_wav, sample_rate=self.sample_rate, channels=1)
        mp3_path.unlink(missing_ok=True)
        return output_wav
