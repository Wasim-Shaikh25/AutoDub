from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class TTSBackend(ABC):
    name: str = "base"

    @abstractmethod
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
        raise NotImplementedError

    def unload(self) -> None:
        return None
