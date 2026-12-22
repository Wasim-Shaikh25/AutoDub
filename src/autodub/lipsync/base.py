"""Lip-sync backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class LipSyncBackend(ABC):
    name: str = "base"

    @abstractmethod
    def sync_window(
        self,
        video_path: Path,
        audio_path: Path,
        output_path: Path,
        *,
        start: float,
        end: float,
        fps: float,
        face_box: tuple[int, int, int, int] | None,
        half: bool = True,
        batch_size: int = 16,
    ) -> Path:
        raise NotImplementedError

    def unload(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name}
