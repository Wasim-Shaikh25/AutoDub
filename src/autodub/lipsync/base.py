"""Lip-sync backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LipSyncJob:
    video_path: Path
    audio_path: Path
    output_path: Path
    start: float
    end: float
    fps: float
    face_box: tuple[int, int, int, int] | None = None
    half: bool = True
    batch_size: int = 16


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

    def sync_windows(self, jobs: list[LipSyncJob]) -> list[Path | Exception]:
        """Process many windows. Default: sequential per-window calls."""
        results: list[Path | Exception] = []
        for job in jobs:
            try:
                results.append(
                    self.sync_window(
                        job.video_path,
                        job.audio_path,
                        job.output_path,
                        start=job.start,
                        end=job.end,
                        fps=job.fps,
                        face_box=job.face_box,
                        half=job.half,
                        batch_size=job.batch_size,
                    )
                )
            except Exception as exc:  # noqa: BLE001 — per-window fallback is required
                results.append(exc)
        return results

    def unload(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name}
