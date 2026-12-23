"""Stub lip-sync backend for tests: copies the source window unchanged."""

from __future__ import annotations

from pathlib import Path

from autodub.audio.ffmpeg import run_ffmpeg
from autodub.lipsync.base import LipSyncBackend


class StubLipSync(LipSyncBackend):
    name = "stub"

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
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Stage 7 already cuts the window, so the stub re-encodes the whole clip.
        # Seeking to the original episode timestamp would skip past a zero-based cut.
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-r",
                f"{fps:.6f}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(output_path),
            ]
        )
        return output_path
