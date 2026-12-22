"""LatentSync high-detail lip-sync wrapper."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from autodub.lipsync.base import LipSyncBackend

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "LatentSync weights or code are missing. Download checkpoints into "
    "$AUTODUB_MODELS_DIR/latentsync and install the LatentSync repo, or use --lipsync musetalk / none."
)


class LatentSyncBackend(LipSyncBackend):
    name = "latentsync"

    def __init__(self, model_dir: Path, repo_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.repo_dir = Path(repo_dir or os.environ.get("LATENTSYNC_ROOT", "/opt/latentsync"))

    def _ready(self) -> bool:
        return self.model_dir.exists() and any(self.model_dir.iterdir())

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
        if not self._ready():
            raise RuntimeError(INSTALL_HINT)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "latentsync.inference",
            "--video_path",
            str(video_path),
            "--audio_path",
            str(audio_path),
            "--video_out_path",
            str(output_path),
            "--fps",
            f"{fps:.6f}",
        ]
        if half:
            cmd.append("--half")
        env = os.environ.copy()
        env["LATENTSYNC_MODEL_DIR"] = str(self.model_dir)
        logger.info("LatentSync window %.3f-%.3f fps=%.4f", start, end, fps)
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if result.returncode != 0 or not output_path.exists():
            raise RuntimeError(f"LatentSync failed: {result.stderr.strip() or INSTALL_HINT}")
        return output_path
