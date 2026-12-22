"""MuseTalk wrapper: FP16, batched inference, clean vocal drive."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from autodub.lipsync.base import LipSyncBackend

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "MuseTalk weights or code are missing. On a GPU pod run "
    "`bash scripts/install_musetalk.sh` and `DOWNLOAD_MUSETALK=1 bash scripts/download_models.sh` "
    "so checkpoints land in $AUTODUB_MODELS_DIR/musetalk (RunPod: /workspace/models/musetalk). "
    "Use --lipsync none for CPU/stub runs."
)


class MuseTalkBackend(LipSyncBackend):
    name = "musetalk"

    def __init__(self, model_dir: Path, repo_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.repo_dir = Path(repo_dir or os.environ.get("MUSETALK_ROOT", "/opt/musetalk"))

    def _ready(self) -> bool:
        markers = [
            self.model_dir / "musetalk" / "pytorch_model.bin",
            self.model_dir / "musetalkV15" / "unet.pth",
            self.model_dir / "pytorch_model.bin",
        ]
        return any(p.exists() for p in markers) or (self.model_dir.exists() and any(self.model_dir.iterdir()))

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
        infer = self.repo_dir / "scripts" / "inference.py"
        cmd = [
            sys.executable,
            str(infer) if infer.exists() else "-m",
        ]
        if not infer.exists():
            cmd.append("musetalk.inference")
        cmd.extend(
            [
                "--video_path",
                str(video_path),
                "--audio_path",
                str(audio_path),
                "--result_dir",
                str(output_path.parent),
                "--fps",
                f"{fps:.6f}",
                "--batch_size",
                str(int(batch_size)),
            ]
        )
        if half:
            cmd.append("--half")
        if face_box:
            x, y, w, h = face_box
            cmd.extend(["--bbox", f"{x},{y},{w},{h}"])
        env = os.environ.copy()
        env["MUSETALK_MODEL_DIR"] = str(self.model_dir)
        logger.info("MuseTalk window %.3f-%.3f fps=%.4f half=%s batch=%s", start, end, fps, half, batch_size)
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(self.repo_dir if self.repo_dir.exists() else Path.cwd()))
        if result.returncode != 0:
            raise RuntimeError(f"MuseTalk failed: {result.stderr.strip() or result.stdout.strip() or INSTALL_HINT}")
        produced = _find_output(output_path.parent, output_path)
        if produced and produced != output_path:
            produced.replace(output_path)
        if not output_path.exists():
            raise RuntimeError("MuseTalk finished without writing an output video. " + INSTALL_HINT)
        return output_path


def _find_output(directory: Path, expected: Path) -> Path | None:
    if expected.exists():
        return expected
    videos = sorted(directory.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return videos[0] if videos else None
