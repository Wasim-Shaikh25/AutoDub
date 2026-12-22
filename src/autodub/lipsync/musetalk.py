"""MuseTalk wrapper: FP16, batched inference, clean vocal drive.

Calls the upstream TMElyralab/MuseTalk CLI exactly as inference.sh does:

    cd <MuseTalk repo>
    python -m scripts.inference --inference_config <yaml> --result_dir <dir> \
        --unet_model_path models/musetalkV15/unet.pth --unet_config models/musetalkV15/musetalk.json \
        --version v15 [--use_float16] --batch_size N

The video/audio inputs are NOT CLI flags: they are listed in a YAML config:

    task_0:
      video_path: "/abs/clip.mp4"
      audio_path: "/abs/clip.wav"
      result_name: "out.mp4"      # optional

The result is written to <result_dir>/<version>/<result_name or video_audio>.mp4.
Upstream catches per-task errors and still exits 0, so success is decided by the
output file existing, not by the return code.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from autodub.lipsync.base import LipSyncBackend

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "MuseTalk weights or code are missing. On a GPU pod run "
    "scripts/install_musetalk.sh and DOWNLOAD_MUSETALK=1 scripts/download_models.sh "
    "so checkpoints land in $AUTODUB_MODELS_DIR/musetalk (RunPod: /workspace/models/musetalk). "
    "Use --lipsync none for CPU/stub runs."
)

REPO_CANDIDATES = ("/opt/musetalk", "/workspace/MuseTalk")
PYTHON_CANDIDATES = ("/opt/musetalk-venv/bin/python", "/workspace/venvs/musetalk/bin/python")


def resolve_musetalk_dir(explicit: Path | str | None = None) -> Path:
    """Explicit arg > $MUSETALK_DIR > $MUSETALK_ROOT (legacy) > /opt/musetalk > /workspace/MuseTalk."""
    if explicit:
        return Path(explicit)
    for var in ("MUSETALK_DIR", "MUSETALK_ROOT"):
        val = os.environ.get(var)
        if val:
            return Path(val)
    for cand in REPO_CANDIDATES:
        if (Path(cand) / "scripts" / "inference.py").exists():
            return Path(cand)
    return Path(REPO_CANDIDATES[0])


def resolve_musetalk_python() -> str:
    """$MUSETALK_PYTHON > /opt/musetalk-venv/bin/python > /workspace/venvs/musetalk/bin/python > sys.executable."""
    val = os.environ.get("MUSETALK_PYTHON")
    if val:
        return val
    for cand in PYTHON_CANDIDATES:
        if os.access(cand, os.X_OK):
            return cand
    return sys.executable


def _pick_version(model_dir: Path, repo_dir: Path) -> str:
    forced = os.environ.get("MUSETALK_VERSION", "").lower()
    if forced in ("v1", "v15"):
        return forced
    roots = [model_dir, repo_dir / "models"]
    if any((r / "musetalkV15" / "unet.pth").exists() for r in roots):
        return "v15"
    if any((r / "musetalk" / "pytorch_model.bin").exists() for r in roots):
        return "v1"
    return "v15"


def _link_models(repo_dir: Path, model_dir: Path) -> None:
    """MuseTalk resolves ./models/... relative to its repo root; point it at the weights dir."""
    target = repo_dir / "models"
    try:
        if not model_dir.exists() or not any(model_dir.iterdir()):
            return
        if target.is_symlink():
            if Path(os.path.realpath(target)) == model_dir.resolve():
                return
            target.unlink()
        elif target.exists():
            if any(target.iterdir()):
                return  # real weights directory shipped with the repo
            target.rmdir()
        target.symlink_to(model_dir.resolve(), target_is_directory=True)
    except OSError as exc:  # read-only repo dir etc.
        logger.warning("Could not link %s -> %s: %s", target, model_dir, exc)


class MuseTalkBackend(LipSyncBackend):
    name = "musetalk"

    def __init__(self, model_dir: Path, repo_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.repo_dir = resolve_musetalk_dir(repo_dir)

    def _ready(self) -> bool:
        markers = [
            self.model_dir / "musetalk" / "pytorch_model.bin",
            self.model_dir / "musetalkV15" / "unet.pth",
            self.model_dir / "pytorch_model.bin",
        ]
        return any(p.exists() for p in markers) or (self.model_dir.exists() and any(self.model_dir.iterdir()))

    def build_command(
        self,
        config_path: Path,
        result_dir: Path,
        *,
        version: str = "v15",
        half: bool = True,
        batch_size: int = 16,
        python: str | None = None,
    ) -> list[str]:
        if version == "v15":
            unet_model, unet_cfg = "models/musetalkV15/unet.pth", "models/musetalkV15/musetalk.json"
        else:
            unet_model, unet_cfg = "models/musetalk/pytorch_model.bin", "models/musetalk/musetalk.json"
        cmd = [
            python or resolve_musetalk_python(),
            "-m",
            "scripts.inference",
            "--inference_config",
            str(config_path),
            "--result_dir",
            str(result_dir),
            "--unet_model_path",
            unet_model,
            "--unet_config",
            unet_cfg,
            "--version",
            version,
            "--batch_size",
            str(int(batch_size)),
            "--ffmpeg_path",
            os.environ.get("MUSETALK_FFMPEG_PATH", "/usr/bin"),
        ]
        if half:
            cmd.append("--use_float16")
        return cmd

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
        repo_dir = self.repo_dir
        if not (repo_dir / "scripts" / "inference.py").exists():
            raise RuntimeError("MuseTalk repo not found at " + str(repo_dir) + " (set MUSETALK_DIR). " + INSTALL_HINT)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _link_models(repo_dir, self.model_dir)
        version = _pick_version(self.model_dir, repo_dir)

        work = Path(tempfile.mkdtemp(prefix=output_path.stem + "_mt_", dir=str(output_path.parent)))
        result_dir = work / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        # Upstream shells out to ffmpeg with unquoted paths; use safe names without spaces.
        safe_video = work / ("in_video" + (Path(video_path).suffix or ".mp4"))
        safe_audio = work / ("in_audio" + (Path(audio_path).suffix or ".wav"))
        _place(Path(video_path), safe_video)
        _place(Path(audio_path), safe_audio)
        result_name = "autodub_out.mp4"
        config_path = work / "inference.yaml"
        config_path.write_text(
            "task_0:\n"
            + "  video_path: " + json.dumps(str(safe_video.resolve())) + "\n"
            + "  audio_path: " + json.dumps(str(safe_audio.resolve())) + "\n"
            + "  result_name: " + json.dumps(result_name) + "\n",
            encoding="utf-8",
        )
        cmd = self.build_command(config_path, result_dir, version=version, half=half, batch_size=batch_size)
        env = os.environ.copy()
        env["MUSETALK_MODEL_DIR"] = str(self.model_dir)
        env["PYTHONPATH"] = str(repo_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        logger.info(
            "MuseTalk window %.3f-%.3f fps=%.4f half=%s batch=%s version=%s python=%s cwd=%s",
            start, end, fps, half, batch_size, version, cmd[0], repo_dir,
        )
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(repo_dir))
            produced = _find_output(result_dir, version, result_name)
            if produced is None:
                tail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[-3000:]
                raise RuntimeError(
                    "MuseTalk produced no output video (exit " + str(result.returncode) + "). " + (tail or INSTALL_HINT)
                )
            if output_path.exists():
                output_path.unlink()
            shutil.move(str(produced), str(output_path))
        finally:
            if os.environ.get("MUSETALK_KEEP_WORK", "") != "1":
                shutil.rmtree(work, ignore_errors=True)
        return output_path


def _place(src: Path, dst: Path) -> None:
    src = src.resolve()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _find_output(result_dir: Path, version: str, result_name: str) -> Path | None:
    expected = result_dir / version / result_name
    if expected.exists() and expected.stat().st_size > 0:
        return expected
    videos = [
        p
        for p in result_dir.rglob("*.mp4")
        if not p.name.endswith("_concat.mp4") and not p.name.startswith("temp_") and p.stat().st_size > 0
    ]
    videos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return videos[0] if videos else None
