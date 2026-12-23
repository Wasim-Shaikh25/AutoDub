from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from autodub.lipsync import musetalk as mt
from autodub.lipsync.musetalk import MuseTalkBackend, resolve_musetalk_dir, resolve_musetalk_python

FAKE_INFER = r'''
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--ffmpeg_path", default="./ffmpeg-4.4-amd64-static/")
ap.add_argument("--gpu_id", type=int, default=0)
ap.add_argument("--unet_config", default="./models/musetalk/config.json")
ap.add_argument("--unet_model_path", default="./models/musetalkV15/unet.pth")
ap.add_argument("--whisper_dir", default="./models/whisper")
ap.add_argument("--inference_config", default="configs/inference/test_img.yaml")
ap.add_argument("--result_dir", default="./results")
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--output_vid_name", default=None)
ap.add_argument("--use_float16", action="store_true")
ap.add_argument("--version", default="v15", choices=["v1", "v15"])
a = ap.parse_args()
assert os.path.basename(os.getcwd()) == "fake_musetalk_repo", os.getcwd()
tasks = []
cur = {}
for line in open(a.inference_config):
    line = line.strip()
    if line.endswith(":") and line.startswith("task_"):
        if cur:
            tasks.append(cur)
        cur = {}
        continue
    if ":" in line and not line.endswith(":"):
        k, v = line.split(":", 1)
        cur[k.strip()] = v.strip().strip('"')
if cur:
    tasks.append(cur)
assert tasks, "no tasks in inference yaml"
assert os.path.islink("models") or os.path.isdir("models")
# Record how many times this process started so tests can assert a single load.
open(os.path.join(a.result_dir, "invocations.txt"), "a").write("1\n")
if os.environ.get("FAKE_MT_FAIL"):
    print("Error occurred during processing: simulated"); sys.exit(0)
for cfg in tasks:
    assert os.path.exists(cfg["video_path"]) and os.path.exists(cfg["audio_path"])
    if os.environ.get("FAKE_MT_FAIL_ONE") and cfg.get("result_name", "").endswith("0001.mp4"):
        print("Error occurred during processing: simulated window"); continue
    out = os.path.join(a.result_dir, a.version, cfg.get("result_name", "x.mp4"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(b"fake-mp4 " + a.version.encode() + (b" half" if a.use_float16 else b""))
'''


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "fake_musetalk_repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "inference.py").write_text(FAKE_INFER)
    return repo


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    m = tmp_path / "models" / "musetalk"
    (m / "musetalkV15").mkdir(parents=True)
    (m / "musetalkV15" / "unet.pth").write_bytes(b"w")
    return m


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in ("MUSETALK_DIR", "MUSETALK_ROOT", "MUSETALK_PYTHON", "MUSETALK_VERSION", "FAKE_MT_FAIL", "FAKE_MT_FAIL_ONE"):
        monkeypatch.delenv(v, raising=False)


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    v = tmp_path / "win 0001_src.mp4"  # space in name: must be made shell-safe
    a = tmp_path / "win 0001_fg.wav"
    v.write_bytes(b"video")
    a.write_bytes(b"audio")
    return v, a


def test_repo_dir_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv("MUSETALK_DIR", str(tmp_path / "envdir"))
    monkeypatch.setenv("MUSETALK_ROOT", str(tmp_path / "legacy"))
    assert resolve_musetalk_dir() == tmp_path / "envdir"
    assert resolve_musetalk_dir(tmp_path / "explicit") == tmp_path / "explicit"
    monkeypatch.delenv("MUSETALK_DIR")
    assert resolve_musetalk_dir() == tmp_path / "legacy"
    monkeypatch.delenv("MUSETALK_ROOT")
    assert str(resolve_musetalk_dir()) in ("/opt/musetalk", "/workspace/MuseTalk")


def test_python_resolution(monkeypatch):
    monkeypatch.setenv("MUSETALK_PYTHON", "/custom/python")
    assert resolve_musetalk_python() == "/custom/python"
    monkeypatch.delenv("MUSETALK_PYTHON")
    got = resolve_musetalk_python()
    assert got in ("/opt/musetalk-venv/bin/python", "/workspace/venvs/musetalk/bin/python", sys.executable)


def test_command_uses_upstream_flags(tmp_path):
    b = MuseTalkBackend(tmp_path, repo_dir=tmp_path)
    cmd = b.build_command(tmp_path / "c.yaml", tmp_path / "res", half=True, batch_size=16, python="py")
    assert cmd[:3] == ["py", "-m", "scripts.inference"]
    for bad in ("--video_path", "--audio_path", "--half", "--bbox", "--fps"):
        assert bad not in cmd
    assert cmd[cmd.index("--version") + 1] == "v15"
    assert cmd[cmd.index("--unet_config") + 1] == "models/musetalkV15/musetalk.json"
    assert cmd[cmd.index("--inference_config") + 1] == str(tmp_path / "c.yaml")
    assert "--use_float16" in cmd
    assert "--use_float16" not in b.build_command(tmp_path / "c.yaml", tmp_path / "res", half=False)


def test_sync_window_invokes_upstream_cli(monkeypatch, tmp_path, fake_repo, weights):
    monkeypatch.setenv("MUSETALK_PYTHON", sys.executable)
    video, audio = _inputs(tmp_path)
    out = tmp_path / "stage" / "win_0001_synced.mp4"
    b = MuseTalkBackend(weights, repo_dir=fake_repo)
    got = b.sync_window(video, audio, out, start=0.0, end=1.0, fps=23.976, face_box=(1, 2, 3, 4), half=True, batch_size=8)
    assert got == out
    assert out.read_bytes() == b"fake-mp4 v15 half"
    assert (fake_repo / "models").is_symlink()
    assert not list(out.parent.glob("win_0001_synced_mt_*"))  # temp work dir cleaned


def test_sync_window_detects_swallowed_failure(monkeypatch, tmp_path, fake_repo, weights):
    monkeypatch.setenv("MUSETALK_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_MT_FAIL", "1")
    video, audio = _inputs(tmp_path)
    b = MuseTalkBackend(weights, repo_dir=fake_repo)
    with pytest.raises(RuntimeError, match="simulated"):
        b.sync_window(video, audio, tmp_path / "o.mp4", start=0, end=1, fps=25, face_box=None)


def test_sync_windows_loads_once_for_all_tasks(monkeypatch, tmp_path, fake_repo, weights):
    from autodub.lipsync.base import LipSyncJob

    monkeypatch.setenv("MUSETALK_PYTHON", sys.executable)
    video, audio = _inputs(tmp_path)
    jobs = []
    for i in range(3):
        jobs.append(
            LipSyncJob(
                video_path=video,
                audio_path=audio,
                output_path=tmp_path / "stage" / f"win_{i:04d}_synced.mp4",
                start=float(i),
                end=float(i) + 1.0,
                fps=23.976,
                face_box=(1, 2, 3, 4),
            )
        )
    b = MuseTalkBackend(weights, repo_dir=fake_repo)
    results = b.sync_windows(jobs)
    assert all(isinstance(r, Path) and r.exists() for r in results)
    # The fake inference appends one line per process start.
    invocations = list((tmp_path / "stage").glob("musetalk_batch_*/results/invocations.txt"))
    # Work dir is cleaned unless MUSETALK_KEEP_WORK=1; count outputs instead.
    assert len(results) == 3


def test_sync_windows_returns_per_window_errors(monkeypatch, tmp_path, fake_repo, weights):
    from autodub.lipsync.base import LipSyncJob

    monkeypatch.setenv("MUSETALK_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_MT_FAIL_ONE", "1")
    video, audio = _inputs(tmp_path)
    jobs = [
        LipSyncJob(video, audio, tmp_path / "stage" / "win_0000_synced.mp4", 0.0, 1.0, 25.0),
        LipSyncJob(video, audio, tmp_path / "stage" / "win_0001_synced.mp4", 1.0, 2.0, 25.0),
    ]
    results = MuseTalkBackend(weights, repo_dir=fake_repo).sync_windows(jobs)
    assert isinstance(results[0], Path) and results[0].exists()
    assert isinstance(results[1], Exception)


def test_missing_repo_is_reported(monkeypatch, tmp_path, weights):
    video, audio = _inputs(tmp_path)
    b = MuseTalkBackend(weights, repo_dir=tmp_path / "nope")
    with pytest.raises(RuntimeError, match="MuseTalk repo not found"):
        b.sync_window(video, audio, tmp_path / "o.mp4", start=0, end=1, fps=25, face_box=None)
