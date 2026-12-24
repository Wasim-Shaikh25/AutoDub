from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_installs_deps_before_copying_source():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copy_pyproject = text.index("COPY pyproject.toml")
    copy_src = text.index("COPY src ./src")
    pin_torch = text.index("torch==2.6.0")
    assert copy_pyproject < pin_torch < copy_src
    assert "chatterbox-tts==0.1.7" in text
    assert "torchaudio==2.6.0" in text
    assert "torchvision==0.21.0" in text
    assert "numpy>=1.26,<2.0" in text
    assert "diffusers==0.29.0" in text
    assert "whisperx==3.3.1" in text
    assert "--no-deps" in text
    assert "import chatterbox" in text
    assert "import whisperx" in text
    assert "whisperx optional install skipped" not in text
    assert "|| true" not in text
    assert "download.pytorch.org/whl/cu124" in text
    assert "ctranslate2>=4.5.0,<5" in text
    assert "ctranslate2==4.4.0" not in text
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1" in text
    assert "nvidia/cudnn/lib" in text
    assert "nvidia/cublas/lib" in text
    assert "libcudnn_ops.so.9" in text
    assert "libcublas.so.12" in text
    assert "nvidia-cudnn-cu12==9.1.0.70" in text
    assert "nvidia-cudnn-cu13" in text
    assert "libcudnn.so.9.1" in text
    assert "libcudnn.so.9.2" in text
    assert "-cu13" in text
    assert "ffmpeg" in text
    assert text.count("FROM ") == 1
    assert "CMD [\"/start.sh\"]" in text


def test_pyproject_pins_compatible_gpu_stack():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "torch==2.6.0" in text
    assert "torchaudio==2.6.0" in text
    assert "torchvision==0.21.0" in text
    assert "numpy>=1.26,<2.0" in text
    assert "chatterbox-tts==0.1.7" in text
    assert "diffusers==0.29.0" in text
    assert "transformers==5.2.0" in text
    assert "whisperx==3.3.1" in text
    assert "ctranslate2>=4.5.0,<5" in text
    assert "ctranslate2==4.4.0" not in text


def test_ci_runs_pytest_before_publish_and_on_pull_request():
    text = (ROOT / ".github/workflows/docker-publish.yml").read_text(encoding="utf-8")
    assert "pull_request:" in text
    assert "pytest" in text
    assert "tests/test_asr_cuda_runtime.py" in text
    assert "needs: test" in text
    test_pos = text.index("pytest")
    push_pos = text.index("Build and push")
    assert test_pos < push_pos


def test_runpod_defaults_lipsync_off_and_requires_successful_cache():
    start = (ROOT / "scripts/runpod_start.sh").read_text(encoding="utf-8")
    docs = (ROOT / "RUNPOD.md").read_text(encoding="utf-8")
    assert "set -euo pipefail" in start
    assert 'AUTODUB_LIPSYNC="${AUTODUB_LIPSYNC:-none}"' in start
    assert "musetalk" not in start.split("AUTODUB_LIPSYNC", 1)[1].splitlines()[0]
    assert "touch \"$MODELS/.autodub_cache_ready\"" in start
    assert "|| echo \"Model cache step reported a warning\"" not in start
    assert "AUTODUB_LIPSYNC=none" in docs
    assert "Lip-sync stays **off by default**" in docs
