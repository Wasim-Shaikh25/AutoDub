# Pre-baked AutoDub GPU image for RunPod (published to ghcr.io/wasim-shaikh25/autodub:latest).
# Base = official RunPod PyTorch image (CUDA 12.4 / py3.11, SSH via /start.sh).
# Main env pins torch 2.6.0 + chatterbox-tts 0.1.7; MuseTalk lives in an isolated Python 3.10 venv.
# Model weights are NOT baked in; they download into /workspace/models on the pod.
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ARG INSTALL_INDEXTTS=false
ARG INSTALL_MUSETALK=true

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    AUTODUB_DATA_DIR=/workspace/data \
    AUTODUB_MODELS_DIR=/workspace/models \
    AUTODUB_MEDIA_ROOT=/workspace/data \
    AUTODUB_MUSETALK_DIR=/workspace/models/musetalk \
    AUTODUB_LATENTSYNC_DIR=/workspace/models/latentsync \
    AUTODUB_INDEXTTS_MODEL_DIR=/workspace/models/indextts2 \
    AUTODUB_LIPSYNC=none \
    AUTODUB_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
    MUSETALK_ROOT=/opt/musetalk \
    MUSETALK_DIR=/opt/musetalk \
    MUSETALK_PYTHON=/opt/musetalk-venv/bin/python \
    HF_HOME=/workspace/models/hf \
    TORCH_HOME=/workspace/models/torch \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    PORT=7860

# torch 2.6+cu124 ships pip NVIDIA wheels under dist-packages. CTranslate2 4.5+
# needs those cuDNN 9 / cuBLAS 12 .so files on the loader path.
ENV LD_LIBRARY_PATH="/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/dist-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/dist-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg rubberband-cli git wget curl libsndfile1 libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
# Stub package so dependency layers cache independently of application source.
RUN mkdir -p src/autodub \
    && printf '%s\n' '"""AutoDub package stub for Docker dependency install."""' > src/autodub/__init__.py

# ---- pinned main GPU stack (installed BEFORE COPY src/) ----------------------
RUN python -m pip install --upgrade pip "setuptools<81" wheel \
    && python -m pip install \
        torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && python -m pip install "numpy>=1.26,<2.0" \
    && python -m pip install \
        "av<17" \
        "transformers==5.2.0" \
        "diffusers==0.29.0" \
        "chatterbox-tts==0.1.7" \
        "faster-whisper==1.1.0" \
        "ctranslate2>=4.5.0,<5" \
        "demucs>=4.0" \
        "sentencepiece>=0.2" \
        "accelerate>=0.30" \
        "bitsandbytes>=0.43" \
        "opencv-python-headless>=4.8" \
        "safetensors==0.5.3" \
        "librosa==0.11.0" \
    && python -m pip install ".[gpu]" \
    && python -m pip install "bitsandbytes>=0.43" "accelerate>=0.30" \
    && python -m pip install "av<17" pyrubberband pyloudnorm gradio gdown huggingface_hub soundfile \
    && python -m pip install "whisperx==3.3.1" --no-deps \
    && python -m pip install "faster-whisper==1.1.0" "ctranslate2>=4.5.0,<5" "nltk>=3.8" "pandas>=2.0" "matplotlib>=3.7" "pyannote.audio==3.3.2" \
    && python -m pip install "av<17" "numpy>=1.26,<2.0" \
    && python -m pip install \
        torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && (python -c "import pkg_resources" || python -m pip install "setuptools<81")

# Each Python heredoc is its own RUN. Docker ends a RUN at the heredoc
# terminator, so a following `&&` is parsed as a new instruction.
# torch 2.6.0+cu124 needs CUDA 12 cuDNN 9.1. Later wheels (ctranslate2 /
# transformers) can install nvidia-*-cu13, which overwrite nvidia/cudnn/lib
# with a CUDA 13 build (9.28) and crash Demucs with CUDNN_STATUS_NOT_INITIALIZED.
RUN python - <<'PY'
import importlib.metadata as metadata
import subprocess
import sys

installed = []
for dist in metadata.distributions():
    name = (dist.metadata.get("Name") or "").strip()
    if name:
        installed.append(name)
drop = [name for name in installed if name.lower().endswith("-cu13") or name.lower().endswith("_cu13")]
if drop:
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", *drop])
subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "--no-cache-dir",
        "nvidia-cudnn-cu12==9.1.0.70",
        "nvidia-cublas-cu12",
        "nvidia-cuda-runtime-cu12",
    ]
)
print("PINNED CUDA12", "removed", drop or "none")
PY

RUN python - <<'PY'
import sysconfig
from pathlib import Path

purelib = Path(sysconfig.get_paths()["purelib"])
cudnn = purelib / "nvidia" / "cudnn" / "lib"
cublas = purelib / "nvidia" / "cublas" / "lib"
cudart = purelib / "nvidia" / "cuda_runtime" / "lib"
assert cudnn.is_dir(), f"missing {cudnn}"
assert cublas.is_dir(), f"missing {cublas}"
assert any(cudnn.glob("libcudnn_ops.so.9*")), f"cuDNN 9 ops library missing in {cudnn}"
assert any(cublas.glob("libcublas.so.12*")), f"cuBLAS 12 missing in {cublas}"
cudnn_bins = sorted(path.name for path in cudnn.glob("libcudnn.so.9*"))
assert any(name.startswith("libcudnn.so.9.1") or name == "libcudnn.so.9" for name in cudnn_bins) or any(
    cudnn.glob("libcudnn.so.9.1*")
), f"CUDA 12 cuDNN 9.1 missing in {cudnn}: {cudnn_bins}"
assert not any(cudnn.glob("libcudnn.so.9.2*")), f"CUDA 13 cuDNN shadowed CUDA 12 libs in {cudnn}: {cudnn_bins}"
conf = Path("/etc/ld.so.conf.d/autodub-nvidia.conf")
lines = [str(path) for path in (cudnn, cublas, cudart) if path.is_dir()]
conf.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("NVIDIA LIBS", purelib, *lines, "cudnn", cudnn_bins)
PY

RUN ldconfig

COPY src ./src
COPY scripts ./scripts
RUN python -m pip install . --no-deps \
    && chmod +x /app/scripts/*.sh

RUN python3 - <<'PY'
import os
from pathlib import Path

import ctranslate2
import faster_whisper
import numpy
import torch
import transformers
import chatterbox
import whisperx
from chatterbox.tts_turbo import ChatterboxTurboTTS

assert torch.__version__.startswith("2.6."), torch.__version__
assert numpy.__version__.startswith("1."), numpy.__version__
assert transformers.__version__.startswith("5.2."), transformers.__version__
ct2 = tuple(int(part) for part in ctranslate2.__version__.split(".")[:2])
assert ct2 >= (4, 5), ctranslate2.__version__
assert os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") in {"1", "true", "yes", "y"}
cudnn = Path("/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib")
cublas = Path("/usr/local/lib/python3.11/dist-packages/nvidia/cublas/lib")
assert any(cudnn.glob("libcudnn_ops.so.9*")), cudnn
assert any(cublas.glob("libcublas.so.12*")), cublas
assert any(cudnn.glob("libcudnn.so.9.1*")) or any(cudnn.glob("libcudnn.so.9")), cudnn
assert not any(cudnn.glob("libcudnn.so.9.2*")), f"CUDA 13 cuDNN must not shadow CUDA 12: {list(cudnn.glob('libcudnn.so.9*'))}"
assert "nvidia/cudnn/lib" in os.environ.get("LD_LIBRARY_PATH", "")
import importlib.metadata as metadata
dist_names = {(dist.metadata.get("Name") or "").lower() for dist in metadata.distributions()}
assert "nvidia-cudnn-cu12" in dist_names, dist_names
assert "nvidia-cudnn-cu13" not in dist_names, dist_names
assert ChatterboxTurboTTS is not None
assert faster_whisper is not None
print(
    "MAIN OK",
    torch.__version__,
    numpy.__version__,
    transformers.__version__,
    "ctranslate2",
    ctranslate2.__version__,
    "chatterbox",
    "whisperx",
    "turbo",
)
PY

# ---- MuseTalk (isolated py3.10 venv, prebuilt OpenMMLab wheels) --------------
RUN if [ "$INSTALL_MUSETALK" = "true" ]; then \
        python -m pip install uv \
        && uv venv --python 3.10 /opt/musetalk-venv \
        && uv pip install --python /opt/musetalk-venv/bin/python pip "setuptools<81" wheel \
        && uv pip install --python /opt/musetalk-venv/bin/python \
            torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118; \
    else \
        echo "Skipping MuseTalk install"; \
    fi

RUN if [ "$INSTALL_MUSETALK" = "true" ]; then \
        git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git /opt/musetalk \
        && grep -v -E "^(tensorflow|tensorboard|gradio)" /opt/musetalk/requirements.txt > /tmp/mt_req.txt \
        && uv pip install --python /opt/musetalk-venv/bin/python -r /tmp/mt_req.txt "numpy==1.23.5" gdown "huggingface_hub[cli]" \
        && uv pip install --python /opt/musetalk-venv/bin/python mmengine \
        && uv pip install --python /opt/musetalk-venv/bin/python "mmcv==2.0.1" \
            --find-links https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html --only-binary mmcv \
        && uv pip install --python /opt/musetalk-venv/bin/python "setuptools<81" \
        && uv pip install --python /opt/musetalk-venv/bin/python --no-build-isolation "chumpy==0.70" \
        && uv pip install --python /opt/musetalk-venv/bin/python "mmdet==3.1.0" \
        && uv pip install --python /opt/musetalk-venv/bin/python --no-build-isolation "mmpose==1.1.0" \
        && uv pip install --python /opt/musetalk-venv/bin/python "numpy==1.23.5" \
        && rm -f /tmp/mt_req.txt; \
    fi

# MuseTalk resolves ./models relative to its repo root -> shared weights on /workspace/models.
RUN mkdir -p /workspace/models/musetalk /workspace/models/hf /workspace/models/torch /workspace/data \
    && if [ "$INSTALL_MUSETALK" = "true" ]; then \
        rm -rf /opt/musetalk/models \
        && ln -s /workspace/models/musetalk /opt/musetalk/models \
        && chmod -R a+rX /opt/musetalk /opt/musetalk-venv; \
    fi

RUN if [ "$INSTALL_MUSETALK" = "true" ]; then \
        cd /opt/musetalk && /opt/musetalk-venv/bin/python -c "import torch, mmcv, mmdet, mmpose, numpy; print('MUSETALK OK', torch.__version__, mmcv.__version__)" \
        && cd /opt/musetalk && /opt/musetalk-venv/bin/python -c "import diffusers, transformers, omegaconf, cv2; from musetalk.utils.utils import load_all_model; print('MUSETALK IMPORTS OK')"; \
    fi

RUN if [ "$INSTALL_INDEXTTS" = "true" ]; then \
        bash /app/scripts/install_indextts2.sh; \
    else \
        echo "Skipping IndexTTS2 install"; \
    fi

EXPOSE 7860 22
# Keep the base image CMD (/start.sh starts SSH); launch_pod.py deploys over SSH.
CMD ["/start.sh"]
