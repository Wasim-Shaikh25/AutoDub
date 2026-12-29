# Pre-baked AutoDub GPU image for RunPod (published to ghcr.io/wasim-shaikh25/autodub:latest).
# Base = CUDA 12.4 runtime (no devel toolkit, no preinstalled PyTorch).
# SSH uses /start.sh + PUBLIC_KEY, matching RunPod startSsh.
# Main env pins torch 2.6.0+cu124 + chatterbox-tts 0.1.7.
# Model weights are NOT baked in; they download into /workspace/models on the pod.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# Layering clones with Chatterbox. IndexTTS2 is optional and stays off unless requested.
ARG INSTALL_INDEXTTS=false

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    AUTODUB_DATA_DIR=/workspace/data \
    AUTODUB_MODELS_DIR=/workspace/models \
    AUTODUB_MEDIA_ROOT=/workspace/data \
    AUTODUB_INDEXTTS_MODEL_DIR=/workspace/models/indextts2 \
    AUTODUB_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
    HF_HOME=/workspace/models/hf \
    TORCH_HOME=/workspace/models/torch \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    PORT=7860

# torch 2.6+cu124 ships pip NVIDIA wheels under dist-packages. CTranslate2 4.5+
# needs those cuDNN 9 / cuBLAS 12 .so files on the loader path.
ENV LD_LIBRARY_PATH="/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/dist-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/dist-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH}"

# Ubuntu 22.04's archive python3.11 is 3.11.0~rc1. Use deadsnakes for a real 3.11.
# The PPA key is vendored in scripts/deadsnakes.asc so builds stay offline-friendly.
COPY scripts/deadsnakes.asc /tmp/deadsnakes.asc
RUN apt-get update && apt-get install -y --no-install-recommends \
        gnupg ca-certificates curl \
    && gpg --dearmor -o /usr/share/keyrings/deadsnakes.gpg /tmp/deadsnakes.asc \
    && gpg --show-keys --with-colons /usr/share/keyrings/deadsnakes.gpg \
        | grep -q '^fpr:::::::::F23C5A6CF475977595C89F51BA6932366A755776:' \
    && echo "deb [signed-by=/usr/share/keyrings/deadsnakes.gpg] https://ppa.launchpadcontent.net/deadsnakes/ppa/ubuntu jammy main" \
        > /etc/apt/sources.list.d/deadsnakes.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
        ffmpeg rubberband-cli git wget curl libsndfile1 libgl1 libglib2.0-0 \
        openssh-server \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && python3.11 --version | grep -E '^Python 3\.11\.[0-9]+' \
    && curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py \
    && python3.11 /tmp/get-pip.py \
    && rm -f /tmp/get-pip.py \
    && mkdir -p /var/run/sshd /root/.ssh /workspace/models /workspace/data \
    && rm -f /etc/ssh/ssh_host_* /tmp/deadsnakes.asc \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/start.sh /start.sh
COPY scripts/export_rp_environment.py /app/scripts/export_rp_environment.py
RUN chmod +x /start.sh /app/scripts/export_rp_environment.py \
    && mkdir -p /etc/profile.d \
    && printf '%s\n' 'if [ -f /etc/rp_environment ]; then . /etc/rp_environment; fi' \
        > /etc/profile.d/autodub-rp-environment.sh \
    && grep -q 'rp_environment' /etc/profile \
        || printf '\n%s\n' 'if [ -f /etc/rp_environment ]; then . /etc/rp_environment; fi' >> /etc/profile \
    && touch /root/.bashrc \
    && grep -q 'rp_environment' /root/.bashrc \
        || printf '\n%s\n' 'if [ -f /etc/rp_environment ]; then . /etc/rp_environment; fi' >> /root/.bashrc

WORKDIR /app
COPY pyproject.toml README.md constraints-gpu.txt ./
COPY scripts/docker_gpu_setup.py /tmp/docker_gpu_setup.py
# Stub package so dependency layers cache independently of application source.
RUN mkdir -p src/autodub \
    && printf '%s\n' '"""AutoDub package stub for Docker dependency install."""' > src/autodub/__init__.py

# ---- pinned main GPU stack (installed BEFORE COPY src/) ----------------------
# One layer: CUDA torch, app wheels, CUDA 12 pin. A second torch install or a
# later --force-reinstall of NVIDIA wheels would duplicate multi-GB files.
# docker_gpu_setup.py pins nvidia-cudnn-cu12==9.1.0.70 and drops nvidia-*-cu13
# / libcudnn.so.9.2 shadows that crash Demucs with CUDNN_STATUS_NOT_INITIALIZED.
RUN python -m pip install --upgrade pip "setuptools<81" wheel \
    && python -m pip install "numpy>=1.26,<2.0" \
    && python -m pip install \
        torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && python -m pip install -c constraints-gpu.txt \
        "numpy>=1.26,<2.0" \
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
        ".[gpu]" \
        pyrubberband pyloudnorm gradio gdown huggingface_hub soundfile \
        "nltk>=3.8" "pandas>=2.0" "matplotlib>=3.7" "pyannote.audio==3.3.2" \
    && python -m pip install "whisperx==3.3.1" --no-deps \
    && python -m pip install -c constraints-gpu.txt \
        "faster-whisper==1.1.0" "ctranslate2>=4.5.0,<5" "av<17" "numpy>=1.26,<2.0" \
    && python -m pip install --force-reinstall --no-deps \
        torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && (python -c "import pkg_resources" || python -m pip install "setuptools<81") \
    && python /tmp/docker_gpu_setup.py \
    && ldconfig \
    && find /usr/local /usr/lib -type d -name '__pycache__' -prune -exec rm -rf {} + \
    && rm -rf /root/.cache /tmp/docker_gpu_setup.py /tmp/pip-*

COPY src ./src
COPY scripts ./scripts
RUN python -m pip install . --no-deps \
    && chmod +x /app/scripts/*.sh /start.sh

RUN python - <<'PY'
import os
import sysconfig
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
purelib = Path(sysconfig.get_paths()["purelib"])
cudnn = purelib / "nvidia" / "cudnn" / "lib"
cublas = purelib / "nvidia" / "cublas" / "lib"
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
    "purelib",
    purelib,
)
PY

RUN mkdir -p /workspace/models/hf /workspace/models/torch /workspace/data

RUN if [ "$INSTALL_INDEXTTS" = "true" ]; then \
        bash /app/scripts/install_indextts2.sh; \
    else \
        echo "Skipping IndexTTS2 install"; \
    fi

EXPOSE 7860 22
# /start.sh installs PUBLIC_KEY and starts sshd; launch over SSH as before.
CMD ["/start.sh"]
