# Pre-baked AutoDub GPU image for RunPod (published to ghcr.io/wasim-shaikh25/autodub:latest).
# Base = official RunPod PyTorch image (torch 2.4 / CUDA 12.4 / py3.11, SSH via /start.sh).
# MuseTalk lives in an isolated Python 3.10 venv with PREBUILT mmcv wheels (no compilation).
# Model weights are NOT baked in; they download into /workspace/models on the pod.
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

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
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg rubberband-cli git wget curl libsndfile1 libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md constraints-docker.txt ./
COPY src ./src
COPY scripts ./scripts

# ---- main auto-dub environment (keeps the base image's CUDA torch) ----------
# chatterbox-tts>=0.1.6 ships ChatterboxTurboTTS, but its published pins would
# replace torch/numpy/transformers. Install the GPU extra under constraints,
# then add Turbo and its runtime extras without touching the CUDA wheels.
RUN python -m pip install --upgrade pip "setuptools<81" wheel \
    && python -m pip install "av<17" \
    && python -m pip install . -c constraints-docker.txt \
    && python -m pip install \
        "torchaudio>=2.4,<2.5" \
        "demucs>=4.0" \
        "faster-whisper>=1.0,<1.3" \
        "transformers>=4.41,<5" \
        "sentencepiece>=0.2" \
        "accelerate>=0.30" \
        "bitsandbytes>=0.43" \
        "opencv-python-headless>=4.8" \
        -c constraints-docker.txt \
    && python -m pip install "chatterbox-tts==0.1.7" --no-deps \
    && python -m pip install "diffusers==0.29.0" "librosa==0.11.0" s3tokenizer "resemble-perth>=1.0.0" "conformer==0.3.2" "safetensors>=0.5.3" pyloudnorm omegaconf \
    && python -m pip install "av<17" pyrubberband pyloudnorm gradio gdown huggingface_hub soundfile \
    && (python -m pip install ".[whisperx]" -c constraints-docker.txt || echo "whisperx optional install skipped") \
    && python -m pip install "av<17" \
    && python -m pip install "numpy>=1.26,<2.1" "transformers>=4.41,<5" -c constraints-docker.txt \
    && (python -c "import pkg_resources" || python -m pip install "setuptools<81") \
    && chmod +x /app/scripts/*.sh

RUN python3 -c "import autodub, faster_whisper, demucs, chatterbox, av, torch, numpy, transformers; from chatterbox.tts_turbo import ChatterboxTurboTTS; print('MAIN OK', torch.__version__, numpy.__version__, transformers.__version__)"

# ---- MuseTalk (isolated py3.10 venv, prebuilt OpenMMLab wheels) --------------
RUN python -m pip install uv \
    && uv venv --python 3.10 /opt/musetalk-venv \
    && uv pip install --python /opt/musetalk-venv/bin/python pip "setuptools<81" wheel \
    && uv pip install --python /opt/musetalk-venv/bin/python \
        torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

RUN git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git /opt/musetalk \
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
    && rm -f /tmp/mt_req.txt

# MuseTalk resolves ./models relative to its repo root -> shared weights on /workspace/models.
RUN mkdir -p /workspace/models/musetalk /workspace/models/hf /workspace/models/torch /workspace/data \
    && rm -rf /opt/musetalk/models \
    && ln -s /workspace/models/musetalk /opt/musetalk/models \
    && chmod -R a+rX /opt/musetalk /opt/musetalk-venv

RUN cd /opt/musetalk && /opt/musetalk-venv/bin/python -c "import torch, mmcv, mmdet, mmpose, numpy; print('MUSETALK OK', torch.__version__, mmcv.__version__)" \
    && cd /opt/musetalk && /opt/musetalk-venv/bin/python -c "import diffusers, transformers, omegaconf, cv2; from musetalk.utils.utils import load_all_model; print('MUSETALK IMPORTS OK')"

EXPOSE 7860 22
# Keep the base image CMD (/start.sh starts SSH); launch_pod.py deploys over SSH.
CMD ["/start.sh"]
