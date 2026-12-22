# Production GPU image for RunPod / local NVIDIA Docker.
# CUDA 12.1 runtime keeps the image usable on RTX 4090 / 3090 24 GB pods.
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUTODUB_DATA_DIR=/data \
    AUTODUB_MODELS_DIR=/workspace/models \
    AUTODUB_MEDIA_ROOT=/data \
    AUTODUB_INDEXTTS_MODEL_DIR=/workspace/models/indextts2 \
    AUTODUB_MUSETALK_DIR=/workspace/models/musetalk \
    AUTODUB_LATENTSYNC_DIR=/workspace/models/latentsync \
    AUTODUB_LIPSYNC=musetalk \
    INDEXTTS_ROOT=/opt/index-tts \
    MUSETALK_ROOT=/opt/musetalk \
    HF_HOME=/workspace/models/hf \
    TORCH_HOME=/workspace/models/torch \
    TRANSFORMERS_CACHE=/workspace/models/hf \
    XDG_CACHE_HOME=/workspace/models/cache \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip python3.11-dev \
        ffmpeg rubberband-cli libsndfile1 git curl ca-certificates \
        build-essential libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

# Confirm ffmpeg is present with Rubber Band support when the distro build provides it.
RUN ffmpeg -hide_banner -filters | grep -i rubberband || echo "ffmpeg librubberband filter not listed; rubberband-cli is installed"

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 \
    && python -m pip install "av<17" \
    && python -m pip install ".[gpu]" \
    && python -m pip install faster-whisper "av<17" opencv-python-headless || true

ARG INSTALL_INDEXTTS=false
ARG INSTALL_MUSETALK=true
RUN chmod +x /app/scripts/*.sh \
    && if [ "$INSTALL_INDEXTTS" = "true" ]; then bash /app/scripts/install_indextts2.sh; fi \
    && if [ "$INSTALL_MUSETALK" = "true" ]; then bash /app/scripts/install_musetalk.sh || echo "MuseTalk install deferred to first GPU boot"; fi

RUN mkdir -p /data /workspace/models /workspace/models/indextts2 /workspace/models/musetalk /workspace/models/latentsync /data/outputs /data/uploads \
    && ln -sfn /workspace/models /models \
    && chmod +x /app/scripts/runpod_start.sh

EXPOSE 7860
VOLUME ["/data", "/workspace/models"]

CMD ["/app/scripts/runpod_start.sh"]
