#!/usr/bin/env bash
set -euo pipefail

MODELS="${AUTODUB_MODELS_DIR:-/workspace/models}"
mkdir -p /data /workspace "$MODELS" "$MODELS/hf" "$MODELS/torch" /data/outputs /data/uploads /data/media
export AUTODUB_DATA_DIR="${AUTODUB_DATA_DIR:-/data}"
export AUTODUB_MODELS_DIR="$MODELS"
export AUTODUB_MEDIA_ROOT="${AUTODUB_MEDIA_ROOT:-/data}"
export AUTODUB_INDEXTTS_MODEL_DIR="${AUTODUB_INDEXTTS_MODEL_DIR:-$MODELS/indextts2}"
export HF_HOME="${HF_HOME:-$MODELS/hf}"
export TORCH_HOME="${TORCH_HOME:-$MODELS/torch}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$MODELS/hf}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -n "${PYTHON_BIN}" ]]; then
  NVIDIA_LIBS="$("${PYTHON_BIN}" - <<'PY' || true
from autodub.asr.cuda_runtime import nvidia_cuda_lib_dirs
print(":".join(str(path) for path in nvidia_cuda_lib_dirs()))
PY
)"
  if [[ -n "${NVIDIA_LIBS}" ]]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
fi

PORT="${PORT:-7860}"

# The UI listens on all interfaces here, so it must have a token. Use AUTODUB_API_TOKEN when set; otherwise
# keep one on the persistent volume, so a restart does not log everyone out or change the token.
if [[ -z "${AUTODUB_API_TOKEN:-}" ]]; then
  TOKEN_FILE="$MODELS/.autodub_api_token"
  if [[ ! -s "$TOKEN_FILE" ]]; then
    ( umask 077; "${PYTHON_BIN:-python3}" -c 'import secrets; print(secrets.token_urlsafe(24))' > "$TOKEN_FILE" )
  fi
  AUTODUB_API_TOKEN="$(cat "$TOKEN_FILE")"
  export AUTODUB_API_TOKEN
  echo "AUTODUB_API_TOKEN was not set; using the one saved in $TOKEN_FILE: ${AUTODUB_API_TOKEN}"
fi

echo "AutoDub starting on 0.0.0.0:${PORT}"
echo "Media root: ${AUTODUB_MEDIA_ROOT}"
echo "Model cache: ${AUTODUB_MODELS_DIR}"
nvidia-smi || echo "No NVIDIA GPU visible; pipeline will fall back to CPU"
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q h264_nvenc && echo "NVENC available" || echo "NVENC not available; libx264 fallback will be used"
rubberband --help >/dev/null 2>&1 && echo "rubberband-cli ready" || echo "rubberband-cli missing"

if [[ "${DOWNLOAD_MODELS_ON_START:-1}" == "1" ]]; then
  if [[ ! -f "$MODELS/.autodub_cache_ready" ]]; then
    echo "Caching models once onto $MODELS"
    bash /app/scripts/download_models.sh
    touch "$MODELS/.autodub_cache_ready"
  else
    echo "Reusing cached models in $MODELS"
  fi
fi

# Optional one-shot CLI: AUTODUB_CLI="batch /data/season --out /data/out --auto-stop-pod"
if [[ "${AUTODUB_CLI:-}" != "" ]]; then
  # shellcheck disable=SC2086
  exec autodub ${AUTODUB_CLI}
fi

exec autodub serve --host 0.0.0.0 --port "${PORT}"
