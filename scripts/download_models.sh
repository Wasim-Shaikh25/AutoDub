#!/usr/bin/env bash
# Pre-cache models onto a RunPod network volume so billed GPU time is spent dubbing.
set -euo pipefail

MODELS="${AUTODUB_MODELS_DIR:-/workspace/models}"
export HF_HOME="${HF_HOME:-$MODELS/hf}"
export TORCH_HOME="${TORCH_HOME:-$MODELS/torch}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$MODELS/demucs" "$MODELS/indextts2"

python - <<PY
from huggingface_hub import snapshot_download
import os

cache = os.environ.get("HF_HOME")
models = os.environ.get("AUTODUB_MODELS_DIR", "/workspace/models")
for repo in [
    "facebook/nllb-200-distilled-600M",
    "Systran/faster-whisper-large-v3",
]:
    print("Downloading", repo)
    snapshot_download(repo, cache_dir=cache)
if os.environ.get("DOWNLOAD_LOCAL_LLM", "0") == "1":
    repo = os.environ.get("AUTODUB_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    print("Downloading local one-shot LLM", repo)
    snapshot_download(repo, cache_dir=cache)
print("Core translation/ASR snapshots cached.")
PY

python - <<'PY'
from demucs.pretrained import get_model
get_model("htdemucs")
print("Demucs htdemucs cached.")
PY

if [[ "${DOWNLOAD_INDEXTTS:-0}" == "1" ]]; then
  bash "$(dirname "$0")/install_indextts2.sh"
fi

echo "Done. Keep $MODELS on a network volume between pods."
