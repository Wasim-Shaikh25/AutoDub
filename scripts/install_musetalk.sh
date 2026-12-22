#!/usr/bin/env bash
# Install MuseTalk code and point checkpoints at the shared models volume.
set -euo pipefail

ROOT="${MUSETALK_ROOT:-/opt/musetalk}"
MODELS="${AUTODUB_MODELS_DIR:-/workspace/models}/musetalk"
mkdir -p "$MODELS"

if [[ ! -d "$ROOT/.git" ]]; then
  git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git "$ROOT"
fi

python -m pip install -r "$ROOT/requirements.txt" || python -m pip install opencv-python-headless einops omegaconf
python -m pip install opencv-python-headless || true

# Keep a stable layout under the network volume.
mkdir -p "$MODELS/musetalk" "$MODELS/musetalkV15" "$MODELS/sd-vae" "$MODELS/whisper" "$MODELS/dwpose" "$MODELS/face-parse-bisent" "$MODELS/syncnet"
if [[ -d "$ROOT/models" && ! -L "$ROOT/models" ]]; then
  rm -rf "$ROOT/models"
fi
ln -sfn "$MODELS" "$ROOT/models"

echo "MuseTalk repo: $ROOT"
echo "MuseTalk weights dir: $MODELS"
echo "Download weights with: DOWNLOAD_MUSETALK=1 bash scripts/download_models.sh"
