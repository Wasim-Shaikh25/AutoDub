#!/usr/bin/env bash
# Optional IndexTTS2 install. Kept separate so the default Chatterbox image stays smaller.
set -euo pipefail

ROOT="${INDEXTTS_ROOT:-/opt/index-tts}"
MODEL_DIR="${AUTODUB_INDEXTTS_MODEL_DIR:-${AUTODUB_MODELS_DIR:-/models}/indextts2}"

if [[ ! -d "$ROOT/.git" ]]; then
  git clone --depth 1 https://github.com/index-tts/index-tts.git "$ROOT"
fi

python -m pip install -e "$ROOT"
python -m pip install -U "huggingface-hub[cli]"

mkdir -p "$MODEL_DIR"
if [[ ! -f "$MODEL_DIR/config.yaml" ]]; then
  huggingface-cli download IndexTeam/IndexTTS-2 --local-dir "$MODEL_DIR"
fi

echo "IndexTTS2 ready."
echo "  code:  $ROOT"
echo "  weights: $MODEL_DIR"
echo "Run with: autodub dub episode.mp4 --tts indextts2"
