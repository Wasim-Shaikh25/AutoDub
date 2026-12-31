#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export HF_HOME=/workspace/hf_cache_v353
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
exec /workspace/autodub-test/.venv/bin/python "$(dirname "$0")/run_cpu_scorecard.py" "$@"
