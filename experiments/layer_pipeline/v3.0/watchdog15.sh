#!/usr/bin/env bash
set -euo pipefail
sleep 880
echo "[WATCHDOG] 15-minute cap reached; terminating pod..."
python3 /workspace/autodub-k2/user_5min/layer_test/runpod_layer_v3/terminate.py || true
