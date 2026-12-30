#!/usr/bin/env bash
set -euo pipefail
sleep 1200
echo "$(date +%H:%M:%S) [WATCHDOG-20M] Triggered! Terminating pod..."
python3 /workspace/autodub-k2/user_5min/layer_test/runpod_layer_v32/terminate.py || true
