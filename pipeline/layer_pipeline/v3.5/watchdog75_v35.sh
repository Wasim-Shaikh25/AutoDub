#!/usr/bin/env bash
set -euo pipefail
sleep 4500
echo "$(date +%H:%M:%S) [WATCHDOG-75M] Triggered! Terminating our v3.5 pod..."
python3 /workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35/terminate_v35.py || true
