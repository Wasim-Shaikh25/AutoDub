#!/usr/bin/env bash
set -euo pipefail
sleep 1500
echo "$(date +%H:%M:%S) [WATCHDOG-25M] Triggered! Terminating clip3 pod..."
python3 /workspace/autodub-k2/user_5min/layer_test/runpod_layer_v33/terminate_clip3.py || true
