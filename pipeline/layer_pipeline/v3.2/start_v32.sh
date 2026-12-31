#!/usr/bin/env bash
rm -f /workspace/layer_test_v32/pod_v32.exit
(
  python3 -c "import librosa" 2>/dev/null || pip install -q librosa
  python3 -u /workspace/layer_test_v32/layer_dub_v32.py /workspace/layer_test_v32
  echo $? > /workspace/layer_test_v32/pod_v32.exit
) </dev/null >/workspace/layer_test_v32/pod_v32.log 2>&1 &
echo $! > /workspace/layer_test_v32/pod_v32.pid
