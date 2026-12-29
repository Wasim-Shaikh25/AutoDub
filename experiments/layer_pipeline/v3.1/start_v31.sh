#!/usr/bin/env bash
rm -f /workspace/layer_test_v31/pod_v31.exit
(
  python3 -u /workspace/layer_test_v31/layer_dub_v31.py /workspace/layer_test_v31
  echo $? > /workspace/layer_test_v31/pod_v31.exit
) </dev/null >/workspace/layer_test_v31/pod_v31.log 2>&1 &
echo $! > /workspace/layer_test_v31/pod_v31.pid
