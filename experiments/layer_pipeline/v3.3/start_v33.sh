#!/usr/bin/env bash
rm -f /workspace/layer_test_v33/pod_v33.exit
(
  python3 -c "import librosa" 2>/dev/null || pip install -q librosa
  python3 -c "import edge_tts" 2>/dev/null || pip install -q edge-tts
  echo "=== [CLIP 1/2] new_clip_2m09s (subtitled + TTS benchmark) ==="
  python3 -u /workspace/layer_test_v33/layer_dub_v33.py /workspace/layer_test_v33 \
    --wav /workspace/layer_test_v33/new_clip_2m09s.wav \
    --dialogues /workspace/layer_test_v33/dialogues_merged.json \
    --out-prefix v33_2m09s \
    --benchmark-tts
  RC1=$?
  if [ "$RC1" -ne 0 ]; then
    echo "CLIP 1 FAILED rc=$RC1"
    echo $RC1 > /workspace/layer_test_v33/pod_v33.exit
    exit $RC1
  fi
  WINNER=$(python3 -c "import json; print(json.load(open('/workspace/layer_test_v33/out/tts_benchmark_v33_2m09s.json'))['winner'])")
  echo "=== [CLIP 2/2] clip3 (no subtitles, winner TTS=$WINNER) ==="
  python3 -u /workspace/layer_test_v33/layer_dub_v33.py /workspace/layer_test_v33 \
    --wav /workspace/layer_test_v33/clip3.wav \
    --out-prefix v33_clip3 \
    --tts-model "$WINNER"
  RC2=$?
  echo $RC2 > /workspace/layer_test_v33/pod_v33.exit
) </dev/null >/workspace/layer_test_v33/pod_v33.log 2>&1 &
echo $! > /workspace/layer_test_v33/pod_v33.pid
