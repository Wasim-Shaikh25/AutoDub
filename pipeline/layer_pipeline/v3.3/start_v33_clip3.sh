#!/usr/bin/env bash
rm -f /workspace/layer_test_v33/pod_v33_clip3.exit
(
  python3 -c "import librosa" 2>/dev/null || pip install -q librosa
  python3 -c "import edge_tts" 2>/dev/null || pip install -q edge-tts
  echo "=== [CLIP3] clip3 (no subtitles, Silero VAD + language voting + ChatterboxTTS) ==="
  python3 -u /workspace/layer_test_v33/layer_dub_v33.py /workspace/layer_test_v33 \
    --wav /workspace/layer_test_v33/clip3.wav \
    --out-prefix v33_clip3 \
    --tts-model ChatterboxTTS \
    --source-asr-model auto \
    --max-tts-calls 10
  RC=$?
  if [ "$RC" -eq 0 ]; then
    echo "=== [EVAL] Running compare_metadata_v33.py on clip3 ==="
    python3 -u /workspace/layer_test_v33/compare_metadata_v33.py \
      --label v33_clip3 \
      --orig-wav /workspace/layer_test_v33/clip3.wav \
      --no-vocals /workspace/layer_test_v33/out/no_vocals_v33_clip3.wav \
      --dub-mix /workspace/layer_test_v33/out/layered_dub_v33_clip3.wav \
      --dub-fg /workspace/layer_test_v33/out/dubbed_fg_vocals_v33_clip3.wav \
      --report-json /workspace/layer_test_v33/out/layered_sync_report_v33_clip3.json \
      --out-csv /workspace/layer_test_v33/out/metadata_comparison_v33_clip3.csv \
      --out-txt /workspace/layer_test_v33/out/metadata_comparison_v33_clip3.txt
    RC=$?
  fi
  echo $RC > /workspace/layer_test_v33/pod_v33_clip3.exit
) </dev/null >/workspace/layer_test_v33/pod_v33_clip3.log 2>&1 &
echo $! > /workspace/layer_test_v33/pod_v33_clip3.pid
