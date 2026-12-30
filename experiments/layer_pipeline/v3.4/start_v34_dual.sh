#!/usr/bin/env bash
rm -f /workspace/layer_test_v34/pod_v34.exit
(
  python3 -c "import librosa" 2>/dev/null || pip install -q librosa
  python3 -c "import edge_tts" 2>/dev/null || pip install -q edge-tts

  echo "=== [CLIP 1/2] clip3 (no subtitles, Silero VAD + language voting + ChatterboxTTS) ==="
  python3 -u /workspace/layer_test_v34/layer_dub_v34.py /workspace/layer_test_v34 \
    --wav /workspace/layer_test_v34/clip3.wav \
    --out-prefix v34_clip3 \
    --tts-model ChatterboxTTS \
    --source-asr-model auto \
    --max-tts-calls 12
  RC1=$?
  if [ "$RC1" -eq 0 ]; then
    echo "=== [EVAL 1/2] compare_metadata_v33.py on clip3 ==="
    python3 -u /workspace/layer_test_v34/compare_metadata_v33.py \
      --label v34_clip3 \
      --orig-wav /workspace/layer_test_v34/clip3.wav \
      --no-vocals /workspace/layer_test_v34/out/no_vocals_v34_clip3.wav \
      --dub-mix /workspace/layer_test_v34/out/layered_dub_v34_clip3.wav \
      --dub-fg /workspace/layer_test_v34/out/dubbed_fg_vocals_v34_clip3.wav \
      --report-json /workspace/layer_test_v34/out/layered_sync_report_v34_clip3.json \
      --out-csv /workspace/layer_test_v34/out/metadata_comparison_v34_clip3.csv \
      --out-txt /workspace/layer_test_v34/out/metadata_comparison_v34_clip3.txt
  fi

  echo "=== [CLIP 2/2] new_clip_2m09s (subtitled, v3.4 adult female anchors + audeering + timing push) ==="
  python3 -u /workspace/layer_test_v34/layer_dub_v34.py /workspace/layer_test_v34 \
    --wav /workspace/layer_test_v34/new_clip_2m09s.wav \
    --dialogues /workspace/layer_test_v34/dialogues_merged.json \
    --out-prefix v34_2m09s \
    --tts-model ChatterboxTTS \
    --max-tts-calls 12
  RC2=$?
  if [ "$RC2" -eq 0 ]; then
    echo "=== [EVAL 2/2] compare_metadata_v33.py on 2m09s ==="
    python3 -u /workspace/layer_test_v34/compare_metadata_v33.py \
      --label v34_2m09s \
      --orig-wav /workspace/layer_test_v34/new_clip_2m09s.wav \
      --no-vocals /workspace/layer_test_v34/out/no_vocals_v34_2m09s.wav \
      --dub-mix /workspace/layer_test_v34/out/layered_dub_v34_2m09s.wav \
      --dub-fg /workspace/layer_test_v34/out/dubbed_fg_vocals_v34_2m09s.wav \
      --report-json /workspace/layer_test_v34/out/layered_sync_report_v34_2m09s.json \
      --out-csv /workspace/layer_test_v34/out/metadata_comparison_v34_2m09s.csv \
      --out-txt /workspace/layer_test_v34/out/metadata_comparison_v34_2m09s.txt
  fi

  if [ "$RC1" -ne 0 ]; then echo $RC1 > /workspace/layer_test_v34/pod_v34.exit; exit $RC1; fi
  echo $RC2 > /workspace/layer_test_v34/pod_v34.exit
) </dev/null >/workspace/layer_test_v34/pod_v34.log 2>&1 &
echo $! > /workspace/layer_test_v34/pod_v34.pid
