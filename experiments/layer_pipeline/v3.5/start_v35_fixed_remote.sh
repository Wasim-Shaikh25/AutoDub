#!/usr/bin/env bash
set -u
W=/workspace/layer_test_v35
mkdir -p "$W/out"
cd "$W"

nohup bash -c '
  set -u
  W=/workspace/layer_test_v35
  export HF_HOME=/workspace/hf_cache
  export TORCH_HOME=/workspace/torch_cache
  mkdir -p "$HF_HOME" "$TORCH_HOME" "$W/out"

  if [ ! -d "$W/anchors_v35_cache" ] && [ -f "$W/anchors_v35_cache.tar.gz" ]; then
    tar -xzf "$W/anchors_v35_cache.tar.gz" -C "$W"
  fi
  # Remove stale anchors_meta_v35.json so elderly age_band fix takes effect cleanly
  rm -f "$W/anchors_v35_cache/anchors_meta_v35.json"

  echo "=== [ENV] $(date -u) ==="
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

  echo "=== [RUN 1/5] 2m09s SEQUENTIAL (N=1) ==="
  rm -rf "$W/show_ds_2m09s_seq"
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/new_clip_2m09s.wav" \
    --dialogues "$W/dialogues_merged.json" \
    --out-prefix v35_2m09s_seq \
    --tts-model ChatterboxTTS \
    --threads 1 \
    --max-tts-calls 6 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_2m09s_seq"
  RC1=$?
  if [ "$RC1" -eq 0 ]; then
    python3 -u "$W/compare_metadata_v35.py" \
      --label v35_2m09s_seq \
      --orig-wav "$W/new_clip_2m09s.wav" \
      --no-vocals "$W/out/no_vocals_v35_2m09s_seq.wav" \
      --dub-mix "$W/out/layered_dub_v35_2m09s_seq.wav" \
      --dub-fg "$W/out/dubbed_fg_vocals_v35_2m09s_seq.wav" \
      --report-json "$W/out/layered_sync_report_v35_2m09s_seq.json" \
      --out-csv "$W/out/metadata_comparison_v35_2m09s_seq.csv" \
      --out-txt "$W/out/metadata_comparison_v35_2m09s_seq.txt"
  fi

  echo "=== [RUN 2/5] 2m09s CHUNKED (N=2) ==="
  rm -rf "$W/show_ds_2m09s_t2"
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/new_clip_2m09s.wav" \
    --dialogues "$W/dialogues_merged.json" \
    --out-prefix v35_2m09s_t2 \
    --tts-model ChatterboxTTS \
    --threads 2 \
    --section-target-s 40 \
    --max-tts-calls 6 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_2m09s_t2" \
    --reuse-demucs-dir "$W/demucs_v35_2m09s_seq"
  RC2=$?
  if [ "$RC2" -eq 0 ]; then
    python3 -u "$W/compare_metadata_v35.py" \
      --label v35_2m09s_t2 \
      --orig-wav "$W/new_clip_2m09s.wav" \
      --no-vocals "$W/out/no_vocals_v35_2m09s_t2.wav" \
      --dub-mix "$W/out/layered_dub_v35_2m09s_t2.wav" \
      --dub-fg "$W/out/dubbed_fg_vocals_v35_2m09s_t2.wav" \
      --report-json "$W/out/layered_sync_report_v35_2m09s_t2.json" \
      --out-csv "$W/out/metadata_comparison_v35_2m09s_t2.csv" \
      --out-txt "$W/out/metadata_comparison_v35_2m09s_t2.txt"
  fi

  echo "=== [RUN 3/5] 2m09s CHUNKED (N=4) ==="
  rm -rf "$W/show_ds_2m09s_t4"
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/new_clip_2m09s.wav" \
    --dialogues "$W/dialogues_merged.json" \
    --out-prefix v35_2m09s_t4 \
    --tts-model ChatterboxTTS \
    --threads 4 \
    --section-target-s 40 \
    --max-tts-calls 6 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_2m09s_t4" \
    --reuse-demucs-dir "$W/demucs_v35_2m09s_seq"
  RC3=$?
  if [ "$RC3" -eq 0 ]; then
    python3 -u "$W/compare_metadata_v35.py" \
      --label v35_2m09s_t4 \
      --orig-wav "$W/new_clip_2m09s.wav" \
      --no-vocals "$W/out/no_vocals_v35_2m09s_t4.wav" \
      --dub-mix "$W/out/layered_dub_v35_2m09s_t4.wav" \
      --dub-fg "$W/out/dubbed_fg_vocals_v35_2m09s_t4.wav" \
      --report-json "$W/out/layered_sync_report_v35_2m09s_t4.json" \
      --out-csv "$W/out/metadata_comparison_v35_2m09s_t4.csv" \
      --out-txt "$W/out/metadata_comparison_v35_2m09s_t4.txt"
  fi

  echo "=== [RUN 4/5] clip3 AUTO-DISCOVER (N=4) ==="
  rm -rf "$W/show_ds_clip3"
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/clip3.wav" \
    --out-prefix v35_clip3 \
    --tts-model ChatterboxTTS \
    --threads 4 \
    --section-target-s 40 \
    --max-tts-calls 6 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_clip3"
  RC4=$?
  if [ "$RC4" -eq 0 ]; then
    python3 -u "$W/compare_metadata_v35.py" \
      --label v35_clip3 \
      --orig-wav "$W/clip3.wav" \
      --no-vocals "$W/out/no_vocals_v35_clip3.wav" \
      --dub-mix "$W/out/layered_dub_v35_clip3.wav" \
      --dub-fg "$W/out/dubbed_fg_vocals_v35_clip3.wav" \
      --report-json "$W/out/layered_sync_report_v35_clip3.json" \
      --out-csv "$W/out/metadata_comparison_v35_clip3.csv" \
      --out-txt "$W/out/metadata_comparison_v35_clip3.txt"
  fi

  echo "=== [RUN 5/5] ep10m (10-min real episode slice, N=4) ==="
  rm -rf "$W/show_ds_ep10m"
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/ep10m.wav" \
    --dialogues "$W/dialogues_ep10m.json" \
    --out-prefix v35_ep10m_t4 \
    --tts-model ChatterboxTTS \
    --threads 4 \
    --section-target-s 60 \
    --max-tts-calls 4 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_ep10m"
  RC5=$?

  echo "=== ALL 5 RUNS FINISHED: RC=$RC1,$RC2,$RC3,$RC4,$RC5 ==="
  echo "$RC1,$RC2,$RC3,$RC4,$RC5" > "$W/pod_v35.exit"
' </dev/null >"$W/pod_v35.log" 2>&1 &
echo $! > "$W/pod_v35.pid"
