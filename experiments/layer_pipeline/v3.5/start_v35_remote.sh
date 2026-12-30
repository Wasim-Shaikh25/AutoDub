#!/usr/bin/env bash
set -u
W=/workspace/layer_test_v35
cd "$W"
mkdir -p "$W/out" "$W/show_ds_2m09s" "$W/show_ds_clip3" "$W/show_ds_ep10m"

(
  echo "=== [UNPACK] Pre-cached base + 6-style emotional anchors ==="
  tar -xzf "$W/anchors_v35_cache.tar.gz" -C "$W"

  echo "=== [RUN 1/7] 2m09s Sequential (N=1, Full Chatterbox, IndexTTS2 probe, ShowDataset run 1) ==="
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/new_clip_2m09s.wav" \
    --dialogues "$W/dialogues_merged.json" \
    --out-prefix v35_2m09s_seq \
    --tts-model ChatterboxTTS \
    --threads 1 \
    --section-target-s 35 \
    --max-tts-calls 6 \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_2m09s" \
    --probe-indextts2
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

  echo "=== [RUN 2/7] 2m09s Chunked Multi-Thread (N=4, Full Chatterbox, ShowDataset run 2 parity) ==="
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/new_clip_2m09s.wav" \
    --dialogues "$W/dialogues_merged.json" \
    --out-prefix v35_2m09s_t4 \
    --tts-model ChatterboxTTS \
    --threads 4 \
    --section-target-s 35 \
    --max-tts-calls 6 \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_2m09s" \
    --reuse-demucs-dir "$W/demucs_v35_2m09s_seq"
  RC2=$?
  if [ "$RC2" -eq 0 ]; then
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

  echo "=== [RUN 3/7] 2m09s Hybrid TTS (Turbo draft + Full final, N=4) ==="
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/new_clip_2m09s.wav" \
    --dialogues "$W/dialogues_merged.json" \
    --out-prefix v35_2m09s_hybrid \
    --tts-model ChatterboxTTS \
    --hybrid-tts \
    --threads 4 \
    --section-target-s 35 \
    --max-tts-calls 6 \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_2m09s" \
    --reuse-demucs-dir "$W/demucs_v35_2m09s_seq"
  RC3=$?
  if [ "$RC3" -eq 0 ]; then
    python3 -u "$W/compare_metadata_v35.py" \
      --label v35_2m09s_hybrid \
      --orig-wav "$W/new_clip_2m09s.wav" \
      --no-vocals "$W/out/no_vocals_v35_2m09s_hybrid.wav" \
      --dub-mix "$W/out/layered_dub_v35_2m09s_hybrid.wav" \
      --dub-fg "$W/out/dubbed_fg_vocals_v35_2m09s_hybrid.wav" \
      --report-json "$W/out/layered_sync_report_v35_2m09s_hybrid.json" \
      --out-csv "$W/out/metadata_comparison_v35_2m09s_hybrid.csv" \
      --out-txt "$W/out/metadata_comparison_v35_2m09s_hybrid.txt"
  fi

  echo "=== [RUN 4/7] clip3 (No Subtitles, N=4, Full Chatterbox, timing + emotion push) ==="
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/clip3.wav" \
    --out-prefix v35_clip3 \
    --tts-model ChatterboxTTS \
    --threads 4 \
    --section-target-s 35 \
    --max-tts-calls 6 \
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

  echo "=== [RUN 5/7] ep10m (10-min real episode slice) N=4 ==="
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

  echo "=== [RUN 6/7] ep10m (10-min real episode slice) N=2 ==="
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/ep10m.wav" \
    --dialogues "$W/dialogues_ep10m.json" \
    --out-prefix v35_ep10m_t2 \
    --tts-model ChatterboxTTS \
    --threads 2 \
    --section-target-s 60 \
    --max-tts-calls 4 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_ep10m" \
    --reuse-demucs-dir "$W/demucs_v35_ep10m_t4"
  RC6=$?

  echo "=== [RUN 7/7] ep10m (10-min real episode slice) N=1 ==="
  python3 -u "$W/layer_dub_v35.py" "$W" \
    --wav "$W/ep10m.wav" \
    --dialogues "$W/dialogues_ep10m.json" \
    --out-prefix v35_ep10m_t1 \
    --tts-model ChatterboxTTS \
    --threads 1 \
    --section-target-s 60 \
    --max-tts-calls 4 \
    --no-bg-speech \
    --anchor-dir "$W/anchors_v35_cache" \
    --show-dataset "$W/show_ds_ep10m" \
    --reuse-demucs-dir "$W/demucs_v35_ep10m_t4"
  RC7=$?

  echo "=== ALL 7 RUNS FINISHED: RC=$RC1,$RC2,$RC3,$RC4,$RC5,$RC6,$RC7 ==="
  echo "$RC1,$RC2,$RC3,$RC4,$RC5,$RC6,$RC7" > "$W/pod_v35.exit"
) </dev/null >"$W/pod_v35.log" 2>&1 &
echo $! > "$W/pod_v35.pid"
