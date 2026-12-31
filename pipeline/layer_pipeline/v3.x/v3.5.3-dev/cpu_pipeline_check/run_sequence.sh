#!/usr/bin/env bash
cd "$(dirname "$0")"
mode="${1:-full}"
export CUDA_VISIBLE_DEVICES="" HF_HOME=/workspace/hf_cache_v353 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
scenes="party dash"
if [ -n "${2:-}" ]; then scenes="$2"; fi
for scene in $scenes; do
  rm -rf "ds_$scene"
  cp -a ../show_dataset_v353 "ds_$scene"
  mkdir -p out
  find out -maxdepth 1 -type f -name "*cpu_$scene*" -delete
  rm -rf "out/char_stems_cpu_$scene" "ledger_branch_$scene.json"
  timeout 700 /workspace/autodub-test/.venv/bin/python run_recorded.py "$scene" "$mode" > "$scene.log" 2>&1
  rc=$?
  echo "$scene exit $rc"
  if [ $rc -ne 0 ]; then tail -n 30 "$scene.log"; exit $rc; fi
done
