#!/usr/bin/env bash
# Fail CI when the published AutoDub image grows back toward the old ~14 GB pull.
set -euo pipefail

IMAGE="${1:-}"
if [[ -z "$IMAGE" ]]; then
  echo "usage: $0 <image-ref>" >&2
  exit 2
fi

MAX_COMPRESSED_GB="${MAX_COMPRESSED_GB:-9}"
MAX_INSPECT_GB="${MAX_INSPECT_GB:-20}"

inspect_bytes="$(docker image inspect "$IMAGE" --format '{{.Size}}')"
compressed_bytes="$(docker save "$IMAGE" | gzip -c | wc -c | tr -d ' ')"

python3 - "$IMAGE" "$inspect_bytes" "$compressed_bytes" "$MAX_INSPECT_GB" "$MAX_COMPRESSED_GB" <<'PY'
import sys

image, inspect_s, compressed_s, max_inspect_s, max_compressed_s = sys.argv[1:]
inspect_size = int(inspect_s)
compressed = int(compressed_s)
max_inspect = float(max_inspect_s) * 1_000_000_000
max_compressed = float(max_compressed_s) * 1_000_000_000

def gb(n: int) -> str:
    return f"{n / 1_000_000_000:.2f} GB"

print(f"IMAGE {image}")
print(f"INSPECT_SIZE {inspect_size} ({gb(inspect_size)}) limit {max_inspect_s} GB")
print(f"COMPRESSED_GZIP {compressed} ({gb(compressed)}) limit {max_compressed_s} GB")

errors = []
if inspect_size > max_inspect:
    errors.append(f"inspect size {gb(inspect_size)} exceeds {max_inspect_s} GB")
if compressed > max_compressed:
    errors.append(f"compressed size {gb(compressed)} exceeds {max_compressed_s} GB")
if errors:
    print("IMAGE SIZE GUARDRAIL FAILED:")
    for error in errors:
        print(f"  - {error}")
    print("The previous ghcr.io/wasim-shaikh25/autodub:latest pull was ~14 GB compressed.")
    print("Do not restore the CUDA devel / dual-PyTorch / duplicate NVIDIA wheel layers.")
    sys.exit(1)
print("IMAGE SIZE GUARDRAIL OK")
PY
