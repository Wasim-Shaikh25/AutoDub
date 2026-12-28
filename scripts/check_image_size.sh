#!/usr/bin/env bash
# Fail CI when the published AutoDub image grows back toward the old ~14 GB pull.
# Accepts a local docker image ref or an OCI archive produced by buildx.
set -euo pipefail

TARGET="${1:-}"
if [[ -z "$TARGET" ]]; then
  echo "usage: $0 <image-ref|oci-archive.tar>" >&2
  exit 2
fi

MAX_COMPRESSED_GB="${MAX_COMPRESSED_GB:-9}"
MAX_INSPECT_GB="${MAX_INSPECT_GB:-20}"

python3 - "$TARGET" "$MAX_INSPECT_GB" "$MAX_COMPRESSED_GB" <<'PY'
import json
import subprocess
import sys
import tarfile
from pathlib import Path

target, max_inspect_s, max_compressed_s = sys.argv[1:]
max_inspect = float(max_inspect_s) * 1_000_000_000
max_compressed = float(max_compressed_s) * 1_000_000_000


def gb(n: int) -> str:
    return f"{n / 1_000_000_000:.2f} GB"


def _read_json(tar: tarfile.TarFile, name: str) -> dict:
    member = tar.getmember(name)
    extracted = tar.extractfile(member)
    if extracted is None:
        raise SystemExit(f"missing {name}")
    return json.loads(extracted.read().decode("utf-8"))


def _blob_name(digest: str) -> str:
    algo, value = digest.split(":", 1)
    return f"blobs/{algo}/{value}"


def oci_compressed_size(archive: Path) -> int:
    with tarfile.open(archive, "r") as tar:
        names = set(tar.getnames())
        index = _read_json(tar, "index.json")
        manifests = index.get("manifests") or []
        if not manifests:
            raise SystemExit(f"no manifests in {archive}")
        desc = manifests[0]
        media = desc.get("mediaType") or ""
        current = _read_json(tar, _blob_name(desc["digest"]))
        if "manifests" in current or media.endswith("index.v1+json") or media.endswith("manifest.list.v2+json"):
            children = current.get("manifests") or []
            chosen = None
            for child in children:
                platform = child.get("platform") or {}
                if platform.get("architecture") in {None, "amd64"} and platform.get("os") in {None, "linux"}:
                    chosen = child
                    break
            if chosen is None:
                chosen = children[0]
            current = _read_json(tar, _blob_name(chosen["digest"]))
        layers = current.get("layers") or []
        if not layers:
            raise SystemExit(f"no layers in {archive}")
        missing = [layer["digest"] for layer in layers if _blob_name(layer["digest"]) not in names]
        if missing:
            raise SystemExit(f"missing layer blobs in {archive}: {missing[:3]}")
        return sum(int(layer.get("size") or 0) for layer in layers)


def docker_sizes(image: str) -> tuple[int, int]:
    inspect_size = int(
        subprocess.check_output(
            ["docker", "image", "inspect", image, "--format", "{{.Size}}"],
            text=True,
        ).strip()
    )
    save = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE)
    gzip_proc = subprocess.Popen(["gzip", "-c"], stdin=save.stdout, stdout=subprocess.PIPE)
    assert save.stdout is not None
    save.stdout.close()
    compressed_bytes, _ = gzip_proc.communicate()
    save.wait()
    compressed = len(compressed_bytes or b"")
    return inspect_size, compressed


path = Path(target)
if path.is_file():
    compressed = oci_compressed_size(path)
    inspect_size = compressed
    label = f"OCI {path}"
else:
    inspect_size, compressed = docker_sizes(target)
    label = f"IMAGE {target}"

print(label)
print(f"INSPECT_SIZE {inspect_size} ({gb(inspect_size)}) limit {max_inspect_s} GB")
print(f"COMPRESSED {compressed} ({gb(compressed)}) limit {max_compressed_s} GB")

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
