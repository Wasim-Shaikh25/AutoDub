#!/usr/bin/env python3
"""Pin CUDA 12 NVIDIA wheels and register them with the dynamic loader.

Run this in the same Docker layer as the GPU pip install. A later
``--force-reinstall`` layer would keep the previous NVIDIA .so files in the
image and add another ~1.3 GB compressed copy.
"""

from __future__ import annotations

import importlib.metadata as metadata
import subprocess
import sys
import sysconfig
from pathlib import Path


# Match torch 2.6.0+cu124's own CUDA 12 wheel pins. Unpinned nvidia-*-cu12
# currently resolves to CUDA 12.9 libs that torch reports as incompatible.
PINNED = (
    "nvidia-cudnn-cu12==9.1.0.70",
    "nvidia-cublas-cu12==12.4.5.8",
    "nvidia-cuda-runtime-cu12==12.4.127",
    "nvidia-cuda-nvrtc-cu12==12.4.127",
)


def _dist_names() -> list[str]:
    names: list[str] = []
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").strip()
        if name:
            names.append(name)
    return names


def drop_cuda13_wheels() -> list[str]:
    drop = [
        name
        for name in _dist_names()
        if name.lower().endswith("-cu13") or name.lower().endswith("_cu13")
    ]
    if drop:
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", *drop])
    return drop


def pin_cuda12_wheels() -> None:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-cache-dir",
            *PINNED,
        ]
    )


def nvidia_lib_dirs() -> tuple[Path, Path, Path]:
    purelib = Path(sysconfig.get_paths()["purelib"])
    cudnn = purelib / "nvidia" / "cudnn" / "lib"
    cublas = purelib / "nvidia" / "cublas" / "lib"
    cudart = purelib / "nvidia" / "cuda_runtime" / "lib"
    return cudnn, cublas, cudart


def assert_cuda12_cudnn() -> list[str]:
    cudnn, cublas, _cudart = nvidia_lib_dirs()
    assert cudnn.is_dir(), f"missing {cudnn}"
    assert cublas.is_dir(), f"missing {cublas}"
    assert any(cudnn.glob("libcudnn_ops.so.9*")), f"cuDNN 9 ops library missing in {cudnn}"
    assert any(cublas.glob("libcublas.so.12*")), f"cuBLAS 12 missing in {cublas}"
    cudnn_bins = sorted(path.name for path in cudnn.glob("libcudnn.so.9*"))
    assert any(name.startswith("libcudnn.so.9.1") or name == "libcudnn.so.9" for name in cudnn_bins) or any(
        cudnn.glob("libcudnn.so.9.1*")
    ), f"CUDA 12 cuDNN 9.1 missing in {cudnn}: {cudnn_bins}"
    assert not any(cudnn.glob("libcudnn.so.9.2*")), (
        f"CUDA 13 cuDNN shadowed CUDA 12 libs in {cudnn}: {cudnn_bins}"
    )
    names = {name.lower() for name in _dist_names()}
    assert "nvidia-cudnn-cu12" in names, names
    assert "nvidia-cudnn-cu13" not in names, names
    return cudnn_bins


def write_loader_conf() -> list[str]:
    lines = [str(path) for path in nvidia_lib_dirs() if path.is_dir()]
    conf = Path("/etc/ld.so.conf.d/autodub-nvidia.conf")
    conf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main() -> None:
    drop = drop_cuda13_wheels()
    pin_cuda12_wheels()
    cudnn_bins = assert_cuda12_cudnn()
    lines = write_loader_conf()
    print("PINNED CUDA12", "removed", drop or "none")
    print("NVIDIA LIBS", *lines, "cudnn", cudnn_bins)


if __name__ == "__main__":
    main()
