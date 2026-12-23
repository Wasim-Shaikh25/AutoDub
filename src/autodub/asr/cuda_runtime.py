"""CUDA library and PyTorch checkpoint helpers for WhisperX / faster-whisper."""

from __future__ import annotations

import ctypes
import importlib
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Load CUDA runtime / cuBLAS before the split cuDNN 9 libraries.
_NVIDIA_LIB_PACKAGES = (
    "nvidia.cuda_runtime",
    "nvidia.cublas",
    "nvidia.cudnn",
    "nvidia.cuda_nvrtc",
    "nvidia.cufft",
    "nvidia.curand",
    "nvidia.cusolver",
    "nvidia.cusparse",
    "nvidia.nccl",
    "nvidia.nvjitlink",
)

_PRELOAD_GLOBS = (
    "libcudart.so*",
    "libnvJitLink.so*",
    "libcublasLt.so*",
    "libcublas.so*",
    "libcudnn*.so*",
)

_CUDA_LIB_MARKERS = (
    "libcudnn",
    "libcublas",
    "libcudart",
    "cudnn_ops",
    "cannot open shared object file",
    "cannot load library",
    "unable to load any of",
)

_PRELOADED_HANDLES: list[ctypes.CDLL] = []
_PREPARED = False


def allow_trusted_torch_checkpoint_loads() -> None:
    """Keep WhisperX / pyannote checkpoints loading on PyTorch 2.6+.

    PyTorch 2.6 changed ``torch.load`` to ``weights_only=True``. WhisperX VAD and
    pyannote checkpoints still pickle OmegaConf objects, so the official
    ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`` override is required unless the caller
    already set it.
    """
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def nvidia_cuda_lib_dirs() -> list[Path]:
    """Return existing pip NVIDIA library directories, in preload order."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for package in _NVIDIA_LIB_PACKAGES:
        for directory in _package_lib_dirs(package):
            resolved = directory.resolve()
            if resolved in seen or not resolved.is_dir():
                continue
            seen.add(resolved)
            dirs.append(resolved)
    return dirs


def is_cuda_shared_library_error(exc: BaseException) -> bool:
    """True when CTranslate2 / faster-whisper failed to load a CUDA .so."""
    text = str(exc).lower()
    if not text:
        return False
    has_lib = any(marker in text for marker in _CUDA_LIB_MARKERS)
    missing = (
        "no such file or directory" in text
        or "cannot open shared object file" in text
        or "cannot load library" in text
        or "unable to load" in text
        or "not found" in text
    )
    return has_lib and missing


def prepare_asr_cuda_runtime(*, force: bool = False) -> list[Path]:
    """Locate pip NVIDIA libs, extend LD_LIBRARY_PATH, and preload them.

    ``LD_LIBRARY_PATH`` is normally read at process start, so Stage 2 also
    ``dlopen``s the discovered ``.so`` files with ``RTLD_GLOBAL`` before
    WhisperX or faster-whisper touch CUDA.
    """
    global _PREPARED
    allow_trusted_torch_checkpoint_loads()
    dirs = nvidia_cuda_lib_dirs()
    _prepend_library_path(dirs)
    if force or not _PREPARED:
        loaded = _preload_cuda_libraries(dirs)
        _PREPARED = True
        if dirs:
            logger.info(
                "CUDA ASR libraries ready from %s (%s preloaded)",
                ", ".join(str(path) for path in dirs),
                loaded,
            )
        else:
            logger.info(
                "No pip nvidia.cudnn / nvidia.cublas libraries found; "
                "using the process CUDA loader path"
            )
    return dirs


def describe_cuda_asr_libs() -> str:
    dirs = nvidia_cuda_lib_dirs()
    if not dirs:
        return "no pip NVIDIA CUDA library directories found"
    details = []
    for directory in dirs:
        names = sorted({path.name for path in directory.glob("libcu*.so*")})
        preview = ", ".join(names[:8]) if names else "no libcu*.so files"
        details.append(f"{directory} [{preview}]")
    return "; ".join(details)


def _package_lib_dirs(package: str) -> list[Path]:
    try:
        module = importlib.import_module(package)
    except Exception:
        return []
    candidates: list[Path] = []
    module_file = getattr(module, "__file__", None)
    if module_file:
        candidates.append(Path(module_file).resolve().parent / "lib")
    for entry in getattr(module, "__path__", []) or []:
        candidates.append(Path(entry) / "lib")
    return candidates


def _prepend_library_path(dirs: list[Path]) -> None:
    if not dirs:
        return
    prefix = ":".join(str(path) for path in dirs)
    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [part for part in current.split(":") if part]
    missing = [str(path) for path in dirs if str(path) not in parts]
    if not missing:
        return
    os.environ["LD_LIBRARY_PATH"] = prefix + (f":{current}" if current else "")


def _preload_cuda_libraries(dirs: list[Path]) -> int:
    loaded = 0
    for directory in dirs:
        for pattern in _PRELOAD_GLOBS:
            for lib_path in sorted(directory.glob(pattern)):
                if not lib_path.is_file():
                    continue
                try:
                    handle = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                except OSError as exc:
                    logger.debug("Could not preload %s (%s)", lib_path, exc)
                    continue
                _PRELOADED_HANDLES.append(handle)
                loaded += 1
    return loaded
