from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from autodub.asr import cuda_runtime
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages import transcribe


def test_cuda_shared_library_error_detects_cudnn8_loader_failure():
    exc = RuntimeError(
        "Could not load library libcudnn_ops_infer.so.8. "
        "Error: libcudnn_ops_infer.so.8: cannot open shared object file: "
        "No such file or directory"
    )
    assert cuda_runtime.is_cuda_shared_library_error(exc)
    assert not cuda_runtime.is_cuda_shared_library_error(RuntimeError("CUDA out of memory"))
    assert not cuda_runtime.is_cuda_shared_library_error(RuntimeError("weights only load failed"))


def test_prepare_sets_weights_only_override_and_finds_nvidia_libs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cudnn = tmp_path / "nvidia" / "cudnn" / "lib"
    cublas = tmp_path / "nvidia" / "cublas" / "lib"
    cudnn.mkdir(parents=True)
    cublas.mkdir(parents=True)
    (cudnn / "libcudnn_ops.so.9").write_bytes(b"")
    (cublas / "libcublas.so.12").write_bytes(b"")

    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")
    monkeypatch.setattr(cuda_runtime, "_PREPARED", False)
    monkeypatch.setattr(
        cuda_runtime,
        "nvidia_cuda_lib_dirs",
        lambda: [cublas, cudnn],
    )
    loaded: list[str] = []

    def fake_preload(dirs: list[Path]) -> int:
        loaded.extend(str(path) for path in dirs)
        return len(dirs)

    monkeypatch.setattr(cuda_runtime, "_preload_cuda_libraries", fake_preload)

    dirs = cuda_runtime.prepare_asr_cuda_runtime()
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    assert dirs == [cublas, cudnn]
    assert loaded == [str(cublas), str(cudnn)]
    assert os.environ["LD_LIBRARY_PATH"].startswith(f"{cublas}:{cudnn}:")
    described = cuda_runtime.describe_cuda_asr_libs()
    assert str(cudnn) in described
    assert "libcudnn_ops.so.9" in described


def test_nvidia_cuda_lib_dirs_reads_namespace_package_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lib_dir = tmp_path / "cudnn" / "lib"
    lib_dir.mkdir(parents=True)
    fake = SimpleNamespace(__file__=None, __path__=[str(tmp_path / "cudnn")])

    def fake_import(name: str):
        if name == "nvidia.cudnn":
            return fake
        raise ImportError(name)

    monkeypatch.setattr(cuda_runtime.importlib, "import_module", fake_import)
    dirs = cuda_runtime.nvidia_cuda_lib_dirs()
    assert dirs == [lib_dir.resolve()]


def test_whisper_transcribe_retries_faster_whisper_after_cudnn_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"")
    settings = get_settings(backend="auto", device="cpu", whisper_model="large-v3-turbo")
    calls = {"prepare": 0, "whisperx": 0, "faster": 0}

    def fake_prepare(*, force: bool = False) -> list[Path]:
        calls["prepare"] += 1
        return []

    def boom(*_args, **_kwargs):
        calls["whisperx"] += 1
        raise RuntimeError(
            "Could not load library libcudnn_ops_infer.so.8: cannot open shared object file"
        )

    def fake_faster(*_args, **_kwargs):
        calls["faster"] += 1
        return [
            DialogueSegment(
                id="seg_0000",
                start=0.0,
                end=1.0,
                text="hello",
                speaker="SPEAKER_00",
            )
        ]

    monkeypatch.setattr(transcribe, "prepare_asr_cuda_runtime", fake_prepare)
    monkeypatch.setattr(transcribe, "describe_cuda_asr_libs", lambda: "mock-cudnn-path")
    monkeypatch.setattr(transcribe, "_whisperx_transcribe", boom)
    monkeypatch.setattr(transcribe, "_faster_whisper_transcribe", fake_faster)

    with caplog.at_level("WARNING"):
        segments = transcribe._whisper_transcribe(vocals, settings, "en")

    assert [seg.text for seg in segments] == ["hello"]
    assert calls["whisperx"] == 1
    assert calls["faster"] == 1
    assert calls["prepare"] >= 2
    assert "CUDA/cuDNN library load failed" in caplog.text
    assert "mock-cudnn-path" in caplog.text


def test_faster_whisper_retries_cuda_library_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"")
    settings = get_settings(backend="auto", device="cuda", whisper_model="large-v3")
    attempts = {"n": 0}

    class FakeInfo:
        pass

    class FakeModel:
        def __init__(self, *_args, **_kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError(
                    "Could not load library libcudnn_ops.so.9: cannot open shared object file"
                )

        def transcribe(self, *_args, **_kwargs):
            segment = SimpleNamespace(
                start=0.1,
                end=0.8,
                text=" hello ",
                words=None,
                avg_logprob=-0.1,
                no_speech_prob=0.01,
                compression_ratio=1.1,
            )
            return [segment], FakeInfo()

    fake_module = SimpleNamespace(WhisperModel=FakeModel)
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", fake_module)
    monkeypatch.setattr(transcribe, "prepare_asr_cuda_runtime", lambda **_kwargs: [])
    monkeypatch.setattr(transcribe, "resolve_device", lambda _requested: "cuda")
    monkeypatch.setattr(transcribe, "unload", lambda _model: None)

    segments = transcribe._faster_whisper_transcribe(vocals, settings, "cuda", "en")
    assert attempts["n"] == 2
    assert segments[0].text == "hello"
