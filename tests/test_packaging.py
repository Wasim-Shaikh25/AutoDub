from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_DOCKERFILE_INSTRUCTIONS = {
    "FROM",
    "RUN",
    "CMD",
    "LABEL",
    "MAINTAINER",
    "EXPOSE",
    "ENV",
    "ADD",
    "COPY",
    "ENTRYPOINT",
    "VOLUME",
    "USER",
    "WORKDIR",
    "ARG",
    "ONBUILD",
    "STOPSIGNAL",
    "HEALTHCHECK",
    "SHELL",
}
_HEREDOC_START = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_SHELL_AFTER_HEREDOC = re.compile(r"^(&&|\|\||\||;)")


def dockerfile_heredoc_parse_errors(text: str) -> list[str]:
    """Return Dockerfile parse bugs caused by content after a heredoc terminator."""
    lines = text.splitlines()
    errors: list[str] = []
    index = 0
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        match = _HEREDOC_START.search(raw)
        if match is None:
            index += 1
            continue
        delimiter = match.group(2)
        opener = stripped.split(None, 1)[0].upper()
        if opener != "RUN":
            errors.append(
                f"line {index + 1}: heredoc {delimiter} must start in its own RUN instruction"
            )
        elif "&&" in raw.split("<<", 1)[0] or raw.rstrip().endswith("\\"):
            errors.append(
                f"line {index + 1}: heredoc {delimiter} must be the only command in its RUN"
            )
        index += 1
        terminated = False
        while index < len(lines):
            if lines[index] == delimiter or lines[index].strip() == delimiter:
                terminated = True
                index += 1
                next_index = index
                while next_index < len(lines) and (
                    not lines[next_index].strip() or lines[next_index].lstrip().startswith("#")
                ):
                    next_index += 1
                if next_index < len(lines):
                    nxt = lines[next_index].lstrip()
                    if _SHELL_AFTER_HEREDOC.match(nxt):
                        errors.append(
                            f"line {next_index + 1}: {nxt.split(None, 1)[0]} follows heredoc terminator {delimiter}"
                        )
                    else:
                        instruction = nxt.split(None, 1)[0].upper()
                        if instruction not in _DOCKERFILE_INSTRUCTIONS:
                            errors.append(
                                f"line {next_index + 1}: expected a Dockerfile instruction after heredoc {delimiter}, got {nxt!r}"
                            )
                break
            index += 1
        if not terminated:
            errors.append(f"unterminated heredoc {delimiter}")
    return errors


def test_dockerfile_installs_deps_before_copying_source():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copy_pyproject = text.index("COPY pyproject.toml")
    copy_src = text.index("COPY src ./src")
    pin_torch = text.index("torch==2.6.0")
    assert copy_pyproject < pin_torch < copy_src
    assert "chatterbox-tts==0.1.7" in text
    assert "torchaudio==2.6.0" in text
    assert "torchvision==0.21.0" in text
    assert "numpy>=1.26,<2.0" in text
    assert "diffusers==0.29.0" in text
    assert "whisperx==3.3.1" in text
    assert "--no-deps" in text
    assert "import chatterbox" in text
    assert "import whisperx" in text
    assert "whisperx optional install skipped" not in text
    assert "|| true" not in text
    assert "download.pytorch.org/whl/cu124" in text
    assert "ctranslate2>=4.5.0,<5" in text
    assert "ctranslate2==4.4.0" not in text
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1" in text
    assert "nvidia/cudnn/lib" in text
    assert "nvidia/cublas/lib" in text
    assert "libcudnn_ops.so.9" in text
    assert "libcublas.so.12" in text
    assert "nvidia-cudnn-cu12==9.1.0.70" in text
    assert "nvidia-cudnn-cu13" in text
    assert "libcudnn.so.9.1" in text
    assert "libcudnn.so.9.2" in text
    assert "-cu13" in text
    assert "ffmpeg" in text
    assert text.count("FROM ") == 1
    assert "CMD [\"/start.sh\"]" in text


def test_pyproject_pins_compatible_gpu_stack():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "torch==2.6.0" in text
    assert "torchaudio==2.6.0" in text
    assert "torchvision==0.21.0" in text
    assert "numpy>=1.26,<2.0" in text
    assert "chatterbox-tts==0.1.7" in text
    assert "diffusers==0.29.0" in text
    assert "transformers==5.2.0" in text
    assert "whisperx==3.3.1" in text
    assert "ctranslate2>=4.5.0,<5" in text
    assert "ctranslate2==4.4.0" not in text


def test_dockerfile_heredocs_parse_as_separate_run_instructions():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    errors = dockerfile_heredoc_parse_errors(text)
    assert errors == []
    assert "python - <<'PY'" in text
    assert "\nPY\n    &&" not in text
    assert "\nPY\n&&" not in text


def test_dockerfile_heredoc_parser_rejects_continuation_after_terminator():
    broken = "\n".join(
        [
            "FROM scratch",
            "RUN python - <<'PY'",
            "print('one')",
            "PY",
            "    && python - <<'PY'",
            "print('two')",
            "PY",
        ]
    )
    errors = dockerfile_heredoc_parse_errors(broken)
    assert errors
    assert any("&& follows heredoc terminator PY" in error for error in errors)


def test_ci_runs_pytest_before_publish_and_on_pull_request():
    text = (ROOT / ".github/workflows/docker-publish.yml").read_text(encoding="utf-8")
    assert "pull_request:" in text
    assert "pytest" in text
    assert "tests/test_asr_cuda_runtime.py" in text
    assert "needs: test" in text
    assert "Validate Dockerfile syntax" in text
    assert "docker buildx build --check" in text
    assert "test_dockerfile_heredocs_parse_as_separate_run_instructions" in text
    assert "test_dockerfile_stays_on_slim_runtime_stack" in text
    assert "check_image_size.sh" in text
    assert "MAX_COMPRESSED_GB" in text
    assert "Report and guard image size" in text
    test_pos = text.index("pytest")
    check_pos = text.index("Validate Dockerfile syntax")
    size_pos = text.index("Report and guard image size")
    push_pos = text.index("Push image")
    assert test_pos < check_pos < size_pos < push_pos


def test_dockerfile_stays_on_slim_runtime_stack():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04" in text
    assert "cuda12.4.1-devel" not in text
    assert "runpod/pytorch" not in text
    assert text.count("FROM ") == 1
    torch_runs = [
        block
        for block in text.split("\nRUN ")
        if "torch==2.6.0" in block
    ]
    assert len(torch_runs) == 1, "PyTorch must be installed in a single RUN layer"
    assert "docker_gpu_setup.py" in text
    assert "constraints-gpu.txt" in text
    assert "openssh-server" in text
    assert "COPY scripts/start.sh /start.sh" in text
    setup = (ROOT / "scripts/docker_gpu_setup.py").read_text(encoding="utf-8")
    assert "nvidia-cudnn-cu12==9.1.0.70" in setup
    assert "--force-reinstall" in setup
    start = (ROOT / "scripts/start.sh").read_text(encoding="utf-8")
    assert "PUBLIC_KEY" in start
    assert "authorized_keys" in start
    assert "sshd" in start or "service ssh start" in start
    assert "sleep infinity" in start


def test_dockerignore_excludes_local_artifacts():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for required in (
        ".git",
        ".github",
        "tests",
        "docs",
        "data",
        "models",
        "outputs",
        "work",
        ".venv",
        "__pycache__",
        "*.mp4",
        "*.wav",
    ):
        assert required in text, required
    assert "!README.md" in text


def test_image_size_guardrail_script_is_executable_policy():
    text = (ROOT / "scripts/check_image_size.sh").read_text(encoding="utf-8")
    assert "MAX_COMPRESSED_GB" in text
    assert "IMAGE SIZE GUARDRAIL FAILED" in text
    workflow = (ROOT / ".github/workflows/docker-publish.yml").read_text(encoding="utf-8")
    assert "gzip" in workflow or "check_image_size.sh" in workflow
    assert "zstd" not in workflow.lower() or "do not" in workflow.lower()


def test_runpod_requires_successful_cache_and_has_no_lipsync():
    start = (ROOT / "scripts/runpod_start.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in start
    assert "AUTODUB_LIPSYNC" not in start
    assert "musetalk" not in start.lower()
    assert "touch \"$MODELS/.autodub_cache_ready\"" in start
    assert "|| echo \"Model cache step reported a warning\"" not in start
