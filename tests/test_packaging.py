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
    assert "mode=min" in text
    assert "type=oci,dest=" in text
    assert "skopeo copy" in text
    assert "Detect Docker-relevant changes" in text
    assert "cache-to: type=gha,mode=max" not in text
    assert "load: true" not in text
    test_pos = text.index("pytest")
    check_pos = text.index("Validate Dockerfile syntax")
    size_pos = text.index("Report and guard image size")
    push_pos = text.index("Push image")
    assert test_pos < check_pos < size_pos < push_pos
    assert text.count("docker/build-push-action") == 1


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
    assert "/etc/rp_environment" in start
    assert "export_rp_environment.py" in start
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "/etc/profile.d/autodub-rp-environment.sh" in dockerfile
    assert "scripts/deadsnakes.asc" in dockerfile
    assert "keyserver.ubuntu.com" not in dockerfile
    key = (ROOT / "scripts/deadsnakes.asc").read_text(encoding="utf-8")
    assert "BEGIN PGP PUBLIC KEY BLOCK" in key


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
    assert "check_image_size.sh" in workflow
    assert "zstd" not in workflow.lower() or "do not" in workflow.lower()


def test_start_sh_exports_runpod_env_and_installs_public_key(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh_home = tmp_path / "root"
    host_keys = tmp_path / "ssh"
    workspace = tmp_path / "workspace"
    sshd_run = tmp_path / "sshd"
    rp_env = tmp_path / "rp_environment"
    profile = tmp_path / "profile"
    profile_d = tmp_path / "profile.d.sh"
    etc_environment = tmp_path / "environment"
    for name, body in {
        "sleep": "#!/bin/sh\nexit 0\n",
        "service": "#!/bin/sh\necho \"service $*\"\nexit 1\n",
        "ssh-keygen": (
            "#!/bin/sh\n"
            "out=\"\"\n"
            "while [ $# -gt 0 ]; do\n"
            "  if [ \"$1\" = \"-f\" ]; then out=\"$2\"; shift; fi\n"
            "  shift\n"
            "done\n"
            "mkdir -p \"$(dirname \"$out\")\"\n"
            "printf 'host-key\\n' > \"$out\"\n"
        ),
    }.items():
        path = bindir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    env = {
        **dict(**{k: v for k, v in __import__("os").environ.items()}),
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(ssh_home),
        "PUBLIC_KEY": "ssh-ed25519 AAAATESTKEY autodub-test",
        "RUNPOD_POD_ID": "pod123",
        "RUNPOD_API_KEY": "rk_test",
        "AUTODUB_SSH_HOME": str(ssh_home),
        "AUTODUB_RP_ENVIRONMENT": str(rp_env),
        "AUTODUB_PROFILE": str(profile),
        "AUTODUB_PROFILE_D": str(profile_d),
        "AUTODUB_ETC_ENVIRONMENT": str(etc_environment),
        "AUTODUB_WORKSPACE": str(workspace),
        "AUTODUB_SSHD_RUN_DIR": str(sshd_run),
        "AUTODUB_HOST_KEY_DIR": str(host_keys),
        "AUTODUB_EXPORT_SCRIPT": str(ROOT / "scripts/export_rp_environment.py"),
        "HF_HOME": "/workspace/models/hf",
        "LD_LIBRARY_PATH": "/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib",
        "AUTODUB_MODELS_DIR": "/workspace/models",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "AUTODUB_QUOTE_TEST": 'a b"c$d',
        "PWD": "/app",
        "SHLVL": "1",
        "OLDPWD": "/tmp",
        "BASH_ENV": "/tmp/should-not-export",
    }
    import subprocess

    result = subprocess.run(
        ["bash", str(ROOT / "scripts/start.sh")],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "sshd failed to start" in result.stderr
    authorized = (ssh_home / ".ssh" / "authorized_keys").read_text(encoding="utf-8")
    assert "ssh-ed25519 AAAATESTKEY autodub-test" in authorized
    exported = rp_env.read_text(encoding="utf-8")
    assert "export RUNPOD_POD_ID=" in exported
    assert "export RUNPOD_API_KEY=" in exported
    assert "export HF_HOME=" in exported
    assert "export LD_LIBRARY_PATH=" in exported
    assert "export AUTODUB_MODELS_DIR=" in exported
    assert "PUBLIC_KEY" not in exported
    assert "PWD=" not in exported
    assert "SHLVL=" not in exported
    assert "OLDPWD=" not in exported
    assert "BASH_ENV=" not in exported
    assert oct(rp_env.stat().st_mode & 0o777) == "0o600"
    bashrc = (ssh_home / ".bashrc").read_text(encoding="utf-8")
    assert str(rp_env) in bashrc
    assert str(rp_env) in profile.read_text(encoding="utf-8")
    assert str(rp_env) in profile_d.read_text(encoding="utf-8")
    etc_env = etc_environment.read_text(encoding="utf-8")
    assert "BASH_ENV=" not in etc_env
    assert "PWD=" not in etc_env
    assert "RUNPOD_POD_ID=" in etc_env
    assert "HF_HOME=" in etc_env
    assert "AUTODUB_MODELS_DIR=" in etc_env
    assert "LD_LIBRARY_PATH=" in etc_env
    sourced = subprocess.run(
        [
            "bash",
            "-c",
            f"source {rp_env}; printf '%s\\n%s\\n%s' \"$RUNPOD_POD_ID\" \"$RUNPOD_API_KEY\" \"$AUTODUB_QUOTE_TEST\"",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert sourced.stdout.splitlines() == ["pod123", "rk_test", 'a b"c$d']
    override = subprocess.run(
        [
            "bash",
            "-c",
            f"RUNPOD_POD_ID=keep-me; source {rp_env}; printf '%s' \"$RUNPOD_POD_ID\"",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert override.stdout == "keep-me"


def test_runpod_requires_successful_cache_and_has_no_lipsync():
    start = (ROOT / "scripts/runpod_start.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in start
    assert "AUTODUB_LIPSYNC" not in start
    assert "musetalk" not in start.lower()
    assert "touch \"$MODELS/.autodub_cache_ready\"" in start
    assert "|| echo \"Model cache step reported a warning\"" not in start
