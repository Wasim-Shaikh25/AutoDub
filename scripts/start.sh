#!/usr/bin/env bash
# RunPod-compatible pod entrypoint. Matches official /start.sh SSH behaviour:
# PUBLIC_KEY is appended to authorized_keys, sshd starts on port 22, and
# container env (including RUNPOD_*) is exported into SSH sessions.
set -euo pipefail

SSH_HOME="${AUTODUB_SSH_HOME:-/root}"
SSH_DIR="${SSH_HOME}/.ssh"
BASHRC="${SSH_HOME}/.bashrc"
RP_ENVIRONMENT_FILE="${AUTODUB_RP_ENVIRONMENT:-/etc/rp_environment}"
PROFILE_FILE="${AUTODUB_PROFILE:-/etc/profile}"
PROFILE_D_FILE="${AUTODUB_PROFILE_D:-/etc/profile.d/autodub-rp-environment.sh}"
ETC_ENVIRONMENT_FILE="${AUTODUB_ETC_ENVIRONMENT:-/etc/environment}"
WORKSPACE_ROOT="${AUTODUB_WORKSPACE:-/workspace}"
SSHD_RUN_DIR="${AUTODUB_SSHD_RUN_DIR:-/run/sshd}"
HOST_KEY_DIR="${AUTODUB_HOST_KEY_DIR:-/etc/ssh}"
EXPORT_SCRIPT="${AUTODUB_EXPORT_SCRIPT:-/app/scripts/export_rp_environment.py}"

mkdir -p "${WORKSPACE_ROOT}" "${WORKSPACE_ROOT}/models" "${WORKSPACE_ROOT}/data" \
  "${SSHD_RUN_DIR}" "${SSH_DIR}"
chmod 700 "${SSH_DIR}"

export_env_vars() {
  echo "Exporting environment variables..."
  local exporter="${EXPORT_SCRIPT}"
  if [[ ! -f "${exporter}" ]]; then
    exporter="$(dirname "$0")/export_rp_environment.py"
  fi
  if [[ ! -f "${exporter}" ]]; then
    exporter="/app/scripts/export_rp_environment.py"
  fi
  python3 "${exporter}" \
    "${RP_ENVIRONMENT_FILE}" \
    "${BASHRC}" \
    "${PROFILE_FILE}" \
    "${PROFILE_D_FILE}" \
    "${ETC_ENVIRONMENT_FILE}"
}

setup_ssh() {
  if [[ -n "${PUBLIC_KEY:-}" ]]; then
    echo "Setting up SSH..."
    echo "$PUBLIC_KEY" >> "${SSH_DIR}/authorized_keys"
    chmod 600 "${SSH_DIR}/authorized_keys"
    chmod 700 -R "${SSH_DIR}"

    if [[ ! -f "${HOST_KEY_DIR}/ssh_host_rsa_key" ]]; then
      ssh-keygen -t rsa -f "${HOST_KEY_DIR}/ssh_host_rsa_key" -q -N '' || echo "RSA host key generation failed" >&2
    fi
    if [[ ! -f "${HOST_KEY_DIR}/ssh_host_ecdsa_key" ]]; then
      ssh-keygen -t ecdsa -f "${HOST_KEY_DIR}/ssh_host_ecdsa_key" -q -N '' || echo "ECDSA host key generation failed" >&2
    fi
    if [[ ! -f "${HOST_KEY_DIR}/ssh_host_ed25519_key" ]]; then
      ssh-keygen -t ed25519 -f "${HOST_KEY_DIR}/ssh_host_ed25519_key" -q -N '' || echo "ED25519 host key generation failed" >&2
    fi

    # sshd returning non-zero must not kill PID 1 and crash-loop the pod.
    if command -v service >/dev/null 2>&1; then
      if ! service ssh start; then
        echo "sshd failed to start" >&2
      fi
    elif ! /usr/sbin/sshd; then
      echo "sshd failed to start" >&2
    fi
    echo "SSH setup finished"
  else
    echo "PUBLIC_KEY is not set; sshd was not started and port 22 stays closed."
    echo "Set PUBLIC_KEY (RunPod startSsh) and restart the pod for SSH access."
  fi
}

if [[ -f /pre_start.sh ]]; then
  echo "Running pre-start script..."
  bash /pre_start.sh || echo "pre_start.sh failed" >&2
fi

echo "Pod Started"

# Export before sshd so the first SSH session already sees RUNPOD_* / CUDA env.
export_env_vars
setup_ssh

echo "Start script(s) finished, Pod is ready to use."

if [[ -f /post_start.sh ]]; then
  echo "Running post-start script..."
  bash /post_start.sh || echo "post_start.sh failed" >&2
fi

# Keep the container alive so RunPod SSH / docker compose can exec in.
# Launch the UI with: bash /app/scripts/runpod_start.sh
exec sleep infinity
