#!/usr/bin/env bash
# RunPod-compatible pod entrypoint. Matches official /start.sh SSH behaviour:
# PUBLIC_KEY is appended to ~/.ssh/authorized_keys and sshd starts on port 22.
set -euo pipefail

mkdir -p /workspace /workspace/models /workspace/data /run/sshd /root/.ssh
chmod 700 /root/.ssh

if [[ -n "${PUBLIC_KEY:-}" ]]; then
  echo "Setting up SSH..."
  echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  chmod 700 -R /root/.ssh

  if [[ ! -f /etc/ssh/ssh_host_rsa_key ]]; then
    ssh-keygen -t rsa -f /etc/ssh/ssh_host_rsa_key -q -N ''
  fi
  if [[ ! -f /etc/ssh/ssh_host_ecdsa_key ]]; then
    ssh-keygen -t ecdsa -f /etc/ssh/ssh_host_ecdsa_key -q -N ''
  fi
  if [[ ! -f /etc/ssh/ssh_host_ed25519_key ]]; then
    ssh-keygen -t ed25519 -f /etc/ssh/ssh_host_ed25519_key -q -N ''
  fi

  if command -v service >/dev/null 2>&1; then
    service ssh start
  else
    /usr/sbin/sshd
  fi
  echo "SSH ready on port 22"
else
  echo "PUBLIC_KEY is not set; sshd was not started and port 22 stays closed."
  echo "Set PUBLIC_KEY (RunPod startSsh) and restart the pod for SSH access."
fi

if [[ -f /pre_start.sh ]]; then
  echo "Running pre-start script..."
  bash /pre_start.sh
fi

echo "Pod Started"

if [[ -f /post_start.sh ]]; then
  echo "Running post-start script..."
  bash /post_start.sh
fi

# Keep the container alive so RunPod SSH / docker compose can exec in.
# Launch the UI with: bash /app/scripts/runpod_start.sh
sleep infinity
