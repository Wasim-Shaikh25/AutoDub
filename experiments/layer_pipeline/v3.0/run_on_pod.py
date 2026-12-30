#!/usr/bin/env python3
"""End-to-end RunPod runner for v3 4-layer audio+subtitles dubbing test with strict 15-min cap."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path("/workspace/autodub-k2/user_5min/layer_test")
OUT = BASE / "runpod_layer_v3"
KEY = os.environ["RUNPOD_API_KEY"]
SSH_KEY = "/home/box/.ssh/id_ed25519"
HARD_CAP_S = 880


def gql(q):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/1"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["data"]


def wait_ssh(pod_id: str, t0: float):
    print(f"[RUNNER] Waiting for pod {pod_id} SSH...", flush=True)
    while time.time() - t0 < 360:
        d = gql(f'query {{ pod(input: {{podId: "{pod_id}"}}) {{ runtime {{ ports {{ ip isIpPublic privatePort publicPort type }} }} }} }}')
        rt = (d.get("pod") or {}).get("runtime") or {}
        for p in (rt.get("ports") or []):
            if p.get("privatePort") == 22 and p.get("ip") and p.get("publicPort"):
                ip, port = p["ip"], str(p["publicPort"])
                r = subprocess.run(
                    ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=5",
                     "-o", "BatchMode=yes", "-p", port, f"root@{ip}", "echo ready"],
                    capture_output=True, text=True, timeout=15
                )
                if r.returncode == 0 and "ready" in r.stdout:
                    print(f"[RUNNER] SSH ready at {ip}:{port} after {time.time() - t0:.1f}s", flush=True)
                    return ip, port
        time.sleep(5)
    raise TimeoutError("Pod SSH did not become ready in time")


def run_cmd(cmd, timeout=600):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {' '.join(cmd)}")


def main():
    t0 = time.time()
    (OUT / "out").mkdir(parents=True, exist_ok=True)
    wd = None
    pod_created = False
    try:
        # 1. Launch pod
        run_cmd([sys.executable, str(OUT / "launch.py")], timeout=180)
        pod_created = True
        pod_info = json.loads((OUT / "pod.json").read_text())
        pod_id = pod_info["pod_id"]

        # 2. Start 15-min hard watchdog
        wd = subprocess.Popen(
            ["bash", str(OUT / "watchdog15.sh")],
            start_new_session=True,
        )

        # 3. Wait for SSH
        ip, port = wait_ssh(pod_id, t0)
        ssh_opts = [
            "-i", SSH_KEY,
            "-o", "StrictHostKeyChecking=no",
            "-o", "ServerAliveInterval=20",
        ]

        # 4. Upload inputs
        run_cmd(["ssh", *ssh_opts, "-p", port, f"root@{ip}", "mkdir -p /workspace/layer_test_v3/out"], timeout=30)
        run_cmd([
            "scp", *ssh_opts, "-P", port,
            str(BASE / "new_clip_2m09s.wav"),
            str(OUT / "dialogues_merged.json"),
            str(OUT / "layer_dub_v3.py"),
            f"root@{ip}:/workspace/layer_test_v3/"
        ], timeout=120)

        # 5. Run layer_dub_v3.py on GPU
        remaining = max(120, int(HARD_CAP_S - (time.time() - t0) - 60))
        print(f"[RUNNER] Running layer_dub_v3.py on GPU (timeout={remaining}s)...", flush=True)
        run_cmd([
            "ssh", *ssh_opts, "-p", port, f"root@{ip}",
            "python3 -u /workspace/layer_test_v3/layer_dub_v3.py /workspace/layer_test_v3"
        ], timeout=remaining)

        # 6. Download artifacts
        print("[RUNNER] Downloading artifacts...", flush=True)
        run_cmd([
            "scp", *ssh_opts, "-P", port,
            f"root@{ip}:/workspace/layer_test_v3/out/layered_dub_v3.wav",
            f"root@{ip}:/workspace/layer_test_v3/out/dubbed_fg_vocals_v3.wav",
            f"root@{ip}:/workspace/layer_test_v3/out/no_vocals.wav",
            f"root@{ip}:/workspace/layer_test_v3/out/layered_dub_v3.srt",
            f"root@{ip}:/workspace/layer_test_v3/out/layered_sync_report_v3.json",
            str(OUT / "out") + "/"
        ], timeout=120)
        print(f"[RUNNER] Artifacts downloaded in {time.time() - t0:.1f}s total", flush=True)

    finally:
        if pod_created:
            print("[RUNNER] Terminating pod in finally block...", flush=True)
            subprocess.run([sys.executable, str(OUT / "terminate.py")], timeout=90, check=False)
        if wd is not None:
            try:
                os.killpg(os.getpgid(wd.pid), signal.SIGTERM)
            except Exception:
                pass
        print(f"[RUNNER] Finished after {time.time() - t0:.1f}s wall time", flush=True)


if __name__ == "__main__":
    main()
