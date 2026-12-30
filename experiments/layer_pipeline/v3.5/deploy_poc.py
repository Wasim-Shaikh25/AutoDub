#!/usr/bin/env python3
"""Launch ONE v3.5 POC pod, start 75m watchdog, upload all files, and kick off detached Phase 1 run."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

KEY = os.environ["RUNPOD_API_KEY"]
D = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35")

def gql(q, v=None):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q, "variables": v or {}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/3.5"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["data"]

# 1. Launch pod
subprocess.run([sys.executable, str(D / "launch_v35.py")], check=True)
pod_meta = json.loads((D / "pod_v35.json").read_text())
pid = pod_meta["pod_id"]

# 2. Start 75-minute watchdog immediately (hard cap <= $0.75 on A40)
subprocess.Popen(["bash", str(D / "watchdog75_v35.sh")], start_new_session=True)
print(f"[DEPLOY-POC] Started 75m watchdog for pod {pid}", flush=True)

# 3. Wait up to 420s for SSH public IP + port
ip, port = None, None
t0 = time.time()
while time.time() - t0 < 420:
    p = gql("query($id: String!) { pod(input: { podId: $id }) { desiredStatus runtime { ports { ip isIpPublic privatePort publicPort } } } }", {"id": pid})["pod"]
    rt = (p or {}).get("runtime") or {}
    for po in rt.get("ports") or []:
        if po.get("privatePort") == 22 and po.get("isIpPublic") and po.get("ip") and po.get("publicPort"):
            ip, port = po["ip"], str(po["publicPort"])
            break
    if ip and port:
        r = subprocess.run(
            ["ssh", "-n", "-i", "/home/box/.ssh/id_ed25519", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=10", "-p", port, f"root@{ip}", "echo SSH_READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"],
            capture_output=True, text=True, timeout=20
        )
        if r.returncode == 0 and "SSH_READY" in r.stdout:
            print(f"[DEPLOY-POC] SSH ready at root@{ip}:{port} in {time.time()-t0:.1f}s | GPU: {r.stdout.strip()}", flush=True)
            break
    if int(time.time() - t0) % 32 < 9:
        print(f"[WAIT {int(time.time()-t0)}s] status={(p or {}).get('desiredStatus')} ip={ip} port={port}", flush=True)
    time.sleep(8)
else:
    subprocess.run([sys.executable, str(D / "terminate_v35.py")], check=False)
    sys.exit("SSH never became ready within 420s; pod terminated.")

(D / "ssh_info_v35.json").write_text(json.dumps({"pod_id": pid, "ip": ip, "port": port}, indent=2))
ssh_opts = ["-i", "/home/box/.ssh/id_ed25519", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=30"]

# 4. Upload all scripts (including v35_baseline_compat.py!), anchors, and clips
subprocess.run(["ssh", *ssh_opts, "-p", port, f"root@{ip}", "mkdir -p /workspace/layer_test_v35/out"], check=True, timeout=30)
files_to_upload = [
    str(D / "layer_dub_v34.py"),
    str(D / "v35_baseline_compat.py"),
    str(D / "v35_emotion_and_chunking.py"),
    str(D / "v35_ledger.py"),
    str(D / "layer_dub_v35.py"),
    str(D / "compare_metadata_v35.py"),
    str(D / "run_poc_phase1.py"),
    str(D / "anchors_v35_cache.tar.gz"),
    "/workspace/autodub-k2/user_5min/layer_test/new_clip_2m09s.wav",
    "/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v3/dialogues_merged.json",
    "/workspace/autodub-k2/test3/clip3.wav",
    str(D / "ep10m/ep10m.wav"),
    str(D / "ep10m/dialogues_ep10m.json"),
]
t_up = time.time()
subprocess.run(["scp", *ssh_opts, "-P", port, *files_to_upload, f"root@{ip}:/workspace/layer_test_v35/"], check=True, timeout=300)
print(f"[DEPLOY-POC] Uploaded {len(files_to_upload)} files in {time.time()-t_up:.1f}s", flush=True)

# 5. Unpack anchors and launch detached Phase 1 run
remote_cmd = r'''
set -e
W=/workspace/layer_test_v35
export HF_HOME=/workspace/hf_cache
export TORCH_HOME=/workspace/torch_cache
mkdir -p "$HF_HOME" "$TORCH_HOME" "$W/out"
if [ ! -d "$W/anchors_v35_cache" ] && [ -f "$W/anchors_v35_cache.tar.gz" ]; then
  tar -xzf "$W/anchors_v35_cache.tar.gz" -C "$W"
fi
rm -f "$W/anchors_v35_cache/anchors_meta_v35.json"
nohup env HF_HOME=/workspace/hf_cache TORCH_HOME=/workspace/torch_cache python3 -u "$W/run_poc_phase1.py" > "$W/poc_phase1.log" 2>&1 < /dev/null &
echo $! > "$W/poc_phase1.pid"
sleep 2
cat "$W/poc_phase1.pid"
head -n 15 "$W/poc_phase1.log" || true
'''
r = subprocess.run(["ssh", *ssh_opts, "-p", port, f"root@{ip}", remote_cmd], capture_output=True, text=True, timeout=60)
print("[DEPLOY-POC] Detached Phase 1 started! Exit:", r.returncode)
print(r.stdout)
if r.stderr:
    print("STDERR:", r.stderr)
