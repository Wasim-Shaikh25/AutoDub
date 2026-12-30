#!/usr/bin/env python3
"""RunPod runner for AutoDub v3.4 dual-clip (clip3 + 2m09s) on our existing pod c17zl1wyn5iqkk."""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

BASE = Path("/workspace/autodub-k2/user_5min/layer_test")
OUT = BASE / "runpod_layer_v33"
OUT_ART = OUT / "out"
OUT_ART.mkdir(parents=True, exist_ok=True)
SSH_KEY = "/home/box/.ssh/id_ed25519"
KEY = os.environ["RUNPOD_API_KEY"]

def gql(q, v=None):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q, "variables": v or {}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/3.4"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())

def get_ssh(pod_id):
    r = gql("query($id: String!) { pod(input: { podId: $id }) { id runtime { ports { ip isIpPublic privatePort publicPort } } } }", {"id": pod_id})
    for p in (((r.get("data") or {}).get("pod") or {}).get("runtime") or {}).get("ports") or []:
        if p.get("privatePort") == 22 and p.get("isIpPublic"):
            return p["ip"], str(p["publicPort"])
    return None, None

def ssh_out(ssh_opts, port, ip, cmd, timeout=30):
    try:
        res = subprocess.run(["ssh", "-n", *ssh_opts, "-p", port, f"root@{ip}", cmd], capture_output=True, text=True, timeout=timeout, check=False)
        return res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"

def main():
    t0 = time.time()
    pod_info = json.loads((OUT / "pod_clip3.json").read_text())
    pod_id = pod_info["pod_id"]
    wd = None
    ssh_opts = ["-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    scp_opts = ["-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=15"]
    try:
        ip = port = None
        t_wait = time.time()
        while time.time() - t_wait < 420:
            ip, port = get_ssh(pod_id)
            if ip and port:
                rc, out, _ = ssh_out(ssh_opts, port, ip, "echo SSH_READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=20)
                if rc == 0 and "SSH_READY" in out:
                    print(f"[RUNNER] SSH ready on {pod_id} ({ip}:{port}) in {time.time()-t0:.1f}s | {out.strip().splitlines()[-1]}", flush=True)
                    break
            time.sleep(8)
        else:
            raise RuntimeError("SSH did not come online within 420s")

        t_ssh = time.time()
        wd = subprocess.Popen(["bash", str(OUT / "watchdog35_v34.sh")], start_new_session=True)
        ssh_out(ssh_opts, port, ip, "mkdir -p /workspace/layer_test_v34/out", timeout=30)
        subprocess.run([
            "scp", *scp_opts, "-P", port,
            "/workspace/autodub-k2/test3/clip3.wav",
            str(BASE / "new_clip_2m09s.wav"),
            str(BASE / "runpod_layer_v3/dialogues_merged.json"),
            str(OUT / "layer_dub_v34.py"),
            str(OUT / "compare_metadata_v33.py"),
            str(OUT / "start_v34_dual.sh"),
            f"root@{ip}:/workspace/layer_test_v34/",
        ], timeout=180, check=True)

        rc, pid_s, err_s = ssh_out(ssh_opts, port, ip, "chmod +x /workspace/layer_test_v34/start_v34_dual.sh && bash /workspace/layer_test_v34/start_v34_dual.sh && cat /workspace/layer_test_v34/pod_v34.pid", timeout=25)
        if rc != 0:
            raise RuntimeError(f"Launch failed: {err_s}")
        print(f"[RUNNER] v3.4 dual-clip started PID={pid_s.strip()}", flush=True)

        log_p, exit_p = "/workspace/layer_test_v34/pod_v34.log", "/workspace/layer_test_v34/pod_v34.exit"
        last_lines = 0
        exit_code = None
        while time.time() - t_ssh < 2000:
            time.sleep(15)
            rc, pout, _ = ssh_out(ssh_opts, port, ip, f"if [ -f {exit_p} ]; then echo EXIT:$(cat {exit_p}); else echo RUNNING; fi; wc -l < {log_p} 2>/dev/null || echo 0; tail -n +{last_lines+1} {log_p} 2>/dev/null | grep -v 'it/s' | grep -v '%|' | head -n 60", timeout=25)
            if rc != 0:
                continue
            pl = pout.splitlines()
            if len(pl) >= 2:
                st = pl[0].strip()
                try: cur = int(pl[1].strip())
                except ValueError: cur = last_lines
                for l in pl[2:]:
                    if l.strip(): print("[POD]", l, flush=True)
                last_lines = max(last_lines, cur)
                if st.startswith("EXIT:"):
                    exit_code = int(st.split(":", 1)[1].strip() or "1")
                    print(f"[RUNNER] v3.4 dual exited code={exit_code} after {time.time()-t_ssh:.1f}s GPU wall", flush=True)
                    break

        subprocess.run(["scp", *scp_opts, "-P", port, f"root@{ip}:{log_p}", str(OUT / "pod_v34.log")], timeout=60, check=False)
        subprocess.run(["scp", *scp_opts, "-r", "-P", port, f"root@{ip}:/workspace/layer_test_v34/out/.", str(OUT_ART) + "/"], timeout=240, check=False)
        if exit_code not in (0, None):
            raise RuntimeError(f"v3.4 dual failed exit={exit_code}")
    finally:
        subprocess.run([sys.executable, str(OUT / "terminate_clip3.py")], timeout=90, check=False)
        if wd is not None:
            try: os.killpg(os.getpgid(wd.pid), signal.SIGTERM)
            except Exception: pass
        print(f"[RUNNER] Finished total {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
