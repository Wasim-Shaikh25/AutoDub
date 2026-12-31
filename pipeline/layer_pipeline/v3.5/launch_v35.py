#!/usr/bin/env python3
"""Launch our dedicated AutoDub v3.5 pod (NEVER touches any existing pod like PR #32!)."""
import json, os, sys, time, urllib.request
from pathlib import Path

KEY = os.environ["RUNPOD_API_KEY"]
PUB = Path("/home/box/.ssh/id_ed25519.pub").read_text().strip()
D = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35")

def gql(q, v=None):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q, "variables": v or {}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/3.5"},
        method="POST",
    )
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=60).read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}")
    if d.get("errors"):
        raise RuntimeError("; ".join(x.get("message", "?") for x in d["errors"]))
    return d["data"]

M = """mutation($input: PodFindAndDeployOnDemandInput!) { podFindAndDeployOnDemand(input: $input) { id costPerHr machine { gpuDisplayName } } }"""

attempts = [
    ("NVIDIA A40", "SECURE"),
    ("NVIDIA RTX A6000", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA RTX PRO 4000 Blackwell", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA A100-SXM4-80GB", "COMMUNITY"),
]

cur = gql("query { myself { pods { id name } clientBalance currentSpendPerHr } }")["myself"]
print("balance before:", cur["clientBalance"], "spend/hr:", cur["currentSpendPerHr"], "existing pods (untouched):", cur["pods"], flush=True)

for round_i in range(3):
    for gpu, cloud in attempts:
        inp = dict(
            cloudType=cloud,
            gpuCount=1,
            gpuTypeId=gpu,
            name="autodub-layer-v35",
            imageName="ghcr.io/wasim-shaikh25/autodub:latest",
            containerDiskInGb=30,
            volumeInGb=50,
            volumeMountPath="/workspace",
            ports="22/tcp",
            minVcpuCount=4,
            minMemoryInGb=16,
            supportPublicIp=True,
            startSsh=True,
            env=[{"key": "PUBLIC_KEY", "value": PUB}],
        )
        t0 = time.time()
        try:
            pod = gql(M, {"input": inp})["podFindAndDeployOnDemand"]
        except Exception as e:
            print(f"{time.strftime('%H:%M:%S')} {gpu} / {cloud}: {e}", flush=True)
            continue
        if not pod:
            continue
        cost = pod["costPerHr"]
        print(f"{time.strftime('%H:%M:%S')} CREATED {pod['id']} {gpu} / {cloud} $" + f"{cost}/hr epoch={t0:.0f}", flush=True)
        (D / "pod_v35.json").write_text(json.dumps({
            "pod_id": pod["id"], "gpu": gpu, "cloud": cloud,
            "cost": cost, "t_created": t0, "balance_before": cur["clientBalance"],
        }, indent=2))
        sys.exit(0)
    if round_i < 2:
        time.sleep(8)
sys.exit("NO POD CREATED")
