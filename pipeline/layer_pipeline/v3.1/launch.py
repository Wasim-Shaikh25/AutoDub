#!/usr/bin/env python3
import json, os, sys, time, urllib.request
from pathlib import Path

KEY = os.environ["RUNPOD_API_KEY"]
PUB = Path("/home/box/.ssh/id_ed25519.pub").read_text().strip()
D = "/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v31"

def gql(q, v=None):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q, "variables": v or {}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/4"},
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
    ("NVIDIA RTX 4000 Ada Generation", "COMMUNITY"),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE"),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
]

cur = gql("query { myself { pods { id } clientBalance currentSpendPerHr } }")["myself"]
if cur["pods"]:
    sys.exit(f"Existing pods present: {cur['pods']}; not creating another.")
print("balance before:", cur["clientBalance"], "spend/hr:", cur["currentSpendPerHr"], flush=True)

for round_i in range(3):
    for gpu, cloud in attempts:
        inp = dict(
            cloudType=cloud,
            gpuCount=1,
            gpuTypeId=gpu,
            name="autodub-layer-v4-2m09s",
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
        print(f"{time.strftime('%H:%M:%S')} CREATED {pod['id']} {gpu} / {cloud} " + "$" + f"{cost}/hr epoch={t0:.0f}", flush=True)
        Path(D + "/pod.json").write_text(json.dumps({
            "pod_id": pod["id"],
            "gpu": gpu,
            "cloud": cloud,
            "cost": cost,
            "t_created": t0,
            "balance_before": cur["clientBalance"],
        }, indent=2))
        sys.exit(0)
    if round_i < 2:
        print("No GPU in round", round_i + 1, "retrying in 10s...", flush=True)
        time.sleep(10)
sys.exit("NO POD CREATED")
