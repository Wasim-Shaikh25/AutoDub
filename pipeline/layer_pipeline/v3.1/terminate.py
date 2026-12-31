#!/usr/bin/env python3
import json, os, sys, time, urllib.request
from pathlib import Path

KEY = os.environ["RUNPOD_API_KEY"]
D = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v31")

def gql(q, v=None):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q, "variables": v or {}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/4"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())

pid = sys.argv[1] if len(sys.argv) > 1 else (json.loads((D / "pod.json").read_text())["pod_id"] if (D / "pod.json").exists() else None)
if pid:
    r = gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pid})
    print(time.strftime("%H:%M:%S"), "terminating", pid, r, flush=True)
else:
    print(time.strftime("%H:%M:%S"), "no pod.json found; checking myself.pods", flush=True)

time.sleep(5)
m = gql("query { myself { clientBalance currentSpendPerHr pods { id costPerHr } } }")["data"]["myself"]
for p in m.get("pods") or []:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": p["id"]})
    time.sleep(3)
if m.get("pods"):
    m = gql("query { myself { clientBalance currentSpendPerHr pods { id costPerHr } } }")["data"]["myself"]
print(time.strftime("%H:%M:%S"), "after: balance", m["clientBalance"], "spend/hr", m["currentSpendPerHr"], "pods", m["pods"], flush=True)
(D / "terminate_verified.json").write_text(json.dumps(m, indent=2))
