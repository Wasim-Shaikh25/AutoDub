#!/usr/bin/env python3
"""Terminate ONLY our own clip3 pod — never touch any other pod!"""
import json, os, sys, time, urllib.request
from pathlib import Path

KEY = os.environ["RUNPOD_API_KEY"]
D = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v33")

def gql(q, v=None):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q, "variables": v or {}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/3.3"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())

pid = sys.argv[1] if len(sys.argv) > 1 else (json.loads((D / "pod_clip3.json").read_text())["pod_id"] if (D / "pod_clip3.json").exists() else None)
if pid:
    r = gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pid})
    print(time.strftime("%H:%M:%S"), "terminating ONLY our pod", pid, r, flush=True)
time.sleep(5)
m = gql("query { myself { clientBalance currentSpendPerHr pods { id name costPerHr } } }")["data"]["myself"]
still_ours = [p for p in (m.get("pods") or []) if p["id"] == pid]
if still_ours:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pid})
    time.sleep(4)
    m = gql("query { myself { clientBalance currentSpendPerHr pods { id name costPerHr } } }")["data"]["myself"]
print(time.strftime("%H:%M:%S"), "after: balance", m["clientBalance"], "spend/hr", m["currentSpendPerHr"], "pods", m["pods"], flush=True)
(D / "terminate_verified_clip3.json").write_text(json.dumps(m, indent=2))
