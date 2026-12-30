import json, os, sys, urllib.request, time
KEY = os.environ["RUNPOD_API_KEY"]
D = "/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v3"
def gql(q):
    req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": q}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "User-Agent": "autodub/1"}, method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=60).read())
pid = sys.argv[1] if len(sys.argv) > 1 else json.load(open(D + "/pod.json"))["pod_id"]
pods = gql("query { myself { pods { id } } }")["data"]["myself"]["pods"]
if any(p["id"] == pid for p in pods):
    print(time.strftime("%H:%M:%S"), "terminating", pid, gql('mutation { podTerminate(input: {podId: "%s"}) }' % pid), flush=True)
else:
    print(time.strftime("%H:%M:%S"), pid, "already gone", flush=True)
time.sleep(5)
m = gql("query { myself { clientBalance currentSpendPerHr pods { id costPerHr } } }")["data"]["myself"]
print(time.strftime("%H:%M:%S"), "after: balance", m["clientBalance"], "spend/hr", m["currentSpendPerHr"], "pods", m["pods"], flush=True)
