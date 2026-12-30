# Retrieving output files from a RunPod pod (ready-to-use, verified against RunPod docs 2026-12-31)

Why this exists: twice this session (dash/party run, then the item-43 A/B run), the dubbed
`.wav`/`.srt` output could not be retrieved before the pod was terminated, because `exec-pod`'s
result channel is text-only and a multi-MB file's base64 encoding blows past it. This is the
fix: use RunPod's own HTTP proxy, which has no such size limit.

## The one rule that matters: expose the port AT CREATE TIME

Adding an HTTP port to a pod that is already running **restarts the pod and wipes any data not
in `/workspace`**. So the port must be requested in the `create-pod` call itself, before the pod
exists -- not added afterward with `update-pod` once you realize you need it.

## Step 1 -- create the pod with a port exposed

Add `"ports": ["8000/http"]` to the `create-pod` body (any free port number works; the pipeline's
own output goes to `/workspace/out/...`, which is unaffected by this). Example:

```json
{
  "name": "autodub-v36-run",
  "cloud": "SECURE",
  "gpu": {"id": "NVIDIA A40", "count": 1},
  "image": "ghcr.io/wasim-shaikh25/autodub:latest",
  "disk": 50,
  "ports": ["8000/http"],
  "restarts": {"policy": "NEVER"}
}
```

## Step 2 -- after the run finishes, serve the output directory

Via `exec-pod`, from inside the directory holding the files to retrieve:

```bash
cd /workspace/out/post/out && nohup python3 -m http.server 8000 --bind 0.0.0.0 > /tmp/http.log 2>&1 &
```

Must bind `0.0.0.0`, not `localhost` -- the proxy can't reach `localhost`.

## Step 3 -- fetch the files through the browser pane

The proxy URL format is fixed and public:

```
https://<pod-id>-<port>.proxy.runpod.net
```

e.g. for pod `pno2cnbcoac2ez` and port `8000`:

```
https://pno2cnbcoac2ez-8000.proxy.runpod.net/
```

Use `mcp__Claude_Browser__navigate` to that URL (directory listing), then click/navigate to the
specific file (e.g. `layered_dub_v35.wav`) to download it into the browser's download location --
or use `preview_start`/`navigate` directly to the file's URL. No size limit, no base64.

## Gotchas (from RunPod's own docs)

- **100-second timeout** on the proxy route (Cloudflare). Fine for a single file download; not
  fine for anything that takes over 100s to start responding (a listing is instant, a big file's
  transfer itself is a response that streams, which is fine once it starts).
- **"Running" in the pod status does not mean the HTTP server is ready.** Always verify from
  outside (the actual navigate/fetch) rather than assuming it's up right after starting the
  `http.server` process.
- **Public and unauthenticated.** Anyone with the URL (plus guessing the pod id) can reach it.
  Fine for this use case (ephemeral test artifacts, pod terminated right after), but don't leave
  it running longer than needed, and don't serve anything sensitive this way without adding auth.
- At most 10 HTTP ports per pod.
