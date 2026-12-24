# RunPod GPU deployment

The current end-to-end walkthrough, including single-GPU rates, clean 10-minute cuts, and the shutdown checklist, is [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md). This file keeps the older compose and start-script notes.

Goal: dub a **12-episode × 60-minute** season on a RunPod Community Cloud **24 GB** GPU (RTX 4090 or RTX 3090) for about **$2** of GPU time, with models cached on a network volume. Lip-sync stays **off by default**; pass `--lip-sync` only when you want MuseTalk.

Prices move. Treat the numbers below as a planning sheet and check the live RunPod rate before you start.

## Why this can fit under ~$2

A community RTX 4090 is often around **$0.34–$0.45/hour**. At $0.39/hour, **$2 buys ~5.1 GPU hours**. Twelve 60-minute episodes therefore need about **15–22 minutes per episode** after models are already on disk.

That budget is realistic only when:

- Weights live on a **network volume** at `/workspace/models` (download once)
- ASR uses **Whisper large-v3-turbo**
- The season runs **stage-major** (`autodub batch`) so each model loads once
- MuseTalk loads **once per episode** and batches every gated window in a single inference YAML (`lipsync_batch_size=16`, FP16)
- Untouched gaps are stream-copied on keyframe boundaries; only lip-synced windows use `h264_nvenc` with `libx264` fallback
- Long episodes can be split into silence-snapped chunks that share one voice bank (`--chunks` / `--chunk i/N`)
- `--auto-stop-pod` stops the pod when the batch finishes so idle GPU time is not billed

A first boot that downloads Demucs + Whisper + Chatterbox/IndexTTS2 + MuseTalk can burn a large fraction of $2 by itself. Cache first, then dub.

## Pod recipe

1. Create a **network volume** (50 GB+ is comfortable) in the same region as the GPU.
2. Deploy a pod:
   - GPU: **RTX 4090** or **RTX 3090** (24 GB)
   - Template: this repo’s `Dockerfile`
   - Volume mount: `/workspace` (models at `/workspace/models`)
   - Episodes: `/data` or `/workspace/media`
   - Expose HTTP port **7860** for the Web UI
   - Env: `HF_TOKEN`, optional LLM vars, `AUTODUB_MODELS_DIR=/workspace/models`, `AUTODUB_LIPSYNC=none`, optional `RUNPOD_API_KEY` + `RUNPOD_POD_ID`
3. Copy the season onto the volume, e.g. `/data/season/ep01.mp4` …
4. The container start script caches models once:

```bash
bash scripts/runpod_start.sh
# or, explicitly, when you plan to enable lip-sync:
DOWNLOAD_MUSETALK=1 bash scripts/download_models.sh
```

The start script writes `/workspace/models/.autodub_cache_ready` only after model downloads succeed. MuseTalk checkpoints are stored in `/workspace/models/musetalk` when `DOWNLOAD_MUSETALK=1`. LatentSync is optional (`DOWNLOAD_LATENTSYNC=1`).

The default Docker image installs Chatterbox, ffmpeg (NVENC when the host provides it), `rubberband-cli`, CUDA torch for Demucs / faster-whisper / Chatterbox, and MuseTalk code. To bake IndexTTS2 into the image:

```bash
docker build --build-arg INSTALL_INDEXTTS=true -t autodub:gpu .
```

5. Run the season:

```bash
autodub batch /data/season --out /data/season_dubbed \
  --source-lang ko --target-lang en \
  --sync-mode natural \
  --tts indextts2 \
  --translator nllb \
  --one-shot-llm \
  --lipsync-batch-size 16 \
  --half \
  --auto-stop-pod \
  --resume
```

The batch prints per-episode wall clock and estimated GPU cost, then writes `batch_summary.json`.

Or start the UI (default container command) on port **7860**. Lip-sync stays off unless you enable it in the UI or pass `--lip-sync`.

## Rough stage budget (cached models, 4090, selective MuseTalk)

| Stage | 12 × 60 min (order of magnitude) |
| --- | --- |
| Demucs `htdemucs` | ~40–80 min |
| WhisperX turbo + align | ~25–50 min |
| Diarization (optional) | ~20–40 min |
| Translation | ~10–25 min |
| Chatterbox or IndexTTS2 per line | ~70–120 min |
| Mix + mux | ~10–20 min |
| MuseTalk on gated speaking faces only (batched, stream-copy stitch) | ~8–20 min |

Total often lands around **3.5–5 hours**. At ~$0.39/hour that is about **$1.40–$2.00**. To stay under $2:

- Prefer community 4090/3090 over secure-cloud markup
- Keep models on `/workspace/models` and reuse them across episodes
- Leave MuseTalk selective (wide shots, back-of-head, tiny faces, and non-speaking frames are skipped)
- Use `--resume` instead of a second full re-dub
- Pass `--auto-stop-pod` with `RUNPOD_API_KEY` and `RUNPOD_POD_ID`
- Shut the pod down as soon as `batch_summary.json` appears if auto-stop is off

If a run is trending past 5 hours, finish the current stage, stop the pod, and resume later.

## docker-compose (local NVIDIA host)

```bash
export HF_TOKEN=...
export AUTODUB_LLM_API_KEY=...
docker compose up --build
```

Volumes:

- `autodub-models` → `/workspace/models`
- `autodub-data` → `/data`
- `./media` → `/data/media`

## Container start script

`scripts/runpod_start.sh`:

- Creates `/data` and `/workspace/models`
- Points Hugging Face / Torch / MuseTalk caches at the volume
- Downloads core weights once (`DOWNLOAD_MUSETALK=1` to also cache MuseTalk)
- Writes `.autodub_cache_ready` only after those downloads succeed
- Prints `nvidia-smi`, NVENC, and rubberband status
- Starts `autodub serve` on `$PORT` (default 7860)
- Or runs a one-shot CLI if `AUTODUB_CLI` is set, e.g. `AUTODUB_CLI="batch /data/season --out /data/out --auto-stop-pod"`

## Practical tips

- Put **one season per folder** with sortable names (`ep01.mp4` … `ep12.mp4`).
- Keep 20+ GB free on `/data` for WAV stems.
- `--lipsync none` is available for CPU, stub, and fast audio-only debug runs.
- Lip-sync is driven by `dubbed_fg_vocals.wav` so BGM and crowd noise cannot trigger mouth motion in pauses.
- A failed MuseTalk window is skipped (`lipsync_failed`) and the original frames are kept; Stage 7 continues.
- `AUTODUB_MODELS_DIR` is passed through to MuseTalk loaders. The MuseTalk venv pins `setuptools<81` and installs `chumpy==0.70` / `mmpose==1.1.0` without build isolation.
- Use `autodub find-dense-window episode.mp4 --seconds 600` before a 10-minute smoke test so you do not bench a quiet opening.
- Multi-person shots pick the face with the highest mouth-motion variance and leave silent listeners untouched.
- Source FPS is preserved, including 23.976 and 29.97, with short mask blending at window edges.
- The Web UI has no multi-user auth unless you set `AUTODUB_API_TOKEN`. When that token is set, the UI prompts for it and the API accepts `Authorization: Bearer` or the `autodub_token` HttpOnly cookie from `POST /api/auth`.
