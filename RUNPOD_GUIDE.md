# Run AutoDub on RunPod

This is the practical path for a GPU pod: pick one card, cache models once, cut a clean 10-minute test clip, dub, download reports, then **terminate the pod**.

Prices move. Check the live RunPod rate before you start. The numbers below are planning figures.

## 1. Pick one GPU (`gpuCount: 1`)

Voice cloning is locked to a single visible GPU so the same actor does not jump intensity across cards. In the RunPod deploy form set **GPU count = 1**.

| GPU | VRAM | Typical community rate | When to use |
| --- | --- | --- | --- |
| RTX 4000 Ada | 20 GB | $0.20–$0.28/hr | Default for 10-minute tests and 60-minute episodes |
| RTX 3090 | 24 GB | $0.22/hr | Same job, more VRAM headroom for IndexTTS / hybrid repairs |
| A40 (Secure) | 48 GB | $0.59/hr | Fallback when community 20–24 GB cards are unavailable |

Do not rent 2+ GPUs for one dub. AutoDub will still pin workers to `cuda:0`, and the extra card is billed for nothing.

Use a **network volume** (50 GB+) in the same region as the GPU. Mount it at `/workspace`.

## 2. Deploy the container

- Image: `ghcr.io/wasim-shaikh25/autodub:latest`
- Volume: `/workspace` (models under `/workspace/models`)
- HTTP: port `7860` if you want the Web UI
- SSH: enable the pod’s SSH / public key option

Environment (pod env or `/workspace/.env`):

```bash
export HF_HOME=/workspace/models/hf
export TORCH_HOME=/workspace/models/torch
export AUTODUB_MODELS_DIR=/workspace/models
export AUTODUB_DATA_DIR=/workspace/data
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# Optional: HF_TOKEN for pyannote. Without it AutoDub still separates male/female/child voices.
```

SSH in:

```bash
ssh root@<pod-ip> -p <ssh-port> -i ~/.ssh/id_ed25519
```

Confirm the GPU:

```bash
nvidia-smi
```

You should see **one** GPU.

## 3. Cache models once

```bash
bash scripts/download_models.sh

```

Weights land in `HF_HOME` / `TORCH_HOME` on the volume. The next pod in the same region should skip the download.

IndexTTS2 / 2.5 checkpoints, if you want hybrid emotion routing, belong in `/workspace/models/indextts2` (`config.yaml` plus the GPT / s2mel weights). Without them, high-emotion lines fall back to standard Chatterbox.

## 4. Download the episode and cut a 10-minute test

Google Drive example:

```bash
pip install gdown
gdown --fuzzy "https://drive.google.com/file/d/<FILE_ID>/view" -O /workspace/data/episode.mp4
```

Find a dialogue-heavy window, then cut it.

### Do not trust a naive `-c copy` cut

A stream-copy cut can keep the source timestamps. HEVC clips have shown:

- `video start_time = 1.888s`
- `audio start_time = -0.006s`

If you dub that file without correction, the dubbed track starts at `0.000s` and drifts ~1.88 s off the picture. AutoDub now probes both `start_time`s, realigns extracted audio to the first video frame, and pads muxed audio when the copied video PTS is still non-zero. Still cut cleanly so you are not debugging timestamps.

### Preferred: find the window, then re-encode the cut

```bash
autodub find-dense-window /workspace/data/episode.mp4 --seconds 600

# Re-encode so both streams start at 0. Slower than copy, safe for a 10-minute test.
ffmpeg -y -ss <START> -i /workspace/data/episode.mp4 -t 600 \
  -c:v libx264 -preset veryfast -crf 18 \
  -c:a aac -b:a 192k \
  -avoid_negative_ts make_zero \
  /workspace/data/episode_10min.mp4
```

### If you must stream-copy

Copy only on a keyframe, then remux to push timestamps toward zero, then **probe**:

```bash
ffmpeg -y -ss <START> -i /workspace/data/episode.mp4 -t 600 \
  -c copy -avoid_negative_ts make_zero -muxpreload 0 -muxdelay 0 \
  /workspace/data/episode_10min.copy.mp4

ffmpeg -y -i /workspace/data/episode_10min.copy.mp4 \
  -c copy -avoid_negative_ts make_zero -muxpreload 0 -muxdelay 0 \
  /workspace/data/episode_10min.mp4

ffprobe -v error -show_entries stream=codec_type,start_time -of json \
  /workspace/data/episode_10min.mp4
```

If `video` `start_time` is still ~1.8 s, re-encode the cut. AutoDub will still try to align, but a zero-based file is the reliable test.

## 5. Dub

Fast hybrid default (Turbo for calm lines; angry / excited / QA repairs go to IndexTTS-2.5 when present, otherwise standard Chatterbox):

```bash
autodub dub /workspace/data/episode_10min.mp4 \
  --source-lang ko --target-lang en \
  --tts chatterbox-turbo \
  --translator nllb \
  --resume \
  --output /workspace/data/ep_test
```

Explicit backends:

```bash
autodub dub /workspace/data/episode_10min.mp4 --tts indextts2 --target-lang en --output /workspace/data/ep_index
autodub dub /workspace/data/episode_10min.mp4 --tts chatterbox --target-lang en --output /workspace/data/ep_chatter
```

Useful flags (existing names still work):

```bash
# Audio only: skip video mux
autodub dub episode_10min.mp4 --tts chatterbox-turbo --audio-only --output ./out_audio

# Local 4-bit one-shot translation
autodub dub episode_10min.mp4 --tts chatterbox-turbo --one-shot-llm --output ./out_llm

# Force LLM verify of suspicious NLLB lines
autodub dub episode_10min.mp4 --tts chatterbox-turbo --llm-verify --output ./out_verify


# Turn hybrid routing off and keep every line on Turbo
autodub dub episode_10min.mp4 --tts chatterbox-turbo --no-hybrid-expressive --output ./out_turbo_only
```

Web UI: `AUTODUB_API_TOKEN=<token> autodub serve --host 0.0.0.0 --port 7860` (serving on a network interface needs a token; `runpod_start.sh` generates one, saves it on the volume and prints it in the pod log) and open the pod’s HTTP port. The TTS menu includes Chatterbox Turbo with hybrid expressive routing checked by default.

## 6. Monitor, resume, download

```bash
# Live GPU
watch -n 2 nvidia-smi

# Pipeline log (also printed to the terminal)
tail -f /workspace/data/ep_test/run.log   # if you redirected stdout
# or just watch the autodub process output
```

If the pod stops mid-run, start a new pod on the **same volume** and repeat the same `autodub dub ... --resume` command. Checkpoints live in `/workspace/data/ep_test/.work_*`.

Outputs:

- `episode_10min.dubbed.mp4` (or `.mkv`)
- `episode_10min.dubbed.srt`
- `episode_10min.sync_report.json`
- `episode_10min.qa_report.json`
- `episode_10min.dubbed.wav` / `episode_10min.dubbed_fg_vocals.wav`

Download with `scp` / RunPod’s file browser.

Phone-friendly copy under 200 MB:

```bash
ffmpeg -y -i episode_10min.dubbed.mp4 \
  -c:v libx264 -preset veryfast -crf 23 \
  -c:a aac -b:a 128k -movflags +faststart \
  episode_10min.phone.mp4
ls -lh episode_10min.phone.mp4
```

Check sync before you dub the full season:

- `qa_report.json` → `summary.max_start_drift_s` should be ≤ 0.25
- angry scenes should not all be `emotion: neutral` at intensity ~0.3
- picture and dubbed dialogue should hit together on the first line

## 7. Mandatory shutdown and cost checklist

Idle pods still bill. When the download finishes:

1. `nvidia-smi` — confirm the dub process is gone.
2. RunPod console → **Stop**, then **Terminate** the pod. A stopped pod can still hold disk charges; terminate when the volume has your outputs.
3. Confirm the pods list is empty (`pods: []`) and the account shows **$0/hr** GPU spend.
4. Keep the network volume if you will dub more episodes this week; delete it when the season is done.

### Cost sketch: 12 × 60-minute episodes under $2

Assumptions: models already cached, community GPU, one card.

| Item | RTX 4000 Ada @ $0.24/hr | RTX 3090 @ $0.22/hr |
| --- | --- | --- |
| 10-minute verification clip (~8–10 min GPU) | ~$0.04 | ~$0.04 |
| One 60-minute episode at ~1.0× realtime (~60 min) | ~$0.24 | ~$0.22 |
| 12 episodes | ~$2.88 | ~$2.64 |

To stay under **$2** for the season:

- Cache models first so the billed window is dub time only.
- Prefer RTX 4000 Ada / 3090 community rates, not the $0.59 A40, unless those cards are gone.
- Target **under 10 minutes of GPU time per 10-minute clip** (v8 speed work). A 60-minute episode then lands near 35–50 minutes if stages stay warm, which is ~$0.15–$0.20 on a $0.22–$0.24 card.
- 12 × 45 min = 9.0 GPU hours × $0.22/hr ≈ **$1.98**.
- Terminate immediately. One forgotten hour on an A40 is $0.59.

If a run is trending long, finish the current stage, stop the pod, and `--resume` later on the same volume.

## Appendix: local docker-compose and the container start script

These two pieces aren't part of the RunPod walkthrough above (sections 1-7), but are
used by it and worth documenting in the same file.

### docker-compose (local NVIDIA host)

```bash
export HF_TOKEN=...
export AUTODUB_LLM_API_KEY=...
docker compose up --build
```

Volumes:

- `autodub-models` → `/workspace/models`
- `autodub-data` → `/data`
- `./media` → `/data/media`

The default Docker image installs Chatterbox, ffmpeg (NVENC when the host provides
it), `rubberband-cli`, and CUDA torch for Demucs / faster-whisper / Chatterbox. To bake
IndexTTS2 into the image:

```bash
docker build --build-arg INSTALL_INDEXTTS=true -t autodub:gpu .
```

### Container start script (`scripts/runpod_start.sh`)

This is what section 2/3 above actually runs on the pod:

- Creates `/data` and `/workspace/models`
- Points Hugging Face / Torch caches at the volume
- Downloads core weights once, and writes `/workspace/models/.autodub_cache_ready`
  only after those downloads succeed
- Prints `nvidia-smi`, NVENC, and rubberband status
- Starts `autodub serve` on `$PORT` (default 7860)
- Or runs a one-shot CLI if `AUTODUB_CLI` is set, e.g.
  `AUTODUB_CLI="batch /data/season --out /data/out --auto-stop-pod"`

### Practical tips

- Put **one season per folder** with sortable names (`ep01.mp4` … `ep12.mp4`).
- Keep 20+ GB free on `/data` for WAV stems.
- Use `autodub find-dense-window episode.mp4 --seconds 600` before a 10-minute smoke
  test so you do not bench a quiet opening.
- Multi-person shots pick the face with the highest mouth-motion variance and leave
  silent listeners untouched.
- Source FPS is preserved, including 23.976 and 29.97, with short mask blending at
  window edges.
- `autodub serve` listens on 127.0.0.1 by default and refuses a network interface
  without a token. `runpod_start.sh` generates `AUTODUB_API_TOKEN` when you did not set
  one, saves it in `$MODELS/.autodub_api_token` on the volume (so a restart keeps it)
  and prints it in the pod log. There is no multi-user auth beyond that single token.
  When that token is set, the UI prompts for it and the API accepts
  `Authorization: Bearer` or the `autodub_token` HttpOnly cookie from `POST /api/auth`.

## Related docs

- Pipeline behaviour: [README.md](README.md)
- Every v1–v8 bug and fix: [ISSUES_AND_SOLUTIONS.md](ISSUES_AND_SOLUTIONS.md)
