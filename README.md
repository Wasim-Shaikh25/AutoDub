# AutoDub

Autonomous GPU-accelerated video dubbing for multilingual long-form video. The pipeline keeps the original picture, preserves Demucs-separated BGM/SFX, clones each speaker, fits every dubbed line to the dialogue timeline by rewriting first, and can run selective MuseTalk lip-sync on speaking faces.

v4 focuses on four production bottlenecks from the first live RunPod test: Stage 7 model reloads and full-video re-encodes, minute/chunk parallelism with a shared voice bank, cinema-blended expressive audio, and subtitle-first transcripts that do not leak source-language text.

This is a **local / RunPod GPU** tool. It is meant to run on a machine with FFmpeg and, for production quality, an NVIDIA GPU (RTX 4090, RTX 3090, A40, or similar 24 GB card). CPU fallbacks exist for testing.

## What it does

Seven checkpointed stages:

1. **Extract & separate** — FFmpeg audio extract, Demucs `htdemucs` vocal / BGM split
2. **Transcribe & diarize** — WhisperX `large-v3-turbo` + wav2vec2 alignment; pyannote speakers when `HF_TOKEN` is set; otherwise faster-whisper. Word timestamps split ASR segments on internal pauses longer than 1.0 s. Whisper hallucinations (`no_speech_prob`, `compression_ratio`, Korean/YouTube credit lines) are dropped. Each remaining segment is classified as `foreground`, `background_speech`, or `ambient_bed`. Soft subtitles (explicit `--subtitle`, sidecar, or embedded text tracks) are cleaned and snapped onto those vocal windows. **Subtitle-first** is the default when a target-language track exists: dialogue windows follow the clean cues, unmatched ASR is not copied into English, and leftover source-language lines are translated instead of pasted through.
3. **Speaker references** — 6–12 s clean vocal clips per speaker, plus an optional season voice bank and a secondary reference for Layer 2 voices
4. **Translate** — timing-aware OpenAI-compatible LLM, or offline NLLB-200. Lines are budgeted at ~2.3–2.7 English words/sec. The LLM also tags `emotion` and `emotion_intensity`.
5. **Synthesize & sync** — per-line IndexTTS2 or Chatterbox cloning. If TTS is outside the ±8% polish band, the line is rewritten shorter or fuller (default 3 attempts) and the candidate closest to natural duration is kept. Rubber Band / FFmpeg stretch is only a final polish, hard-capped at `0.92x–1.08x`.
6. **Assemble** — 3-layer mix: `no_vocals` BGM + Layer 3 ambient vocal bed + Layer 2 English at original quiet intensity + Layer 1 English at original foreground intensity. Dialogue intensity uses **active-speech RMS** (silence padding is ignored). Foreground lines are floored and lifted above the local accompaniment with sidechain ducking so they cannot be crushed under the music; background speech stays softer but audible. A cinema blend pass matches spectral brightness to the original dialogue stem, adds light scene reverb, and fades segment edges so voices sit in the room instead of sounding like a dry studio paste. Integrated loudness is matched to the source clip.
7. **Lip-sync** — MuseTalk by default on GPU. Models load **once** and every gated window is processed in a single batched inference YAML. Only Layer 1 windows with a clear near-frontal speaking face (`min_face_px=80`) are processed. Per-window MuseTalk failures fall back to the original frames (`gate: lipsync_failed`) without aborting the stage. Untouched gaps are stream-copied on keyframe boundaries; only lip-synced windows are re-encoded (`h264_nvenc` when available). Drive audio is the clean `dubbed_fg_vocals.wav` stem. FPS and line timestamps stay locked to the source, including 23.976 / 29.97.

Outputs per episode: dubbed `.mp4`/`.mkv`, original + dubbed `.srt`, `sync_report.json`, `dubbed_fg_vocals.wav`, and `lipsync_report.json`.

### Sync modes

- **Natural** (default): a line may extend into neighbouring silence while keeping a 150 ms inter-speaker gap. Distinct speakers may overlap when they overlapped in the original timeline.
- **Exact**: every line stays inside its original `[start, end]` window.

Rewriting is the primary timing control in both directions. Speed changes stay inside `--max-stretch-pct` (default 8).

### Three dialogue layers

- **Layer 1 `foreground`**: loud, cleanly transcribed main speakers, dubbed at original foreground intensity.
- **Layer 2 `background_speech`**: quieter intelligible chatter, dubbed separately and mixed back at the original quieter dB level.
- **Layer 3 `ambient_bed`**: unintelligible murmur, laughs, reactions, and BGM/SFX. Original `vocals.wav` is kept outside dubbed windows and ducked with 50–100 ms fades while Layer 1/2 English is playing.

## Install (local)

System packages: `ffmpeg`, `rubberband-cli`, `libsndfile1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Production GPU stack (CUDA 12.1 wheels recommended):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[gpu]"
pip install "av<17"
# Optional WhisperX:
pip install -e ".[whisperx]"
# Optional IndexTTS2:
bash scripts/install_indextts2.sh
# MuseTalk (GPU lip-sync default):
bash scripts/install_musetalk.sh
DOWNLOAD_MUSETALK=1 bash scripts/download_models.sh
```

`av<17` is pinned so faster-whisper 1.2.1 does not crash on PyAV 19.

Copy `.env.example` to `.env` and set `HF_TOKEN` and LLM credentials if you use the LLM translator.

## CLI

```bash
# Single episode (MuseTalk lip-sync on by default)
autodub dub episode.mp4 \
  --source-lang ko --target-lang en \
  --sync-mode natural \
  --tts chatterbox --translator llm \
  --lipsync musetalk \
  --subtitle episode.en.srt \
  --resume --output ./outputs/ep01

# Audio-only / CPU debug
autodub dub episode.mp4 --lipsync none --backend stub --tts stub --translator stub --output ./outputs/demo

# 12-episode season
autodub batch ./season --out ./season_dubbed --sync-mode natural --translator nllb --lipsync musetalk --auto-stop-pod

# Fast verification: densest 10-minute dialogue window
autodub find-dense-window episode.mp4 --seconds 600
autodub dub episode.mp4 --pick-dense-window 600 --lipsync none --translator nllb

# Parallel chunks (shared voice bank, silence-snapped splits)
autodub prepare-voice-bank episode.mp4 --output ./ep01_prepare
autodub dub episode.mp4 --chunks --chunk-seconds 300 --workers 2 --output ./ep01_chunks
autodub dub episode.mp4 --chunk 2/6 --output ./ep01_chunks   # one RunPod worker
autodub merge-chunks ./ep01_chunks --stem episode

# Web UI
autodub serve --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860`. The UI shows the job queue, stage progress, a dialogue timing audit (layer, rewrite text, dB, speed), subtitle mode, in-browser preview, and downloads. Pass `--no-subtitles` to force Whisper-only ASR.

## GPU memory

Stages load one heavy model at a time and unload VRAM before the next stage. Season batches run **stage-major** and keep weights on `/workspace/models`.

## Docker / RunPod

See [RUNPOD.md](RUNPOD.md) for pod setup, MuseTalk weight caching, NVENC, and a cost plan for a 12×60 min season with lip-sync.

```bash
docker compose up --build
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Tests cover rewrite-first sync, 3-layer gating and mix, loudness matching, stubbed lip-sync, real FFmpeg stretch + mux, checkpoint resume, the stub pipeline, FastAPI, and Web UI rendering. They do not download GPU models.

## Environment

| Variable | Purpose |
| --- | --- |
| `AUTODUB_DEVICE` | `auto` / `cuda` / `cpu` |
| `AUTODUB_DATA_DIR` | Jobs, uploads, work dirs |
| `AUTODUB_MODELS_DIR` | Model cache root (`/workspace/models` on RunPod) |
| `AUTODUB_MEDIA_ROOT` | Folder the Web UI can browse |
| `AUTODUB_LIPSYNC` | `musetalk` / `latentsync` / `none` / `stub` |
| `HF_TOKEN` | pyannote diarization |
| `AUTODUB_LLM_BASE_URL` | OpenAI-compatible server |
| `AUTODUB_LLM_API_KEY` | LLM key |
| `AUTODUB_LLM_MODEL` | Model name |
| `AUTODUB_BACKEND` | `auto` or `stub` |
| `RUNPOD_API_KEY` / `RUNPOD_POD_ID` | Used by `autodub batch --auto-stop-pod` |

## Emotion and TTS backends

Each translated line carries `emotion` and `emotion_intensity`. Those fields, rewrite attempts, original vs rewritten text, raw duration, layer, and dB levels are written to `sync_report.json` and shown in the Web UI audit table.

- **Chatterbox** maps `(emotion, intensity)` to per-line `exaggeration` and `cfg_weight`. Excited, urgent, angry, and crying lines raise exaggeration and lower CFG so the read is not flat.
- **IndexTTS2** (`--tts indextts2`) clones from the speaker reference, uses the line's original vocal as `emo_audio_prompt` by default, and can take a target duration.
- Speaker references prefer expressive 6–12 s turns (dynamics + spectral flux), not the flattest loud clip.
- **Edge-TTS** remains the CPU fallback.

## Notes on ASR vs conversational voice models

Dubbing needs word-accurate start/end times so each English line can sit on the original window. WhisperX is used for that alignment. IndexTTS2 or Chatterbox is used at synthesis time so each speaker keeps a cloned voice.
