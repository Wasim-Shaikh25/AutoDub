# AutoDub

Autonomous GPU-accelerated video dubbing for multilingual long-form video. The pipeline keeps the original picture, preserves Demucs-separated BGM/SFX, clones each speaker, fits every dubbed line to the dialogue timeline by rewriting first, and can run selective MuseTalk lip-sync on speaking faces.

v4 focuses on four production bottlenecks from the first live RunPod test: Stage 7 model reloads and full-video re-encodes, minute/chunk parallelism with a shared voice bank, cinema-blended expressive audio, and subtitle-first transcripts that do not leak source-language text.

This is a **local / RunPod GPU** tool. It is meant to run on a machine with FFmpeg and, for production quality, an NVIDIA GPU (RTX 4090, RTX 3090, A40, or similar 24 GB card). CPU fallbacks exist for testing.

## What it does

Seven checkpointed stages:

1. **Extract & separate** — FFmpeg audio extract, Demucs `htdemucs` vocal / BGM split
2. **Transcribe & diarize** — WhisperX `large-v3-turbo` + wav2vec2 alignment; pyannote speakers when `HF_TOKEN` is set; otherwise faster-whisper. When pyannote is unavailable, fails, or collapses a mixed cast onto one speaker, an ungated acoustic fallback clusters dialogue from `vocals.wav` using voiced median F0, MFCC statistics, and spectral proxies. A hard F0 gender guard then keeps male (≤160 Hz), female (≥175 Hz), and child/high (>255 Hz) lines on distinct speaker IDs even if pyannote mixed them. Word timestamps split ASR segments on internal pauses longer than 1.0 s. Whisper hallucinations (`no_speech_prob > 0.65`, `avg_logprob < -1.2`, `compression_ratio > 2.4`, repeated-phrase / credit spam) are dropped and the drop count is written to Stage 2 telemetry. Each remaining segment is classified as `foreground`, `background_speech`, or `ambient_bed`. Soft subtitles (explicit `--subtitle`, sidecar, or embedded text tracks) are cleaned and snapped onto those vocal windows. **Subtitle-first** is the default when a target-language track exists: dialogue windows follow the clean cues, unmatched ASR is not copied into English, and leftover source-language lines are translated instead of pasted through. After cue snap, energy/onset VAD on `vocals.wav` expands every dialogue window to the true acoustic start and end of the source speech plus configurable safety padding (default ±0.35 s) and records any unsubtitled vocal regions for bleed removal.
3. **Speaker references** — 6–12 s clean vocal clips per speaker, plus an optional season voice bank and a secondary reference for Layer 2 voices. Reference clips only concatenate same-gender lines, and Stage 3 logs each speaker's detected gender, median F0, and line count. Stage 5 never clones a female line from a male reference (or the reverse).
4. **Translate** — offline NLLB-200 by default, with subtitle-first English when a clean target track exists. Each line is duration-sized up front from its speaking window (~2.5–2.8 words/sec) so most takes fit on the first TTS pass. Either verified target-language subtitles or LLM verification/translation is mandatory by default: when those subtitles are used, Stage 4 skips the LLM unless `--one-shot-llm` or `--llm-verify` is passed; when NLLB translates ASR or source-language subtitles, `--llm-verify` auto-enables unless `--one-shot-llm` or `--no-llm-verify` is set. Optional `--one-shot-llm` loads a local 4-bit 7B/8B instruct model (`Qwen/Qwen2.5-7B-Instruct` by default) on the GPU, translates and duration-sizes each line in one shot, then unloads the model so Stage 5 can use the full VRAM pool. `--llm-verify` keeps NLLB / target subtitles and uses the same LLM only to repair suspicious lines. Both flags auto-ignore on CPU or GPUs below 10 GiB total / 7.5 GiB free VRAM and fall back to NLLB. `--llm-base-url` is only needed for an external OpenAI-compatible server. Failed one-shot calls fall back to NLLB.
5. **Synthesize & sync** — per-line IndexTTS2, Chatterbox, or Chatterbox-Turbo (`--tts chatterbox-turbo`) cloning, with VRAM-sized parallel workers (`--tts-workers auto`). Acoustic prosody from the actor's `vocals.wav` window (intensity envelope, F0 contour, cadence, internal pauses >250 ms) drives Chatterbox `exaggeration`/`cfg_weight`, IndexTTS2 emotion controls, and intensity-matched speaker references. Multi-beat English lines are split at the original pause points. After timing fit, a bounded intensity-envelope transfer copies the original rises, drops, and emphasis onto the English take. Chatterbox retries 1-word lines with safer punctuation/carrier variants so Stage 5 does not crash. Each raw take is silence-trimmed with 15–25 ms fade margins, excessive internal gaps are compressed unless the original Korean line held a matching pause, and runaway/hallucinated clips (far longer than the word count or picture window) are retried up to twice with tighter CFG / lower exaggeration before timing placement. Suspect clips are also back-checked for intelligibility (`--verify-tts suspect` by default) and retried with safer decoding, falling back from Chatterbox-Turbo to standard Chatterbox when Turbo garbles a line. Each finished line is cached as `stage5/seg_XXXX.wav` plus a fingerprint so a crash resumes at the unfinished line. Natural mode accepts a take that already fits the dialogue window plus safe adjacent silence; rewrite is capped at `--max-rewrite-attempts` (default 1) and only fires on a genuine overflow. Rubber Band / FFmpeg stretch is only a final polish, hard-capped at `0.92x–1.08x`.
6. **Assemble** — residual source-language vocal bleed is stripped from `bgm.wav` across every detected speech window (vocal-band subtraction against `vocals.wav` plus a deep 150–4000 Hz duck). Original vocals are muted on those same windows. Then the 3-layer mix: cleaned BGM + Layer 3 ambient vocal bed + Layer 2 English at original quiet intensity + Layer 1 English at original foreground intensity. Dialogue intensity uses **active-speech RMS** (silence padding is ignored). Foreground speech is gently compressed and peak-limited so whispers stay audible and shouts never clip, while relative emotional intensity is preserved. An envelope-following sidechain ducks BGM during speech (~100 ms attack, ~280 ms release) so dialogue keeps about 9–12 dB of clarity over the music and the bed returns cleanly in gaps. Background dubbed lines sit about 7–10 dB below foreground. A cinema blend pass matches spectral brightness to the original dialogue stem, adds light scene reverb, and fades segment edges so voices sit in the room instead of sounding like a dry studio paste. Integrated loudness is matched to the source clip. Right before mux, Stage 6.5 compares the dubbed mix with the original audio: duration, per-line drift, voice-vs-BGM clarity, intensity/emotion envelopes, and translation sanity. Faults are auto-repaired where it is safe, then written to `qa_report.json` and summarized in `sync_report.json`.
7. **Lip-sync** — off by default. Stage 6 already muxes dubbed audio onto the original picture with `-c:v copy`; Stage 7 then attaches adaptive soft subtitles and skips MuseTalk. Pass `--lip-sync` to run VRAM-sized MuseTalk workers (`--lipsync-workers auto`). Face gating downscales frames, samples ~5 fps, and analyses windows in parallel so 100+ windows finish in minutes rather than decoding every 1080p frame on one CPU thread. Each MuseTalk worker loads the model once and processes its assigned windows. Only Layer 1 windows with a clear near-frontal speaking face (`min_face_px=80`) are processed. Per-window MuseTalk failures fall back to the original frames (`gate: lipsync_failed`) without aborting the stage. Untouched gaps are stream-copied on keyframe boundaries; only lip-synced windows are re-encoded (`h264_nvenc` when available). Drive audio is the clean `dubbed_fg_vocals.wav` stem. FPS and line timestamps stay locked to the source, including 23.976 / 29.97.

Outputs per episode: dubbed `.mp4`/`.mkv`, original + dubbed `.srt`, `sync_report.json`, `qa_report.json`, `dubbed_fg_vocals.wav`, and `lipsync_report.json`. Pass `--audio-only` to skip Stage 6 video mux and Stage 7 lip-sync and write only `<stem>.dubbed.m4a`, `<stem>.dubbed.wav`, `<stem>.dubbed.srt`, `<stem>.sync_report.json`, and `<stem>.qa_report.json`.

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
# Production GPU stack (CUDA 12.4 wheels; CTranslate2 4.5+ needs cuDNN 9):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[gpu]"
pip install "av<17"
# Optional WhisperX:
pip install -e ".[whisperx]"
# PyTorch 2.6 defaults torch.load to weights_only=True; WhisperX / pyannote
# checkpoints still need the legacy loader:
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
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
  --tts chatterbox-turbo --translator nllb \
  --subtitle episode.en.srt \
  --resume --output ./outputs/ep01

# Optional local 4-bit one-shot translation, then optional MuseTalk lip-sync
autodub dub episode.mp4 --one-shot-llm --llm-model Qwen/Qwen2.5-7B-Instruct --lip-sync

# Audio-only / CPU debug
autodub dub episode.mp4 --backend stub --tts stub --translator stub --output ./outputs/demo

# Dubbed audio only: skip video mux and lip-sync, even if --lip-sync is also passed
autodub dub episode.mp4 --audio-only --output ./outputs/ep01_audio
autodub dub episode.mp4 --audio-only --chunks --chunk-seconds 300 --output ./ep01_chunks
autodub merge-chunks ./ep01_chunks --stem episode --audio-only

# 12-episode season
autodub batch ./season --out ./season_dubbed --sync-mode natural --translator nllb --auto-stop-pod

# Fast verification: densest 10-minute dialogue window
autodub find-dense-window episode.mp4 --seconds 600
autodub dub episode.mp4 --pick-dense-window 600 --translator nllb

# Parallel chunks (shared voice bank, silence-snapped splits)
autodub prepare-voice-bank episode.mp4 --output ./ep01_prepare
autodub dub episode.mp4 --chunks --chunk-seconds 300 --workers 2 --output ./ep01_chunks
autodub dub episode.mp4 --chunk 2/6 --output ./ep01_chunks   # one RunPod worker
autodub merge-chunks ./ep01_chunks --stem episode

# Web UI
autodub serve --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860`. The UI shows the job queue, stage progress, a dialogue timing audit (layer, rewrite text, dB, speed), subtitle mode, in-browser preview, and downloads. Pass `--no-subtitles` to force Whisper-only ASR. The **Audio only** checkbox skips video mux and lip-sync and returns the dubbed audio file for playback and download.

## GPU memory

Stages load one heavy model family at a time and unload VRAM before the next stage. Before Stage 5 the main process also runs `gc.collect()` and `torch.cuda.empty_cache()` so leftover Demucs/Whisper/NLLB allocations are released. Inside Stage 5 and Stage 7, AutoDub copies that model across a VRAM-sized worker pool on a single GPU (`cuda:0`). Chatterbox is budgeted at ~4.0 GiB per worker plus a 3.25 GiB reserve (measured ~3.8 GiB per worker on an A40): 2 workers on 12 GB, 3 on 16 GB, 5 on 24 GB, 9 on 40 GB, 11 on 48 GB, and up to 16 on 80 GB, then clamped to CPU cores and the pending line count. Chatterbox-Turbo is budgeted at ~2.5 GiB per worker plus a 3.0 GiB reserve: 3 workers on 12 GB, 5 on 16 GB, 8 on 24 GB, and up to 16 on 48–80 GB, then clamped to CPU cores (9 on a 9-vCPU A40) and the pending line count. `--chunks` / `--chunk i/N` still work; auto worker counts are divided across local chunk workers so a single GPU is not oversubscribed. CUDA OOM steps the pool down by about 25% and resumes unfinished lines from `stage5/seg_XXXX.wav`. Transient Demucs, Whisper, translation, TTS, FFmpeg, and MuseTalk errors retry with backoff and CUDA cache cleanup. A single failed line or lip-sync window is logged and skipped instead of aborting the episode. Season batches run **stage-major** and keep weights on `/workspace/models`.

## Docker / RunPod

See [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md) for the end-to-end RunPod path (single GPU, model cache, clean 10-minute cuts, CLI, shutdown). [RUNPOD.md](RUNPOD.md) still covers compose, the start script, and MuseTalk caching. Production bugs and fixes from v1 through v8 are listed in [ISSUES_AND_SOLUTIONS.md](ISSUES_AND_SOLUTIONS.md).

```bash
docker compose up --build
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Tests cover rewrite-first sync, 3-layer gating and mix, loudness matching, TTS silence-trim and runaway retry, sidechain clarity, original-vs-dubbed QA repair, stubbed lip-sync, real FFmpeg stretch + mux, checkpoint resume, the stub pipeline, FastAPI, and Web UI rendering. They do not download GPU models.

## Environment

| Variable | Purpose |
| --- | --- |
| `AUTODUB_DEVICE` | `auto` / `cuda` / `cpu` |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` | `1` so PyTorch 2.6 can load WhisperX / pyannote checkpoints |
| `AUTODUB_DATA_DIR` | Jobs, uploads, work dirs |
| `AUTODUB_MODELS_DIR` | Model cache root (`/workspace/models` on RunPod) |
| `AUTODUB_MEDIA_ROOT` | Folder the Web UI can browse |
| `AUTODUB_LIPSYNC` | `none` (default) / `musetalk` / `latentsync` / `stub` |
| `AUTODUB_ONE_SHOT_LLM` | `true` to enable local 4-bit one-shot translation |
| `AUTODUB_LLM_MODEL` | Local HF id, default `Qwen/Qwen2.5-7B-Instruct` |
| `AUTODUB_LLM_BASE_URL` | Optional remote OpenAI-compatible server; blank = local GPU |
| `HF_TOKEN` | Optional pyannote diarization. Without it, AutoDub clusters speakers from vocal F0/MFCC features and still separates male, female, and child voices. |
| `AUTODUB_LLM_BASE_URL` | OpenAI-compatible server |
| `AUTODUB_LLM_API_KEY` | LLM key |
| `AUTODUB_LLM_MODEL` | Model name |
| `AUTODUB_BACKEND` | `auto` or `stub` |
| `AUTODUB_TTS_WORKERS` | `auto` or Stage 5 worker count |
| `AUTODUB_LIPSYNC_WORKERS` | `auto` or Stage 7 worker count |
| `AUTODUB_MAX_REWRITE_ATTEMPTS` | Rewrite cap after the first TTS take (default 1) |
| `AUTODUB_RETRY_ATTEMPTS` | Bounded retries for transient stage errors |
| `RUNPOD_API_KEY` / `RUNPOD_POD_ID` | Used by `autodub batch --auto-stop-pod` |

## Emotion and TTS backends

Each translated line carries `emotion` and `emotion_intensity`. Those fields, rewrite attempts, original vs rewritten text, raw duration, layer, and dB levels are written to `sync_report.json` and shown in the Web UI audit table.

- **Chatterbox** maps `(emotion, intensity)` to per-line `exaggeration` and `cfg_weight`. Excited, urgent, angry, and crying lines raise exaggeration and lower CFG so the read is not flat.
- **Chatterbox-Turbo** (`--tts chatterbox-turbo`) is the 350M 1-step distilled cloner. It keeps the speaker reference, ignores unsupported CFG/exaggeration kwargs, and can use paralinguistic cues such as `[laugh]`, `[sigh]`, and `[gasp]`. If Turbo weights fail to load, AutoDub falls back to standard Chatterbox. With hybrid routing left on (default), calm lines stay on Turbo and angry / excited / shouting / crying lines plus Stage 6 QA repairs go to IndexTTS-2.5 when those checkpoints exist, otherwise standard Chatterbox. Pass `--no-hybrid-expressive` to keep every line on Turbo.
- **IndexTTS2 / IndexTTS-2.5** (`--tts indextts2`) clones from the speaker cluster clip (`spk_audio_prompt`), uses the line's original vocal as `emo_audio_prompt`, and can take a target duration or `duration_factor`.
- Speaker references prefer expressive 6–12 s turns (dynamics + spectral flux), not the flattest loud clip.
- **Edge-TTS** remains the CPU fallback.

## Notes on ASR vs conversational voice models

Dubbing needs word-accurate start/end times so each English line can sit on the original window. WhisperX is used for that alignment. IndexTTS2, Chatterbox, or Chatterbox-Turbo is used at synthesis time so each speaker keeps a cloned voice.
