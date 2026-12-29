# AutoDub

Autonomous GPU-accelerated video dubbing. The default path is the **layering pipeline** (v3.2 behaviour): separate the background, extract every spoken line, gate meaning and TTS, place each line at its original start, and mix `no_vocals + dubbed foreground` only.

There is no lip-sync stage. Timing is fitted by rewriting the line. Audio is never time-stretched and never pitch-shifted. The pipeline runs sequentially on one GPU.

This is a local / RunPod GPU tool. Production quality needs FFmpeg and one NVIDIA GPU. CPU stub backends exist for tests.

## What it does

1. **Separate** — Demucs keeps the background intact and isolates vocals.
2. **Extract lines** — Subtitles own their windows. Cues with no speech underneath are skipped. Unsubtitled speech is transcribed and dubbed. Quiet real speech is kept.
3. **Voice lock** — Characters are matched against the show registry in `shows/<show_id>/`. Each character keeps one synthetic anchor across every episode.
4. **Translate** — Target-language subtitles are reused when they already match. Otherwise lines are translated. LLM verification is on by default.
5. **Synthesize** — Chatterbox clones the locked anchor. Back-ASR, gender, timing, and acoustic gates retry or rewrite. The end-timing loop aims for ±150 ms.
6. **Mix and compare** — `no_vocals + dubbed_fg`. A residual check looks for source-language leak. The metadata comparator writes a per-line scorecard.

`--audio-only` writes dubbed audio and skips the video mux. `--one-shot-llm` and `--llm-verify` are unchanged.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the stage contract.

## Install (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[gpu]"
pip install "av<17"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

## CLI

```bash
autodub dub episode.mp4 \
  --source-lang ko --target-lang en \
  --tts chatterbox-turbo --translator nllb \
  --subtitle episode.en.srt \
  --show-id my-show --output ./outputs/ep01

autodub dub episode.mp4 --source-lang ja --target-lang fr --output ./outputs/ep01_fr
autodub dub episode.mp4 --audio-only --output ./outputs/ep01_audio
autodub dub episode.mp4 --one-shot-llm --llm-model Qwen/Qwen2.5-7B-Instruct
autodub dub episode.mp4 --no-llm-verify

# Compare an existing dub
autodub compare \
  --orig-wav audio.wav --no-vocals bgm.wav \
  --dub-mix episode.dubbed.wav --dub-fg episode.dubbed_fg_vocals.wav \
  --sync-report episode.sync_report.json \
  --source-lang ko --target-lang en --output ./compare

autodub serve --port 7860
```

Source and target language are selectable for every Chatterbox language. English targets may use Chatterbox-Turbo. Other targets use Chatterbox Multilingual.

Defaults that matter:

| Setting | Default | Why |
| --- | --- | --- |
| `--max-stretch-pct` | `0` | Timing is rewritten, never stretched |
| `--dialogue-pitch-semitones` | `0` | Pitch is never shifted |
| `--llm-verify` | on | Suspicious translations are repaired when VRAM allows |
| ambient / original vocal bed | off | The mix must not leak the source language |
| `--max-rewrite-attempts` | `3` | End-timing rewrite loop |

## Web UI

`autodub serve` listens on 127.0.0.1. A network interface needs `AUTODUB_API_TOKEN`.

The UI exposes source/target language, show id, audio-only, one-shot LLM, LLM verify, and a **Character voices** panel to load `shows/<show_id>/characters.json`, swap a voice, and lock it.

## Docker / RunPod

See [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md). The image defaults to `INSTALL_INDEXTTS=false` because the layering pipeline clones with Chatterbox. Install IndexTTS2 only if you explicitly want that optional backend.

```bash
docker compose up --build
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Layering tests cover gates, rewrite notes, silent-cue skip, voice lock, language routing, and the no-stretch / no-pitch invariants.

## Outputs

Per episode: dubbed video or audio, original and dubbed SRT, `sync_report.json`, `dubbed_fg_vocals.wav`, `voice_bank.json`, and `compare/metadata_comparison.txt` plus `scorecard.json`. The show dataset under `shows/<show_id>/` keeps the character registry, glossary, translations, rewrite notes, and per-line archive.
