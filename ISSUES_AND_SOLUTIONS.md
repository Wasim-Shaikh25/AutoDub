# AutoDub issues and solutions (v1–v8)

This log records every major production issue found while dubbing Korean drama clips, with the symptom, the root cause, and the fix that landed in the repo. Pull requests are on [Wasim-Shaikh25/AutoDub](https://github.com/Wasim-Shaikh25/AutoDub).

## v1–v4 — first live pipeline

### Flat robotic voices (Edge-TTS)

- **Symptom:** English lines sounded like a generic announcer. Speaker identity and acting were gone.
- **Root cause:** Edge-TTS is a fixed neural voice. It cannot clone the original actor.
- **Solution:** Production TTS is zero-shot cloning: Chatterbox, Chatterbox-Turbo, or IndexTTS2. Edge-TTS remains a CPU debug path only. See PRs [#1](https://github.com/Wasim-Shaikh25/AutoDub/pull/1), [#8](https://github.com/Wasim-Shaikh25/AutoDub/pull/8).

### Speed-stretching ruined cadence

- **Symptom:** Lines were sped up or slowed down until the delivery no longer matched the actor.
- **Root cause:** Timing was solved by rubber-band stretch instead of rewriting the English to the dialogue window.
- **Solution:** Rewrite-first sync. Stretch is a polish band of about ±8%. Stage 4 sizes each line to ~2.5–2.8 words/sec before TTS. See PR [#1](https://github.com/Wasim-Shaikh25/AutoDub/pull/1).

### Korean speech bleed at dialogue starts

- **Symptom:** A syllable of Korean leaked under the English at the head or tail of a line.
- **Root cause:** Subtitle windows lagged the true acoustic start/end, and BGM still carried residual vocals.
- **Solution:** Energy/onset VAD expands windows to the real speech plus padding. Stage 6 subtracts vocal bleed from `bgm.wav` and mutes original vocals on dubbed windows. See PR [#3](https://github.com/Wasim-Shaikh25/AutoDub/pull/3).

### Missing background crowd layer

- **Symptom:** Crowd murmur, laughs, and room tone disappeared, so the mix felt dry.
- **Root cause:** The pipeline treated every vocal as dialogue to replace.
- **Solution:** Three layers: foreground English, quieter background English, and the original ambient vocal bed outside dubbed windows. See PRs [#1](https://github.com/Wasim-Shaikh25/AutoDub/pull/1), [#7](https://github.com/Wasim-Shaikh25/AutoDub/pull/7).

### Subtitle language mismatch

- **Symptom:** Embedded non-target (often Korean or mixed) subtitles were treated as English, or English output still contained source-language text.
- **Root cause:** Soft-sub discovery did not verify language before subtitle-first mode.
- **Solution:** Language check on sidecar/embedded tracks. Subtitle-first English is used only for a clean target-language track. See PRs [#1](https://github.com/Wasim-Shaikh25/AutoDub/pull/1), [#12](https://github.com/Wasim-Shaikh25/AutoDub/pull/12).

## v5–v6 — speaker lock, VRAM, translation, mix, QA

### Multi-GPU intensity inconsistency

- **Symptom:** The same actor’s English intensity jumped between lines when workers landed on different GPUs.
- **Root cause:** TTS copies were spread across more than one visible GPU.
- **Solution:** Strict single-GPU rule. All Stage 5 / Stage 7 workers stay on `cuda:0` (the first visible device). RunPod pods must use `gpuCount: 1`. See PRs [#5](https://github.com/Wasim-Shaikh25/AutoDub/pull/5), [#14](https://github.com/Wasim-Shaikh25/AutoDub/pull/14).

### Female/male voice gender swaps

- **Symptom:** A female line was cloned from a male reference, or the reverse.
- **Root cause:** pyannote collapse, missing `HF_TOKEN`, and Stage 5 falling back to the wrong cluster clip.
- **Solution:** Acoustic F0 gender guard, same-gender reference selection, and a hard refuse of opposite-gender refs. See PRs [#6](https://github.com/Wasim-Shaikh25/AutoDub/pull/6), [#10](https://github.com/Wasim-Shaikh25/AutoDub/pull/10), [#16](https://github.com/Wasim-Shaikh25/AutoDub/pull/16).

### 40 fragmented speakers per 10-minute clip

- **Symptom:** Diarization invented dozens of IDs, so the voice bank could not stay consistent.
- **Root cause:** Short fragments and ungated clustering were kept as separate speakers.
- **Solution:** Fragment merge toward a 6–10 speaker target, with duration/line-count gates. See PR [#16](https://github.com/Wasim-Shaikh25/AutoDub/pull/16).

### Per-cue synthesis split one sentence across speakers

- **Symptom:** A single spoken sentence was synthesized as several cues with different voices.
- **Root cause:** Subtitle cues were treated as independent TTS jobs even when they were one turn.
- **Solution:** Same-speaker turn merge before Stage 5, then expand timings back onto cues. See PRs [#10](https://github.com/Wasim-Shaikh25/AutoDub/pull/10), [#17](https://github.com/Wasim-Shaikh25/AutoDub/pull/17).

### 241 CUDA OOMs and per-line model reloads

- **Symptom:** Stage 5 thrashed VRAM, reloaded Chatterbox per line, and logged hundreds of OOMs.
- **Root cause:** No cached Stage 5 TTS, unbounded workers, and leftover models from earlier stages.
- **Solution:** Load TTS once per stage, VRAM-sized workers, OOM step-down, sequential stage unloads. See PRs [#11](https://github.com/Wasim-Shaikh25/AutoDub/pull/11), [#14](https://github.com/Wasim-Shaikh25/AutoDub/pull/14), [#16](https://github.com/Wasim-Shaikh25/AutoDub/pull/16).

### NLLB overwrote verified English subtitles

- **Symptom:** `"Ma'am!"` became `"Grandma, grandma."`
- **Root cause:** A duration/word-count heuristic treated a clean English cue as suspicious and sent it through NLLB.
- **Solution:** Verified target-language subtitles are authoritative. QA/Stage 4 must not rewrite them with NLLB. See PRs [#12](https://github.com/Wasim-Shaikh25/AutoDub/pull/12), [#16](https://github.com/Wasim-Shaikh25/AutoDub/pull/16).

### Quiet −28.8 LUFS output mix

- **Symptom:** The finished episode was far quieter than the source and hard to hear on a phone.
- **Root cause:** Loudness match followed a quiet drama stem with no floor.
- **Solution:** Match source loudness, but never target below the −23 LUFS floor. See PRs [#7](https://github.com/Wasim-Shaikh25/AutoDub/pull/7), [#16](https://github.com/Wasim-Shaikh25/AutoDub/pull/16).

### Shallow Stage 6 QA that only checked loudness

- **Symptom:** QA passed mixes whose words, gender, or timing were wrong.
- **Root cause:** Stage 6.5 originally scored global loudness and coarse drift only.
- **Solution:** Per-line original-vs-dubbed checks for intelligibility, gender, pace, and clarity, with bounded repair. See PRs [#7](https://github.com/Wasim-Shaikh25/AutoDub/pull/7), [#16](https://github.com/Wasim-Shaikh25/AutoDub/pull/16). v8 tightens this further (below).

## v7 — CUDA image, reloads, rewrite, Dockerfile

### CUDA 13 cuDNN 9.28 shadowed CUDA 12 cuDNN 9.1.0.70

- **Symptom:** Demucs / WhisperX crashed on the RunPod image after a pip install pulled `nvidia-cudnn-cu13`.
- **Root cause:** CUDA 13 cuDNN libraries overrode the CUDA 12 set that CTranslate2 / torch 2.6 expect.
- **Solution:** Pin `nvidia-cudnn-cu12==9.1.0.70`, uninstall `*-cu13` wheels, and assert `libcudnn.so.9.1` in the Dockerfile. See PRs [#13](https://github.com/Wasim-Shaikh25/AutoDub/pull/13), [#17](https://github.com/Wasim-Shaikh25/AutoDub/pull/17).

### Stage 5 reloaded `faster-whisper tiny.en` 49 times

- **Symptom:** Intelligibility checks dominated Stage 5 wall clock. A duplicate pass ran again after rewrite, and fallback Chatterbox reloaded too.
- **Root cause:** The tiny.en singleton was unloaded between lines/passes, and fallback TTS was constructed per retry.
- **Solution:** Cache tiny.en and fallback Chatterbox for the whole Stage 5 run. See PR [#17](https://github.com/Wasim-Shaikh25/AutoDub/pull/17). v8 adds a thread lock so Stage 6 cannot load it seven times in parallel.

### Slow CPU Stage 6 mix/QA

- **Symptom:** Cinema blend, mix, and QA were single-threaded and slow on a 10-minute clip.
- **Root cause:** Per-clip Python loops and serial QA measurement.
- **Solution:** CPU thread pools for cinema blend and QA, cached intelligibility reuse. See PRs [#14](https://github.com/Wasim-Shaikh25/AutoDub/pull/14), [#17](https://github.com/Wasim-Shaikh25/AutoDub/pull/17).

### Stage 5 rewrite sent verified `"Call 911."` through Korean NLLB

- **Symptom:** A verified English cue became `"Call 119 and call 119!"`.
- **Root cause:** The rewrite path treated verified subtitles like NLLB output and retranslated from Korean.
- **Solution:** Rewrite verified English with English compress/expand only. Never send those lines through Korean NLLB. See PR [#17](https://github.com/Wasim-Shaikh25/AutoDub/pull/17).

### Overly conservative turn merging (`119 -> 112`)

- **Symptom:** Adjacent same-speaker cues stayed split, so one turn became many TTS jobs.
- **Root cause:** Turn-merge gap was too tight after earlier fragmentation fixes.
- **Solution:** Same-speaker turns merge across a wider silence gap (about 0.58 s) while still splitting on real speaker changes. See PR [#17](https://github.com/Wasim-Shaikh25/AutoDub/pull/17).

### Dockerfile line 106 heredoc syntax error

- **Symptom:** `docker build` failed to parse the image. CI never reached the GPU layers.
- **Root cause:** A `RUN python - <<'PY'` heredoc was followed by more shell on the same instruction (`ldconfig`).
- **Solution:** Split the heredoc and `ldconfig` into separate `RUN` lines. CI now parses Dockerfile heredocs and runs `docker buildx build --check` when available. See PR [#18](https://github.com/Wasim-Shaikh25/AutoDub/pull/18).

## v8 — frame sync, emotion, Stage 6 QA, speed (this change)

### 1.88 s global video/audio frame sync offset

- **Symptom:** Dubbed speech started at `0.000s` while HEVC picture from a `-c copy` cut had `video start_time = 1.888s` and `audio start_time = -0.006s`. Mouths and English drifted by about 1.88 s.
- **Root cause:** Stream-copy cuts keep the source PTS. Extract wrote a WAV whose t=0 followed the audio stream, then mux copied the delayed video timestamps onto dubbed audio that started at zero.
- **Solution:** Probe both stream `start_time`s with ffprobe. Log the offset. On extract, trim or pad the WAV so t=0 is the first video frame. On mux, pad/trim dubbed audio to the copied video `start_time` and pass `-avoid_negative_ts make_zero`. Dense-window cuts remux with zero preload/delay. Alignment target is under 30 ms.

### Per-line start/end frame drift

- **Symptom:** 14/119 lines shifted more than 0.5 s. Some started up to 1.59 s early via `borrowed_before`; others overran by +2.68 s.
- **Root cause:** Natural mode could borrow up to 1.20 s of silence *before* the actor opened their mouth, and after-borrow plus capped stretch let lines run long into the next window.
- **Solution:** Cap `borrowed_before` at 0.25 s and `borrowed_after` at 0.35 s. Stage 6 QA now fails `start_drift > 0.25s` and `end_overrun > 0.35s`.

### Flat anger / intensity / expression

- **Symptom:** 0/119 lines tagged `angry`. Intensities sat at 0.31–0.46. Shouted scenes came out calm.
- **Root cause:** Three stacked bugs:
  1. `Chatterbox-Turbo` drops `exaggeration` and `cfg_weight` (`_TURBO_BLOCKED_KWARGS`), so Turbo cannot act.
  2. Stage 5 replaced 68/103 line refs with a calm 6–7 s cluster clip (`SPEAKER_XX.wav`) because Turbo wants a prompt longer than 5 s.
  3. Emotion scoring averaged lexical tags with a compressed waveform intensity and never used speaker-relative RMS, pitch range, or cadence.
- **Solution:** Acoustic + textual scoring using speaker-median RMS, pitch std/slope, speaking rate, and `!` / interjections. Loud tense lines score `angry` / `excited` / `urgent` at intensity 0.55–0.95. Emotional lines keep their own clip (Turbo pads/loops it). IndexTTS gets cluster `spk_audio_prompt` plus the line’s `emo_audio_prompt` and the 8-emotion vector. `--tts chatterbox-turbo` keeps Turbo for calm lines and routes high-emotion lines and QA repairs to IndexTTS-2.5 when checkpoints exist, otherwise standard Chatterbox with exaggeration 0.65–0.95 and cfg 0.3–0.6. Emotion repairs never go back through flat Turbo.

### Stage 6 QA did not enforce a layer-by-layer match

- **Symptom:** QA flagged only 2 prosody mismatches and 2 start drifts. Failed lines were re-synthesized through the same flat Turbo + calm cluster path. Word / length / intensity / emotion / timing parity was not required before export.
- **Root cause:** `compare_vocal_layers` computed intensity mismatch but did not add it to `reasons` or `needs_resynth`. Prosody failed only when correlation was tiny *and* intensity already mismatched. Drift thresholds were 0.30 s. Repair called `build_tts(settings)`, which for `--tts chatterbox-turbo` was Turbo again.
- **Solution:** Per foreground line, compare original vocals vs dubbed vocals on words/WER, length and frame timing, RMS/intensity envelope, pitch/arousal/rate, and layer overlap. Failures re-synthesize on the expressive backend with the line emotion ref, splice into `dubbed_fg_vocals.wav` and `mixed.wav`, then rewrite `qa_report.json` with before/after metrics.

### Speed bottlenecks pushing a 10-minute clip past 15 minutes

- **Symptom:** Stage 6 QA raced 7 threads that each loaded `tiny.en`. tiny.en was unloaded after Stage 5 and loaded again after QA repair. A 61 s stall sat between Stage 5 end and Stage 6 blend. Stage 5 took 8 m 34 s; Stage 6 blend/loudness took 86 s.
- **Root cause:** No lock around the whisper singleton. Pipeline `unload()` after Stage 5 dropped a model Stage 6 immediately needed. Cinema blend re-decoded every clip just to read duration. Loudness match ran ebur128 on the full video instead of `stage1/audio.wav`.
- **Solution:** `threading.Lock()` around tiny.en load and transcribe. Keep tiny.en across Stage 5 and Stage 6; unload only after QA. Cinema blend uses fitted durations. Loudness matches the extracted WAV. Target: a 10-minute clip finishes in under 10 minutes on one RTX 4000 Ada or RTX 3090.

## How to verify

```bash
pip install -e ".[dev]"
pytest -q
```

On a GPU pod, follow [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md). After a 10-minute test clip, read `sync_report.json` and `qa_report.json`: start drift should stay within 0.25 s, angry lines should not be tagged neutral at intensity 0.3, and `qa_report.json` should list layer repairs that were remixed before mux.
