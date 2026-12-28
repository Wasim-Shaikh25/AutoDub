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
- **Solution:** Strict single-GPU rule. All Stage 5 workers stay on `cuda:0` (the first visible device). RunPod pods must use `gpuCount: 1`. See PRs [#5](https://github.com/Wasim-Shaikh25/AutoDub/pull/5), [#14](https://github.com/Wasim-Shaikh25/AutoDub/pull/14).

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

## v8 — frame sync, emotion, Stage 6 QA, speed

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

## v8 deep triage and PR #20 solutions

Forensic pass on the v8 RunPod preview of `The.K2.S01E01`, dense window `39:00–49:00`. PR [#20](https://github.com/Wasim-Shaikh25/AutoDub/pull/20) lands the six fixes below. Stretch stays inside the ±8% Rubber Band polish band. Timing misses are rewritten, never hard-stretched.

### 1. QA repair splice left old tails, and pause insertion wrote digital-zero holes

- **Symptom:** 12/18 repaired turns in v8 were shorter than the take they replaced. The old tail kept playing after a gap. Longer repairs overlapped the next line. Separately, 46/103 raw clips contained literal digital-zero (−240 dB) silences. 37/119 segment windows stretched across long silences or into neighbouring lines. `seg_0087` had a 14.6 s zero hole inside a 17.26 s window; `seg_0070` had a 4.58 s hole. Same-speaker turns still split at 0.58 s, while a few different speaker IDs were merged into one turn (`seg_0009`).
- **Root cause:** `stages/qa.py::_splice_repaired_clip` wrote `fg[offset:end] = piece` without clearing the full original span, and spliced raw TTS with no trim, level-match, pitch, or cinema blend. `tts/beats.py::synthesize_with_pauses` inserted `np.zeros` for every detected pause, including multi-second non-speech gaps that `detect_internal_pauses` treated as dramatic beats. Turn merge allowed shattered speaker IDs to share a clip.
- **Solution:** Clear the full original clip span, fill with room tone, and crossfade the repaired take. Run repairs through trim, level-match, formant-preserving pitch, and cinema blend. Reject a repair that would overlap the next line’s original start minus gap. Bound windows to acoustic speech, split internal non-speech gaps longer than 0.8–1.0 s, re-insert only genuine internal pauses capped at ~0.6 s, and fill those pauses with room tone. Same-speaker turns may merge across ~1.0 s when continuous. Different speaker IDs never share a turn.

### 2. Between-line Korean leaks, music pumping, and crushed SFX

- **Symptom:** Mix added raw `vocals.wav` back at about unity outside the 89 bleed windows, leaking **12.8 s of loud raw Korean** across 22 gaps. `suppress_vocal_bleed` carved **−23 to −30.5 dB out of 150–4000 Hz** across 66% of the runtime with 18 ms edges, so music pumped muffled → bright at every dialogue edge. Demucs already kept Korean bleed in the music stem near −38 dB. **97 of 101** sharp SFX hits that landed in the vocal stem fell inside bleed windows and were crushed by the 48 dB duck (median **−29.7 dB**).
- **Root cause:** The three-layer mix treated the original vocal stem as an ambience bed and ducked it as speech. Bleed suppression used a deep mid-band hole instead of a vocal-aware gate.
- **Solution:** One Demucs pass now writes `drums.wav`, `bass.wav`, `other.wav`, and `music.wav` (`bass + other`). The mix is four buses: Music (`bass + other`), Percussive/SFX (`drums` + non-speech vocal-stem transients), Dialogue (dubbed English), and room-tone ambience. Raw `vocals.wav` is never added back. Non-speech laughs, breaths, and sharp hits stay at unity on the SFX/ambience bus. Leftover Korean speech in gaps is gated. Silent holes get room tone from the quietest background. Bleed suppression is a gentle spectral gate, only inside speech windows and only on bins where the vocal stem dominates, with a floor near −12 dB. Music ducking is 3–6 dB RMS sidechain, 80–120 ms attack, 300–500 ms release, plus hold. Master bus uses equal-power clip fades, light glue compression, a −1 dBTP ceiling, and source loudness match with the −23 LUFS floor.

### 3. Cascading timing drift from the foreground gap loop

- **Symptom:** One long line pushed every later line. `seg_0073–0075` pushed `seg_0076` by **+1.87 s**. Background-speech lines went through the same placement loop and could shove foreground neighbours. PR #19 capped borrow at 250 ms before / 350 ms after, but left `min_start = decisions[i-1].placed_end + gap`.
- **Root cause:** `_enforce_gaps_and_overlap` repaired gaps by shifting the current line later, so lateness accumulated.
- **Solution:** Every foreground line stays on its own original acoustic onset, with at most the PR #19 borrow into genuine silence. Each foreground end is hard-capped at `next_foreground.original_start - min_gap`. Overruns are rewritten (section 4), never absorbed by pushing the next line. Background speech, music, and SFX stay locked to the original timeline and are excluded from the foreground neighbour list.

### 4. Equal-length subtitle splits and single-shot duration fitting

- **Symptom:** `_split_window` chopped multi-cue speech windows into equal parts and ignored cue timestamps. That affected **43 segments across 19 groups**, shifted English lines such as `seg_0002` and `seg_0110`, and left **20 English cues uncovered**, so their Korean leaked.
- **Root cause:** Cue-to-vocal mapping grouped by best overlap, then sliced the vocal window into `len(cues)` equal pieces. Stage 5 rewrite produced one alternate take, then polish stretch.
- **Solution:** Match English cues one-to-one in monotonic time order using cue timestamps and acoustic speech. When one speech window holds several cues, split at cue boundaries snapped to local energy minima. Cover every speech-backed cue. A lightweight source-vs-target timing guard catches shifted lines before TTS. When a take misses its acoustic window plus up to ~0.3 s trailing silence, generate **tight / standard / expanded** variants that keep meaning, tone, and names, without stock tails such as `"right now"` / `"over here"`. Local LLM (`--one-shot-llm` / `--llm-verify`) returns all three in one JSON prompt; otherwise a rule-based generator handles contractions, compression, and discourse markers. Variants are pre-ranked by speaker syllable rate; at most the top 2 are synthesized in the same TTS batch. Scoring penalizes overruns, then meaning and naturalness. Rubber Band polish stays within ±8%. CLI and Web UI expose `--dialogue-variants` / `--max-variant-synths`.

### 5. Dialogue pitch sat slightly dark, and the child voice was far too deep

- **Symptom:** Overall dubbed F0 was close to Korean (202.4 Hz vs 197.5 Hz). Male voices sat about 0.9 semitones low. The child voice was **−6.8 semitones** too deep (178.8 Hz vs 266.6 Hz).
- **Root cause:** Stage 5 matched intensity and envelope, but never applied a global dialogue lift or per-speaker F0 correction.
- **Solution:** `--dialogue-pitch-semitones` defaults to `+0.8` (`0.0` disables) on CLI and Web UI. The shift is formant-preserving Rubber Band (`rubberband -F -p`, or `pyrubberband`) on the Dialogue bus only. Per-speaker F0 matching toward the original median voiced F0 is clamped to ±2.0 semitones for adults, and up to +6/+7 semitones for detected child voices. Global offset and F0 correction share one Rubber Band pass.

### 6. How to verify PR #20

```bash
pip install -e ".[dev]"
pytest -q
pytest -q tests/test_pr20_v8_fixes.py tests/test_packaging.py::test_dockerfile_heredocs_parse_as_separate_run_instructions
```

On a GPU pod, follow [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md). After a 10-minute window, confirm `qa_report.json` repairs do not leave old tails, mix gaps contain no raw Korean, SFX hits remain audible, `sync_report.json` shows foreground starts on the original onsets, and child lines are no longer ~7 semitones flat.

## v9 fixes

Full analysis: [docs/V9_ANALYSIS_AND_PLAN.md](docs/V9_ANALYSIS_AND_PLAN.md).

| Problem | Fix |
| --- | --- |
| Several subtitle cues in one speech window were split at the midpoint | Stage 2 passes `vocals.wav` to cue snapping; splits land in the quietest point near each cue boundary |
| Resume reused stale Stage 2/4/5 output after changing subtitle, translator, LLM or sync options | Work-folder name and checkpoint key include a settings fingerprint |
| Ducker hold loop ran per sample (~26M steps per call) | Per-frame hold (20 ms) |
| `- Hi / - Hello` cues voiced as one speaker | SRT/ASS dash-dialogue cues split per speaker |
| Gender decided by pitch alone (checks reused the same estimate) | Evidence fusion: pitch + formant (F3) + Korean address terms (오빠, 언니, 형, 누나); disagreements flagged in `speaker_evidence.json`; `--speaker-overrides` JSON to force a label or merge speakers |
| Mixed-gender splits created phantom speakers | Minority class needs ≥2 lines and ≥1.5 s (or one line ≥2 s) |
| Subtitle track could be shifted or for another cut | Cue offset estimate against ASR, plus a LaBSE meaning check (when `sentence-transformers` is installed); untrusted cues become editable |
| Translation had no episode context | Whole-episode LLM pass (windows with neighbours, speaker, gender, glossary). Human subtitle lines are locked |
| Dialogue only lifted relative to music; drums added after the duck; single-pass loudnorm | Dialogue anchor (shared gain toward -20 dB, max +6 dB), drums ducked with the bed, linear two-pass loudness |
| Fixed 2.5 words/sec for every line | Per-line budget from the original actor's syllables per second against that speaker's median (2.0-3.4 w/s) |
| Dubbed lines could start or end between frames | Line starts and lengths snapped to whole frames when the speed stays inside the polish band; frames recorded in `sync_report.json` |
| Question marks were labelled urgent; only 9 emotions | Six more emotions (surprised, disgusted, tender, anxious, determined, playful); context pass tags emotion and intensity for every line |
| No whole-episode check | `flow_report.json` data in the sync report: per-minute dialogue level, music-to-dialogue ratio, voice switches, drift, clicks |
| Lip-sync (MuseTalk/LatentSync, ~2.3k lines) | Removed. Pipeline is 6 stages. Old stage-7 checkpoints are ignored |
| Dubbed line crossing a picture cut the original did not | `ffmpeg` scene-cut detection (cached in `stage1/scene_cuts.json`); lines are pulled back to the cut or shifted up to 0.35 s; `--no-scene-cuts` to disable |
| Pitch/formants/text could all be wrong together | Optional neural voice-gender vote (`--neural-gender`, small HF model) and optional on-screen face vote (`--face-gender`, needs InsightFace; counts only single-face frames). Both abstain when their model is missing |
| One translation draft | `--whisper-draft`: Whisper's audio translate task as a second opinion shown to the context pass (off by default; loads Whisper large-v3 in Stage 4) |

The neural, face and Whisper-draft paths are tested with fake models only. No real model weights, GPU or video have been run.

## v9 follow-ups: PRs #22, #25 and #26

Found by the architecture review in [docs/ARCHITECTURE_PROPOSALS.md](docs/ARCHITECTURE_PROPOSALS.md) and by review of each PR. All are tested with stubs and synthetic media only; none has been timed or run on a GPU or a real episode.

| Problem | Fix |
| --- | --- |
| Age was not estimated | PR #22: child / teen / young adult / adult / senior from address terms, self cues, the child pitch rule and optional face and neural-model votes; `speaker_overrides.json` accepts `age`; `speaker_eval` scores gender and age against a cast list. PR #25: a face vote needs 5 single-face frames |
| A job's own LLM URL with no key received the server's `OPENAI_API_KEY` | The environment key is only sent to the default endpoint, `AUTODUB_LLM_BASE_URL` or api.openai.com, and the job-level key resolution is kept |
| Resume key covered about 31 of 110 settings and only the file name | Every setting except an explicit exclusion list, plus the video's size and first MiB; Stage 6-only settings use a separate mix key |
| Deterministic errors (missing file, bad ffmpeg input) were retried 3 x 3 or more | They fail once; an ffmpeg error that already retried is marked and never retried by an outer wrapper; Windows file locks are still retried |
| A hung ffmpeg, ffprobe or rubberband stalled a job forever | Every external call has a time limit (`ffmpeg_timeout_s`, default 8 h, for whole-episode steps) and a timeout is not retried |
| `vram.unload` freed nothing | Moves torch modules, and modules a wrapper holds, to the CPU before releasing the cache |
| Web UI defaulted to 0.0.0.0 with no token | Listens on 127.0.0.1; a network interface needs `AUTODUB_API_TOKEN`; `runpod_start.sh` generates and keeps a token |
| Formant analysis aliased high frequencies | Band-limited before downsampling |
| The gender review flag was only logged | Listed after Stage 3, in `sync_report.json`, the chunk merge and the Web UI |
| Chunk mode redid Demucs, Whisper and speakers in every chunk and could give one character different IDs | Chunks reuse the prepare pass (`--reuse-prepare`); a changed cut or reuse setting restarts the chunk; each chunk keeps its own settings copy so its resume key is stable |
| Unused `smooth_stretch_max`, `cautious_stretch_max`, `vocal_duck_db`, `speech_vocal_duck_db` and lip-sync leftovers | Removed |

| Chunks translated and levelled themselves: names, tone and loudness could differ between chunks | The prepare pass translates the whole episode once and measures one loudness target; chunks reuse both (see [docs/CHUNKING_DESIGN.md](docs/CHUNKING_DESIGN.md)) |
| A slice cut between keyframes repeated footage, so merged audio drifted from the merged video | Cuts snap to keyframes; merge places audio after the footage already in the video; `joins_report.json` records the level step and audio/video gap at each join |
| Demucs moved the whole-episode mix to the GPU | The mix stays on the CPU; Demucs moves one segment at a time |

Not a bug: `_video_start()` returns 0.0 on purpose, because Stage 1 aligns the working timeline to the first video frame.

## RunPod 2m09s Netflix Korean trailer (`new_clip_2m09s.mp4`)

These findings come from a real GPU measurement run (`scripts/measure_chunking.py --chunk-seconds 30`) and from Wasim watching the single-pass dubbed MP4. The trailer has burned-in English subtitles in the pixels, so Stage 4 could not lock onto a soft target-language track.

### 1. Stage 5 host-RAM OOM on the A40

- **Symptom:** `auto` TTS workers sized only from VRAM spawned ~11 Chatterbox-Turbo processes (~41 GB VRAM). Each worker also used ~4–5 GB host RAM. The Secure A40 cgroup hit `memory.max = 50 GB` (`oom_kill = 5`) and Stage 5 died with no traceback.
- **Root cause:** `plan_tts_workers` ignored container RAM. A Secure RTX 4000 Ada with `AUTODUB_TTS_WORKERS=3` finished with 0 OOMs and peaked at 50.5 GiB.
- **Fix:** Detect the effective RAM limit from cgroup v2 `memory.max`, cgroup v1 `memory.limit_in_bytes` (ignore huge sentinels above host RAM), and host RAM. Reserve 34 GB for the parent, cached artifacts, and page cache (3 workers peaked at 50.5 GiB, so the base is about 32.5 GiB), budget 6 GB per Chatterbox worker, and clamp `auto` by `min(vram, ram, cpu, pending)` (at least 1). A 50 GB cgroup and the 57.7 GiB Ada pod both plan at most 3 workers, not ~11. Logs print both limits. Explicit `AUTODUB_TTS_WORKERS=N` / `--tts-workers N` still override auto. `scripts/measure_chunking.py` now accepts `--tts-workers`.

### 2. Chunk `reuse_prepare=True` still redid Stages 1–3

- **Symptom:** The chunked measurement created `measure/chunked/_prepare/` and then `chunk_000` wrote its own Demucs stems and re-ran Whisper. The 30 s pass burned the remaining RunPod time on chunk 0 of 4.
- **Root cause:** The prepare seeder refused reuse when the copy-slice duration differed from the planned window by more than 0.35 s, or when the first keyframe sat a few dozen milliseconds after `format_start` (HEVC padding, AAC priming, MKV/TS offsets). Real slices routinely miss that 0.35 s gate.
- **Fix:** Look a short distance ahead for the first keyframe, accept copy-slice padding up to 0.75–1.0 s (measured HEVC padding was about 0.5 s), and slice the prepared stems to the actual sliced duration. A multi-second mismatch still re-runs Stages 1–3.

### 3. `/etc/rp_environment` exported shell internals and `BASH_ENV`

- **Symptom:** PR #29 review on `385e463`: `PWD`, `SHLVL`, `_`, and a global `BASH_ENV=/etc/rp_environment` made every non-interactive bash re-source the snapshot, clobber `$PWD`, and override `FOO=bar bash script.sh`. The file was world-readable `0644` even though it can hold `RUNPOD_API_KEY` / `HF_TOKEN`. Multiline values broke PAM `/etc/environment`.
- **Fix:** Skip shell-internal names, write `${VAR:-...}` so explicit overrides survive, source the file only from login/interactive profiles, drop global `BASH_ENV`, write `/etc/rp_environment` as `0600`, and skip multiline values in `/etc/environment`.

### 4. Dropped speech: 48 seconds of dead silence

- **Symptom:** Source speech at 01:05–01:24 (“I regret taking meth the most.”) and 01:40–02:09 (“I sold more than Park Wang-yeol.”) was present at about −8 dB, but `dubbed_fg_vocals.wav` was silent for 19.6 s and 28.5 s. Only 14 segments were found in 129 s. `seg_0000` was a 9.89 s window for one short sentence; `seg_0005` was 11.40 s and merged two clauses.
- **Root cause:** Primary Whisper/VAD dropped quiet or music-masked lines. Uncovered VAD regions were used only for bleed masking, never re-transcribed. Pause splitting waited for 0.9 s gaps, so two utterances stayed one giant window.
- **Fix:** After primary ASR, scan gaps ≥ 1.5 s with sustained speech-band energy and re-transcribe those slices with VAD off / a lower no-speech gate, falling back to raw `audio.wav` when Demucs attenuated the voice. Split ASR segments on word-timestamp pauses ≥ 0.45 s.

### 5. Frame sync, over-stretch, and turn drift

- **Symptom:** `seg_0000` (`2.32–12.21`, raw 3.29 s) bloated to 7.48 s (`status=short`). `seg_0005` bloated from 6.96 s to 11.16 s. Merging `seg_0012`+`seg_0013` put 7.21 s of TTS into a 4.41 s window, causing 1.80 s start drift and 2.06 s end overrun (`status=capped`).
- **Root cause:** Giant ASR windows made a short line look “too short,” and Stage 5 turn-merge allowed 1.0 s gaps and 14 s turns. Placement could borrow enough silence to walk the line off its true start.
- **Fix:** Tighter ASR windows from the 0.45 s pause split. Turns still merge short same-speaker pauses, but never when the combined window would overrun by more than 0.35 s or drift the start by more than 0.25 s. Start borrow is capped at 0.25 s so short lines stay anchored at the true speech start.

### 6. NLLB-200-600M gibberish survived Stage 4

- **Symptom:** `"한국도 더 이상 마약청정국이 아닙니다."` became `"South Korea is no longer a drug control agency."` `"버닝썬에 대한 죄값은 치러지지 않았어요."` became `"The burning sun wasn't paid."` One line ended `"..., the system was"`. Qwen2.5-7B-Instruct was downloaded, but Stage 4 still emitted raw NLLB.
- **Root cause:** Burned-in pixels are not a soft subtitle track. LLM verify only repaired structurally “suspicious” lines, so fluent but wrong English passed. The context pass was allowed to keep a draft that did not match the Korean source.
- **Fix:** When the LLM is active, every machine line is re-checked against the source. Truncated clauses and known mangled idioms are suspicious. The repair/context prompts retranslate from the original Korean plus neighbouring lines instead of lightly editing broken NLLB. Clean lines that already match stay unchanged.

### 7. Every line tagged angry/excited, garbled Turbo takes, gender mismatch

- **Symptom:** All 14 trailer lines were `angry` or `excited` at 0.78–0.90. Chatterbox-Turbo logged `token_repetition=True`. QA reported `prosody_fails: 9/14`, `intensity_correlation: 0.46`, and `gender_mismatches: 2` (male `SPEAKER_00` / `SPEAKER_01` dubbed as female).
- **Root cause:** Loud documentary speech crossed low RMS thresholds (`intensity_mean >= 0.12`), so `classify_line_emotion` promoted neutral lines to angry/excited. Stage 5 then forced intensity up to 90% of waveform arousal. High exaggeration drove Turbo repetition. Opposite-gender takes were not re-synthesized.
- **Fix:** Raise shout/arousal thresholds, keep calm/serious/neutral delivery, and cap Chatterbox exaggeration in a natural band (≤ 0.72). On `token_repetition`, retry with lower temperature. After TTS, if the take’s pitch gender conflicts with the speaker, retry with safer neutral sampling.

## How to verify

```bash
pip install -e ".[dev]"
pytest -q
```

On a GPU pod, follow [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md). After a 10-minute test clip, read `sync_report.json` and `qa_report.json`: start drift should stay within 0.25 s, angry lines should not be tagged neutral at intensity 0.3, and `qa_report.json` should list layer repairs that were remixed before mux.
