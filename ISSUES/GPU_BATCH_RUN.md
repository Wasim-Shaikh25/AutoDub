# GPU_BATCH_RUN.md — one batched RunPod session (runbook)

**Owner rules this satisfies** (`AGENTS.md` → "RunPod / GPU usage"): **$1 max
spend, batch everything, video artifact mandatory.** One pod, one ordered
manifest, every producing step muxes a downloadable `.mp4` the owner watches —
text metrics are supporting evidence, never the proof.

**Entrypoint:** `ISSUES/gpu_batch.sh` — run it once over SSH; it executes the
manifest, writes everything to `/workspace/outputs/gpu_batch/`, enforces a hard
wall-clock budget cap, and stops/terminates the pod itself at the end
(`autodub.cost.stop_runpod_pod`, REST + GraphQL fallback — `runpodctl` is not in
the image; `RUNPOD_API_KEY` + `RUNPOD_POD_ID` must be set, `RUNPOD_POD_ID` is
injected by RunPod automatically).

**Sources:** `FEATURES.md` "GPU-validation checklist" (18 items),
`ISSUES/ISSUE-45/` (kill test = flagship), `ISSUES.md` GPU-queued items
(25/29/30/32/33–37, 102), `RUNPOD_GUIDE.md` (pod/image/`INSTALL_INDEXTTS` flow),
`ISSUES/ISSUE-102/README.md`.

---

## 0. What must be true before launch (owner side, ~5 min, unbilled)

1. **Pod:** 1 GPU (`gpuCount: 1` — never 2+), image `ghcr.io/wasim-shaikh25/autodub:latest`,
   network volume ≥50 GB mounted at `/workspace`, SSH enabled. Preferred card:
   **RTX 3090 @ ~$0.22/hr** (24 GB fits IndexTTS-2.5 fp16 alongside nothing else
   loaded); RTX 4000 Ada @ ~$0.24/hr works; A40 @ $0.59/hr only if the cheap
   cards are gone (halves the safe time budget — see §3).
2. **Env on the pod:** set `RUNPOD_API_KEY=<owner's key>` in the pod env so the
   script can self-terminate. Everything else (`HF_HOME`, `AUTODUB_*`,
   `RUNPOD_POD_ID`) is already handled by the image's `/etc/rp_environment`
   export into SSH sessions.
3. **Media:** put the test episode at `/workspace/data/episode.mp4` **or** pass
   `GDRIVE_ID=<file id>` (the script `gdown`s it — `gdown` is already in the
   image per the Dockerfile).
4. **Get `ISSUES/` onto the pod.** The Docker image ships only `/app/src` +
   `/app/scripts` — **`ISSUES/` is not in the image**, and `ISSUES/ISSUE-45/out/`
   fixtures are `.gitignore`d (`*.wav`). Two supported ways:
   - `git clone --depth 1 -b fix/audit-followups https://github.com/Wasim-Shaikh25/AutoDub.git /workspace/repo`
     (the script does this itself if `ISSUES_DIR` isn't found — needs the repo
     reachable from the pod), or
   - `scp -r ISSUES/ root@<pod>:/workspace/ISSUES/` and run
     `ISSUES_DIR=/workspace/ISSUES bash /workspace/ISSUES/gpu_batch.sh`.
   The kill-test does **not** need the gitignored `out/` fixtures: it builds its
   manifest from the session's own dub run (real Korean line audio, real word
   timestamps, real speaker refs — see `kt_build_manifest.py` below), which is a
   *stronger* test than replaying the old dash fixture.
5. **Optional:** `scp cast.json` (hand-written cast list) to
   `/workspace/data/cast.json` for `speaker_eval`; `--glossary names.json` to
   `/workspace/data/` if you want item-30 name respelling exercised.

Launch:

```bash
ssh root@<pod-ip> -p <port>
export RUNPOD_API_KEY=...            # if not already in pod env
HOURLY_USD=0.22 bash ISSUES/gpu_batch.sh    # or from the clone: bash /workspace/repo/ISSUES/gpu_batch.sh
```

Everything below this line is what the script does, in order.

---

## 1. Session manifest (ordered — cheap gates first)

Each row: what it validates → the exact command the script runs → expected
artifact → ~minutes on a 3090 → which `ISSUES.md` item / `FEATURES.md`
checklist row it clears. "clears the GPU gate" = evidence produced for owner
sign-off, not "LLM says closed" — `ISSUES.md` status flips only after the owner
watches the artifacts.

### Phase S0 — gates (fail fast, nearly free)

| # | Step | Validates | Command (as run by gpu_batch.sh) | Artifact | ~min | Closes |
|---|------|-----------|----------------------------------|----------|------|--------|
| S0a | env gate | GPU visible, torch CUDA, ffmpeg/NVENC, `autodub` importable | `nvidia-smi`; `python -c "import torch; torch.cuda.is_available()"`; `ffmpeg -version`; `autodub --help` | `run.log`, `steps.jsonl` | 2 | checklist #1 gate |
| S0b | ISSUES/ + deps | kill-test scripts present; `speechbrain`+`scikit-learn` installed for ISSUE-102 / GP curves | `git clone --depth 1 -b fix/audit-followups $REPO_URL /workspace/repo` (if needed); `pip install -c /app/constraints-gpu.txt speechbrain scikit-learn` | `run.log` | 4 | enables #102, #45 |
| S0c | model cache | core weights on volume (`download_models.sh` skipped if `.autodub_cache_ready` marker exists); IndexTTS2 code+weights | `bash /app/scripts/download_models.sh`; `env PIP_CONSTRAINT=/app/constraints-gpu.txt bash /app/scripts/install_indextts2.sh` (only when `config.yaml` missing) | `/workspace/models/` | 0 warm / ~10 cold | enables #49, all dub steps |
| S0d | media | test episode present | `gdown --fuzzy "…/$GDRIVE_ID/view" -O $EPISODE` (only if needed) | `/workspace/data/episode.mp4` | 0–3 | all dub steps |

### Phase S1 — the mandatory-video core run (also the biggest single item)

| # | Step | Validates | Command | Artifact | ~min | Closes |
|---|------|-----------|---------|----------|------|--------|
| S1 | 10-min dense-window dub, Turbo+NLLB | the whole core loop: extract→Demucs→ASR→diarize→refs→translate→TTS(Turbo, exercises s3tokenizer)→sync(150 ms late rule)→QA→mux. `--pick-dense-window` does find+cut+sidecars internally | `autodub dub $EPISODE --source-lang ko --target-lang en --tts chatterbox-turbo --translator nllb --pick-dense-window 600 --resume --output $OUT/dub_10min -v` | `dub_10min/*.dense.dubbed.mp4` (+`.phone.mp4`), `*.dubbed.srt`, `*.sync_report.json`, `*.qa_report.json`, `*.dense_window.json`, `.work_*/stage2/speaker_evidence.json`, `.work_*/stage5/turns.json` | 11 | checklist #1+#2; items **25** (ROBOTIC SNR/ref gates exercised), **29**/**32** (owner listen), **33-partial** (one current-pipeline render), **35** (Turbo synth = R0/R1 live-check), checklist #6 (`sync_report.json` late rows under `late_line_policy=strict`), items 56/61 (registry + identity gate run inside stages 3/5), #76/#72/#77 hybrid/intensity (routes to IndexTTS if installed, honest Chatterbox fallback logged), #60 pitch clamps, #108/#109 QA |

### Phase S2 — ISSUE-45 kill test (flagship)

Builds the manifest **from S1's own outputs** — real Korean line vocals
(`stage3/lines/<id>.wav`), real Whisper word times (`translated_final.json`),
real clone refs (`stage3/<speaker>.wav`), top-3 lines by `emotion_intensity`.

| # | Step | Validates | Command | Artifact | ~min | Closes |
|---|------|-----------|---------|----------|------|--------|
| S2a | manifest | line selection on real data | `python $TOOLS/kt_build_manifest.py --work-dir $WORK_DIR --video <sliced.mp4> --out $OUT/killtest/manifest.json --lines 3` *(create-on-pod — inline in gpu_batch.sh)* | `killtest/manifest.json` | 1 | item 45 prep |
| S2b | plan | §4a→§4b→§4c chain on GPU-pod deps: per-word audeering dims + mini aligner (**byte-identical to SimAlign, zero deps** — `simalign`+LaBSE are NOT in the image) + PCHIP curve (scipy already installed; `gp` needs the scikit-learn installed in S0b) | `python $ISSUES_DIR/ISSUE-45/kill_test.py plan --manifest $KT/manifest.json --out $KT/plan.json --aligner mini --device cuda` | `killtest/plan.json` (per-line curve + t*) | 3 | item 45 §7 CPU→GPU parity check |
| S2c | synthesis | **real IndexTTS-2.5 inference**: condition A (flat: 1 emo_prompt + line vector) + condition C (phrase sweep, concat `C_i.wav`→`C.wav`) + condition **D** (`emo_text` instruction channel — the design note's "first POC", signature-probed) | `python $TOOLS/kt_run_synthesis.py --plan $KT/plan.json --audio-root $KT/audio --out $KT/kt_synthesis.json` *(create-on-pod)* — calls `build_synthesis_jobs` + `try_synthesize(jobs, settings_hint=Settings(tts="indextts2"))` + `tts._model.infer(use_emo_text=…)` | `killtest/audio/<line>/{A,C_i,C,D}.wav`, `kt_synthesis.json` (honest per-job status) | 7 | item **45** §6 audio exists; item **49** real-inference evidence |
| S2d | autoscore | objective arc-match pre-screen (peak position vs intended t*, ±0.35 s) | `python $ISSUES_DIR/ISSUE-45/kill_test.py autoscore --plan $KT/plan.json --audio-root $KT/audio --out $KT/autoscore.json --device cuda` | `killtest/autoscore.json` | 2 | item 45 §6 |
| S2e | blind sheet | human-rating machinery | `python $ISSUES_DIR/ISSUE-45/kill_test.py sheet --plan $KT/plan.json --audio-root $KT/audio --out $KT/ratings` | `killtest/ratings.csv/.html`, `ratings_key.json` | <1 | item 45 §6 |
| S2f | mux | **the watchable artifact**: per line, SOURCE (real video slice) → A → B (title card: "blocked — needs upstream patch") → C → D | `python $TOOLS/kt_mux.py …` then `python $TOOLS/mux_compare.py <line>_spec.json` *(both create-on-pod)* | `killtest/<line>_compare.mp4` (+`.phone.mp4`) | 1 | item 45 §6 video proof |

**Honest gaps recorded, not hidden:** condition **B** (curve FiLM) cannot
render — it needs the upstream IndexTTS-2.5 patch (`indextts_conditioning.md`
Level 2); it appears in the video as a labeled title card and in
`kt_synthesis.json` as `blocked-needs-upstream-patch`. `kill_test.py`'s own
`synthesize` subcommand is bypassed on purpose: it calls `try_synthesize(jobs)`
with no `settings_hint`, so `build_tts` never runs and every job lands in
"skipped: backend unavailable" — the driver calls the same real functions with
a real `Settings`. `try_synthesize` also never concatenates `C_i.wav`→`C.wav`;
the driver does (ffmpeg concat demuxer → `C.wav`, PCM).

### Phase S3 — queued validations (as budget allows; ordered by value/minute)

| # | Step | Validates | Command | Artifact | ~min | Closes |
|---|------|-----------|---------|----------|------|--------|
| S3a | IndexTTS-2.5 in the real pipeline | end-to-end backend run (not just kill-test clips): `--tts indextts2` on a 120 s dense window of the same slice → owner A/Bs it against S1's Turbo dub | `autodub dub $SLICED --source-lang ko --target-lang en --tts indextts2 --translator nllb --pick-dense-window 120 --no-resume --output $OUT/dub_indextts -v` | `dub_indextts/*.dubbed.mp4` (+`.phone.mp4`) | 7 | item **49**; checklist #3; `ISSUES.md` item 98's D-line gap stays a *port* question but "real inference works" is answered |
| S3b | ISSUE-102 A/B | `char_stems.build_character_stems` (WavLM-SV `embed_speaker` + SepFormer) on S1's real `stage1/vocals.wav`; `overlap_audio.split_overlap_group` on the first genuine 2-speaker overlap; per-stem wavs + accept/reject reasons | `python $TOOLS/issue102_ab.py --work-dir $WORK_DIR --out-dir $OUT/issue102` *(create-on-pod)* + `mux_compare.py $OUT/issue102/ab_spec.json` | `issue102/stems_char_*.wav`, `ab_report.json`, **`ab_char_stems.mp4`** (mix window → each stem same window → separated streams) | 7 | item **102**'s required GPU A/B before any Stage-2/3 wiring; checklist #8 |
| S3c | speaker_eval | fused gender/age vs hand-written cast on a real episode | `python -m autodub.audio.speaker_eval --work-dir $WORK_DIR --cast $CAST_JSON --json` (only if `cast.json` provided) | stdout → `run.log` | <1 | checklist #7 (partial — the neural/face voters' real weights still need InsightFace, not in image → recorded abstention) |
| S3d | resume check | checkpoint/resume (`#121`): identical command → every stage logs "Skipping completed stage N" | `autodub dub $EPISODE … --resume --output $DUB_DIR` (same as S1) | `run.log` | <1 | checklist #11 (resume half; `--auto-stop-pod` is proven by this script's own self-stop) |

### Stretch (only with `RUN_STRETCH=1`, still inside the same cap)

| # | Step | Validates | Command | Artifact | ~min | Closes |
|---|------|-----------|---------|----------|------|--------|
| X1 | Turbo paralinguistics dub | `[laugh]`/`[sigh]`/`[gasp]` tags audible on real lines | `autodub dub $SLICED … --tts chatterbox-turbo --turbo-paralinguistics --no-resume -o $OUT/dub_turbo_para` | `dub_turbo_para/*.dubbed.mp4` | 4 | #77 listen; checklist #4 partial |
| X2 | background-speech discovery | `discover_background_speech` re-ASR + promote (no CLI flag — env var on the Settings field) | `env AUTODUB_DISCOVER_BACKGROUND_SPEECH=1 autodub dub $SLICED … -o $OUT/dub_bgspeech` | `dub_bgspeech/*.dubbed.mp4`, stage2 discovery logs | 5 | checklist #9; FEATURES #7/#8 |
| X3 | chunk-mode measurement | `measure_chunking.py` real run: single vs `--chunks --reuse-prepare`, wall time, peak VRAM, joins report, speaker-ID consistency | `python /app/scripts/measure_chunking.py $SLICED --out $OUT/measure --chunk-seconds 120 --skip-no-reuse` | `measure/measurement.json`, chunked+single `*.dubbed.mp4` | 18 | checklist #10; FEATURES #120 |

### Phase S4 — package + self-stop (always runs)

`*.phone.mp4` re-encodes (crf 26, faststart) of every headline video →
`batch_summary.json` (per-step rc/seconds, artifact list, elapsed,
`est_cost_usd` from `HOURLY_USD`) → `stop_runpod_pod(terminate=True)` when
`RUNPOD_API_KEY`+`RUNPOD_POD_ID` are set (`GPU_BATCH_STOP_POD=0` to opt out,
`GPU_BATCH_TERMINATE=0` to stop-not-terminate). If the env vars are missing the
script ends with a loud **TERMINATE THE POD MANUALLY** warning — the pod still
bills while idle.

---

## 2. Create-on-pod scripts (the only non-repo code)

All four live **inline** in `gpu_batch.sh` as heredocs (written to
`$OUT/tools/` at runtime) — nothing external is invented or fetched:

| Script | Why it doesn't exist in the repo |
|--------|----------------------------------|
| `mux_compare.py` | No comparison-muxer exists anywhere. JSON spec → labeled SOURCE/video-slice + `showwaves` wav segments + title cards for blocked conditions → one mp4. Probes `drawtext` once; if the image's ffmpeg lacks libfreetype it drops labels instead of failing (artifact is mandatory, labels aren't). |
| `kt_build_manifest.py` | `kill_test.py` needs a manifest; no builder exists. Reads `stage5/translated_final.json` (fallback `stage2/segments.json`), `stage3/refs.json`, `stage3/lines/*.wav`; picks top-N `emotion_intensity` foreground lines with ≥2 word spans in 0.8–6.0 s; rebases word times to the line clip. |
| `kt_run_synthesis.py` | `kill_test.py synthesize` never reaches a backend (no `settings_hint` → always "skipped"). This calls the same real `build_synthesis_jobs`/`try_synthesize` with `get_settings(tts="indextts2", device="cuda")`, then concats `C_i→C.wav` (harness gap) and adds condition D via `_accepts`-probed `use_emo_text`/`emo_text`. |
| `issue102_ab.py` | No A/B harness exists for `char_stems`/`overlap_audio` — that's exactly what ISSUE-102's README says is missing. Runs `build_character_stems(vocals, sr, embed_speaker, …)` + `split_overlap_group` on real data, writes `ab_report.json` + mux spec. |

Everything else the script calls is a real shipped/tested entry point:
`autodub` CLI, `scripts/download_models.sh`, `scripts/install_indextts2.sh`,
`scripts/measure_chunking.py`, `python -m autodub.audio.speaker_eval`,
`autodub.cost.stop_runpod_pod`, and the `ISSUES/ISSUE-45/*.py` POCs.

---

## 3. Time & budget math

Planning rates (check live price before launch — `RUNPOD_GUIDE.md` §1):

| GPU | $/hr | planned core minutes* | planned cost | hard cap (`$0.80 ÷ rate`) | spend at cap |
|-----|------|----------------------|--------------|---------------------------|--------------|
| RTX 3090 | 0.22 | ~55 min | **$0.20** | **218 min** | $0.80 |
| RTX 4000 Ada | 0.24 | ~55 min | $0.22 | 200 min | $0.80 |
| A40 (Secure) | 0.59 | ~55 min | $0.54 | 81 min | $0.80 |

\* S0 gates ~7 + S1 dub ~11 + S2 kill-test ~14 + S3a/S3b ~14 + S3c/S3d ~1 +
packaging ~2 ≈ **49–60 min**, assuming a warm model volume (cold cache adds
~10 min of one-time downloads — still billed, still inside the cap). All
minutes are estimates, not measured — `steps.jsonl` records the real seconds
per step; `batch_summary.json` prints `est_cost_usd` from actual elapsed time.

**Hard cutoff (non-negotiable):** `MAX_MINUTES = floor($0.80 / $HOURLY_USD × 60)`
— **218 min on a 3090**, 200 on 4000 Ada, **81 on an A40**. Every step runs
under `timeout <remaining>`; when <300 s remain, remaining steps are recorded
as `skipped: budget cap` and the script jumps to packaging + self-stop. Even a
hung step dies at the cap. `$0.80` ceiling inside the `$1` owner cap leaves
~$0.20 margin for boot time, download variance, and volume/egress cents.

**Margin:** planned $0.20 vs. $1.00 cap = **5× headroom** on a 3090. Even with
a cold volume, IndexTTS install, and every stretch item (`RUN_STRETCH=1`,
+~27 min) the plan is ≈ $0.35. The A40 is the only card where the core plan is
close to the ceiling — skip `RUN_STRETCH` there.

---

## 4. Video artifacts (what the owner downloads and watches)

All under `/workspace/outputs/gpu_batch/` — download the whole folder.

| File | What it proves when watched |
|------|------------------------------|
| `dub_10min/*.dense.dubbed.mp4` (+`.phone.mp4`) | **The** artifact: core dub on Turbo — voices in-gender and ±4 st (items 29/32), no robotic takes (item 25), late lines inside 150 ms (checklist #6 → also `sync_report.json`), QA column sane (`qa_report.json`), no angry→neutral collapse (checklist #4 partial — fusion #73/#74 are still unwired, honestly noted). |
| `killtest/<line>_compare.mp4` (× up to 3) | ISSUE-45 flagship: SOURCE (real video moment) → A flat → B (title card: blocked/needs upstream patch — honest, not faked) → C phrase sweep → D `emo_text`. The arc question ("does the intensity shift land where the source's did?") is answerable by watching; `autoscore.json` + `ratings.*` support it. |
| `issue102/ab_char_stems.mp4` | Mix window → each `char_XX` stem over the same window → separated overlap streams. If a stem carries the other speaker's voice, you hear it — that's the wiring go/no-go for item 102. |
| `dub_indextts/*.dubbed.mp4` (+`.phone.mp4`) | IndexTTS-2.5 pipeline output vs the Turbo dub of the same window — item 49's comparison on angry lines, plus expression-vs-Chatterbox listen (checklist #3). |
| `dub_turbo_para/*.dubbed.mp4`, `dub_bgspeech/*.dubbed.mp4`, `measure/` (stretch only) | paralinguistic tags audible (#77); promoted background speech (#7/#8); chunk-mode joins (`measure/measurement.json` + chunked dubs). |

---

## 5. Fallback tiers — if IndexTTS-2.5 can't fit

IndexTTS can be missing three ways: weights absent (`config.yaml` never lands),
`install_indextts2.sh`'s editable install unresolvable under the pinned stack
(transformers 5.2 vs upstream's requirement — **a real item-49 finding, recorded
not hidden**), or VRAM pressure. In all cases the script self-degrades — steps
record `skipped: <reason>` and the session still produces video.

| Tier | Condition | What still runs → video |
|------|-----------|--------------------------|
| T0 | no IndexTTS code/weights at all | S1 Turbo dub (hybrid honestly falls back to standard Chatterbox, logged) → `dub_10min` video; S2 **plan/autoscore/sheet/manifest still run** (`pending-gpu` jobs recorded skipped — the §6 machinery minus audio); S3b ISSUE-102 A/B → `ab_char_stems.mp4` (unaffected); S3c/S3d. Freed minutes go to RUN_STRETCH. Kill-test synthesis deferred — item 45 stays GPU-gated, reported as such. |
| T1 | IndexTTS installed, VRAM-tight | `KILL_LINES=1 bash ISSUES/gpu_batch.sh` (1 line ≈ 4 synth jobs + D instead of ~10); fp16 is already on (`indextts_fp16` default); driver runs standalone so no other model is resident. |
| T2 | `pip install` fails / no PyPI reach | `SKIP_PIP=1` → ISSUE-102 degrades to clustering-only partial A/B (stems built, overlaps stay raw — still real, still videoed); GP method unavailable → pchip only; simalign already avoided (`--aligner mini`). |
| T3 | no `speechbrain` specifically | same as T2's ISSUE-102 degradation — recorded in `ab_report.json` (`sepformer_loaded: false`). |
| T4 | drawtext-less ffmpeg | mux drops labels, keeps showwaves + audio — artifact still produced. |
| T5 | no `cast.json` / no episode media | `speaker_eval` skipped; without `episode.mp4`+`GDRIVE_ID` all dub-dependent steps self-skip (S0 gate still reports env truth) — pod self-stops at the cap regardless. |

**Deliberately NOT attempted this session** (honest exclusions):
- **ISSUE-34 (K=4 startup trace)** — the multi-instance runner is LOST
  (`FEATURES.md` #127); nothing to launch. Stays open.
- **ISSUE-36 (batched TTS)** — never implemented (`FEATURES.md` #128); the
  `--tts-workers auto` pool is exercised inside S1 but that's worker
  parallelism, not batching. Stays open.
- **ISSUE-37 / item 39 (full episode vs 30 min)** — a 60-min run alone is
  ~35–60 GPU-minutes; it can't share a $1 pod with the kill test. That's the
  *next* session's sole purpose, sequenced after this one per ISSUE-37's own
  README ("after item 33").
- **ISSUE-104 real-adapter validation** — needs the ~5 GB 4-bit Qwen download +
  VRAM headroom; candidate for the same next session or `RUN_STRETCH=1` on an
  A40-sparing basis — not silently half-run.
- **`--whisper-draft` / LaBSE crosscheck / `--one-shot-llm`** (checklist #13)
  and non-{en,ko} language smoke (checklist #14) — download-heavy optional
  paths; parked behind the stretch rationale above rather than silently eating
  the cap.
- **ISSUE-56 (nonverbal classifier)** — gated on a human picking M-copy vs
  merged first; `discovery/nonverbal.py` stays inert.

---

## 6. Env knobs (all optional, all with safe defaults)

`GPU_BATCH_OUT`, `EPISODE`, `GDRIVE_ID`, `DUB_SECONDS` (600), `IDX_DUB_SECONDS`
(120), `KILL_LINES` (3), `CAST_JSON`, `HOURLY_USD` (0.22), `BUDGET_USD` (0.80),
`GPU_BATCH_MAX_MINUTES` (auto = $0.80/hr), `RESERVE_S` (300), `RUN_STRETCH` (0),
`WANT_INDEXTTS` (1), `RUN_SIMALIGN` (0), `SKIP_PIP` (0), `GPU_BATCH_STOP_POD`
(1), `GPU_BATCH_TERMINATE` (1), `REPO_URL`, `REPO_REF` (fix/audit-followups),
`REPO_DIR`, `ISSUES_DIR`.

### 6a. Lessons from session 1 (2026-12-31, pod `ju90ygaoxl5lwu`, A4000 16GB)

Set these env vars **before** launching `autodub dub` on a 16GB card — they cut
most of the session's wasted time:

```bash
# HF_HUB_OFFLINE=1 looks like it should skip the remote cache-check on every
# LLM reload — but it BREAKS Chatterbox-Turbo: its per-line file resolution
# does a Hub lookup that fails offline (speed test 1 produced 0 TTS wavs).
# Leave it unset; the reload waste is better fixed by keeping the model
# resident (the 3B below makes that affordable).
export AUTODUB_LLM_MODEL="Qwen/Qwen2.5-3B-Instruct"   # ~2GB 4-bit vs 7B's ~5GB — kills most transient OOMs, frees VRAM for parallel IndexTTS
# NOTE (session-1 finding): the env var alone is DEAD — config.py pre-fills
# llm_model with the 7B default so the env fallback never fires. The script
# passes --llm-model "$AUTODUB_LLM_MODEL" on every `autodub dub` call instead.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # reduces fragmentation-driven OOM retries
```

Observed without them: ~228 `Loading local` cycles (one per LLM call — the
adapter unloads after every call to share VRAM), **280 transient CUDA OOMs**,
**25/127 TTS lines exhausting 4/4 retries → fallback**. On 16GB, `autodub dub`
stage-5 + IndexTTS-2 (~5GB) cannot overlap; IndexTTS must run solo after the
dub, or in the venv when VRAM frees. The venv recipe that worked:

```bash
python -m venv --system-site-packages /workspace/venv-idx
/workspace/venv-idx/bin/pip install transformers==4.52.1 tokenizers==0.21.0 \
    accelerate==1.8.1 safetensors==0.5.2 openai-whisper munch cn2an g2p-en \
    jieba json5 wetext WeTextProcessing descript-audiotools==0.7.2 modelscope
PYTHONPATH=/opt/index-tts /workspace/venv-idx/bin/python idx_synth.py \
    --text ... --ref <speaker.wav> [--emo-text 'calm, warm'] --out x.wav
```

(`hf download IndexTeam/IndexTTS-2 --local-dir /workspace/models/indextts2` —
the old `huggingface-cli` name no longer exists in the image.)

## 7. After the run — owner checklist

1. Download `/workspace/outputs/gpu_batch/` (or the `*.phone.mp4` subset on a phone).
2. Watch: the 10-min dub → the kill-test compare clips → the ISSUE-102 A/B →
   the IndexTTS dub. Fill `killtest/ratings.csv` blind, then
   `python ISSUES/ISSUE-45/kill_test.py score --ratings ratings.csv --key ratings_key.json`
   locally for the §6 verdict.
3. Read `batch_summary.json` — real per-step seconds + `est_cost_usd`.
4. Confirm the pods list is empty / `$0/hr` (or terminate manually if
   `RUNPOD_API_KEY` wasn't set).
5. Update `ISSUES.md` statuses only for what the artifacts actually prove —
   per AGENTS.md, items stay open until a batched run *clears* them and the
   owner signs off.
