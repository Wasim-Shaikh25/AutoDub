# ISSUE-106 — feature_audit_mix_ops: FEATURES.md audit (mix/QA, chunking, ops, docs, LOST)

Scope: the last four `FEATURES.md` sections — `## Mix, QA & audio metrics` (rows 101–119),
`## Chunking & performance` (rows 120–135), `## Deployment / RunPod / ops` (rows 136–145),
`## Docs / tooling` (rows 146–156) — plus every item in `## Genuinely LOST`. ~50 rows.

Method: current code read on `fix/audit-followups` under `src/autodub/`; deleted mechanisms
read via `git show origin/main:experiments/layer_pipeline/...` and
`git ls-tree -r origin/main`. Every non-`present+wired` verdict carries `file:line` evidence.
Sibling reports in this folder (`audio_defects.md`, `verify_gender_pitch.md`, `speed_plan.md`)
hold the full root-cause writeups referenced here.

## Verdict vocabulary

| Verdict | Meaning |
|---|---|
| `present+wired` | Mechanism exists in `src/autodub` and a live code path reaches it |
| `present-but-unfed` | Code exists but the path that would feed it never fires / is inert / is gated off |
| `abstains` | Capability deliberately absent (removed on purpose or never built); callers abstain honestly |
| `lost` | Existed on `main`, deleted with the tree, no replacement in `src/autodub` |
| `changed-tool` | Capability covered by a *different* mechanism than the row describes |
| `lost→staged` | (LOST section only) replacement drafted under `ISSUES/ISSUE-104|105`, stub-tested, not wired |
| `still-lost` | (LOST section only) no replacement drafted |

---

## A. Mix, QA & audio metrics (rows 101–119)

| # | Feature | Main mechanism (path) | Verdict | src location | Sev | Note |
|---|---|---|---|---|---|---|
| 101 | 4-bus mix (music `bass+other` / percussive-SFX `drums` + non-speech vocal transients / dialogue / room-tone ambience) | `v3.5/layer_dub_v34.py` one Demucs pass → 4 buses | `present+wired` | `audio/mix.py:114-130` (bed = `bass+other`, `+drums` L126-130); vocal transient bus `audio/buses.py:34-57` | med | Bed is built from **raw** split stems — `other.wav` carries the htdemucs vocal ghost at full amplitude under every line; see #102 |
| 102 | Vocal-bleed suppression (spectral gate, −12 dB floor) + mute original vocals on dubbed windows | gated `suppress_vocal_bleed` + vocal mute | **`present-but-unfed`** | `stages/assemble.py:55-61` writes `stage6/bgm_clean.wav` and reassigns `bgm`; but `mix.py:114-130` rebuilds the bed from raw stems whenever `used_split_stems` (always true — `extract.py:136-138` writes them); `bgm_clean` is passed to `mix_timeline` (`assemble.py:131-132`) but loaded only for length (`mix.py:102-105`); QA repair + flow report also get the clean path (`assemble.py:179,209`) while the mixed bed stays raw | **HIGH** | Dead code path — root cause of session-1 echo + Korean leak (`audio_defects.md`). Vocal mute itself is covered: `vocals.wav` never enters the mix; only `recover_nonspeech_vocals` passes gated transients (`mix.py:217-220`) |
| 103 | Three dialogue layers at original intensities (fg / bg-speech ~7–10 dB down / ambient bed) | layered mix at measured levels | `present+wired` | `audio/mix.py:1` (4-layer docstring), `_separate_background_from_foreground` L489-505, `_relevel_layer` L356, `preserve_bg_vocals`/`preserve_ambient_bed` wired L209-220 + web form `server/app.py:194-195` | low | Layer split is SNR-driven (`classify_vocal_layers`); "measured ~7–10 dB" intent preserved via `_relevel_layer` targets |
| 104 | Cinema blend (spectrum match, air rolloff, early reflections, edge fades) | per-clip acoustic blend | `present+wired` | `audio/cinema.py:111-130` `add_early_reflections` (0.55×src@18 ms + 0.28×src@29 ms, wet 0.08 fg / 0.16 bg); `config.py:128` `cinema_blend=True` default; call site `stages/assemble.py:63-111` | **HIGH** | **No A/B gate.** Default-on slapback delay lines are a second candidate cause of the owner-reported echo (`audio_defects.md` symptom 1) |
| 105 | Room-tone fill for silent holes (quietest grain; no digital zeros) | `roomtone.py` grain fill | `present+wired` | `audio/roomtone.py` (grain pick L101-138, `fill_region_with_room_tone` L39-68); wired `buses.py:54,135`, `splice.py:55-62`, `tts/beats.py:87,116` | med | Grain loops verbatim — `_loop_grain` tiles a 0.35 s grain (`roomtone.py:141-146`); tiled Demucs residual = the "gggrgrgrrg" artifact (`audio_defects.md` symptom 3) |
| 106 | Non-speech vocal recovery (laughs/breaths/transients at unity on SFX bus) | transient recovery bus | `present+wired` | `buses.py:34-57` `recover_nonspeech_vocals` + `buses.py:60-93` `source_speech_leak_mask` (harmonicity/crest classifier: keeps quiet laughs, mutes speech); wired `mix.py:217-220` | low | Audio-level keep-original; the *segment-level* gate is #107 |
| 107 | Segment-level nonverbal keep-original gate (`keep_original` policy; `split_mixed`) | `nonverbal_gate.classify`/`split_mixed` — `lv35.py:548-560` (`v353_nonverbal_gate`), `split_mixed_speaker_cues` `lv35.py:272-321` | **`lost`** | `discovery/nonverbal.py:52` `classify` is a documented inert pass-through; `is_nonverbal` never set True (`translate.py:79-83` own comment: "Inert today… item 56 is still unresolved"); called but never fires at `background_speech.py:264-265` | **HIGH** | Classifiers + `keep_original` policy + mixed-span split all deleted. Replacement = SenseVoice events + ISSUE-104 `line_lang_router` non-lexical flag (design only, ISSUE-56 parked) |
| 108 | Per-line layer-by-layer QA (words/WER, length/frame timing, RMS/intensity, pitch/arousal, layer overlap → `needs_resynth`) | `compare_vocal_layers` per line | `present+wired` | `stages/qa.py:220-265` `_layer_compare` → `compare_vocal_layers` (`audio/qa.py`), threaded `stage6-layer` pool L259-265; refreshed post-repair L348-397 | med | Column gaps vs main's scorer: no EARLY_ONSET / INTERNAL_SILENCE gates (`verify_gender_pitch.md`) |
| 109 | QA auto-repair (resynth w/ line emo ref, cleared-span splice + room tone + crossfade, rewrite `qa_report.json`) | bounded resynth + clean splice | `present+wired` | `stages/qa.py` `_resynthesize_failed_qa_segments` (resynth L494+), `splice.py` cleared-span repair, `qa_report.json` rewrite | med | **Model-rebuild churn**: resynth calls `release_cuda_memory` + `build_expressive_tts` (`qa.py:494-495`) and rebuilds the translator (`qa.py:745-751`, unload L785) — the reload thrash #124 was built to kill |
| 110 | Post-TTS intelligibility back-check (multilingual tiny/base whisper, WER/overlap, signal fallback) | back-ASR verify + retry | `present+wired` | `audio/intelligibility.py:140-175` (whisper per-target-lang pick, signal fallback never downloads), score/retry helpers L184-219 | low | Extended to any target (PR #91); locked singleton model #124 |
| 111 | `sync_report.json` + `qa_report.json` | structured reports | `present+wired` | `stages/qa.py` report writes; `sync_report` + `speakers_needing_review` + flow data present | low | — |
| 112 | `flow_report` (per-minute level, music:dialogue ratio, voice switches, drift, clicks) | per-minute metrics | `present+wired` | `audio/flow.py:110` `build_flow_report`; wired `assemble.py:207-210` → `stage6/flow_report.json` | low | FEATURES caveat stands: needs real-episode look |
| 113 | Loudness: −23 LUFS floor, linear two-pass, dialogue anchor, drums ducked with bed, master bus (glue comp, −1 dBTP, fades) | floors + anchor + two-pass | `present+wired` | `audio/loudness.py:15` `LOUDNESS_FLOOR_LUFS=-23.0`, `resolve_target_lufs` L49-66 (floor lift log), `apply_loudnorm` L74+; anchor `mix.py:317` `_anchor_dialogue`; master bus `buses.py:96` (ceiling 0.891); drums on ducked bus `mix.py:126-130` | low | — |
| 114 | Per-stem level matching to character's own track + pitch-distance ≤4 st telemetry | per-stem target + telemetry | `changed-tool` | level side → `_relevel_layer` `mix.py:356` (per-layer targets + active-speech RMS); pitch side → **gate absent** | med | `LvlDiff` column + the ≤4 st PITCH_DISTANCE gate are gone (`verify_gender_pitch.md`); per-*character* (not per-layer) matching absent |
| 115–116 | (merged into #67) | — | — | — | — | bookkeeping rows |
| 117 | `.webm` output mux (VP9+Opus) | codec per suffix | `present+wired` | `audio/ffmpeg.py:477` (libopus), L522-526 (`libvpx-vp9` re-encode path) | low | — |
| 118 | `--audio-only` output path | flag + separate outputs | `present+wired` | CLI flag; `server/app.py:193`; merge honors it `chunks.py:609` | low | — |
| 119 | NVDEC/NVENC hwcodec probes | cached probes | `present+wired` | `audio/hwcodec.py:15,43` (`nvdec_available`/`nvenc_available`); used `ffmpeg.py:331-333` (decode), L572-585 (NVENC→libx264 fallback) | low | — |

## B. Chunking & performance (rows 120–135)

| # | Feature | Main mechanism | Verdict | src location | Sev | Note |
|---|---|---|---|---|---|---|
| 120 | `--chunks`: keyframe-snapped cuts, shared prepare pass, one whole-episode translation + one loudness target, `joins_report.json` | prepare pass + keyframe snaps | `present+wired` | `chunks.py`: `prepare_shared_voice_bank` L124+, shared-translation key reuse L146-183 (`stage4/translated.json` + `.key`), one loudness target L175-183; `check_joins` L868-910 (level step + non-keyframe warning L927), wired L707-708 | med | FEATURES caveat stands: `measure_chunking.py` never run on real media (stub/synthetic only) |
| 121 | Checkpoint/resume (atomic; settings+video fingerprint; separate mix-only Stage-6 key) | fingerprinted checkpoints | `present+wired` | `pipeline.py:96-98` (stale-fingerprint drop), `_checkpoint_key` L206, `_checkpoint_dirname` L218, `_mix_fingerprint` L266, `_settings_fingerprint` L286 | low | — |
| 122 | Season `batch` runner (stage-major, per-stage resume, `--auto-stop-pod`) | stage-major loop + pod stop | `present+wired` | `batch.py` `run_batch` + `auto_stop_pod`; cli `cli.py:248-307` | low | — |
| 123 | Bounded retry policy (fail-once deterministic, WinLock retry, ffmpeg-timeout no-retry, OOM cleanup, per-call timeouts) | `retry_call` + timeouts | `present+wired` | `retry.py:37` `retry_call`; call sites `extract.py:30,53`, `synthesize.py:691,1115,1299`, `ffmpeg.py:68,104,316`, `pipeline.py:174` | low | — |
| 124 | Model lifecycle: load once per stage, sequential unload, CPU offload, locked shared `tiny`/`base` across Stages 5–6 | singletons + lock + offload | `present+wired` **with regression** | `vram.py:18-95` (`release_cuda_memory`, `unload`); `synthesize.py:133` `release_stage5_models` (called L250/625/2047); locked whisper singleton `intelligibility.py:276-351` (`_WHISPER_LOCK` L279) | med | QA resynth rebuilds the TTS (`qa.py:494-495`) **and** the translator (`qa.py:745-751`) mid-stage — reload churn the row claims to eliminate |
| 125 | Speed work (parallel line prep, cached intelligibility, fitted durations, loudness on extracted WAV) | per-hotspot fixes | `present+wired` | QA layer-compare `ThreadPoolExecutor` `qa.py:259-265`; `tts/cache.py` fingerprints; loudness on WAV `loudness.py` | med | <10-min target needs GPU validation; session-1 evidence says unreachable on 16 GB (`speed_plan.md`: ~5–8 min optimistic / ~10–12 realistic) |
| 126 | Silence-based section chunking + real N-thread parallelism on one GPU | section split + threads (`v35_emotion_and_chunking.py`) | `changed-tool` | `chunks.py` + `tts/parallel.py` worker pool cover the intent differently | low | Old impl deleted w/ tree; "4 threads = 1 thread" bug does not port |
| 127 | Multi-instance K processes on one GPU (MPS, frozen `0444` snapshot, shared vLLM AWQ; 1.87–2.71× at K≤3) | `v3.5.3-dev/code/poc_multi_instance_v352.py` | **`lost`** | — | med | Deleted w/ tree (main only). Design preserved `ISSUES/ISSUE-14/`; coordinator pattern `ISSUES/ISSUE-36/multi_instance_runner.py`; K=4 startup open (ISSUE-34) |
| 128 | Batched TTS synthesis | batching (item 36) | `abstains` | — | med | Never implemented anywhere; ISSUE-36 pending next GPU; biggest single speed lever per `speed_plan.md` |
| 129 | One-change ablation ladder R0–R5 | `v3.5.1/run_ladder_v351.py`, `v3.5.2/run_ladder_v352.py` + `reports/ladder/` | **`lost`** | — | low | Harness deleted; s3tokenizer dtype crash (ISSUE-35 R0/R1) possibly still live on the Turbo stack |
| 130 | CPU preflight before GPU launch | `v3.5.3-dev/preflight_v353.py` (exit 0/1) | **`lost`** | — | low | `RUNPOD_GUIDE.md` discipline covers partially; no compile/import/disk dry-run gate exists |
| 131 | Single-GPU rule (`cuda:0`, `gpuCount:1`) | strict pin | `present+wired` | `gpu.py:144` (single-GPU doc); workers pin via `CUDA_VISIBLE_DEVICES` `tts/parallel.py:40-44`; RUNPOD_GUIDE §1 `gpuCount:1` | low | — |
| 132 | 4-bit NF4 quantized Qwen (`AUTODUB_LLM_4BIT`) | NF4 load path | **`present-but-unfed`** | path exists: `translate/llm_adapter.py:117-160` (BitsAndBytes NF4), `local_llm.py:32-44` `load_in_4bit=True` default | med | **`AUTODUB_LLM_4BIT` is read nowhere in `src/`** — dead env var, same class as `AUTODUB_LLM_MODEL` (`config.py:51` prefills `llm_model`, so the env fallback at `config.py:236-237` never fires; `gpu_batch.sh` works around via explicit `--llm-model`). FEATURES row claims env-driven knob |
| 133 | Demucs CPU-input per-segment moves + OOM→CPU retry + honest fail | chunked device moves | `present+wired` | `extract.py:54-64` (OOM→`device=cpu` retry), L96-122 (`apply_model split=True` keeps mix on CPU, one segment at a time to GPU) | low | — |
| 134 | Speed research (vLLM, `chatterbox-vllm`, 4-bit AWQ, cached speaker conditionals) | research doc | `abstains` | `ISSUES/ISSUE-7/SPEED_RESEARCH.md`; `ISSUES/ISSUE-106/speed_plan.md` | low | Doc-only by design; NF4 landed in spirit (#132) |
| 135 | `--gpu` cost estimate + RunPod stop/terminate REST helper | `cost.py` + `--auto-stop-pod` | `present+wired` | `cost.py:16-30` (`estimate_cost_usd`, `format_batch_cost_report`), `stop_runpod_pod` (REST + GraphQL fallback; needs `RUNPOD_API_KEY`+`RUNPOD_POD_ID`); cli `--gpu-hourly-usd`/`--auto-stop-pod` `cli.py:248-249` | low | — |

## C. Deployment / RunPod / ops (rows 136–145)

| # | Feature | Main mechanism | Verdict | src location | Sev | Note |
|---|---|---|---|---|---|---|
| 136 | Docker image (CUDA 12.4, cuDNN 9.1.0.70 pin + assert, slimmed, heredoc-safe RUNs) | pinned+asserted deps | `present+wired` | `Dockerfile` (asserts L137,145; `INSTALL_INDEXTTS` arg; `AUTODUB_LLM_MODEL` baked L20) | low | `constraints-gpu.txt` keeps the stack pinned (torch 2.6.0 / transformers 5.2.0 / chatterbox-tts 0.1.7 …) |
| 137 | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` + pip-NVIDIA `LD_LIBRARY_PATH` preload | env + ctypes preload | `present+wired` | `Dockerfile:23,28`; `asr/cuda_runtime.py:45-106` (env default L57, `nvidia_cuda_lib_dirs` L61, `LD_LIBRARY_PATH` extend + CDLL preload L91-106); `runpod_start.sh` L16-23 | low | — |
| 138 | `runpod_start.sh` (cache-once + ready marker, token gen, serve or one-shot) + `download_models.sh` + `install_indextts2.sh` | hardened start script | `present+wired` | `scripts/runpod_start.sh` (`.autodub_cache_ready` marker, persisted token `$MODELS/.autodub_api_token` L30-42); `download_models.sh` (HF/Torch caches, `DOWNLOAD_LOCAL_LLM`/`DOWNLOAD_INDEXTTS` gates); `install_indextts2.sh` | low | Minor defect: `install_indextts2.sh:17` calls `huggingface-cli`, the removed binary name — image ships `hf` (`GPU_BATCH_RUN.md` §6a); script will fail as-is on current stack |
| 139 | `docker-compose.yml` local NVIDIA path + `INSTALL_INDEXTTS` arg | compose + build arg | `present+wired` | `docker-compose.yml`, `Dockerfile` arg | low | — |
| 140 | Web UI `autodub serve` (job queue, progress, timing table, preview, downloads, uploads, browse; token-gated) | token-gated server + UI | `present+wired` | `server/app.py`: endpoints L94-414; traversal guard `L142-145` + `L231-234` (`root not in target.parents`); exposure refuse L39-50; bearer/cookie auth L53-69,115-121 | low | — |
| 141 | CLI `dub`/`batch`/`find-dense-window`/`prepare-voice-bank`/`merge-chunks`/`serve` | Typer app | `present+wired` | `cli.py` | low | Known parity gaps F-007/F-069/F-071 per FEATURES |
| 142 | CI: docker-publish, `validate-version.yml`, `release-version.yml`, heredoc parse check | workflows | `present+wired` | `.github/workflows/docker-publish.yml` (9 GB compressed / 20 GB inspect ceilings), `validate-version.yml`, `release-version.yml` (`scripts/version_lib.sh` shared) | low | — |
| 143 | RunPod ops playbook (one pod, terminate-not-EXITED, watchdog, shared `HF_HOME`, budget ≤$1, staggered starts) | doc discipline + versioned launch scripts | `changed-tool` / partial `lost` | docs: `RUNPOD_GUIDE.md`, `GPU_BATCH_RUN.md`, `ISSUES/gpu_batch.sh` (budget-capped manifest, self-stop, T0–T5 fallback tiers); terminate: `cost.py stop_runpod_pod` | low | FEATURES note "box-side launch/watchdog scripts were never in git" is **wrong**: versioned `launch.py`/`pod.json`/`run_on_pod.py` existed under `experiments/layer_pipeline/v3.0–v3.5/` on main (deleted w/ tree). Pod-*launch* capability is lost; terminate survives via REST helper |
| 144 | `constraints-gpu.txt` GPU stack pins | pinned constraints | `present+wired` | `constraints-gpu.txt` | low | — |
| 145 | MuseTalk/LatentSync lip-sync | — | `abstains` | — | — | Deliberately removed (PR #21); zero refs; standing rule never re-add |

## D. Docs / tooling (rows 146–156)

| # | Feature | Main mechanism | Verdict | src location | Sev | Note |
|---|---|---|---|---|---|---|
| 146 | `ISSUES.md` tracker + `ISSUES/ISSUE-<N>/` staging registry | tracker + staging workflow | `present+wired` | `ISSUES.md`, `ISSUES/README.md`, `ISSUES/ISSUE-*/README.md`; AGENTS.md-binding | low | — |
| 147 | `VERSIONS.md` semver ledger + `VERSION` + `app-v*` tags | ledger + CI enforcement | `present+wired` | `VERSIONS.md`, `VERSION`, workflows validate/release | low | — |
| 148 | `ISSUES_AND_SOLUTIONS.md`, `HANDOFF.md`, `AUDIT_LINE_BY_LINE.md`(+`AUDIT_NOTES.md`), `FINDINGS.md`, `docs/*` | living + historical docs | `present+wired` | all present at root/`docs/` | low | AGENTS.md doc-index correctly marks which are historical |
| 149 | 119-file line-by-line audit + F-### findings | deterministic read-through | `present+wired` | `AUDIT_LINE_BY_LINE.md` + fixes `eb358df`/`55af9cb`/`d0a8430` | low | — |
| 150 | `MD_DIVERGENCE.md` M/D feature map | structural diff doc | `lost` | — | low | **Never existed in git** — 0 hits on `origin/main` and on this branch; it was a workspace file. FEATURES' "deleted w/ tree" is inaccurate; content summarized in `VERSIONS.md` 1.11.4 / `ISSUES.md` #98 |
| 151 | `pipeline/layer_pipeline/` tree (monolith→phases, `_shared/` dedup, naming cleanup) | restructure PRs | `abstains` | — | — | Deleted by design after Phase-E ports verified |
| 152 | `--baseline v3.2` golden reproduction + parity test | `v35_baseline_compat.py` + `test_v32_baseline_parity.py` (main only) | **`lost`** | — | med | No reproduction mode in src; v3.2 tag remains on main but nothing can re-run it as a parity gate |
| 153 | Frozen `v3.0`→`v3.5.2` snapshots + `same_ruler` tooling | snapshots + `same_ruler_v32_v35.py` + `scorers/compare_layers_v4.py` | **`lost`** | — | low | Still on `origin/main` (`v3.5/same_ruler_v32_v35.py`, `v3.5/out/same_ruler/`); deleted from this branch |
| 154 | Generic naming rule (no `_vN` filenames) | AGENTS.md rule + renames | `present+wired` | `AGENTS.md` naming section | low | FEATURES' "10 test filenames grandfathered" is now **stale**: 0 `*_vN*` files under `tests/` (only orphaned `.pyc` remnants in `tests/__pycache__`) — F-075 can close |
| 155 | `ISSUES/ISSUE-*` preserved research (#7, #13, #14, #45, #102, #56, #104) | registry folders | `present+wired` | `ISSUES/ISSUE-*/` | low | — |
| 156 | "How audio is judged" methodology | HANDOFF §11 | `abstains` | `HANDOFF.md` §11 retained; tools deleted (#67) | low | Staged replacement = `ISSUES/ISSUE-105/scorecard.py` |

## E. Genuinely LOST — per-item verification

| Lost item (FEATURES ref) | Evidence on `origin/main` | Status now | Where |
|---|---|---|---|
| Death/violence emotion override (#75) | layer_pipeline emotion path | `lost→staged` | `ISSUE-104/emotion_tagger.py` (LLM semantic tagger, stub-tested); ISSUE-45 prosodic curve still future |
| Frozen per-line decision ledger (#66) | `v3.5.1|v3.5.2|v3.5|v3.5.3-dev/code/v35_ledger.py` | `lost→staged` | `ISSUE-105/decision_ledger.py` built, self-test green, **not wired** |
| Full-column scorecard + CPU runner + UTMOS gate (#67/#115) | `v3.5.3-dev/code/compare_metadata_v35.py` (all 13 cols + UNFILLED red-mark + HTML report), `run_cpu_scorecard.py` | `lost→staged` **partial** | `ISSUE-105/scorecard.py` maps all 13 old columns onto `qa_report`/`sync_report`/`fitted.json` w/ honest `n/a` gaps (UTMOS/AGE/INTERNAL_SILENCE). **Defects**: docstring cites `v3.x/_shared/compare_timing_report.py` — no such file on main; real scorer is `compare_metadata_v35.py`. **Still-lost**: `run_cpu_scorecard.py` (CPU GPU-free runner), the HTML/red-mark report, the UTMOS gate |
| `--baseline v3.2` + parity test (#152) | `v35_baseline_compat.py` (`--baseline v3.2` BaselineConfig), `test_v32_baseline_parity.py` | `still-lost` | nothing drafted |
| Multi-instance K runner (#127) | `poc_multi_instance_v352.py` (K=1-4, frozen snapshot, LPT split) | `still-lost` | design `ISSUES/ISSUE-14/`; coordinator `ISSUES/ISSUE-36/multi_instance_runner.py` |
| CPU preflight (#130) | `preflight_v353.py` | `still-lost` | nothing drafted |
| Fact gate + name respell (#26/#27) | `_FACT_GROUPS` `v353_fixes.py:997-1010`; `apply_name_respelling` `layer_dub_v34.py:1461` (LLM 3-respell prompt L1440-1443, applied L1920) | `lost→staged` | `check_fact_preservation` `ISSUE-104/llm_verify_checks.py:145-165`; `ISSUE-105/name_respell.py` — both stub-tested, not wired |
| `drop_bg_same_character` (#70) | wired `lv35.py:1194,1258` via `fx353.drop_bg_same_character` | `lost→staged` | `ISSUE-105/drop_bg_same_character.py` (self-test green); port point identified: `filter_bg_candidates` `background_speech.py:248` |
| Detector benchmark + model-selection flags (#84) | `poc_detectors_v352.py`, `v352_detectors.py`; flags `--emotion-model`/`--speaker-model` `lv35.py:250-252` | `still-lost` | nothing drafted |
| Ablation ladder harness (#129) | `run_ladder_v351.py`, `run_ladder_v352.py`, `reports/ladder/` R2–R5 scorecards | `still-lost` | nothing drafted |
| Scorecard red-mark / UNFILLED HTML report (#42) | inside `compare_metadata_v35.py` | `still-lost` | `scorecard.py` is a data view only — no rendered report |
| `--dialogues` JSON ingestion (#10) | `lv35.py:212` `--dialogues` flag; `v3.0/dialogues_merged.json` input format | `still-lost` | no dialogue-JSON input path in `cli.py` (grep clean) |
| Silero-VAD audio-only discovery + per-span lang-ID (#9/#12) | `v34.discover_dialogues_from_vocals` (`lv34.py:1611`, called `lv35.py:606`) | **`changed-tool` partial** | `discovery/background_speech.py` is a real wired port (`transcribe.py:19,180-184`) behind `discover_background_speech` (default False, `config.py:115`) — covers VAD discovery but **no per-span language-ID** (returns source-lang candidates only, docstring L16); wordless `discover_dialogues_from_vocals` entry point itself is gone |
| Static language heuristics (scripts/stopwords/kinship/cues/meta/fit tables/hallucination/interjection/carrier lists) | throughout layer_pipeline | `abstains` (heuristics) + `lost→staged` (replacements) | deleted deliberately 1.18.0; consumers abstain honestly; 6 LLM drafts built in `ISSUE-104/` (18/18 stub tests), not wired |

---

## Summary counts (54 auditable rows; #115/#116 merged rows excluded)

| Verdict | Rows | Count |
|---|---|---|
| `present+wired` | 101,103,104,105,106,108,109,110,111,112,113,117,118,119,120,121,122,123,124,125,131,133,135,136,137,138,139,140,141,142,144,146,147,148,149,154,155 | **37** |
| `present-but-unfed` | 102 (bleed dead path), 132 (dead env var) | **2** |
| `changed-tool` | 114,126,143 | **3** |
| `lost` | 107,127,129,130,150,152,153 | **7** |
| `abstains` | 128,134,145,151,156 | **5** |

LOST-section: **6 lost→staged** (death-override, ledger, scorecard-partial, fact+respell, drop_bg) vs **7 still-lost** items/bullets (baseline-parity, K-runner, preflight, detector bench, ladder, UNFILLED report, --dialogues) + 2 partials (#9/#12 discovery ported sans lang-ID; heuristics deliberately abstained).

## Top regressions (ranked by session-1 impact)

1. **`bgm_clean.wav` dead path (#102)** — `suppress_vocal_bleed` output never reaches the mix; raw `other.wav` vocal ghost under every line. Direct cause of echo + Korean leak. Fix = wire cleaned bed or drop `other.wav` (`audio_defects.md`).
2. **`cinema_blend` slapback, default-on, unvalidated (#104)** — `cinema.py:111-130`; needs measured-need gate.
3. **Dead env vars: `AUTODUB_LLM_4BIT` (#132) and `AUTODUB_LLM_MODEL`** — documented knobs that never fire; only CLI flags/defaults work.
4. **QA resynth model-rebuild churn (#109 vs #124 claim)** — `qa.py:494-495,745-751` rebuilds TTS + translator inside a Stage-6 repair pass.
5. **Nonverbal keep-original gate lost (#107)** — laughs/screams can still be dubbed into words; only the audio-level transient recovery (#106) survives. ISSUE-56 still the blocker.
6. **Scorecard staged but wrong-cited and partial (#67/#115)** — `scorecard.py` docstring names a nonexistent scorer path; CPU runner / HTML report / UTMOS gate absent.
7. **`--chunks` parallelism gated to stub** — `chunks.py:569` `workers>1` only when `backend=="stub"`; real backends run sequential.
8. **Room-tone grain tiling** — 0.35 s verbatim loop (`roomtone.py:141-146` via `splice.py:55-62`) = grinding artifact.
9. **`install_indextts2.sh:17` `huggingface-cli`** — removed binary name; script fails on current image.
10. **`MD_DIVERGENCE.md` never committed (#150)** and FEATURES' #143 "never in git" claim wrong — versioned pod launchers did exist under `experiments/`; pod-launch tooling is genuinely gone.
