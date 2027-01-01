# Speed audit & plan — "2-minute video end-to-end under 2 minutes"

Scope: `src/autodub/` on the RunPod A4000 (16 GB VRAM) image used in GPU session 1.
Owner's bar: a 2-minute source video dubs end-to-end in under 2 minutes.

Evidence base:

- Session-1 logs (`ISSUES/GPU_BATCH_RUN.md` §6a, session notes): 10-min window
  took ~127 min — **228 LLM load/unload cycles**, 280 transient OOM recoveries,
  41/127 TTS engine fallbacks.
- `.qa-temp/gpu_session1/stages.tgz` file mtimes — the **132-second dense-window
  run** (`speedtest2`, same `.work_…dense__chatterbox-turbo__en` work dir as the
  shipped `qa_report.json`). Timestamps inside the tarball give a real per-stage
  decomposition under the *pre-fix* config (default 7B model, no
  `expandable_segments`, HF online checks):
  - Stages 1–3 (extract+Demucs → ASR/diarize → speaker refs): all outputs
    written by 00:16.
  - **Stage 4 translate: 00:16 → 01:03 ≈ 47 min** for ~127–173 segments
    (`context_edits.json` 00:57, `faults.json` 01:02, `translated.json` 01:03).
  - **Stage 5 TTS: 01:05 → ≥01:34 ≈ 30+ min** for ~127 `stage5/raw/seg_*.wav`
    takes, including a second pass at 01:27–01:34 (variant/rewrite round).
  - Stage 6 not captured in the tarball; the finished `qa_report.json`
    (48 foreground layer lines, `auto_repairs=17`, `intelligibility_fails=29`,
    `timing_fails=24`) proves the run completed.
- Post-fix session-1 run of the same 2-min window: **~20 min** with
  `--llm-model Qwen/Qwen2.5-3B-Instruct` + `expandable_segments` +
  `HF_HUB_OFFLINE=1` — 1 LLM load, 0 OOMs. (If that run resumed stage-4
  checkpoints from the earlier attempt rather than re-translating, the
  clean-run total is closer to 20–25 min than 15; either way the stage-4
  conclusion below is unchanged — the tarball shows what the LLM passes cost
  when they actually run.)

## 1. Per-stage budget — now vs. achievable (132 s clip, ~48 foreground lines)

| Stage | What runs | Observed (pathological cfg) | Achievable, flags only | Achievable, + code levers |
|---|---|---|---|---|
| 1 extract + separate | ffmpeg pull + Demucs vocals split | ≤ ~2–4 min (inside the 00:16 block) | ~1.5–2 min — Demucs htdemucs_ft is a fixed GPU cost | same |
| 2 transcribe + diarize | faster-whisper ASR, diarization, embedding/age-vote calls | ~10–14 min (inside the 00:16 block; includes 7B age-vote loads) | ~4–6 min (3B votes, offline HF) | ~2–3 min (batched ASR decode) |
| 3 speaker refs | per-speaker ref cuts + embeddings | seconds | seconds | same |
| **4 translate** | NLLB batch + LLM context pass (6-line windows) + LLM verify repairs + respell | **~47 min** (dozens of 7B load+gen cycles) | **~3–8 min** (`--one-shot-llm` = 1 LLM pass, verify auto-off; or NLLB + `--no-llm-verify` + `--no-context-translate`) | ~0.5–1.5 min (vLLM AWQ server via `--llm-base-url`, larger context windows, prompt caching) |
| **5 synthesize** | TTS pool + dialogue variants + rewrite + 3 guard passes + whisper back-ASR | **~30+ min** (~13 s/file wall w/ OOM step-downs; ~127 takes incl. variants) | **~4–8 min** (turbo + `--tts-workers 2-3`, `--verify-tts suspect`, `--no-dialogue-variants` or `max_variant_synths=1`) | ~2–4 min (persistent pool across passes; pre-TTS syllable calibration → ~1.5 takes/line; cached Chatterbox conditionals / CUDA-graph fork 4–5×) |
| 6 assemble + QA | fit/stretch/mux + QA re-checks (**rebuilds translator AND expressive TTS**: `stages/qa.py` ~L495, ~L745) | ~5–10 min (two more model load/unload rounds) | ~2–4 min | ~1–2 min (reuse stage-5 backend; skip re-verification already covered) |
| **Total** | | **~90–100 min** | **~15–22 min** | **~7–12 min** |

(Per-line TTS evidence: first raw pass 01:05→01:24 ≈ 19 min for ~85 files ≈
~13 s/file under OOM thrash; clean turbo takes are ~2–4 s/line, so ~130 takes
across 2 workers ≈ 4–6 min floor with fitting and back-ASR.)

## 2. Chunking — wired or orphaned?

**`--chunks` is fully wired but is not a speed lever today.**
`src/autodub/chunks.py` (`run_chunked_episode` ~L533) does the real work:
`prepare_shared_voice_bank` runs stages 1–4 once (incl. the shared whole-episode
translation, `stage4/shared_translation.key`), `plan_chunks` →
`snap_cuts_to_keyframes`, per-chunk `run_chunk` (slice + `make_prepare_seeder`
so resume skips to stage 5), then `merge_chunks` + `joins_report.json`.
`src/autodub/cli.py` exposes `--chunks`, `--chunk i/N`, and `merge-chunks`;
`Settings.chunk_seconds`/`chunk_workers` exist (config.py L130–131).

But `docs/CHUNKING_DESIGN.md` is explicit: *"Synthesis is still sequential on
one GPU for real backends. Chunks do not run in parallel"* — the parallel path
is reserved for `backend=="stub"`. So today `--chunks` removes **repeated**
work on resume (stages 1–4 run once, a crashed chunk resumes at stage 5), it
does not make a single run faster. For a 2-min clip it adds plan/merge overhead
and buys nothing.

**Main's multi-instance idea is the real speed path, and it is orphaned.**
`main:experiments/layer_pipeline/` ran K=3 staggered pipeline instances
(`poc_multi_instance_v352.py`, `runtime_v353.json`; design notes now in
`ISSUES/ISSUE-14/MULTI_INSTANCE_DESIGN.md`). Its port is
`ISSUES/ISSUE-36/multi_instance_runner.py`: K `autodub dub` subprocesses on one
GPU, DP-balanced contiguous sections (workload = dur + 0.35 s/line),
keyframe-snapped, frozen 0444 snapshot, file-marker ready-probe, MPS wrapper,
VRAM gate (default 2048 MB/instance, 80 % cap, `--instances auto` =
free//2048 cap 8), BudgetGuard, merge via production `chunks` helpers. 20
offline tests pass; **zero GPU validation** — real per-instance VRAM, MPS in the
shipped image, ready-probe calibration, seed parity, concat A/V correctness all
unknown. The old line's ~2.5× claim at K=3 is unverified on this codebase.

## 3. Ordered levers

Ranked by savings-per-risk for the 16 GB pod. Marking: **[flag]** = CLI/env
only, **[code]** = src change, **[I36]** = ISSUE-36 runner.

| # | Lever | Type | Est. saving (2-min clip) | Risk / cost |
|---|---|---|---|---|
| 1 | `HF_HUB_OFFLINE=1` + prewarm model cache | [flag] env | ~8–10 s per HF cache-check site; removes all hub round-trips | None (after first cache fill). Session-proven |
| 2 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | [flag] env | Kills the 280-OOM-thrash class; indirectly huge | None. Session-proven |
| 3 | `--llm-model Qwen/Qwen2.5-3B-Instruct` (NOT `AUTODUB_LLM_MODEL` — env is **dead**: `config.py` L236 pre-fills `llm_model` so the env fallback never fires) | [flag] | 7B 4-bit ~5–6.5 GB → 3B ~2 GB; loads ~2–3× faster; LLM+TTS pool+whisper can coexist | Small quality drop on context/verify repairs; session-proved acceptable |
| 4 | `--one-shot-llm` (or keep NLLB + `--no-llm-verify --no-context-translate`) | [flag] | Stage 4 ~47 min → ~2–5 min; `stages/translate.py` L473–476 sets `llm_verify=False` for one-shot | Translation quality unverified by owner; keep as A/B |
| 5 | `--tts chatterbox-turbo --tts-workers 2` (auto resolves low: gpu.py 4.0 GB/worker Chatterbox + 3.25 GB headroom ⇒ ~3 max; turbo ~1.5–2.5 GB ⇒ 2–3 workers fit beside whisper tiny.en + NLLB + 3B LLM ≈ 8–9 GB total) | [flag] | Stage 5 ~30 min → ~4–8 min | Hybrid wrapper still lazy-loads IndexTTS2 (6 GB!) or standard Chatterbox for high-emotion lines (`tts/hybrid.py` L47–85) — main residual OOM/fallback source on 16 GB |
| 6 | `--verify-tts suspect` (default) or `off`; `--no-dialogue-variants` or `max_variant_synths=1` (variants are a hidden 2–3× TTS multiplier: `_synthesize_dialogue_variants`, synthesize.py ~L1156); `--audio-only` for pure timing runs | [flag] | Removes up to 2 extra synths/line + a whisper transcribe/clip | `off` drops the 29-fail intelligibility safety net — QA report will degrade |
| 7 | vLLM AWQ server for all LLM passes via `--llm-base-url` → `RemoteLLMAdapter` (exists today; per ISSUE-7 research ~15–25× on LLM stages, ~4.5 GB resident) | [code] tiny — server + flag | Stage 4 → <1 min; kills the load/unload class entirely | Serving infra on pod; verify OpenAI-compat path end-to-end once |
| 8 | Keep models resident across stages — kill `unload()`-between-stages where VRAM allows; reuse stage-5 TTS for QA repairs instead of `build_expressive_tts` rebuild (qa.py L495/L745); `_cached_stage5_tts`/`_cached_fallback_tts` already do this *within* stage 5 (synthesize.py L112–130) but `release_stage5_models` frees before stage 6 | [code] | ~2–4 min of reload time + OOM-avoidance churn | Largest 16 GB risk: LLM + turbo pool + fallback Chatterbox + IndexTTS2 cannot coexist; needs a residency budget, not blanket keep-alive |
| 9 | Persistent spawn pool across stage-5 passes — each `synthesize_jobs_parallel` call re-spawns `ProcessPoolExecutor` and each worker re-loads the model (`tts/parallel.py`); first pass + variants + 3 guard passes ⇒ up to ~5–6 pool spawns/run | [code] | ~1–3 min + fewer OOM windows | Moderate refactor; must keep OOM step-down semantics |
| 10 | Batched ASR + voice-analysis (`transcribe.py` today decodes per-window; ISSUE-7 measured 6–8×) | [code] | ~2–4 min on stage 2 | Touch ASR only after flags verified |
| 11 | chatterbox-vllm / rsxdalv CUDA-graph fork / cached conditionals (ISSUE-7: 4–12× TTS) | [code] big | Stage 5 → ~1–2 min (batched B=16–32 covers ~130 takes in a few batches) | New backend integration; fixed-CFG risk; biggest single win for the <2-min bar |
| 12 | `--chunks` for long videos only (resume granularity, shared stages 1–4) | [flag] | Negative for 2-min; large for ≥10-min crash-resume | None to use |
| 13 | ISSUE-36 multi-instance runner, K=2–3 on 16 GB | [I36] | Maybe 1.3–2× on the TTS-heavy section *if* real per-instance VRAM ≤ ~4–5 GB — the 2048 MB/instance default is an unvalidated estimate and realistic instances need NLLB+whisper+TTS ≈ 4–6 GB | High for a 2-min clip (split overhead, ready-probe, seed parity); best reserved for ≥10-min runs. Needs the validation list in its README before any timing claim |
| 14 | 24 GB card (3090 $0.22/h, 4090 $0.34/h per ISSUE-7) | [flag] infra | Removes the residency fight entirely — LLM+pool+IndexTTS coexist | Cost is trivial vs. pod time already burned |

## 4. Speed-test profile for the next pod session

Run in this order. A–C are `--audio-only` timing probes; **run D is the one
that ships the required muxed video artifact** (owner rule: every GPU run
produces a watchable video). Time each stage from the log timestamps.

```bash
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# NOTE: --llm-model flag, NOT AUTODUB_LLM_MODEL env (dead — config.py L236)

# A. Flags-only floor (baseline for this plan) — expect ~15–22 min
autodub dub K2_source.mkv --pick-dense-window 132 --audio-only \
  --llm-model Qwen/Qwen2.5-3B-Instruct \
  --tts chatterbox-turbo --tts-workers 2 \
  --verify-tts suspect

# B. LLM-minimal variant — expect ~8–14 min
autodub dub K2_source.mkv --pick-dense-window 132 --audio-only \
  --llm-model Qwen/Qwen2.5-3B-Instruct \
  --tts chatterbox-turbo --tts-workers 2 \
  --one-shot-llm --no-context-translate \
  --verify-tts suspect --no-dialogue-variants

# C. Max-speed probe (upper bound of what flags can do) — expect ~6–10 min
autodub dub K2_source.mkv --pick-dense-window 132 --audio-only \
  --llm-model Qwen/Qwen2.5-3B-Instruct \
  --tts chatterbox-turbo --tts-workers 3 \
  --one-shot-llm --no-context-translate \
  --verify-tts off --no-dialogue-variants

# D. Same as B but full mux, for the owner's listen check
#    (drop --audio-only; keep everything else)

# E. If time remains: ISSUE-36 runner, K=2 vs K=1 on the 10-min window
python ISSUES/ISSUE-36/multi_instance_runner.py K2_10min.mkv \
  -o /workspace/out/mi_k2 --instances 2 \
  --per-instance-vram-mb 4096 --stagger-s 20 --audio-only
```

Record per run: wall clock, stage-5 takes/line + attempts histogram (the
per-line `attempt_rows`/`variant_rows` written into the stage-5 report and
attempt log — synthesize.py ~L545), count of LLM `Loaded`/`unloaded` log lines
(the 228-cycle metric), OOM-recovery count, and the QA report's
`auto_repairs`/`intelligibility_fails`/`timing_fails` deltas vs.
`.qa-temp/gpu_session1/speedtest2/…qa_report.json` as the quality guardrail.

## 5. Verdict

**< 2 min for a 2-min video on 16 GB: not reachable with the current
architecture.** The honest floor, stage by stage, assuming *every* code lever
above lands:

- Stage 1 Demucs: ~60–90 s (fixed)
- Stage 2 batched ASR + diarization: ~60–120 s
- Stage 4 on vLLM: ~30–60 s
- Stage 5 batched/vLLM-served TTS (~130 takes in ~4–8 batches) + back-ASR +
  fitting: ~60–90 s
- Stage 6 assemble+QA: ~30–60 s
- Sequential model cold-starts that can't overlap on 16 GB: ~30–60 s

→ **~5–8 min optimistic, ~10–12 min realistic** on the A4000 16 GB. On 24 GB
(3090/4090) with everything resident + MPS overlap, ~2–3 min is plausible —
the bar is within sight on different hardware, not on 16 GB.

What the next pod session should actually prove: flags-only (profile B) lands a
2-min clip in **~8–14 min**, a ~7–10× improvement over the pathological run for
zero code risk. The remaining 4–6× to the bar is real engineering: vLLM LLM
serving (#7), batched TTS (#11), and persistent model residency (#8/#9) — in
that order.

### Open unknowns to state honestly

- Real per-instance VRAM for the ISSUE-36 runner (2048 MB is an estimate —
  measure before claiming any K-scaling).
- Whether NVIDIA MPS exists in the shipped RunPod image.
- Actual takes/line on the current stage 5 (2.77 was measured on the old
  `layer_pipeline` code; the stage-5 `attempt_rows` report from profile A
  gives the real number).
- Whether the ~20-min post-fix run re-ran stage 4 or resumed the earlier
  `translated.json` — the tarball mtimes are consistent with either reading;
  profile B settles it.
