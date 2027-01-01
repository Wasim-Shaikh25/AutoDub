# ISSUE-36 — Batched TTS / multi-instance runner on one GPU

**Status**: ported — coordinator now lives at `src/autodub/multi_instance.py`,
wired as `autodub multi-dub` (typer) and still runs standalone via
`python -m autodub.multi_instance`. Offline self-test (20 tests) green against
the ported module; **GPU validation pending** (MPS, ready-probe calibration,
K=1 vs K=3 wall time).
**Source**: `ISSUES.md` item 36 ("Batched TTS", was `next GPU`)

## What this is

`ISSUES.md` row 36 tracks the batched/parallel TTS work: throughput for synthesis
by running **K independent `autodub dub` subprocesses on ONE GPU**, each owning a
contiguous, silence-bounded, keyframe-snapped section of the episode — instead of
threads contending inside one process (the pattern `chunks.py` reserves for
`backend == "stub"` only).

This folder ports the *coordinator* from `main`'s deleted experiment tree
(`experiments/layer_pipeline/v3.5.2/poc_multi_instance_v352.py`; design doc now at
`ISSUES/ISSUE-14/MULTI_INSTANCE_DESIGN.md`; semantics per `HANDOFF.md` §3.6 +
`runtime_v353.json`) onto the shipped `src/autodub/` architecture — same idea as
ISSUE-104/105: staged, proven in-folder, **not wired into `src/` yet**.

## Port mapping (old name → new name)

| v3.5.2 POC (`poc_multi_instance_v352.py`) | `multi_instance_runner.py` |
|---|---|
| `build_snapshot` → `frozen_snapshot_<clip>.json` (0444, `autodub_v352_frozen_snapshot`) | `build_snapshot_payload` + `freeze_snapshot` → `frozen_snapshot.json` (0444, `autodub_frozen_snapshot`) |
| `lpt(sections, K)` — M atomic silence sections → K workers (non-contiguous) | `plan_sections` — DP partition into N **contiguous** sections minimizing max speech workload (`workload_s = dur + 0.35`, same model) |
| `worker_fn` (in-proc chatterbox loop, cond cache, det seeds) | `autodub dub <slice> --voice-bank … --resume` subprocesses; per-line TTS is the stock pipeline's job |
| in-proc `ready_ev`/`start_ev` Events | `default_ready_probe` — file markers: `.work_*/checkpoint.json` stage ≥4, `.work_*/stage5/`, or the stage-5 log line |
| `GpuSampler` (nvidia-smi thread) | `GpuSampler` (same) + `gpu_probe` + `vram_headroom_ok` (~2 GiB/job, ~80 % cap) |
| `nvidia-cuda-mps-control -d` / `echo quit` | `Mps` wrapper (same commands, best-effort) |
| `--instances K|auto` (`free_mb // 3500`, cap 4) | `--instances K|auto` (`free_mb // per_instance_vram_mb`, default 2048, cap 8) |
| K-sweep + consistency-vs-K1 (sha1/F0/LUFS/drift/seams) | **dropped** — verification here is rc + snapshot SHA-256 + concat; a K-sweep harness can come later |
| shared vLLM AWQ server | **dropped** — translation is frozen into the snapshot once (prepare pass), no translation server competes for VRAM |
| none (POC had no spend guard) | `BudgetGuard` — `HOURLY_USD`/`BUDGET_USD`/`RESERVE_S`, same shape as `ISSUES/gpu_batch.sh` |
| `stack()` + `seam_check` in numpy | `concat_sections` (ffmpeg concat `-c copy`, re-encode fallback) + `merge_section_audio`/`_merge_srts`/`check_joins` — the *production* merge machinery (`chunks.py`), not a parallel reimplementation |

## How the coordinator works

1. **Prepare once**: `chunks.prepare_shared_voice_bank(translate=True)` —
   extract + transcribe + speaker refs (+ whole-episode translation) run a
   single time; voice bank + `stage4/translated.json` become the frozen state.
2. **Plan sections**: `plan_sections` DP over dubbed spans from
   `_prepare/stage2/segments.json`, then `snap_cuts_to_keyframes` so `ffmpeg -ss
   -c copy` slices land on keyframes inside speech gaps.
3. **Freeze**: `frozen_snapshot.json` (0444) — speaker→ref map, shared
   translation (+sha1), sections, prepare lineage.
4. **Per instance**: `slice_media` + `write_sliced_sidecars` +
   `seed_instance_workdir` (copies prepared stage 1–3/4 results + checkpoint
   markers via `make_prepare_seeder`, so `autodub dub --resume` skips straight
   to synthesis; if seeding can't be proven valid the instance simply re-runs
   stages on its slice — slower, still correct, recorded as `seeded: false`).
5. **Launch staggered**: instance i+1 only after i is ready (models resident)
   and ≥ `stagger_s` elapsed; `ready_timeout_s` → abort; per-launch VRAM
   headroom gate; MPS on; shared `HF_HOME`; logs at `instances/i<N>.log`.
6. **Stack**: section videos concat-copied at exact timestamps; WAVs/SRTs
   offset-merged via the production `chunks` helpers; `coordinator.json` holds
   per-instance rc/ready-latency/timing/VRAM peak, snapshot integrity, budget.

## Self-test (offline, CPU)

    python ISSUES/ISSUE-36/test_multi_instance.py      # 20 tests, all passing
    python -m compileall ISSUES/ISSUE-36/

Covers: workload-balanced DP sections, never-cuts-a-line, degenerate inputs
(no spans / too few gaps / fewer lines than instances), 0444 freeze + tamper
detection, budget-cap math + exhaustion, VRAM gate + auto-K, ready-probe
markers, stagger/ready/timeout/died/skip launch logic on stub subprocesses
with a fake clock, concat listing, instance command shape.

## GPU/pod usage

    python ISSUES/ISSUE-36/multi_instance_runner.py /workspace/data/episode.mp4 \
        -o /workspace/outputs/mi --instances 3 --stagger-s 20 --ready-timeout-s 480 \
        --source-lang ko --target-lang en --tts chatterbox-turbo -v
    # env: HOURLY_USD=0.22 BUDGET_USD=0.80 RESERVE_S=300 HF_HOME=/workspace/hf_cache
    # extra `autodub dub` flags after `--`:  ... -- --max-stretch-pct 5

## Still needed (GPU validation — the reason this is `wip`)

- **MPS + real K≥2 run on a pod**: does `nvidia-cuda-mps-control -d` exist in the
  shipped image, do K Chatterbox contexts timeshare, what is the real
  per-instance VRAM (the 2048 MB estimate is a guess until measured)?
- **Ready-probe calibration**: confirm `.work_*/checkpoint.json` stage≥4 /
  `stage5/` / log markers actually appear mid-run; tune `ready_timeout_s`.
- **Seed-parity check**: instance workdir name + resume key must match what the
  subprocess computes (`_checkpoint_dirname` + settings fingerprint); if not,
  instances re-run stages 1–4 — correct but wasteful; verify `seeded: true`.
- **Merge correctness on real output**: concat-copy A/V sync at joins
  (`joins_report.json`), SRT offset sanity, a watchable `.mp4` per the owner
  video-artifact rule.
- **Throughput measurement**: wall time K=1 vs K=3 on a real episode slice —
  the actual "batched TTS" speedup claim (HANDOFF §5.2 reported ~2.5x at K=3 on
  the old line) — plus the K=4 startup question (item 34).
