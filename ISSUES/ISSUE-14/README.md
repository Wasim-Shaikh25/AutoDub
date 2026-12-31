# ISSUE-14 — multi-instance, multi-process single-GPU architecture

Status: **proof-of-concept design, reference only.** This folder exists so the design document
ISSUES.md item 14 ("Multi-instance on one GPU") refers to has somewhere to live now that
`pipeline/layer_pipeline/` has been deleted (Phase E of
`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, now itself gone — see `VERSIONS.md`'s 1.16.0
entry).

## What this is

`MULTI_INSTANCE_DESIGN.md` (moved here verbatim from
`pipeline/layer_pipeline/v3.5.1/docs/MULTI_INSTANCE_DESIGN.md`) designs running `K` separate
worker processes on one physical GPU (each owning its own `ChatterboxTTS` + `faster-whisper`
instance, backed by one shared vLLM continuous-batching server), to beat the ~24.6% mean GPU
utilization a single shared-instance, 4-thread design achieved. It covers CLI instance control
(`--instances K | auto`), NVIDIA MPS verification on a RunPod A40 container, and measured VRAM
figures for that specific configuration.

## Why it is reference-only, not live code

This is a deployment/parallelism concern for `pipeline/layer_pipeline`'s own process model
(`poc_multi_instance_v351.py`), not one of the capability areas
`UNIFICATION_PLAN.md` analyzed for porting into `src/autodub` — `src/autodub` has its own,
separately-designed execution model (`pipeline.py`/`batch.py`/`checkpoint.py`, with its own
threading via `tts/parallel.py`) that was not compared against this document's specific
multi-process-per-GPU approach. Kept here as reference in case a future multi-GPU-utilization
push on `src/autodub` wants to start from this document's measured numbers (MPS verification,
worker-count formula, shared-vLLM-server VRAM budget) rather than re-deriving them.
