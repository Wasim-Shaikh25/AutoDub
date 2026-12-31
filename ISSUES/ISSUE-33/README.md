# ISSUE-33 — Rerender all four clips (party, dash, 2m09s, clip3)

**Status**: next GPU
**Source**: `ISSUES.md` item 33

## What this is

Re-render all four standard test clips (party, dash, 2m09s, clip3) on the current
pipeline (v3.5.3 + every fix merged this session) to get a real, current scorecard.

## Current state

2m09s and clip3 have **no successful v3.5.3 GPU render yet** — party and dash have real
GPU runs from earlier this session (see `pipeline/layer_pipeline/v3.x/v3.6/NOTES.md`
and `gpu_run_outputs/` on `feature/clean-versioning`), but 2m09s/clip3 don't.

## Next step

Needs an actual RunPod GPU session. Not attempted in this registry yet — open this
when GPU budget/time is allocated for it, and record the run's cost, config, and
results here before porting any resulting scorecard data back into `ISSUES.md`.
