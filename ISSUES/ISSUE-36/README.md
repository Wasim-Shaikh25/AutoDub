# ISSUE-36 — Batched TTS generation

**Status**: next GPU
**Source**: `ISSUES.md` item 36

## What this is

Batch multiple TTS synthesis calls together (rather than one at a time) for
throughput, as part of the GPU-run speedup work.

## Current state

Not started.

## Next step

Needs a real GPU session to measure actual throughput gain. Record batch size,
timing, and any quality difference versus unbatched synthesis here.
