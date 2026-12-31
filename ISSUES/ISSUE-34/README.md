# ISSUE-34 — K=4 multi-instance startup trace

**Status**: next GPU
**Source**: `ISSUES.md` item 34

## What this is

Trace the startup behavior of running 4 pipeline instances concurrently on one GPU
(the N-instance design, GLOBAL PHASE 10) — confirm clean, well-understood startup
timing/resource behavior at K=4, not just that it eventually works.

## Current state

Not started. No trace has been captured.

**Note**: this session's regression audit explicitly confirmed the N-instance threading
design (GLOBAL PHASE 10) was NOT touched by any of this session's merged fixes — so
whatever this trace finds should reflect the pipeline's original, long-standing
behavior, not anything introduced recently.

## Next step

Needs a real GPU session with 4 concurrent instances launched; capture timing/resource
logs here before concluding anything.
