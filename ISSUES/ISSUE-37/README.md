# ISSUE-37 — Full episode vs. the 30-minute goal

**Status**: next GPU
**Source**: `ISSUES.md` item 37

## What this is

Demonstrate the pipeline can process a full episode within the 30-minute wall-clock
goal.

## Current state

Not yet demonstrated — depends on item 33 (all 4 clips rendering successfully first)
and ideally item 36 (batched TTS) for real throughput numbers before attempting a
full-length timing target.

## Next step

Sequence this after ISSUE-33 and ISSUE-36. Record actual wall-clock timing here once
attempted, broken down by phase if possible (the pipeline is now split into
`phases/phase1_demucs.py` through `phase12_ledger_save.py` on `feature/clean-versioning`,
which makes per-phase timing easier to capture than before the restructure).
