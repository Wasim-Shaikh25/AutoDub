# ISSUE-35 — One-change ablation ladder (R0-R5)

**Status**: next GPU, partially run
**Source**: `ISSUES.md` item 35

## What this is

An ablation ladder (R0 through R5), each rung changing exactly one thing versus the
previous, to isolate which individual change drives which quality/timing effect.

## Current state

R0/R1 crashed on an `s3tokenizer` dtype issue. R2-R5 completed. No rerun has happened
since this session's fixes landed (late-line fix, emotion fusion, voice order, etc.) —
the R0/R1 crash may or may not still reproduce on the current code.

## Next step

1. First retry R0/R1 to see if the `s3tokenizer` dtype crash still reproduces on
   current `main`/`feature/clean-versioning` — it may have been incidentally fixed by
   an unrelated dependency change this session, or it may still be live.
2. If still broken, diagnose and fix the dtype issue before re-attempting the full
   ladder.
3. Re-run R0-R5 on the current pipeline once R0/R1 are unblocked, to get an ablation
   result that reflects this session's fixes.
