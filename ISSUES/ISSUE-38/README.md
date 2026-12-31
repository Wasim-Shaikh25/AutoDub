# ISSUE-38 — Port proven code into `main`

**Status**: wip, largely done
**Source**: `ISSUES.md` item 38

## What this is

Get proven/tested feature work actually merged into `main` (as opposed to sitting on
feature branches indefinitely).

## Current state

**Largely resolved already.** Items 24/25/31/41/42/49 are now all merged to `main`
directly (PRs #52/#53/#54/#56/#59) — this is the mechanism that actually happened,
rather than `feature/clean-versioning` absorbing them first and then being promoted.
`feature/clean-versioning` separately also has all of these (ported via PR #72) plus a
full restructure (folder move, M/D consolidation, monolith breakup) that `main` does
not have.

## What's left

The one remaining "port" of this kind is **PR #51** (`feature/clean-versioning` →
`main`) itself — merging the entire restructured branch into `main`, which is
deliberately paused pending Grok's GPU equivalence test proving `feature/clean-versioning`
behaves the same as the old `v3.6-rca` baseline. This is a user decision, not
something to act on from this registry.
