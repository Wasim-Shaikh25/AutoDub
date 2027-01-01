# ISSUE-107 — Remaining gaps after the per-cue stacking pass

**Status:** conflict pass merged via PR #95 (branch `cursor/session2-stack-timestamps-b017`). GPU listen still open.

## Why this issue exists

The owner asked for every remaining gap found in the end-to-end check to be tracked as one issue and fixed in one pass, using the stacking-and-timestamp strategy and the current language-agnostic standards.

The full record of the working session is in `SESSION.md`. The handoff for Claude and Devine is `FOLLOW.md`. The baseline scoreboard is `SCOREBOARD.txt`, kept as a reference until the owner deletes it.

## Conflicts kept

Where two solutions were on the table, this issue keeps the one that matched v3.2 and the owner's standing rules:

- Stretch default 0. Rewrite to fit.
- Pitch default 0. No F0 pitch shift.
- No early start.
- Stack every finished line on its own timestamp.
- Stop stacked audio at the next timestamp. Do not silence the line.
- Keep a mistagged non-target subtitle as source text.
- Flag a wrong-gender take for repair. Do not mark it PASS.

## Still not closed by code alone

GPU listen, bed-level measurement on a new mix, and wiring `ISSUE-102` / `ISSUE-104` stay open until a real run.
