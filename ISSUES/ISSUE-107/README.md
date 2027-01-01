# ISSUE-107 — Remaining session gaps after the session-2 stacking pass

**Status:** conflict pass on `cursor/session2-stack-timestamps-b017`. GPU listen still open.

## Why this issue exists

The owner asked for every remaining session gap to be tracked as one issue and fixed in one pass, using the stacking-and-timestamp strategy and the current language-agnostic standards.

The full session record is in `SESSION.md`. The handoff for Claude and Devine is `FOLLOW.md`. The session-2 scoreboard is `SCOREBOARD_SESSION2.txt`, kept as a reference until the owner deletes it.

## Conflicts kept

When the session held two solutions, this issue keeps the one that matched v3.2 and the owner's standing rules:

- Stretch default 0. Rewrite to fit.
- Pitch default 0. No F0 pitch shift.
- No early start.
- Stack every finished line on its own timestamp.
- Stop stacked audio at the next timestamp. Do not silence the line.
- Keep a mistagged non-target subtitle as source text.
- Flag a wrong-gender take for repair. Do not mark it PASS.

## Still not closed by code alone

GPU listen, bed-level measurement on a new mix, and wiring `ISSUE-102` / `ISSUE-104` stay open until a real run.
