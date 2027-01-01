# ISSUE-107 — Remaining session gaps after the session-2 stacking pass

**Status:** ported on `cursor/session2-stack-timestamps-b017`. Full suite 481 passed. GPU listen still open.

## Why this issue exists

The owner asked for every remaining session gap to be tracked as one issue and fixed in one pass, using the stacking-and-timestamp strategy and the current language-agnostic standards.

The full session record is in `SESSION.md`.

## Remaining gaps found by the end-to-end check

1. A fitted wav can be longer than the planned timestamp window, because stretch is capped at ±8%. The mixer then stacks that longer wav, so lines can overlap even when the report says they do not.
2. Natural placement can still start a line up to 0.25 s before its original onset.
3. Dialogue pitch default is 0, but F0 matching can still shift a take.
4. QA measures planned cue windows, not the rendered wav length.
5. When cue-language detection abstains and a subtitle file has no language tag, the file can be accepted as the target language.
6. A wrong-gender take is kept if both rerenders still conflict.
7. Per-character stems remain unwired (`ISSUE-102`).
8. Bed level in quiet gaps and the full GPU listen are still open.

## Approach

- Keep the ±8% polish cap. Do not hard-stretch.
- Stop early starts.
- Stop F0 pitch shifts unless a non-zero global pitch is explicitly requested.
- Clip stacked foreground audio at the next line start so the rendered mix cannot overlap.
- Make QA flag a rendered wav that runs into the next line.
- When language detection abstains and there is no tag, keep the track as source text if source and target differ.
- Record every item in `FEATURES.md`.

## Not closed by code alone

GPU listen, bed-level measurement on a new mix, and wiring `ISSUE-102` / `ISSUE-104` stay open until a real run.
