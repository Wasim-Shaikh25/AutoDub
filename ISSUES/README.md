# Issue Registry

This folder is a **staging ground**, not production code. Each `ISSUE-<N>/` subfolder
holds everything related to investigating or fixing one open item from the root
`ISSUES.md` tracker: notes, research, scripts, draft patches, experiment results.

**Nothing in here is wired into the real pipeline.** A file living in
`ISSUES/ISSUE-45/` does not run as part of any dub. This is where work happens *before*
it is proven, so the real pipeline code under `src/` and `pipeline/layer_pipeline/`
never carries half-finished or unvalidated changes.

## Workflow

1. Open an `ISSUE-<N>/` folder for issue number `N` (matching `ISSUES.md`'s numbering)
   when starting real investigation or fix work on it — not for every open item up
   front, only when work actually begins.
2. Put everything related to that work in the folder: a `README.md` describing the
   issue, approach, and current status; research notes; draft scripts; test scaffolding;
   anything needed to develop and validate the fix in isolation.
3. Validate the fix *inside this folder* — run it, test it, prove it does what it
   claims — before touching the real pipeline code at all.
4. Once proven: port the actual code change into its real location in the pipeline,
   wire it in properly (following the pipeline's existing conventions, not the
   folder's draft structure), re-validate against the full existing test suite in its
   real location, and only then open a PR to merge it.
5. Update the issue's status in `ISSUES.md` and in the `ISSUE-<N>/README.md` at each
   step (open → investigating → fix drafted, unvalidated → validated in registry →
   ported and merged). Leave the registry folder in place after merging, as a record —
   don't delete it.

See `AGENTS.md` at the repo root for the binding version of this workflow.

## Current folders

- `ISSUE-28` — Gender/pitch from own track (blocked on item 24's D-line port)
- `ISSUE-33` through `ISSUE-39` — the next-GPU batch (clip reruns, K=4 startup trace,
  one-change ladder, batched TTS, full-episode timing, porting proven code, full K2
  Episode 1 run)
- `ISSUE-45` — Expressive emotion research (includes the affect-curve-transfer research,
  research-complete, not implemented)
