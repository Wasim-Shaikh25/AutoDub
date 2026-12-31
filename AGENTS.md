# AGENTS.md — binding guidelines for this repo

## Issue registry workflow (`ISSUES/`)

`ISSUES/` is a **staging ground**, not production code. It holds, one subfolder per
issue number from `ISSUES.md`, everything related to investigating or fixing that
issue before it is proven: research notes, draft scripts, experiment results, draft
patches. Nothing under `ISSUES/` is wired into the real pipeline or imported by it.

**Binding rules:**

1. Open `ISSUES/ISSUE-<N>/` (matching `ISSUES.md`'s numbering, e.g. `ISSUE-45`) when
   real investigation or fix work begins on issue `N` — not speculatively for every
   open item.
2. Put a `README.md` in the folder describing the issue, the approach, and current
   status, plus whatever else the work needs (scripts, notes, test scaffolding, draft
   patches).
3. Validate the fix *inside the folder* — run it, test it, prove it does what it
   claims — before touching real pipeline code under `src/` or
   `pipeline/layer_pipeline/`.
4. Only once proven: port the actual code change into its real location, wire it in
   following the pipeline's existing conventions (not the folder's draft structure),
   re-run the full existing test suite against it, and only then open a PR to merge.
5. Update the issue's status in both `ISSUES.md` and the `ISSUE-<N>/README.md` at each
   step. Leave the registry folder in place after merging, as a record of how the fix
   was developed — do not delete it.

Full detail: `ISSUES/README.md`.

## Two separate products in this repo — do not merge their trees

- `src/autodub/` — the shipped CLI + web UI product (`autodub` command, Docker image,
  RunPod deployment via `RUNPOD_GUIDE.md`). Issue history: `ISSUES_AND_SOLUTIONS.md`.
- `pipeline/layer_pipeline/` (on `feature/clean-versioning`; `experiments/layer_pipeline/`
  on `main`) — the experimental Korean-drama dubbing pipeline this session's work
  lives in. Issue tracker: `ISSUES.md`. **Not yet ported into `src/autodub/`** — see
  `HANDOFF.md`.

These are kept as separate top-level trees on purpose, not an accident of history.
Do not move one into the other, and do not merge their issue trackers or RunPod guides
into one file — they track genuinely different things for genuinely different
products. If a doc file looks redundant, check which product it belongs to first.

## Naming conventions

No version-baked or cryptic naming (`_v34`, `_v353`, `layer_dub_v35.py`-style
prefixes) in new or restructured code. Use plain, descriptive `snake_case`/`PascalCase`
names. Version history belongs in `VERSIONS.md` and git tags, not filenames.
