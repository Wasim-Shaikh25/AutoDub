# Repo Audit Findings — v3.2 → v3.6-rca Backfill

Produced while backfilling the historical version chain (`v3.2`...`v3.6-rca`) onto
`feature/clean-versioning` under the new clean semver scheme (see `VERSIONS.md`). Each
finding below says what was found, why it matters, and what was done about it — fixed,
flagged, or explicitly left alone with a reason.

**Scope and an honest limit on it**: this audit covers repo/tag *structure* (duplicate
tags, duplicated files, branch divergence) because that's checkable with git itself and
safe to document without touching behavior. It does **not** include a line-by-line
correctness review of the ~50,000+ lines of pipeline-code diffs across these 12 historical
releases — that would need real GPU runs and domain judgment per change (exactly the kind
of work the rest of this handoff's item list, e.g. items 24/25/31/41/42, already exists to
do), not something a structural pass over old, already-shipped history can respon

sibly claim to have verified. Where I noticed something that looked like an actual
behavioral issue while reading a diff, it's called out below; this is not a claim that
none exist elsewhere.

## 1. Duplicate release tags: `v*` vs `vv*` vs `exp-*`

Three tag families exist for the same releases: `v3.2`, `vv3.2`, `exp-v3.2` (and so on
through `v3.6-rca`). Checked all of them:

- **`v*` tags** (`v3.0`...`v3.6-rca`) point to the actual merge commits on `main` (e.g.
  `v3.2` = `2d29dce`, "Merge v3.2 (PR #35)"). **These are canonical** — confirmed every
  one is an ancestor of `origin/main`, in the exact chronological order of PR #33→#46.
  This backfill uses this family.
- **`vv*` tags** point to the *exact same commits* as the matching `v*` tag (e.g. `vv3.2`
  == `v3.2` == `2d29dce`, byte-identical). These are accidental duplicate tags with no
  independent content — almost certainly a double-push or typo at tagging time.
  **Recommendation**: delete the `vv*` tags. Not done here — deleting a pushed tag is a
  shared-history action I'm leaving for an explicit go-ahead rather than doing silently
  mid-backfill.
- **`exp-v*` tags** point to the feature-branch tip commit *before* the merge (e.g.
  `exp-v3.2` = `243b51a`, same tree/content as `v3.2`, different commit object — it's the
  second parent of the `v3.2` merge commit). Not duplicates in the harmful sense; they're
  just the pre-merge side of history. No action needed.

## 2. `layer_dub_v34.py` is byte-identical in two actively-maintained locations

`experiments/layer_pipeline/v3.x/v3.5.3/layer_dub_v34.py` (the "M" path) and
`experiments/layer_pipeline/v3.x/v3.5.3-dev/code/layer_dub_v34.py` (the "D" path) are
**currently identical** (same MD5), but they are two separate files, not a shared module
or a symlink — each has to be hand-edited in both places to stay that way.

This already bit this exact project once this session: the 4-bit (NF4) Qwen quantization
change (commit `a8ceed7`) had to be applied to `layer_dub_v34.py` in **both** M and D
paths by hand, specifically because they're independent copies. Nothing stops a future
change from being applied to only one, silently diverging the "reference" and "dev" lines
on a file that's supposed to track together.

**Flagged, not fixed**: consolidating this into one shared module (or a symlink) would
change how both pipeline lines import this file, which needs real testing on both before
it's safe — out of scope for a structural-only backfill pass. Recommend doing this as a
dedicated, tested cleanup PR once the dev-line fixes (items 24/28/31/41/42/43) have
landed and stabilized, so there's only one merge of this consolidation to verify instead
of one per in-flight change.

## 3. `layer_dub_v35.py` has genuinely diverged between M and D (by design, not a bug)

Unlike `v34.py` above, `layer_dub_v35.py` differs (different MD5) between
`v3.x/v3.5.3/` (M) and `v3.x/v3.5.3-dev/code/` (D). This is intentional and already
documented elsewhere in this repo (`HANDOFF.md`'s M/D path-alias convention) — D carries
dev-only features (e.g. the identity-gate rerender guard added for item 48 this session)
that haven't been promoted to M yet. Not a conflict to resolve here; noted only because
it's the single biggest source of "which file is the real one" confusion in this repo,
and is a concrete example of exactly the problem the new clean-versioning scheme (one
linear sequence, one `VERSIONS.md`) is meant to stop happening going forward.

## 4. `experiments/wip_backup/` — known, already-documented, out of scope here

Lives only on the `wip/emotion-fusion` branch (never merged to `main`), and duplicates
the stems work also present on `wip/char-stems`. Already flagged by this project's own
`HANDOFF.md` (sections 7/10) as regressed/unmerged. Not touched here because it never
reached `main`, so it isn't part of the `v3.2`→`v3.6-rca` history being backfilled.

## 5. Per-step notes from the backfill

Any version-specific structural note or small fix made while processing an individual
step of the chain is recorded in that step's own section of `VERSIONS.md`, not duplicated
here — check there for the step in question.
