# AutoDub — Clean Version History

This file is the single source of truth for this repo's clean semantic-version scheme
(MAJOR.MINOR.PATCH, starting at `1.0.0`). It replaces, going forward, the older ad-hoc
tag scheme (`v3.0`, `v3.1`, ..., `v3.5.3.5`, `exp-v3.6-rca`, etc.) which mixed formats and
grew hard to follow across `HANDOFF.md`, `experiments/layer_pipeline/v3.x/VERSIONS.md`
and `NOTES.md`.

**The old tags and files are not touched or deleted.** They stay as the historical record
of experimental, feature-by-feature work. This file starts a fresh, append-only ledger for
every version released from here on, each with one clear explanation.

## Where this lives

`feature/clean-versioning` is the persistent integration branch for this scheme — every
fix/feature PR (robotic sound, per-character tracks, emotion fusion, and so on) merges
**into `feature/clean-versioning`**, not into `main`. This plays the same role the old
`experiments/layer-pipeline` branch played for the ad-hoc scheme: one long-lived branch
where all the real work lands and gets tagged/released, while `main` is left as-is for
now. Folding `feature/clean-versioning` into `main` as one consolidated step is a
separate, later decision — not part of how releases happen day to day.

## How this works

- The `VERSION` file at the repo root holds the version about to be (or just) released,
  e.g. `1.0.0`.
- A PR that is meant to cut a new release — based on and targeting `feature/clean-versioning`
  — bumps `VERSION` and adds a new `### <version>` section to the top of the **Versions**
  list below, following semver: **PATCH** for a fix with no behavior change for users,
  **MINOR** for a backward-compatible feature addition, **MAJOR** for a breaking change.
  The new version must be strictly greater than the one it replaces — no skipping back,
  no re-using a number.
- That PR is checked immediately by `.github/workflows/validate-version.yml`: it fails
  the PR (not just the eventual merge) if `VERSION` isn't plain semver, if no matching
  `### <version>` section exists in this file, or if the version isn't strictly newer
  than the last release — so a bad bump never reaches `feature/clean-versioning` in the
  first place.
- On merge to `feature/clean-versioning`, `.github/workflows/release-version.yml` re-runs
  that same check (in case a PR check was bypassed) using the shared
  `scripts/version_lib.sh`, then creates the git tag `app-v<version>` (the `app-v` prefix
  keeps it unambiguous against the old `v3.x`/`exp-*` tags) and publishes a GitHub Release
  whose notes are that section's text. If `VERSION` wasn't bumped (the tag already
  exists), it does nothing — ordinary commits never create spurious tags.
- Exactly one version in this file is marked **Status: current stable** — always the most
  recently released one, unless it was since reverted (then move the marker back to the
  last good version and add a note on the reverted one explaining why).

## Versions

<!-- Newest first. Add new entries directly below this line, above 1.0.0. -->

### 1.0.0 — 2026-12-31

**Status: current stable**

**What this is**: the re-baseline point for the new clean versioning scheme. This version's
actual code and behavior are identical to what the old scheme called `v3.2` (tag `v3.2`,
commit `243b51a`, merged to `main` in PR #35) — the repo owner's reference/"golden" version:
a 3-layer meaning gate and gender voting, the version their own ear judged as "good," and the
version every later experimental change had to keep reproducing under `--baseline v3.2`
(`exp-v3.5.3` series) to count as a non-regression.

**Why 1.0.0 and not something tied to "3.2"**: the old numbers (`v3.0`...`v3.6-rca`,
`exp-*`) tracked individual experiments and feature branches, not a single maintained
release line, so the numbering doesn't mean "3.2 is newer/better than 2.x" the way normal
semver would. This file starts over at `1.0.0` specifically so that from here on, a higher
version number always means a later, intentionally-released state of the main pipeline —
nothing more has to be inferred from tag names or cross-referenced across three documents.

**Contains**: everything on `main` as of the `v3.2` merge (the content this branch,
`feature/clean-versioning`, started from) — see
`experiments/layer_pipeline/v3.2/` for the code, and `HANDOFF.md` line 179 /
`experiments/layer_pipeline/v3.x/VERSIONS.md` for the original write-up of what `v3.2` is
and why it was the reference point.
