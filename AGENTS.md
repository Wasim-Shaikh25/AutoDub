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
   claims — before touching real pipeline code under `src/`.
4. Only once proven: port the actual code change into its real location, wire it in
   following the pipeline's existing conventions (not the folder's draft structure),
   re-run the full existing test suite against it, and only then open a PR to merge.
5. Update the issue's status in both `ISSUES.md` and the `ISSUE-<N>/README.md` at each
   step. Leave the registry folder in place after merging, as a record of how the fix
   was developed — do not delete it.

Full detail: `ISSUES/README.md`.

## One product now — `pipeline/layer_pipeline/` is gone

Until the 5-phase unification effort (Phases A–E, see `docs/UNIFICATION_PLAN.md`),
this repo held two separate trees: `src/autodub/` (the shipped CLI + web UI product)
and `pipeline/layer_pipeline/` (a 447-file experimental pipeline, called
`experiments/layer_pipeline/` on `main`, where most of this project's real fix work
actually happened). **That is no longer true.** Phase E deleted
`pipeline/layer_pipeline/` entirely after Phases A–D ported every genuinely-working
mechanism from it into `src/autodub/` — voice identity/stems, TTS selection/timing/
identity-gate, sync late-tolerance/overlap-audio/emotion-fusion, discovery/nonverbal
wiring. `src/autodub/` is now the one real codebase.

**This matters for reading old docs**: `ISSUES.md`, `HANDOFF.md`, and
`docs/UNIFICATION_PLAN.md` all talk about `pipeline/layer_pipeline/` extensively — that
tree no longer exists on `feature/clean-versioning`. Those files are historical
records of how the unification happened, not a description of where code lives today.
See the Documentation Index below for what's current vs. historical.

`main` still has the old, unmerged `experiments/layer_pipeline/` tree and its own,
differently-restructured `ISSUES.md` — that branch has not been touched by this
unification effort yet (see `docs/UNIFICATION_PLAN.md` and `VERSIONS.md` for the plan
to eventually promote `feature/clean-versioning` to `main`).

## Naming conventions

No version-baked or cryptic naming (`_v34`, `_v353`, `layer_dub_v35.py`-style
prefixes) in new or restructured code. Use plain, descriptive `snake_case`/`PascalCase`
names. Version history belongs in `VERSIONS.md` and git tags, not filenames.

## RunPod / GPU usage — binding rules (owner directive, 2026-12-31)

- **Budget cap: $1 maximum per autonomous GPU spend.** Never start a pod or
  serverless job that could exceed ~$1 without stopping. Prefer spot/serverless,
  strict timeouts, and always tear the pod down after the run.
- **Batch GPU work:** whenever a pod is up, run as many pending validations as
  fit in that one session (emotion POCs, GPU-unverified items from `ISSUES.md`,
  ISSUE-102 wiring checks, listen-checks) — never one pod per experiment.
- **Video artifact required:** every GPU run must produce a downloadable video
  (muxed dubbed clip or visualization) — text metrics alone are not acceptable
  proof; the owner validates by watching and hearing.
- GPU-queued items stay open in `ISSUES.md` until a batched pod run clears them.
- **Parallelize on the single GPU:** on one pod, independent validations SHOULD
  run as parallel *staggered* processes on the single GPU when VRAM headroom
  allows (~2 GB/job currently observed; abort a launch that would push total
  use past ~80% VRAM). Launch each next process only after the previous one
  reports ready (model resident), keep the model cache shared via one
  `HF_HOME`, and enable NVIDIA MPS when available. The coordinator pattern for
  this lives in `ISSUES/ISSUE-36/multi_instance_runner.py`.

## Product laws — binding rules from HANDOFF.md §2 (never violate)

- **Never speed up or slow down audio** — change the dialogue instead.
- **A line may end early; it must never end late** or overlap the next line or
  scene. No early starts before the source speech. Later lines must not shift.
- **No lip sync — ever.** The user removed it; do not re-add it.
- **Wordless vocalizations** (laughs, screams, sighs, crying) keep the original
  audio; never turn them into words.
- **One locked voice per character** across all sections/episodes, from a
  per-show registry. Order: dataset fingerprint → wordless keeps original →
  clone from the character's own clean lines. No ready-made synthetic voices.
- **Tight gender/age** — never give a female speaker a child voice.
- **Per-line scorecard before stacking** (timestamp, length, gender, age,
  intensity, expression); the scorecard should head toward 100%.
- **Background speech** is dubbed at its original level, including unsubtitled.
- **Hard facts stay exact** (names, numbers, negations); one fixed pronunciation
  per name; timing rewrites keep meaning + carry change notes.
- **Language-agnostic** — Korean→English is the test pair, not a hardcode.
- **Root-cause debugging + one-change ablations** from the best baseline; do
  not layer patches on patches.
- Goal: **60-min episode < 30 min on one GPU**, cheaply.

## RunPod / GPU procedure — binding (extends the GPU rules above)

- **CPU preflight before every launch**: compile/import check, dry run, disk
  space, ONE copy per model in a shared `HF_HOME`, outputs on the container
  disk (`/tmp` or `/workspace/out`), staggered instance startup.
- **Record and report the actual GPU rented** and count total spend across ALL
  pods in a session (a silent GPU-swap once reported the wrong card).
- **EXITED is not terminated** — a stopped pod still bills storage. Always
  `podTerminate` then verify `pods: []` / $0/h.
- **Download outputs before terminating.** Every run must produce a
  downloadable video artifact — metrics alone are not proof.
- **Set `PYTHONUTF8=1`** for runs that write Korean text.
- **Multi-instance**: K=3 is the practical setting (K=4 startup is a known
  unsolved problem — ISSUE-36). Stagger ~20-60s, wait-for-ready, ~2GiB/job
  headroom, abort if it would push VRAM past ~80%.
- **First 10 minutes check** on a dialogue-heavy window before any long run.
- **GPU only when the user says so**, strictly one GPU.

## How audio is judged without listening (HANDOFF §11)

Every "checked the audio" means MEASURED per-line vs the source: back-ASR word
overlap ≥0.85 + proper-noun check, UTMOS naturalness, WavLM identity cosine vs
character fingerprint, F0/pitch distance (≤4 semitones), VAD start/end lateness
(≤150ms, no overlap, no early onset), per-stem loudness, emotion match vs source.
Numbers first; then ask the user to listen for what numbers can't show.

## Documentation index — every `.md` file in this repo, what it's for, when to read it

Read this before adding a new doc file, or before trusting an old one's claims about
current code. Several of these are deliberately historical records, not living
descriptions of `src/autodub/` today — using the wrong one as a source of truth is a
repeated mistake this project has made.

### Living / current — trust these for "what is true right now"

- **`README.md`** — the project's own front door: what AutoDub does, how to install
  and run it, the CLI/web-UI surface. Read first if you're new to the repo or need
  user-facing behavior (flags, requirements, GPU/CPU expectations).
- **`AGENTS.md`** (this file) — binding rules for anyone (human or agent) working in
  this repo: the issue-registry workflow, naming conventions, and this index. Read
  before starting any nontrivial change.
- **`VERSIONS.md`** — the single source of truth for the clean semver history
  (`1.0.0` = old `v3.2`, counting up). Read to find out what version introduced or
  fixed something, or to see the full chronological changelog of this branch. Append
  a new entry here for any change that deserves a version bump — don't invent a
  parallel changelog elsewhere.
- **`ISSUES/README.md`** + **`ISSUES/ISSUE-<N>/README.md`** — the issue-registry
  staging ground described above. Read `ISSUES/ISSUE-<N>/` before resuming work on a
  specific open item — it holds that item's current state, notes, and scripts.
- **`RUNPOD_GUIDE.md`** — the practical, current guide to running `src/autodub/` on a
  RunPod GPU pod: picking a card, caching models, running a test clip, downloading
  results, terminating the pod. Includes an appendix with the docker-compose /
  container-start-script material that used to live in a separate, now-deleted
  `RUNPOD.md`. Read before spinning up a real GPU pod for this product.
- **`AUDIT_LINE_BY_LINE.md`** — a currently-in-progress, exhaustive file-by-file audit
  checklist of every file in `src/autodub/`. Not a historical record — it's a live
  working document being filled in. Read it to see what's already been checked, or to
  continue filling it in; don't treat an unchecked row as "verified clean."

### Historical — accurate about a *past* state, not current code; useful for context, not for current facts

- **`HANDOFF.md`** — Grok Bot's original handoff to Claude (written 2026-12-30), describing
  the state of `main` at that specific commit, the branch layout at that moment, and a
  49-item priority list for what to work on next. Almost everything in its branch-layout
  and "what's next" sections has since happened or changed — read it for the *origin
  story* and the original intent behind later work, not for current repo state.
- **`ISSUES.md`** — a 101-item issue tracker, but **it tracks `pipeline/layer_pipeline/`'s
  own internal history, a tree that no longer exists** (see "One product now" above).
  Item 102 is the one entry that actually names an `src/autodub/` path. Read this for
  *why* a piece of `src/autodub/` code looks the way it does (most of its fixes were
  later ported forward), never as a live status board for the shipped product.
- **`ISSUES_AND_SOLUTIONS.md`** — a production issue log for `src/autodub/` itself (v1–v8
  of the shipped product): symptom, root cause, fix, with PR links. This one DOES track
  `src/autodub/`, unlike `ISSUES.md` above — don't confuse the two by name alone. Still
  historical in the sense that it stops at v8; nothing here is being actively updated.
- **`FINDINGS.md`** — a short audit log from backfilling the `v3.2`→`v3.6-rca` version
  tags onto `feature/clean-versioning`'s new semver scheme. Narrow scope (repo/tag
  structure only, explicitly not pipeline logic) — read only if you need to know why a
  specific old tag maps to a specific new version number.
- **`docs/UNIFICATION_PLAN.md`** — the blueprint for the 5-phase port that eliminated
  `pipeline/layer_pipeline/` (Phases A–E: voice identity/stems, TTS selection/timing,
  sync/emotion, discovery/orchestration, deletion). The plan is fully executed; this
  file is now a record of the reasoning behind decisions baked into current
  `src/autodub/` code (e.g. why `late_tolerance_ms` exists, why `emotion_fusion.py`
  isn't a package). Read it to understand *why* something in `src/autodub/` is shaped
  the way it is; don't read it expecting `pipeline/layer_pipeline/` to exist.
- **`docs/ARCHITECTURE_REVIEW.md`** — a full read-through review of `main` at commit
  `2c09c80` (before the Turbo TTS backend PR). Cites specific line numbers that no
  longer match current `src/autodub/` (confirmed by a later audit — e.g. `pipeline.py`
  has been restructured since). Read for the *reasoning* behind a past blocker/fix,
  never for a current line number or function shape.
- **`docs/ARCHITECTURE_PROPOSALS.md`** — a proposals document scoped to `main` at commit
  `1eb16cb`. Some proposals (splitting `stages/synthesize.py`, a `ModelManager`) may
  still be legitimate open asks for today's code, but its own cited evidence (line
  counts, file sizes) is from that old commit and unverified against current code —
  re-check any number before acting on it.
- **`docs/V9_ANALYSIS_AND_PLAN.md`** — an analysis pass reading specific files at a
  specific old commit, including the `lipsync/` feature, which **has since been fully
  removed from `src/autodub/`** (confirmed by audit — zero references remain). Large
  parts of this file now describe code that doesn't exist. Read only for historical
  context on a decision, never as a current-state reference.
- **`docs/CHUNKING_DESIGN.md`** — explains the `--chunks` stage-level chunking feature:
  what state is shared vs. per-chunk, and how to measure it (`scripts/measure_chunking.py`).
  Honest about its own limits ("tested with stubs and synthetic media only, nothing
  timed or listened to on a real episode"). More current than the other `docs/` files,
  but still unverified against today's exact code — check before relying on specifics.
- **`docs/REQUIREMENTS_CHECKLIST.md`** — a running checklist of user-stated requirements
  and feedback across the whole project (generic naming, CLI/web-UI parity, timing
  rules, etc.), not an architecture snapshot, so it ages more slowly than the other
  `docs/` files. Still, some items (e.g. "Korean is the default source language") are
  mid-change as of the in-progress language-generalization work — check the current
  branch state before trusting an item that names a specific language or old default.

### A rule of thumb for telling the two apart

If a doc cites a specific commit hash, a specific line number, or describes
`pipeline/layer_pipeline/` as if it still exists, treat it as historical — verify any
factual claim against the actual current code before relying on it. If a doc has no
such anchor and is actively maintained (appended to, not just written once), it's
living. When in doubt, `git log --follow -p -- <file>` the doc itself — a file with
one commit from months ago and nothing since is a strong historical signal.
