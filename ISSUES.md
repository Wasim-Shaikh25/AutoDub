# AutoDub — Issue Tracker (`main`)

AutoDub is a Korean→English AI video dubbing pipeline (`src/autodub/` on `main` is the
shipped CLI/web-UI product; `experiments/layer_pipeline/` holds the v3.x experimental
"layer pipeline" that the product line is gradually absorbing fixes from — `main` still
keeps this under `experiments/`; the restructured `feature/clean-versioning` branch has
moved it to `pipeline/layer_pipeline/` and gone further — see that branch's own
`ISSUES.md` for its state, which has now diverged from this one).

This file is the single numbered tracking list for every issue/item raised across the
project's whole history — from Grok Bot's original 49-item handoff (`HANDOFF.md`)
through two later deep-review passes done this session. It **supersedes the
status-tracking** that was previously scattered across `HANDOFF.md`,
`experiments/layer_pipeline/v3.x/VERSIONS.md` and `experiments/layer_pipeline/v3.x/v3.6/NOTES.md`
— those files keep their narrative/design-doc content and are still worth reading for
detail, but from now on **this file is the place to check "is item N actually done"**.

Items **1–49** preserve Grok Bot's original handoff numbering (`HANDOFF.md` section 6)
exactly, with status corrected to reflect what is actually true today. Items **50+**
are this session's two review passes — see "This session's two audit passes" below for
which finding came from which pass.

Status vocabulary used below:
- **done** — merged to `main`, verified to the extent stated.
- **merged-unverified-on-GPU** — code-complete, merged, tested on CPU / unit tests only,
  never run on a real GPU.
- **fixed, open PR** — code fix exists and is tested, but the PR has not merged yet.
- **open** — not yet fixed.
- **blocked** — open, and depends on another open item.
- **wip** — in progress.

Last updated: 2026-12-31, against `main` @ `bc5470e` (merge of PR #54, the most recent
of 5 fix-PRs — #52, #53, #54, #56, #59 — that merged since this file's previous draft)
and `feature/clean-versioning` @ `db5e019` (merge of PR #79).

---

## Items 1–49 (Grok Bot's original handoff list, status corrected)

| # | Item | Status | Commit / PR | Notes |
|---|---|---|---|---|
| 1 | v3.2 mode test | done | — | `--baseline v3.2`; golden parity test `LP/v3.5.1/test_v32_baseline_parity.py`. |
| 2 | Meaning-drop fix | done | — | |
| 3 | 4 threads = 1 thread | done | — | v3.5. |
| 4 | Voice lock across sections | done | — | |
| 5 | Fingerprints | done | — | WavLM speaker fingerprints. |
| 6 | Show dataset | done | — | |
| 7 | Speed research | done | — | `LP/v3.5/SPEED_RESEARCH.md`. |
| 8 | Timing rule + red mark | done | — | v3.5.1. |
| 9 | Late-line retry fix | done | — | v3.5.1; dash regressed again on the v3.5.3-dev GPU run — see item 48 for the real fix. |
| 10 | Emotion checker fix | done | — | Superseded/extended by item 43. |
| 11 | Child voices blocked | done | — | v3.4 onward. |
| 12 | Fewer extra characters on clip3 | done | — | v3.5.1. |
| 13 | Emotion detector research | done | — | `LP/v3.5.1/docs/EMOTION_RESEARCH.md`. |
| 14 | Multi-instance on one GPU | done | — | K=4 startup trace remains item 34. |
| 15 | Git tags v3.0–v3.5.2 | done | — | |
| 16 | Scorecard early-end pass | done | — | |
| 17 | Internal silences removed | done | — | v3.5.2. |
| 18 | No early starts | done | — | v3.5.2; one early onset on dash in the v3.5.3-dev GPU run. |
| 19 | Female speaker wrongly given child-ish pitch line | done | — | v3.5.2: `sent_0015` → `char_04_F`; pitch-only check still flags its 168.6 Hz dub. |
| 20 | 2m09s cut-off line fixed | done | — | v3.5.2, `sent_0016`. |
| 21 | Model selection flags | done | — | v3.5.2. |
| 22 | Model comparison | done | — | v3.5.2 detector benchmark. |
| 23 | Preflight rule | done | — | `M/preflight_v353.py`. |
| 24 | Per-character tracks | **done** (M line only — see item 98) | PR #56, merged `d1f3b48` (`b43dd1f` + `ef39f61`) | Per-character stems run strictly after voice-lock (GLOBAL PHASE 6), before Phase 7, on a `.copy()` of vocals under RNG snapshot/restore. `test_char_stems_additive_v36.py` 3/3 CPU-only. **Only touched `v3.5.3/layer_dub_v35.py` (the "M" line)** — confirmed by `git show --stat` on both commits: zero `v3.5.3-dev/` files changed. `v3.5.3-dev`'s own char-stems integration (fuller, already wired into voice resolution/stacking) was explicitly left untouched. Not run on GPU. |
| 25 | Machine-like sound (ROBOTIC) | **merged-unverified-on-GPU** | PR #54, merged `bc5470e` (`f7e4a0d` + `cf3c3f2`) | Root causes fixed on CPU (naturalness-vs-emotion retry branching, safe SNR estimator) — and this is the **one of the five fix-PRs that touched both lines**: `git show --stat` on its commits confirms both `v3.5.3/layer_dub_v35.py` and `v3.5.3-dev/code/layer_dub_v35.py`, plus `v353_voice_refs.py` (dev only, clone-reference SNR check). No GPU re-score has happened yet. |
| 26 | Flat emotion | open on `main` (**fixed on `feature/clean-versioning`**, PR #73 — see "What's left" below) | — | `main` still never calls `predict_sensevoice`/`predict_emotion2vec` (item 70). IndexTTS-2.5 (item 49) is the best mitigation on `main` so far; not integrated by default. |
| 27 | Loudness per own track | done | `096e556` (PR #42, tag `exp-v3.5.3.2`) | |
| 28 | Gender/pitch from own track | blocked | — | Dev-only; depends on item 24, which is now done on `main`'s `M` line but not ported to `D` — needs porting/re-verification. |
| 29 | Voices within 4 semitones | done on CPU, needs a listen | `248090a` (PR #41, tag `exp-v3.5.3.1`) | Scorecard gate merged; several CPU lines still fail the pitch gate. |
| 30 | Name map + fact gate (Um/Ume Hye-rin) | **merged-unverified-on-GPU** | PR #49, `32e3f39` (`5701d1e`, `6537618`) | Unchanged since previous update. `llm_fn` Korean-romanization fallback wired in `M`/`D`; `KNOWN_NAME_RESPELL` fuzzy-matched; `check_proper_nouns_heard` skips the strict phonetic check for glossary names. **Known remaining gap on `main`**: item 62/75's substring false-positive and item 71's dead-code-better-fix are still open on `main` (fixed only on `feature/clean-versioning`, PR #73). |
| 31 | Overlapping speakers split | **done** (M line only — see item 98) | PR #52, merged `b56344a` (`16ed4a8` + `fcf0289`) | Real SepFormer-based split for per-line analysis. The originally-flagged review gap (item 94, confidently-wrong 2-speaker split on 3+-speaker cues) **is now fixed**: `split_overlap_group` requires `len(group_items) == len(kept_streams)` before accepting any assignment, rejecting with `reason="3plus_speakers_unsupported"` otherwise. Items 95 (silent test no-op) and 96 (embedding double-assign) are also fixed in the same merge — see their rows below. GPU verification still open. |
| 32 | Scorecard gender uses the model | done on CPU, needs a listen | — | v3.5.2 wired `w2v_gender_conf` into gender decisions. |
| 33 | Rerender 4 clips (party, dash, 2m09s, clip3) | next GPU | — | 2m09s and clip3 have no successful v3.5.3 GPU render yet. |
| 34 | K=4 startup trace | next GPU | — | |
| 35 | One-change ladder | next GPU | — | R0/R1 crashed (s3tokenizer dtype); R2–R5 completed. |
| 36 | Batched TTS | next GPU | — | |
| 37 | Full episode vs 30 minutes | next GPU | — | Not yet demonstrated. |
| 38 | Port proven code into `main` | wip | — | Items 24/25/31/41/42/49 are now all merged to `main` directly (this is the mechanism Grok's plan actually took, rather than the `feature/clean-versioning` effort absorbing them first). |
| 39 | Full K2 Episode 1 run | later | — | |
| 40 | Non-verbal keep original | done (full sub-span splicing still not implemented — open on both branches, see item 73) | `b3880914` (PR #45, tag `exp-v3.5.3.5`) | Module-level gate merged. On `main`, item 73's module (`v353_nonverbal_gate.py`) is still unreachable from the real pipeline (only fixed on `feature/clean-versioning`, and even there only the detection wiring, not the audio-splicing capability). |
| 41 | Voice order | **done** (M line only — see item 98) | PR #59, merged `455f6a7` (`193c5f5` + `fe5956f`) | Dataset-fingerprint → clone → never-synthetic-unless-flagged priority. **Item 90's critical gap (keep-original decision computed but never enforced) is now fixed**: `fe5956f` adds `enforce_keep_original_decision_v353()`, which splices the line into `nonverbal_bursts` and flips `has_speech=False` so the decision is actually acted on, not just logged. GPU/CPU-scorecard verification still open. |
| 42 | Fingerprint gate with retries | **done** (M line only — see item 98) | PR #59 (same merge as item 41) | Up to 2 retries. **Item 91's gap (silent no-op with no ledger trace when a fingerprint can't be computed) is now fixed**: `fe5956f` always writes a `step_8b_voice_identity_gate` entry, `status: "not_measured"` when the gate can't run. Also consolidated the duplicate timing-window check onto `late_line_fix.identity_rerender_fits_window()` (closes item 82, below). |
| 43 | Negative/death text never happy | **merged, real-GPU-A/B-verified** | `dba8e12` + `c107868` + `b09b002`, on `main` | Unchanged since previous update — see item 94 (not invoked detectors — fixed only on `feature/clean-versioning`) and item 65 (dims-override confidence-gating — fixed only on `feature/clean-versioning`) for related, still-`main`-open gaps in the same subsystem. |
| 44 | Junk background lines dropped and logged | done | `89105946` (PR #44, tag `exp-v3.5.3.4`) | |
| 45 | Expressive emotion research | open (research-complete follow-up now also exists — see "Emotion research" section below) | — | GPU POC done (item 49's backend). A **second**, newer research pass (affect-curve transfer) exists on `feature/clean-versioning` PR #77 — not implemented anywhere, see below. |
| 46 | Full CPU scorecard | done | — | Runner supports all four clips; party/dash baselines recorded. |
| 47 | Feature-by-feature versioned merges | done | — | v3.5.3.1–.5 tagged; items 24/25/31/41/42/43/49 are all now merged to `main` too. |
| 48 | Dash late lines root cause (`+450ms` vs `+150ms`) | **done** | PR #49, `32e3f39` | Unchanged — confirmed fixed by direct code read against current `main`. |
| 49 | IndexTTS-2.5 backend (v3.6) | **done** (M line only — see item 98) | PR #53, merged `5fb5c9d` (`4a8f01d`) | Clean `--tts-backend {chatterbox,indextts25}` abstraction; default Chatterbox path unchanged. GPU verification of real IndexTTS-2.5 inference still open — package isn't installed, no GPU run has used it. |

---

## Items 50+ — this session's deep-review findings

### This session's two audit passes

This session ran **two separate review passes** over the pipeline, at different times,
against different `main` states. Keeping them distinct (rather than one merged list)
matters because the second pass exists specifically to confirm the first pass's findings
weren't broken by the 5 fix-PRs that merged in between.

**Pass 1 — the original deep-review ("last night's audit")**, items 50–97 below, source:
`experiments/layer_pipeline/v3.x/v3.6/REVIEW_core_pipeline_logic.md` (items 50–80),
`REVIEW_architecture.md` (items 81–89), `REVIEW_open_fix_prs.md` (items 90–97). Run against
an older `main` (base commit `732bb9f`, before PR #49), and later against the then-5-open
fix-PRs individually, before any of them merged.

**Pass 2 — the later regression/quality re-audit**, run after items 24/25/31/41/42/49's
fix-PRs had all merged into `main`. This pass's purpose was narrower: confirm no new
regression was introduced by the merges, re-confirm several Pass-1 findings were
genuinely fixed (not just claimed fixed) by reading the actual merged diffs, and flag
anything that changed status as a *side effect* of a merge rather than because anyone
set out to fix it. Its findings, by item number:
- **Confirmed genuinely fixed by the merges** (not just claimed): items 90, 91 (by PR #59,
  `fe5956f`), items 94, 96 (by PR #52, `fcf0289`), item 82 (by PR #59's timing-check
  consolidation).
- **Confirmed test gap closed, not just hidden**: item 95 (PR #52's explicit `pytest.skip()`
  instead of a silent no-assert pass).
- **Newly live, not hypothetical** (flagged by this pass specifically): item 83 — now that
  both item 24 (PR #56) and item 31 (PR #52) are merged, the "two independent SepFormer
  separations unaware of each other" risk this finding described is no longer a future
  risk, it is live on every run with both `--char-stems` and
  `--overlap-speaker-split` on. Likewise item 84 — items 41/42 are merged and genuinely do
  fingerprint from raw `vocals_mono` rather than item 24's cleaner per-character stems
  (confirmed by reading `fe5956f`/`193c5f5`), so this is no longer "blocked pending
  items 41/42 merging" — it's open and live now.
- **Confirmed still open, untouched by any of the 5 merges**: items 52–61, 63–69, 71, 72,
  73, 74–80, 87, 88, 89, 97 (none of the 5 fix-PRs touched this subsystem).
- **Corrected a factual error in the pre-merge tracker**: item 98 (housekeeping) previously
  said item 24 "ported to both `M` and `D`" and the other four were "`M`-only" — direct
  `git show --stat` on every merged commit shows the **opposite pattern for item 25**:
  item 25 (PR #54) is the one PR of the five that touched **both** lines; items 24, 31,
  41, 42, and 49 are all **M-only**. See item 98 below for the corrected table.

### From `REVIEW_core_pipeline_logic.md` (Pass 1, items 50–80)

| # | Finding | Status on `main` | Notes |
|---|---|---|---|
| 50 | H1 — `+450ms` vs `+150ms` late-line bug | **done** | Same bug as item 48. |
| 51 | H2 — hybrid Turbo→Full promotion ignored `gate_timing` | **done** | Same fix as item 48/50. |
| 52 | H3 — `nonverbal_translation_guard_v353` mutable module-global state | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | Latent risk; not currently reproducible on `main` (sequential `run_pipeline()` calls only). |
| 53 | H4 — nonverbal gate can drop real dialogue on ASR failure + unrelated event | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | |
| 54 | H5 — fact gate only checks 1 of 4 declared `_FACT_GROUPS` | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | |
| 55 | H6 — `load_separator_cpu` permanently disables separation after one failure | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — now retries once with a loud warning) | |
| 56 | M1 — two independent, non-unified nonverbal classifiers | open on `main` and on `feature/clean-versioning` (investigated on the latter, deliberately left: genuine behavioral-risk ambiguity) | |
| 57 | M2 — unguarded module-global lazy-singleton caches, no lock | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — `threading.Lock` added) | |
| 58 | M3 — duplicate "minimum clean duration" constants | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | |
| 59 | M4 — `avg_logprob <= -8.9` treated as exact sentinel | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — explicit `no_asr_segments` flag) | |
| 60 | M5 — "strong" nonverbal flag over-fires on weak tokens | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | |
| 61 | N1 — `is_overlapping` tagging broader than "dash" cues | open on `main`; **investigated and closed as not-a-bug on `feature/clean-versioning`** (PR #75 — narrowing it would silently stop detecting undash-tagged simultaneous speech) | |
| 62 | N2 — `check_proper_nouns_heard` substring false-positive ("rin" matches "ring") | open on `main` (**fixed on `feature/clean-versioning`**, PR #73, Finding B) | Duplicate: item 75. |
| 63 | N3 — natural-pause branch reports wrong `placed_end` | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | |
| 64 | N4 — hardcoded single-episode fixes in shared modules | open on `main`; **partially fixed on `feature/clean-versioning`** (PR #75 adds a content-fingerprint check to `RECHECK_OVERRIDES`; `KNOWN_NAME_RESPELL`/`_FACT_GROUPS` left in place with a documented risk comment) | |
| 65 | N5 — dims-vs-category polarity override not confidence-gated | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — `DIMS_OVERRIDE_MIN_VAL_Z = 0.55`) | Duplicate: item 76. |
| 66 | N6 — `layer_dub_v34.py`'s dead orphaned `main()` | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — deleted) | |
| 67 | N7 — broad `except Exception` in model loaders, no ledger record | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — now writes `model_loader_fallbacks` ledger entry) | |
| 68 | N8 — `compare_metadata_v35.py` etc. not covered by either review pass | open (review gap, both branches) | |
| 69 | A-CRIT — `hard_max_end` uses `max()` instead of `min()` under `--timing-rule v3.2` | open on `main` (**fixed on `feature/clean-versioning`**, PR #74) | Confirmed still live on `main` by direct code read. Violates Standing Rule #2 under the one baseline mode meant to be frozen golden reproduction. |
| 70 | A-HIGH-1 — SenseVoice/emotion2vec never actually invoked | open on `main` (**fixed on `feature/clean-versioning`**, PR #73, Finding A — closes item 26 on that branch) | |
| 71 | A-HIGH-2 — better name-map fix (`apply_name_map_v353`) is dead code | open on both branches | The practical substring-false-positive symptom (item 62/74/75) is fixed on `feature/clean-versioning` via a different path (fixing `apply_name_respelling` in place); the dead, better function is still never called on either branch. |
| 72 | A-HIGH-3 — `drop_bg_same_character` is dead code | open on `main` (**fixed on `feature/clean-versioning`**, PR #73, Finding C) | |
| 73 | A-HIGH-4 — `v353_nonverbal_gate.py` unreachable from the real pipeline | open on `main`; **partially fixed on `feature/clean-versioning`** (PR #73, Finding D — now reachable/wired on real per-line data; sub-span audio splicing still not implemented, documented as an intentional scope cut) | |
| 74 | A-MED-1 — `apply_name_respelling` unanchored substring replace | open on `main` (**fixed on `feature/clean-versioning`**, PR #73, Finding B — now word-boundary-safe, longest-key-first) | |
| 75 | A-MED-2 — docstring/code mismatch, duplicate of item 62 | open on `main` (**fixed on `feature/clean-versioning`**, same fix as item 62) | |
| 76 | A-MED-3 — pre-stacking fix-pass can accept late candidates under v3.2 rule | open on `main` (**fixed on `feature/clean-versioning`**, same fix as item 65) | |
| 77 | A-MED-4 — `pre_stack_verified` goes stale, not logged as a conflict | open on `main` (**fixed on `feature/clean-versioning`**, PR #75) | |
| 78 | A-MED-5 — `gender_from_signals` disagrees with inline ladder, unused | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — reconciled, single function now called) | |
| 79 | A-LOW-1 — unsorted `--dialogues` JSON can corrupt `prev_e`/`next_s` | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — sorted on load, warns if unsorted) | |
| 80 | A-LOW-2 — `detect_repetition` only checks fixed-stride n-grams | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — now checks every offset) | |

### From `REVIEW_architecture.md` (Pass 1, items 81–89)

| # | Finding | Status on `main` | Notes |
|---|---|---|---|
| 81 | Arch-1 — item-48 bug was live in both lines, unfixed by the then-5-open PRs | **done** (superseded by item 48/50) | |
| 82 | Arch-2 — PR #59's own timing check vs. `late_line_fix`'s would coexist with different semantics | **done** | Confirmed fixed, not just averted: PR #59's merged form (`fe5956f`) consolidated onto `late_line_fix.identity_rerender_fits_window()` directly. |
| 83 | Arch-3 — items 24 and 31 both run independent SepFormer separations, unaware of each other | **open, now live** (not fixed on `main`; **fixed on `feature/clean-versioning`**, PR #79, item #83) | Both items 24 and 31 are merged to `main` now — any run with both `--char-stems` and `--overlap-speaker-split` on separates the same audio twice through two different thresholds. |
| 84 | Arch-4 — items 41/42's fingerprinting doesn't prefer item 24's cleaner stems | **open, now live** (not fixed on `main`; **fixed on `feature/clean-versioning`**, PR #79, item #84) | Confirmed by code read: `fe5956f`/`193c5f5` fingerprint from raw `vocals_mono`. |
| 85 | Arch-5 — `run_pipeline()` is a 1400+ line function with no extension points | open on `main` (not applicable to it going forward — **done on `feature/clean-versioning`**, PR #79, which split it into `phases/`) | `main` keeps the original monolithic `layer_dub_v35.py`/`layer_dub_pipeline.py`. |
| 86 | Arch-6 — item 43 M/D drift was already resolved | **done** | |
| 87 | Arch-7 — scratch scripts littering `v3.5.3-dev/` top level | open on both branches | Not addressed by any merged PR on either branch yet. |
| 88 | Arch-dup-1 — `layer_dub_v34.py` byte-identical, hand-maintained twice | open on `main` (**done on `feature/clean-versioning`**, PR #78 — consolidated into `_shared/`) | |
| 89 | Arch-dup-2/3 — several more byte-identical M/D modules; two harness scripts diverged, unreviewed | open on `main` (**done on `feature/clean-versioning`** for the byte-identical modules, PR #78; the two diverged harness scripts remain a documented, lower-priority follow-up on both branches) | |

### From `REVIEW_open_fix_prs.md` (Pass 1, items 90–97)

| # | Finding | Status on `main` | Notes |
|---|---|---|---|
| 90 | PR #59 — CRITICAL: "keep original" decision computed but never enforced | **done** | Fixed in the merged PR (`fe5956f`, `enforce_keep_original_decision_v353()`). Confirmed by Pass 2 against the actual merged diff, not just the PR's own description. |
| 91 | PR #59 — HIGH: identity gate silent no-op, zero ledger trace | **done** | Fixed in the same merge — always writes a `step_8b_voice_identity_gate` entry now. |
| 92 | PR #56 — overclaimed "guarantees by construction" | **done** | Fixed by the same merge that fixed item 24 (`ef39f61`). |
| 93 | PR #56 — unguarded second `import v353_char_stems` could crash post-write | **done** | Fixed in the same merge. |
| 94 | PR #52 — MEDIUM/HIGH: SepFormer always returns 2 streams, 3+-speaker cues silently mis-split | **done** | Fixed in the merged PR (`fcf0289`): requires `len(group_items) == len(kept_streams)`. |
| 95 | PR #52 — one test silently no-ops when `speechbrain` isn't installed, still counts as pass | **done** | Fixed in the same merge: explicit `pytest.skip()`/`_SkipTest`, visible as "skipped" not "passed". |
| 96 | PR #52 — unused embedding-refinement branch can double-assign a stream | **done** | Fixed in the same merge: assigns by descending similarity with mutual exclusion. |
| 97 | PR #54 — tests import safety-cap literals from the module under test | open on `main` (**fixed on `feature/clean-versioning`**, PR #75 — pinned as literals) | Confirmed PR #54's merged form on `main` does **not** include this fix — checked directly, not assumed. |

---

## Housekeeping items (branch/PR porting and CI)

| # | Item | Status | Commit / PR | Notes |
|---|---|---|---|---|
| 98 | 5 fix PRs (items 24/25/31/41/42/49) — which ported to the `v3.5.3-dev` ("D") line? | open / partly done — **corrected from the previous draft of this file** | — | Direct `git show --stat` on every merged commit, not assumption: **item 25 (PR #54) is the only one of the five that touched both `v3.5.3/` (M) and `v3.5.3-dev/code/` (D)**. Items **24 (PR #56), 31 (PR #52), 41/42 (PR #59), and 49 (PR #53) are all M-only** — none touched a single file under `v3.5.3-dev/`. The previous draft of this file had this backwards (claimed item 24 was ported to both and the other four were M-only); that was wrong and is corrected here. |
| 99 | Fix PRs' working components need porting into `feature/clean-versioning` once proven | **done** | PR #72 `port/fix-prs-and-rename-into-clean-versioning` | All 5 items (24/25/31/41/42/49) ported into `feature/clean-versioning` as its v1.10.0, re-targeted onto that branch's renamed file layout. |
| 100 | Merging the open PRs one by one, "when you say go" | wip — 5 of the original list have now merged | — | Merged since the previous draft: PR #52, #53, #54, #56, #59 (all to `main`); PR #68, #69, #70 (all to `feature/clean-versioning`, along with #72–#79 added since). **Still open, pending the user's go-ahead**: PR #51 (`feature/clean-versioning` → `main`) — now a substantially bigger merge than when this item was first written, since `feature/clean-versioning` has since restructured its folder layout and consolidated duplicate files. |
| 101 | `feature/clean-versioning`'s `validate-version.yml` base-ref scoping bug | **done** | PR #70, merged | Unchanged from the previous draft — confirmed still merged and live. |

---

## Emotion research (not implemented, reference only)

A second, later research pass looked at a different, bigger idea than item 45's
"expressive emotion" integration work: transferring a **continuous arousal/valence
curve** from the source Korean audio onto the English dub (not just one categorical
label per line), using the same duration-preserving time-warp machinery already built
for RMS energy-envelope transfer, fed into the TTS decoder as a second FiLM-style
conditioning channel (IndexTTS-2.5, item 49, is the natural backend candidate since it
already accepts dual-prompt conditioning).

**Status: research complete, not implemented, on either branch.** Full write-up —
problem statement, the surviving candidate mechanism, a rejected alternative, the
real Korean/English word-order gap it has to deal with, a feasibility breakdown of each
sub-piece, a proposed kill test, and a suggested implementation order — is in
`pipeline/layer_pipeline/v3.x/v3.6/EMOTION_AFFECT_CURVE_RESEARCH.md` on
`feature/clean-versioning`, PR #77 (`docs/affect-curve-transfer-research`, open, not
merged). Nothing in that document has been coded or tested; it exists so a future pass
doesn't have to re-derive the research. Not present on `main` at all (the file only
exists on the PR #77 branch against `feature/clean-versioning`).

---

## What's left, by category (as of this update)

**(a) Still-open bugs/findings with no PR against `main`:**
- Items 52–61 (except 56, deliberately-left), 63–69, 71, 72, 73, 74–80, 87, 97 — all
  fixed on `feature/clean-versioning` already (see tables above for which PR), not yet
  ported back to `main`.
- Items 83, 84 — newly live on `main` now that items 24 and 31/41/42 are all merged
  there; fixed on `feature/clean-versioning` (PR #79) but not on `main`.
- Item 56 (M1, two nonverbal classifiers) — deliberately left open on both branches;
  genuine design ambiguity, not a missed fix.
- Item 68 (review-coverage gap for 3 scorer/harness scripts) — nobody has reviewed these
  yet on either branch.
- Item 87 (scratch-script clutter in `v3.5.3-dev/`) — open on both branches.

**(b) Structural/cleanup work still pending (on `main` only — already done on
`feature/clean-versioning`):**
- Item 85 (monolith breakup) — `main` still has the single `layer_dub_v35.py`/
  `layer_dub_pipeline.py`; only `feature/clean-versioning` has split it into `phases/`.
- Items 88/89 (byte-identical M/D module consolidation) — only done on
  `feature/clean-versioning` (`_shared/`).
- The `experiments/` → `pipeline/` folder move — only done on `feature/clean-versioning`.
- Item 98's gap — porting items 24/31/41/42/49 into `main`'s own `D` line is still not
  done anywhere; `feature/clean-versioning`'s own re-check (PR #79) concluded items 31
  and 41/42 are **not actually missing functionality** in its `D` line (it has its own,
  parallel working mechanisms) — only item 49 (IndexTTS-2.5 backend) is a genuine,
  still-open port gap there. That conclusion is specific to `feature/clean-versioning`'s
  `D` line and has not been re-checked against `main`'s `D` line, which has not had any
  of the same investigative pass run against it.

**(c) Gated on a future GPU run, or on Grok's equivalence test for PR #51:**
- Items 25, 30, 31, 41, 42, 49 — all merged-unverified-on-GPU on `main`; none has had a
  real GPU/CPU-scorecard rescore since merging.
- Item 45 / the affect-curve research (PR #77) — not implemented at all; gated on a
  future "do we build this" decision, not just a GPU run.
- PR #51 (`feature/clean-versioning` → `main`) — gated on the user's explicit go-ahead
  per standing instruction; this merge has grown significantly larger in scope since
  item 100 was first written (now includes the whole folder restructure and dedup, not
  just the original versioning-scheme change).
