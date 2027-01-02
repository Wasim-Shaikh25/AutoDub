# AutoDub — Issue Tracker (`feature/clean-versioning`)

AutoDub is a Korean→English AI video dubbing pipeline (`src/autodub/` is the shipped
CLI/web-UI product; `pipeline/layer_pipeline/` holds the v3.x experimental "layer
pipeline" that the product line is gradually absorbing fixes from). **This branch has
moved and restructured that tree** — it used to live at `experiments/layer_pipeline/`
(still true on `main`); here it is `pipeline/layer_pipeline/`, several previously
byte-identical M/D files have been consolidated into `pipeline/layer_pipeline/v3.x/_shared/`,
and the M line's monolithic pipeline entry point has been split into per-phase modules.
`main`'s own `ISSUES.md` is a **different file reflecting `main`'s own, less-restructured
state** — the two will keep differing; that's expected, not a mistake.

This file is the single numbered tracking list for every issue/item raised across the
project's whole history — from Grok Bot's original 49-item handoff (`HANDOFF.md`)
through two later deep-review passes done this session. Items **1–49** preserve Grok
Bot's original handoff numbering exactly, status corrected. Items **50+** are this
session's two review passes — see "This session's two audit passes" below.

Status vocabulary (same as `main`'s file, for consistency):
- **done** — merged, verified to the extent stated.
- **merged-unverified-on-GPU** — code-complete, merged, tested on CPU / unit tests only,
  never run on a real GPU.
- **fixed, open PR** — code fix exists and is tested, but the PR has not merged yet.
- **open** — not yet fixed.
- **blocked** — open, and depends on another open item.
- **wip** — in progress.

Last updated: 2026-12-31, against `feature/clean-versioning` @ `db5e019` (merge of PR
#79, `VERSION` 1.11.4) and `main` @ `bc5470e` (merge of PR #54).

---

## Items 1–49 (Grok Bot's original handoff list, status corrected)

| # | Item | Status | Commit / PR | Notes |
|---|---|---|---|---|
| 1 | v3.2 mode test | done | — | `--baseline v3.2`. |
| 2 | Meaning-drop fix | done | — | |
| 3 | 4 threads = 1 thread | done | — | v3.5. |
| 4 | Voice lock across sections | done | — | |
| 5 | Fingerprints | done | — | WavLM speaker fingerprints. |
| 6 | Show dataset | done | — | |
| 7 | Speed research | done | — | Research doc moved to `ISSUES/ISSUE-7/SPEED_RESEARCH.md` during Phase E (`pipeline/layer_pipeline/` deletion); see that folder's `README.md` for what was/wasn't acted on. |
| 8 | Timing rule + red mark | done | — | v3.5.1. |
| 9 | Late-line retry fix | done | — | Superseded by item 48's real fix. |
| 10 | Emotion checker fix | done | — | Superseded/extended by item 43. |
| 11 | Child voices blocked | done | — | v3.4 onward. |
| 12 | Fewer extra characters on clip3 | done | — | v3.5.1. |
| 13 | Emotion detector research | done | — | Research doc moved to `ISSUES/ISSUE-13/EMOTION_RESEARCH.md` during Phase E (`pipeline/layer_pipeline/` deletion); see that folder's `README.md`. |
| 14 | Multi-instance on one GPU | done | — | K=4 startup trace remains item 34. Design doc moved to `ISSUES/ISSUE-14/MULTI_INSTANCE_DESIGN.md` during Phase E (`pipeline/layer_pipeline/` deletion). |
| 15 | Git tags v3.0–v3.5.2 | done | — | |
| 16 | Scorecard early-end pass | done | — | |
| 17 | Internal silences removed | done | — | v3.5.2. |
| 18 | No early starts | done | — | v3.5.2. |
| 19 | Female speaker wrongly given child-ish pitch line | done | — | v3.5.2. |
| 20 | 2m09s cut-off line fixed | done | — | v3.5.2. |
| 21 | Model selection flags | done | — | v3.5.2. |
| 22 | Model comparison | done | — | v3.5.2 detector benchmark. |
| 23 | Preflight rule | done | — | `pipeline/layer_pipeline/v3.x/v3.5.3/preflight_check.py`. |
| 24 | Per-character tracks | **done** (M line — `pipeline/layer_pipeline/v3.x/v3.5.3/char_stems.py`, shared) | PR #72 (port, v1.10.0); split further in PR #79 (v1.11.4, phase6) | Ported from `main`'s PR #56 logic, re-targeted onto this branch's renamed files. Runs strictly after voice-lock, on a `.copy()` of vocals, RNG-safe. As of PR #79, also **char-stems-aware fingerprinting fixed** (item 84, below) — the gap that existed on `main` is closed here. Still M-line only; `D`'s own, separately-built char-stems integration is untouched and was found (PR #79's `MD_DIVERGENCE.md` re-check) to already do more (build→analyze→resolve→stack), just via a different mechanism. |
| 25 | Machine-like sound (ROBOTIC) | **merged-unverified-on-GPU** | PR #72 (port, v1.10.0) | Ported from `main`'s PR #54; this is the one of the five ports that touches both `v3.5.3/` and `v3.5.3-dev/code/` (clone-reference SNR check is dev-line-specific). No GPU re-score yet. |
| 26 | Flat emotion | **done** | PR #73 (v1.11.0), Finding A | `predict_sensevoice`/`predict_emotion2vec` are now actually called and feed `fuse_emotion()`'s `_votes` dict — closes the root cause identified by item 70. Not GPU-verified for an actual audio-quality improvement, but the dead-code gap is closed. |
| 27 | Loudness per own track | done | — | |
| 28 | Gender/pitch from own track | blocked | — | Dev-only; depends on item 24 (done on `M`, not on `D`). |
| 29 | Voices within 4 semitones | done on CPU + GPU artifact ready — `dense.dubbed.mkv` (10-min K2 window, 22 speakers) awaiting owner listen | — | `.qa-temp/gpu_session1/` |
| 30 | Name map + fact gate (Um/Ume Hye-rin) | **improved, merged-unverified-on-GPU** | PR #72 (ported base fix); PR #73 (v1.11.0, Finding B improves it further) | Finding B fixes the item 62/74/75 substring false-positive and makes `apply_name_respelling` word-boundary-safe + longest-key-first. The separate, better, still-unused `apply_name_map_v353`-equivalent function remains dead code (item 71, still open). |
| 31 | Overlapping speakers split | **done** (M line — `pipeline/layer_pipeline/v3.x/v3.6/overlap_speaker_split.py`) | PR #72 (port, v1.10.0) | Ported from `main`'s PR #52, including its already-merged 3+-speaker guard, explicit-skip test fix, and mutual-exclusion embedding fix (items 94/95/96, already fixed on `main` before this port happened). As of PR #79's re-check (`MD_DIVERGENCE.md`): `D`'s lack of this exact mechanism is **not actually a gap** — `D` already solves the same underlying problem with its own `fx353.plan_clean_windows`/`separate_two_speakers` path. Left open as a design decision, not a missed port. |
| 32 | Scorecard gender uses the model | done on CPU + GPU artifact ready — same `dense.dubbed.mkv` + `qa_report.json` awaiting owner listen | — | `.qa-temp/gpu_session1/speedtest2/` |
| 33 | Rerender 4 clips (party, dash, 2m09s, clip3) | next GPU | — | |
| 34 | K=4 startup trace | next GPU | — | |
| 35 | One-change ladder | next GPU | — | |
| 36 | Batched TTS | wip | — | Multi-instance coordinator ported to `src/autodub/multi_instance.py` + `autodub multi-dub` CLI (20-test offline self-test green); needs a real GPU run — MPS check, ready-probe calibration, K=1 vs K=3 wall time. Staged copy kept at `ISSUES/ISSUE-36/multi_instance_runner.py`. |
| 37 | Full episode vs 30 minutes | next GPU | — | |
| 38 | Port proven code into `main`/this branch | **done** for items 24/25/31/41/42/49 | PR #72 | This branch has now absorbed all 5 of the fix-PRs that landed on `main`, plus 4 previously-dead-code wirings (PR #73), the critical timing fix (PR #74), 18 more small fixes (PR #75), the folder move (PR #76), M/D dedup (PR #78), and the monolith split (PR #79) — substantially further than `main`. |
| 39 | Full K2 Episode 1 run | later | — | |
| 40 | Non-verbal keep original | **partially extended** | PR #72 (base); PR #73 (v1.11.0), Finding D | `nonverbal_gate.classify()`/`split_mixed()` now run on real per-line pipeline data (previously only reachable from `preflight_check.py`'s import-sanity check and their own test). **Still not implemented**: re-splicing the final audio mix to dub only the word span and keep the vocalisation span original — the per-line TTS placement system places one clip per whole dialogue line; carving that into sub-spans is a design change explicitly left out of scope, not a bug. |
| 41 | Voice order | **done** (M line — `pipeline/layer_pipeline/v3.x/v3.5.3/voice_reference_resolver.py` + `_shared/voice_fingerprint_gate.py`) | PR #72 (port, v1.10.0) | Ported from `main`'s PR #59, including its already-merged critical fix (item 90, keep-original enforcement — fixed on `main` before this port happened). |
| 42 | Fingerprint gate with retries | **done** (M line) | PR #72 (port, v1.10.0) | Ported from `main`'s PR #59, including its already-merged high-severity fix (item 91, ledger trace on no-fingerprint — fixed on `main` before this port happened), and the consolidated timing-window check (item 82). |
| 43 | Negative/death text never happy | **merged, real-GPU-A/B-verified**, further hardened | PR #68/#72 (sync from `main`); PR #75 (v1.11.1, item 65/76 fix) | Carries `main`'s real A/B GPU verification. **Additionally fixed here** (not on `main`): the dims-vs-category polarity override is now confidence-gated (`DIMS_OVERRIDE_MIN_VAL_Z = 0.55`, items 65/76). |
| 44 | Junk background lines dropped and logged | done | — | |
| 45 | Expressive emotion research | **wip** — §7 CPU POCs + GPU session-1: `emo_text` conditioning PROVEN live (`{'angry': 0.95}` vectors, flat/angry/sad wavs on pod); kill-test audio produced, blind scoring pending | — | Research doc + POCs in `ISSUES/ISSUE-45/`. GPU evidence: `.qa-temp/gpu_session1/kt_{flat,angry,sad}.wav` (2026-12-31 pod `ju90ygaoxl5lwu`). |
| 46 | Full CPU scorecard | done | — | |
| 47 | Feature-by-feature versioned merges | done | — | |
| 48 | Dash late lines root cause (`+450ms` vs `+150ms`) | **done** | PR #68/#72 (synced from `main`) | |
| 49 | IndexTTS-2.5 backend (v3.6) | **done** (M line — `pipeline/layer_pipeline/v3.x/v3.6/tts_backends.py`); **GPU-verified 2026-12-31**: real inference produced speech on pod via isolated venv (transformers 4.52.1 + `--no-deps`); `emo_text`/`use_emo_text` channel confirmed | PR #72 (port, v1.10.0) | Upstream pins `transformers==4.52.1` (needs `OffloadedCache`, removed in image's 5.2) — in-proc wiring needs venv/subprocess isolation or an image variant. Recipe + evidence in `ISSUES/GPU_BATCH_RUN.md` §6a and `.qa-temp/gpu_session1/`. In-proc port still pending. |

---

## Items 50+ — this session's deep-review findings

### This session's two audit passes

**Pass 1 — the original deep-review ("last night's audit")**, items 50–97, source:
`REVIEW_core_pipeline_logic.md`/`REVIEW_architecture.md`/`REVIEW_open_fix_prs.md` (now
only preserved as local working files, not yet committed to either branch — findings
captured here). Run against an older `main` state, before any of the 5 fix-PRs or this
branch's restructure existed.

**Pass 2 — the later regression/quality re-audit**, run after `main`'s 5 fix-PRs merged
and after this branch ported + extended + restructured on top of them. Confirmed:
- Items 90, 91, 94, 95, 96, 82 arrived on this branch **already fixed**, inherited via the
  port (PR #72) from `main`'s already-merged, already-fixed PR #52/#59 content — not
  re-fixed independently here.
- Items 83, 84 (SepFormer double-separation; fingerprint-vs-char-stems ordering), live on
  `main` once items 24/31/41-42 merged there, are **fixed here**, specifically by PR #79
  (which split the monolith and used the opportunity to add a shared-separation cache and
  reorder the fingerprint step).
- Item 98 (porting items 31/41-42/49 into the `D` line) was **re-examined, not just
  re-asserted**, during PR #79: items 31 and 41/42 turned out to **not be missing
  functionality** in `D` at all — `D` solves the same two problems with its own,
  already-working, differently-built mechanisms that predate or parallel M's. Item 49 is
  the one of the three that's a genuine, still-open gap. Full writeup:
  `pipeline/layer_pipeline/v3.x/MD_DIVERGENCE.md`.

### From `REVIEW_core_pipeline_logic.md` (Pass 1, items 50–80)

| # | Finding | Status on `feature/clean-versioning` | Notes |
|---|---|---|---|
| 50 | H1 — late-line bug | **done** | Same fix as item 48. |
| 51 | H2 — hybrid promotion ignored `gate_timing` | **done** | Same fix as item 48/50. |
| 52 | H3 — mutable module-global nonverbal-guard state | **done** | PR #75 (v1.11.1) — scoped per-call via an explicit `nonverbal_guard` parameter. |
| 53 | H4 — nonverbal gate can drop real dialogue on ASR failure | **done** | PR #75 — now also requires the "strong" signal. |
| 54 | H5 — fact gate only checks 1 of 4 `_FACT_GROUPS` | **done** | PR #75 — `daughter`/`suicide` groups wired into the actual check. |
| 55 | H6 — `load_separator_cpu` permanently disables separation on one failure | **done** | PR #75 — retries once, loud `[WARNING]` log. |
| 56 | M1 — two independent, non-unified nonverbal classifiers | open — **deliberately left**, investigated | PR #75 investigated and concluded this is a genuine behavioral-risk ambiguity (different input shapes, existing regression tests depend on each classifier's current behavior); left open rather than forcing an unsafe merge. |
| 57 | M2 — unguarded module-global lazy-singleton caches, no lock | **done** | PR #75 — `threading.Lock` added around LUFS-meter and separator-model caches. |
| 58 | M3 — duplicate "minimum clean duration" constants | **done** | PR #75 — unified to `0.35`. |
| 59 | M4 — `avg_logprob <= -8.9` treated as exact sentinel | **done** | PR #75 — explicit `no_asr_segments` flag. |
| 60 | M5 — "strong" nonverbal flag over-fires on weak tokens | **done** | PR #75 — tightened so two different weak tokens no longer trivially qualify. |
| 61 | N1 — `is_overlapping` tagging broader than "dash" cues | **closed as not-a-bug**, investigated | PR #75 investigated and concluded it should stay as-is — narrowing it would silently stop detecting undash-tagged simultaneous speech. Reasoning documented in `VERSIONS.md`. |
| 62 | N2 — `check_proper_nouns_heard` substring false-positive | **done** | PR #73, Finding B. Duplicate: item 75. |
| 63 | N3 — natural-pause branch reports wrong `placed_end` | **done** | PR #75 — now reports real truncation amount. |
| 64 | N4 — hardcoded single-episode fixes in shared modules | **partially fixed** | PR #75 adds a content-fingerprint check to `RECHECK_OVERRIDES` (no longer keyed by bare dialogue-id alone); `KNOWN_NAME_RESPELL`/`_FACT_GROUPS` intentionally left in place, with a risk comment, as genuinely still-hardcoded. |
| 65 | N5 — dims-vs-category polarity override not confidence-gated | **done** | PR #75 — `DIMS_OVERRIDE_MIN_VAL_Z = 0.55`. Duplicate: item 76. |
| 66 | N6 — dead orphaned `main()` in `layer_dub_base.py` | **done** | PR #75 — deleted. |
| 67 | N7 — broad `except Exception` in model loaders, no ledger record | **done** | PR #75 — writes `model_loader_fallbacks` ledger entry. |
| 68 | N8 — 3 scorer/harness scripts not covered by either review pass | open (review gap) | Unreviewed on this branch too. |
| 69 | A-CRIT — `hard_max_end` uses `max()` instead of `min()` under `--timing-rule v3.2` | **done** | PR #74 — fixed in all 4 places the expression occurs (`late_line_fix.compute_hard_max_end()`, its template, and both the M and D entry points). New regression test pins the corrected value. |
| 70 | A-HIGH-1 — SenseVoice/emotion2vec never invoked | **done** | PR #73, Finding A — closes item 26. |
| 71 | A-HIGH-2 — better name-map fix is dead code | open | The practical substring-false-positive symptom (items 62/74/75) is fixed via a different path (making `apply_name_respelling` itself safe); the separate, better, unused function is still never called. |
| 72 | A-HIGH-3 — `drop_bg_same_character` is dead code | **done** | PR #73, Finding C — now called right after speaker clustering. |
| 73 | A-HIGH-4 — `nonverbal_gate.py` unreachable from the real pipeline | **partially fixed** | PR #73, Finding D — now wired on real per-line data. Sub-span audio splicing still not implemented (documented, intentional scope cut, same gap as item 40). |
| 74 | A-MED-1 — `apply_name_respelling` unanchored substring replace | **done** | PR #73, Finding B — word-boundary-safe, longest-key-first. |
| 75 | A-MED-2 — docstring/code mismatch, duplicate of item 62 | **done** | Same fix as item 62. |
| 76 | A-MED-3 — pre-stacking fix-pass accepts late candidates under v3.2 rule | **done** | Same fix as item 65. |
| 77 | A-MED-4 — `pre_stack_verified` goes stale, not logged as conflict | **done** | PR #75 — now re-verified post-correction with a logged ledger conflict on mismatch. |
| 78 | A-MED-5 — `gender_from_signals` disagrees with inline ladder, unused | **done** | PR #75 — reconciled into a single called function. |
| 79 | A-LOW-1 — unsorted `--dialogues` JSON can corrupt timing | **done** | PR #75 — sorted on load, warns if it wasn't already. |
| 80 | A-LOW-2 — `detect_repetition` only checks fixed-stride n-grams | **done** | PR #75 — checks every starting offset. |

### From `REVIEW_architecture.md` (Pass 1, items 81–89)

| # | Finding | Status on `feature/clean-versioning` | Notes |
|---|---|---|---|
| 81 | Arch-1 — item-48 bug live in both lines pre-merge | **done** (superseded by item 48/50) | |
| 82 | Arch-2 — two competing timing checks would coexist | **done** | Inherited already-fixed from `main`'s merged PR #59 via the PR #72 port. |
| 83 | Arch-3 — items 24/31 run independent SepFormer separations | **done** | PR #79 (v1.11.4) — shared SepFormer instance + containment-based region cache, used by both `overlap_speaker_split.split_all_overlap_groups` (phase 4) and `char_stems.build_character_stems` (phase 6). |
| 84 | Arch-4 — items 41/42 fingerprint from raw vocals, not item 24's stems | **done** | PR #79 — char-stems build now runs before the fingerprint step; a confident (`>=0.45` cosine) match against a built stem's fingerprint recomputes from that stem's own audio. |
| 85 | Arch-5 — `run_pipeline()` 1400+ line monolith, no extension points | **done** | PR #79 — `pipeline/layer_pipeline/v3.x/v3.5.3/layer_dub_pipeline.py` is now a 258-line orchestrator + a `phases/` subpackage (`phase1_demucs.py` … `phase12_ledger_save.py`); `phase9_synthesis.py` (902 lines) deliberately kept bundled — see PR #79's own notes on why splitting it further would add mis-wiring risk for no clean boundary. M line only; `D`'s entry point is untouched. |
| 86 | Arch-6 — item 43 M/D drift already resolved | **done** | |
| 87 | Arch-7 — scratch scripts littering `v3.5.3-dev/` top level | open | Not addressed by PR #76 (which was a pure mechanical folder move) or any later PR. |
| 88 | Arch-dup-1 — `layer_dub_base.py` byte-identical, hand-maintained twice | **done** | PR #78 (v1.11.3) — consolidated into `pipeline/layer_pipeline/v3.x/_shared/`. (Despite the name, `layer_dub_base.py` itself turned out to be one of the genuinely-diverged files per PR #78's audit — see item 89's note — but the *class* of bug this item flagged is fixed for the 7 modules that really were identical.) |
| 89 | Arch-dup-2/3 — several more byte-identical M/D modules; two harness scripts diverged | **done** for the byte-identical set; open for the 2 diverged harness scripts | PR #78 moved `baseline_compat.py`, `char_stems.py`, `compare_timing_report.py`, `emotion_speaker_detectors.py`, `pipeline_ledger.py`, `voice_fingerprint_gate.py`, `voice_reference_fallback.py` to `_shared/` after verifying byte-identity. `preflight_check.py`/`test_nonverbal_classifier.py` kept deliberately duplicated (self-locating path logic / per-line test coverage) with the reason documented in `_shared/README.md`. `run_all_gpu_stages.py`/`run_multi_character_test.py` (168/437 lines diverged) remain unreviewed, lower priority. |

### From `REVIEW_open_fix_prs.md` (Pass 1, items 90–97)

| # | Finding | Status on `feature/clean-versioning` | Notes |
|---|---|---|---|
| 90 | PR #59 — CRITICAL: "keep original" decision never enforced | **done** | Inherited already-fixed from `main` via the PR #72 port — not re-fixed independently here. |
| 91 | PR #59 — HIGH: identity gate silent no-op | **done** | Same — inherited already-fixed via PR #72. |
| 92 | PR #56 — overclaimed "guarantees by construction" | **done** | Inherited already-fixed via PR #72. |
| 93 | PR #56 — unguarded second `import` could crash post-write | **done** | Inherited already-fixed via PR #72. |
| 94 | PR #52 — 3+-speaker cues silently mis-split | **done** | Inherited already-fixed via PR #72. |
| 95 | PR #52 — test silently no-ops without `speechbrain` | **done** | Inherited already-fixed via PR #72; independently re-verified on this branch (PR #75 notes: "already fixed on this branch, ported together with item 31 — verified by running the test file with speechbrain absent, 3 skips, visibly"). |
| 96 | PR #52 — embedding-refinement branch could double-assign | **done** | Inherited already-fixed via PR #72. |
| 97 | PR #54 — tests import safety-cap literals from the module under test | **done** | PR #75 (v1.11.1) — `test_v353_robotic_fix.py` now pins the expected literal values instead of importing them. |

---

## Housekeeping items

| # | Item | Status | Commit / PR | Notes |
|---|---|---|---|---|
| 98 | Which of items 24/25/31/41-42/49 are ported into the `D` (`v3.5.3-dev/code/`) line? | **re-examined, not closed** | PR #79's `pipeline/layer_pipeline/v3.x/MD_DIVERGENCE.md` | Direct structural diff + grep against both entry points, not guessed: **items 31 and 41/42 are not actually missing functionality in `D`** — `D` already solves the same problems with its own working mechanisms (`fx353.plan_clean_windows`/`separate_two_speakers`; `vfp353.tts_identity_gate(..., max_retries=2)` on real separated stems) that predate or parallel `M`'s. Wiring `M`'s versions into `D` on top would create two competing mechanisms with no reconciliation rule, not close a gap — left open by design. **Item 49 (IndexTTS-2.5 backend) is a genuine, still-open gap** — `D`'s `eval_candidate_v35` has no backend-selection abstraction at all; not ported because `D` has zero entry-point wiring regression tests (unlike `M`'s `test_*_wiring_v36.py` suite), so a safe port needs that test added first. Item 25 is the only one of the five that was already ported to both lines (inherited from `main`'s PR #54, which touched both). Item 24 is `M`-only, but `D` has its own, more complete char-stems integration that predates this item entirely. |
| 99 | Fix PRs' working components need porting into `feature/clean-versioning` | **done** | PR #72 | All 5 (items 24/25/31/41/42/49) ported, re-targeted onto this branch's renamed file layout. |
| 100 | Merging the open PRs one by one, "when you say go" | wip | — | Merged on this branch since the previous draft: #68, #69, #70, #72, #73, #74, #75, #76, #78, #79. **Still open, pending the user's go-ahead**: PR #51 (`feature/clean-versioning` → `main`) — now a much larger merge than originally scoped, since this branch has restructured its folder layout, deduplicated M/D modules, and split the monolith since PR #51 was opened. PR #77 (affect-curve research doc) is also open against this branch, docs-only, no code. |
| 101 | `validate-version.yml` base-ref scoping bug | **done** | PR #70, merged | Unchanged from the previous draft. |
| 102 | `audio/char_stems.py`/`audio/overlap_audio.py` ported into `src/autodub` but never wired into `stages/`/`pipeline.py` | **open, deliberately not force-wired** | Phase D (`VERSIONS.md` 1.15.0) found it; Phase E (`VERSIONS.md` 1.16.0, `pipeline/layer_pipeline/` deletion) re-confirmed it and gave it this tracking number + `ISSUES/ISSUE-102/` | Real, tested code (not research-only); orphaned by deliberate choice, pending a real GPU A/B verification pass before wiring a GPU-heavy, unverified stem-separation call path into the main per-line flow. See `ISSUES/ISSUE-102/README.md` for the full writeup and what a future wiring pass needs to do. |
| 103 | Decommission `pipeline/layer_pipeline/` (Phase E of `pipeline/layer_pipeline/UNIFICATION_PLAN.md`) | **done** | This branch (`unify/phase-e-cleanup`) |
| 104 | LLM-based replacements for removed language heuristics | **wip** — drafts built, stub-tested | `ISSUES/ISSUE-104/` | The language-agnostic cleanup deleted every static language approximation (script regexes, stop-word detection, emotion cue lists, kinship terms, meta-chatter patterns, English fitting tables, hallucination phrase lists, interjection lists). Consumers now abstain honestly; each gets an LLM-based dynamic replacement via `llm_adapter` — see `ISSUES/ISSUE-104/README.md` for the per-feature table. Six draft modules now live in the folder (`transcript_corrector.py`, `line_lang_router.py`, `llm_verify_checks.py`, `llm_text_fit.py`, `emotion_tagger.py`, `speaker_gender_voter.py`) plus `tests_104.py` (18 stub tests, all passing — `PYTHONPATH=src python ISSUES/ISSUE-104/tests_104.py`). Not yet wired into `src/` — porting is gated on a real-adapter/GPU validation run per the ISSUES/ workflow. | All 447 files deleted after verifying every capability area `UNIFICATION_PLAN.md` section 1 flagged as "genuinely layer_pipeline's advantage" has a real, wired home in `src/autodub` (items 102's char_stems/overlap_audio gap is the one exception, tracked above — already ported, just not wired, not lost). Research-only material moved to `ISSUES/ISSUE-7/`, `ISSUES/ISSUE-13/`, `ISSUES/ISSUE-14/`, `ISSUES/ISSUE-45/`, `ISSUES/ISSUE-102/` first. See `VERSIONS.md`'s 1.16.0 entry for the full 5-phase summary. |
| 106 | Dubbed-video defects (owner watch notes, 2026-12-31/2027-01-01) | **partially fixed** — per-cue stacking, mux lock, bleed floor, and per-take gender gate wired; GPU listen still open | `ISSUES/ISSUE-106/` | Owner's listen notes on `dense.dubbed.mkv`: echo/double dialogue (line plays twice), Korean/original audio leaking through, timestamp layer-check suspicion (target-vs-original frame matching), gender recognition wrong on some lines, grinding bg artifact ("gggrgrgrrg"), character pitch off. Emotion wavs (kt_*) confirmed good. Audit: compare main's mechanisms vs current `src/autodub` handling per defect. |
| 107 | Remaining gaps after the per-cue stacking pass | **partially fixed** — stretch and pitch defaults are 0, gender conflicts stay flagged, and each cue keeps its own timestamp; GPU listen still open | `ISSUES/ISSUE-107/` | One issue for the gaps left after the end-to-end check. Working-session record in `SESSION.md`. Handoff in `FOLLOW.md`. Reference scoreboard in `SCOREBOARD.txt`. |
| 108 | `intensity_corr` regression — dubbed arousal range compressed (0.70 → 0.48 → 0.25 across three GPU runs) | **open** — suspect floors identified | `ISSUES/ISSUE-108/` | `blend_emotion_intensity` floors at 0.55 when `audio_v >= 0.62`; `tts/hybrid.py` floors exaggeration at 0.65 — as the mix runs hotter each run more lines cross the shout floor and the rendered range compresses. Needs range-scaled floors or a low-intensity bypass + scoreboard verification. |
| 109 | Fingerprint-driven line identity + original-vs-dub frame matching (owner proposal) | **poc done — method validated on gpu_session4 K2 slice; awaits owner review before any `src/` port** | `ISSUES/ISSUE-109/` | Owner's design: capture a forensic fingerprint per original line at extraction (pitch curve, intensity, voice type) → drive the render from it + emotion layered on top → cross-check original voice activity vs placed dub (before-frame/after-frame, "mouth still talking" residual, gap ambience). `fingerprint_poc.py` ran end-to-end on the 50-line K2 slice: 18/50 lines end >150 ms early (worst −1.55 s), 20/50 pitch-ratio out of band, 6 hard gender flips, tiny cues rendered 2–11× long; restore-identity demo corrected ratios 0.29→0.98 and 0.53→0.99. Full results: `ISSUES/ISSUE-109/poc_report.md`. |
| 105 | Feature-parity rebuilds: capabilities lost with the layer_pipeline tree | **open** | `ISSUES/ISSUE-105/` | `FEATURES.md` confirmed the tree deletion removed capabilities, not just heuristic code: item-43 death-override (only GPU-A/B-verified fix), fact gate, name respell, frozen decision ledger, scorecard+UTMOS, `drop_bg_same_character`, nonverbal gate, voice-order 3-branch. Owner directive: features return via models, not old code. Coverage map + one true gap (decision ledger) in `ISSUES/ISSUE-105/README.md`. |

---

## Emotion research (not implemented, reference only)

A later, separate research pass looked at a bigger idea than item 45's "expressive
emotion" work: transferring a **continuous arousal/valence curve** from the source
Korean audio onto the English dub (not just one categorical label per line), reusing
the same duration-preserving time-warp machinery already built for RMS
energy-envelope transfer, fed into the TTS decoder as a second FiLM-style conditioning
channel — IndexTTS-2.5 (item 49, already scaffolded on this branch) is the natural
backend candidate since it already accepts dual-prompt conditioning.

**Status: research complete; §7 POC pass in progress in `ISSUES/ISSUE-45/`.** Full
write-up — problem statement, the surviving candidate mechanism, a rejected
alternative, the real Korean/English word-order gap it has to deal with, a feasibility
breakdown of word-level extraction (assemble-able from existing WhisperX + WavLM-dim)
vs. cross-lingual alignment (solved, FastAlign/awesome-align) vs. curve reconstruction
(real remaining engineering work), a proposed kill test, and a suggested
implementation order — is in `ISSUES/ISSUE-45/EMOTION_AFFECT_CURVE_RESEARCH.md`
(moved there during Phase E's `pipeline/layer_pipeline/` deletion; it previously sat
on PR #77, `docs/affect-curve-transfer-research`, open, not merged).

The §7 implementation order is now being executed in the same folder, per the ISSUES/
staging rules (nothing ports to `src/` until GPU-validated):
`word_emotion_extract.py` (§4a — per-word arousal/valence/dominance, **verified on real
ko + en audio**), `word_align_poc.py` (§4b — SimAlign on LaBSE, **~0.96 recall incl.
SOV→SVO reorders**, plus a byte-identical dependency-free port), `curve_reconstruct.py`
(§4c — PCHIP/GP smoothing over out-of-order anchors, **self-test passes; GP handles
noisy anchors better than PCHIP**), `indextts_conditioning.md` (§7.4 design note —
frame-level FiLM needs an upstream IndexTTS-2.5 patch; per-phrase sweep needs none),
and `kill_test.py` (§6 harness — runnable plan/sheet/autoscore now, synthesis
GPU-gated). Current per-piece status: `ISSUES/ISSUE-45/README.md`.

---

## What's left, by category (as of this update)

**(a) Still-open bugs/findings with no PR on this branch:**
- Item 56 (M1, two nonverbal classifiers) — deliberately left; genuine design ambiguity.
- Item 61 (N1, broad `is_overlapping` tagging) — investigated and closed as correct
  behavior, not a bug; no code change needed or planned.
- Item 64 (N4, hardcoded single-episode fixes) — partially fixed; `KNOWN_NAME_RESPELL`/
  `_FACT_GROUPS` remain genuinely hardcoded, flagged as a real risk to the
  language-agnostic goal, not yet scheduled.
- Item 68 (review-coverage gap, 3 harness scripts) — unreviewed.
- Item 71 (dead, better name-map function never called) — the practical symptom is
  fixed via a different path; the architectural untidiness remains.
- Item 73 / item 40 (nonverbal sub-span audio splicing) — a real design change, bigger
  than a wiring fix, intentionally out of scope so far.
- Item 87 (scratch-script clutter in `v3.5.3-dev/`) — not addressed by any merged PR.
- Item 89's 2 diverged harness scripts (`run_all_gpu_stages.py`/
  `run_multi_character_test.py`) — unreviewed, lower priority.
- Item 98's IndexTTS-2.5-backend gap in the `D` line — the one of the three items-98
  sub-findings that's a confirmed, genuine port gap, gated on adding `D` a wiring-test
  safety net first.

**(b) Structural/cleanup work still pending:**
- Nothing major remains from this session's restructure scope — the folder move
  (#76), M/D dedup (#78), and monolith split (#85, #79) are all done. What's left is
  the smaller items above (56, 61-as-non-issue, 64, 68, 71, 73, 87, 89's 2 scripts) and
  the `D`-line port gaps under item 98.

**(c) Gated on a future GPU run, or on Grok's equivalence test for PR #51:**
- Items 25, 30, 31, 41, 42, 49 — merged-unverified-on-GPU; none has had a real
  GPU/CPU-scorecard rescore since merging on either branch.

- The affect-curve work (item 45, `ISSUES/ISSUE-45/`) — §7 POC pass in progress: the
  three word-level sub-problems (extract/align/reconstruct) are proven runnable on real
  audio on CPU; what's GPU-gated is the actual falsification — IndexTTS-2.5 synthesis
  for kill-test conditions A/B/C, plus the upstream FiLM patch condition B needs.
- PR #51 (`feature/clean-versioning` → `main`) — gated on the user's explicit go-ahead;
  now a much larger merge than when it was first opened, given everything this branch
  has absorbed and restructured since.
