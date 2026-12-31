# Line-by-Line Deterministic Code Audit — `src/autodub/`

**Status: TEMPLATE — not yet filled in.** This file is a checklist + findings register for a
full, deterministic, file-by-file audit of the shipped product (`src/autodub/`, 118 files,
~27,437 lines as of `feature/clean-versioning` @ `07210f9`). It exists because a first-pass
architectural audit (see `AGENTS.md` and session history) sampled rather than read every file in
full, and the repo owner wants a second, exhaustive pass before any refactor is planned: **audit
only in this pass — do not fix anything, do not refactor, do not open a PR.** Findings go in this
file; a human decides what to act on afterward.

**Do not skip files. Do not summarize without reading the whole file.** A file under 50 lines
still gets its row filled in (even if the finding is "nothing wrong, read in full") — the goal is
a complete, trustworthy record, not a highlight reel.

## How to fill this file

For every file below:

1. **Read it in full** (not a skim, not the first/last 20 lines — every line).
2. **Check git history for business-logic drift**, not just current-state correctness. Many of
   these files went through 5 phases of fast-moving, multi-agent porting work this session
   (`unify/phase-a-*` through `unify/phase-e-*`, all merged into `feature/clean-versioning`) on
   top of an even longer prior history. For any function that looks like it was touched by that
   porting work, or that implements a rule with a specific numeric constant/threshold (a timing
   window, a confidence cutoff, a semitone count, a duration budget), run
   `git log --follow -p -- <file>` and check: did a later commit change this constant or this
   logic's shape without the commit message saying why? Does the current behavior still match
   what the function's own docstring/comment claims it does? A mismatch between "what the
   comment says" and "what the code does" is exactly the kind of business-logic regression this
   audit exists to catch — it will NOT be caught by tests that only check the current code is
   internally self-consistent.
3. **Fill in the row** in the table for that file: mark it read, write a one-line purpose summary,
   and list every finding (or explicitly write "none found" — don't leave it blank, blank is
   indistinguishable from "not yet looked at").
4. **Every finding gets**: a file:line reference, a severity (`critical` / `high` / `medium` /
   `low` / `nit`), a confidence (`confirmed` — you traced it and are sure; `suspected` — you
   noticed something off but didn't have time/certainty to fully confirm), and a category from:
   `business-logic-regression` (behavior silently changed from original intent — the single most
   important category for this audit), `bug` (wrong regardless of history), `dead-code`
   (unreachable/never called), `duplication` (same logic exists elsewhere), `hardcoded-value`
   (a magic number/string that should be config or at least a named constant), `naming`,
   `doc-mismatch` (comment/docstring no longer matches the code), `other`.
5. **Do not fix anything you find.** Write it down. If you're tempted to "just fix this one-liner
   while I'm here," don't — a mixed audit-and-fix pass makes this file untrustworthy as a record
   of what was true before any edits.
6. **Cross-file findings** (duplication between two files, a value that's hardcoded in one place
   but a config field in another, a module nobody calls) go in the "Cross-File Findings" section
   at the bottom, not repeated in every affected file's row — reference both files there.

Known context already established (don't re-litigate, but do verify it's still true as you pass
through these specific files):
- `src/autodub/emotion_fusion.py` — confirmed orphan, zero production call sites, only used by
  its own test. (Earlier audit finding — re-confirm while you're reading it anyway.)
- `src/autodub/audio/overlap_audio.py` + `src/autodub/audio/char_stems.py` — confirmed orphan,
  deliberately left unwired pending real GPU verification (tracked as ISSUES.md item 102).
- `src/autodub/discovery/nonverbal.py` — wired in (called from `background_speech.py` /
  `stages/translate.py`) but currently inert: `classify()` never actually returns
  `checked=True`/flags anything as nonverbal yet. Confirm this is still accurately described by
  the module's own docstring as you read it.
- A branch `lang/generalize-source-target` is **in progress** (not yet merged) reworking
  hardcoded Korean/English assumptions in several files (`translate/base.py`, `translate/verify.py`,
  `audio/speaker_age.py`, and others) into a language-agnostic design with a new shared LLM
  adaptor. If a file you're auditing shows obvious hardcoded "korean"/"english" naming, note it,
  but don't treat it as a NEW finding if it's already in that branch's known scope — check
  `git log origin/lang/generalize-source-target` briefly if unsure whether something is already
  being handled.
- `ISSUES.md` at the repo root is **not about `src/autodub`** — it's a history file for the now-
  deleted `pipeline/layer_pipeline/` experimental tree (confirmed by a prior audit). Don't use it
  as a source of truth about current `src/autodub` behavior; if you want historical context for
  why a piece of `src/autodub` code looks the way it does, `git log`/`git blame` on the actual
  file is more reliable than this file.

---

## Package: root-level modules

| File | Lines | Read? | Purpose (1 line) | Findings (or "none found") |
|---|---|---|---|---|
| `src/autodub/__init__.py` | 3 | [ ] | | |
| `src/autodub/__main__.py` | 4 | [ ] | | |
| `src/autodub/batch.py` | 112 | [ ] | | |
| `src/autodub/checkpoint.py` | 74 | [ ] | | |
| `src/autodub/chunks.py` | 995 | [ ] | | |
| `src/autodub/cli.py` | 383 | [ ] | | |
| `src/autodub/config.py` | 335 | [ ] | | |
| `src/autodub/cost.py` | 68 | [ ] | | |
| `src/autodub/dense.py` | 184 | [ ] | | |
| `src/autodub/device.py` | 47 | [ ] | | |
| `src/autodub/emotion.py` | 333 | [ ] | | |
| `src/autodub/emotion_fusion.py` | 278 | [ ] | | |
| `src/autodub/gpu.py` | 481 | [ ] | | |
| `src/autodub/languages.py` | 57 | [ ] | | |
| `src/autodub/models.py` | 169 | [ ] | | |
| `src/autodub/pipeline.py` | 381 | [ ] | | |
| `src/autodub/proc.py` | 43 | [ ] | | |
| `src/autodub/retry.py` | 93 | [ ] | | |
| `src/autodub/vram.py` | 95 | [ ] | | |

## Package: `asr/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `asr/__init__.py` | 17 | [ ] | | |
| `asr/cuda_runtime.py` | 170 | [ ] | | |
| `asr/hallucination.py` | 208 | [ ] | | |

## Package: `audio/` (largest package — take it in two or three sittings if needed, don't rush)

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `audio/__init__.py` | 18 | [ ] | | |
| `audio/align.py` | 253 | [ ] | | |
| `audio/bleed.py` | 188 | [ ] | | |
| `audio/buses.py` | 187 | [ ] | | |
| `audio/char_stems.py` | 750 | [ ] | | |
| `audio/cinema.py` | 158 | [ ] | | |
| `audio/diarize.py` | 1416 | [ ] | | |
| `audio/dynamics.py` | 164 | [ ] | | |
| `audio/emotion_dims.py` | 132 | [ ] | | |
| `audio/envelope.py` | 96 | [ ] | | |
| `audio/face_gender.py` | 132 | [ ] | | |
| `audio/ffmpeg.py` | 636 | [ ] | | |
| `audio/flow.py` | 142 | [ ] | | |
| `audio/gating.py` | 179 | [ ] | | |
| `audio/hwcodec.py` | 73 | [ ] | | |
| `audio/intelligibility.py` | 350 | [ ] | | |
| `audio/intensity.py` | 140 | [ ] | | |
| `audio/io.py` | 66 | [ ] | | |
| `audio/loudness.py` | 75 | [ ] | | |
| `audio/mix.py` | 560 | [ ] | | |
| `audio/neural_gender.py` | 81 | [ ] | | |
| `audio/overlap_audio.py` | 322 | [ ] | | |
| `audio/pitch.py` | 177 | [ ] | | |
| `audio/prosody.py` | 370 | [ ] | | |
| `audio/qa.py` | 527 | [ ] | | |
| `audio/roomtone.py` | 163 | [ ] | | |
| `audio/speaker_age.py` | 340 | [ ] | | |
| `audio/speaker_eval.py` | 125 | [ ] | | |
| `audio/speaker_evidence.py` | 408 | [ ] | | |
| `audio/splice.py` | 106 | [ ] | | |
| `audio/stretch.py` | 74 | [ ] | | |
| `audio/trim.py` | 220 | [ ] | | |
| `audio/vad.py` | 286 | [ ] | | |
| `audio/voice_identity.py` | 263 | [ ] | | |
| `audio/voice_reference.py` | 306 | [ ] | | |

## Package: `discovery/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `discovery/__init__.py` | 6 | [ ] | | |
| `discovery/background_speech.py` | 360 | [ ] | | |
| `discovery/nonverbal.py` | 59 | [ ] | | |

## Package: `server/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `server/__init__.py` | 3 | [ ] | | |
| `server/app.py` | 417 | [ ] | | |
| `server/jobs.py` | 252 | [ ] | | |

## Package: `stages/` (the real pipeline call graph — read `pipeline.py` above first for context)

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `stages/__init__.py` | 17 | [ ] | | |
| `stages/assemble.py` | 291 | [ ] | | |
| `stages/extract.py` | 152 | [ ] | | |
| `stages/qa.py` | 820 | [ ] | | |
| `stages/speakers.py` | 232 | [ ] | | |
| `stages/synthesize.py` | 2251 | [ ] | | **Largest file in the repo. Known to have 38 bare `except Exception` blocks (counted, not individually verified) — check each one specifically: is the error logged/recorded anywhere (a ledger entry, a log line with enough detail to debug later), or does it silently swallow? This is the single highest-value file in this audit.** |
| `stages/transcribe.py` | 610 | [ ] | | |
| `stages/translate.py` | 558 | [ ] | | |

## Package: `subtitles/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `subtitles/__init__.py` | 12 | [ ] | | |
| `subtitles/align.py` | 268 | [ ] | | |
| `subtitles/crosscheck.py` | 143 | [ ] | | |
| `subtitles/discover.py` | 468 | [ ] | | |
| `subtitles/export.py` | 46 | [ ] | | |
| `subtitles/language.py` | 239 | [ ] | | |
| `subtitles/meta.py` | 25 | [ ] | | |
| `subtitles/models.py` | 77 | [ ] | | |
| `subtitles/parse.py` | 155 | [ ] | | |

## Package: `sync/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `sync/__init__.py` | 21 | [ ] | | |
| `sync/engine.py` | 482 | [ ] | | **Already investigated once this session for a specific regression concern (original Korean-timestamp/frame-matching design) — that investigation found no unintentional regression, with real commit evidence. Re-verify that finding independently rather than trusting it, since this file is high-stakes; don't just copy the earlier conclusion into this row without actually reading the file and its full `git log -p` yourself.** |
| `sync/frames.py` | 177 | [ ] | | Same note as `engine.py` — independently re-verify, don't trust the earlier finding blind. |
| `sync/length.py` | 84 | [ ] | | |
| `sync/pauses.py` | 46 | [ ] | | |
| `sync/rewrite.py` | 54 | [ ] | | |
| `sync/scenes.py` | 117 | [ ] | | |
| `sync/turns.py` | 282 | [ ] | | |
| `sync/variants.py` | 278 | [ ] | | |

## Package: `translate/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `translate/__init__.py` | 3 | [ ] | | |
| `translate/base.py` | 407 | [ ] | | May be mid-edit on `lang/generalize-source-target` — check which branch you're actually auditing and note it. |
| `translate/context.py` | 252 | [ ] | | |
| `translate/factory.py` | 118 | [ ] | | |
| `translate/fallback.py` | 150 | [ ] | | |
| `translate/llm.py` | 334 | [ ] | | |
| `translate/llm_budget.py` | 96 | [ ] | | |
| `translate/local_llm.py` | 143 | [ ] | | |
| `translate/nllb.py` | 198 | [ ] | | |
| `translate/result.py` | 24 | [ ] | | |
| `translate/stub.py` | 88 | [ ] | | |
| `translate/verify.py` | 255 | [ ] | | May be mid-edit on `lang/generalize-source-target` — check which branch you're actually auditing and note it. |
| `translate/whisper_draft.py` | 78 | [ ] | | |

## Package: `tts/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `tts/__init__.py` | 3 | [ ] | | |
| `tts/base.py` | 29 | [ ] | | |
| `tts/beats.py` | 120 | [ ] | | |
| `tts/cache.py` | 158 | [ ] | | |
| `tts/chatterbox.py` | 220 | [ ] | | |
| `tts/chatterbox_turbo.py` | 379 | [ ] | | |
| `tts/edge.py` | 57 | [ ] | | |
| `tts/factory.py` | 67 | [ ] | | |
| `tts/guard.py` | 128 | [ ] | | |
| `tts/hybrid.py` | 200 | [ ] | | |
| `tts/identity_gate.py` | 131 | [ ] | | |
| `tts/indextts2.py` | 186 | [ ] | | |
| `tts/parallel.py` | 261 | [ ] | | |
| `tts/selection.py` | 115 | [ ] | | |
| `tts/stub.py` | 45 | [ ] | | |
| `tts/timing_guard.py` | 177 | [ ] | | |

---

## Cross-File Findings

(Duplication across files, config sprawl, a value hardcoded in one place but a `Settings` field
in another, modules that call each other in a way that doesn't match any single file's own
docstring, anything that only becomes visible once you've read multiple files. List each finding
with every file:line it touches.)

-

---

## Settings / Config Field Audit (`config.py`'s `Settings` class specifically)

For every field in `Settings`, confirm: (a) it is actually read somewhere (grep for it — a field
nobody reads is dead config), (b) its default value and docstring/comment match what the code
that reads it actually does with it, (c) it isn't a near-duplicate of another field under a
different name. List every field here with a one-line verdict.

| Field | Read anywhere? | Default sane? | Notes |
|---|---|---|---|
| | | | |

---

## Summary (fill in last, after every row above is complete)

- Total files read: __ / 118
- Findings by severity: critical __, high __, medium __, low __, nit __
- Findings by category: business-logic-regression __, bug __, dead-code __, duplication __, hardcoded-value __, naming __, doc-mismatch __, other __
- The 5 highest-priority findings, ranked, with a one-line reason each:
  1.
  2.
  3.
  4.
  5.
