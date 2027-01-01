# AutoDub — Clean Version History

This file is the single source of truth for this repo's clean semantic-version scheme
(MAJOR.MINOR.PATCH, starting at `1.0.0`). It replaces, going forward, the older ad-hoc
tag scheme (`v3.0`, `v3.1`, ..., `v3.5.3.5`, `exp-v3.6-rca`, etc.) which mixed formats and
grew hard to follow across `HANDOFF.md`, `pipeline/layer_pipeline/v3.x/VERSIONS.md`
and `NOTES.md`.

**The old tags and files are not touched or deleted.** They stay as the historical record
of experimental, feature-by-feature work. This file starts a fresh, append-only ledger for
every version released from here on, each with one clear explanation.

### 1.18.5 — 2027-01-01

**What this is**: enforce the per-line end bound at render, deepen in-window ghost suppression on the `other` stem, and repair the neural gender voter's model id.

- A line never plays past its decided `placed_end`: fitted clips now carry `end` through stage 6, and the mixer bounds every clip at `min(own placed_end, next clip start)` — the "never end late or overlap" rule is now guaranteed at render, not only at scheduling. Rewrite-to-fit stays the primary mechanism; the bound is the last-resort marker equivalent.
- The demucs `other` stem (where source-voice harmonics concentrate) gets a much deeper in-window spectral gate (~-26 dB floor, looser dominance test, stronger subtraction/blend) — closest equivalent of the `no_vocals`-bed approach while keeping the 4-stem bed. `bgm` keeps the gentle music-preserving settings.
- `audit_rendered_overlaps` now flags a render running past its own `placed_end`, not only past the next cue.
- `neural_gender_model` default corrected to `alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech` — the previous id returns 401 (gated/removed), silently disabling the voter; labels are `female`/`male`, handled by the existing parser.

### 1.18.4 — 2027-01-01

**What this is**: remove script and punctuation helpers from timing, and keep the scoreboard out of the repo.

- Each dubbed cue keeps its own timestamp. Turn merge no longer reads terminal punctuation or letter case.
- Line pace uses spoken characters and the original acoustic window. Script syllable tables are gone.
- The ISSUE-107 baseline scoreboard is kept at `ISSUES/ISSUE-107/SCOREBOARD.txt` as a reference.

### 1.18.3 — 2027-01-01

**What this is**: keep the v3.2 timing rules where two answers were on the table, and write the baseline scoreboard.

- Stretch and dialogue pitch default to 0 on settings, CLI, and the web UI. Rewrite attempts default to 3.
- The foreground stem stops at the next line timestamp.
- Gender is checked again after rewrites. A remaining conflict is flagged for QA repair.
- The original-vs-dub baseline scoreboard is kept as a reference in `ISSUES/ISSUE-107/SCOREBOARD.txt`.

### 1.18.2 — 2027-01-01

**What this is**: ISSUE-107 closes the remaining gaps that code can close.

- Lines no longer start before their original onset.
- F0 matching no longer pitch-shifts a take.
- The mixer stops a foreground wav at the next line's timestamp.
- QA records a rendered wav that runs into the next line.
- An untagged subtitle track is kept as source text when source and target differ.

### 1.18.1 — 2027-01-01

**What this is**: placement and mux fixes on the per-cue stacking timeline.

- Finished same-speaker lines stay separate and are stacked at their own timestamps. Every cue keeps its own timestamp — cue merging is off entirely, so no script- or punctuation-shaped "unfinished sentence" heuristic is needed.
- Mux no longer pads an already aligned mix by `video_start`, and no longer uses `-shortest`. Output length follows the video duration.
- In-window vocal-bleed floor lowered from about -12 dB to about -18 dB, with a small window widen.
- A Stage 5 take whose measured gender conflicts with the line is rerendered. QA gender repair drops a reference that conflicts with the original line.
- A subtitle track whose container tag matches neither language is kept as source text and translated, including a mistagged embedded track. Translation uses that track language.
- A tiny cue that repeats the previous line is not dubbed again. A take far shorter than its words is retried. Placement keeps a line's own acoustic window instead of crushing it into the leftover gap. Rewrite attempts default to 3, and dialogue pitch default is 0.
- Whisper tagging is relative to the speaker's own level. `AUTODUB_LLM_MODEL` and `AUTODUB_LLM_4BIT` are read.

### 1.18.0 — 2026-12-31

**Status: current stable**

**What this is**: post-audit cleanup that takes the language-agnostic work to its
conclusion — one registry file, zero heuristics. `src/autodub/languages.py` is now
the ONLY module containing ISO codes, language names, or language-keyed data, and
it holds mechanical identifier mappings only (backend code tables, voice/label
ids, capability sets, alias normalization). Every static language approximation
was deleted rather than ported: script-range regexes, Latin stop-word detection,
KO/EN emotion cue lists, kinship terms, meta-chatter patterns, English
contraction/expansion/discourse tables, hallucination phrase lists, interjection
allowlists, literal-gloss checks, carrier-phrase retries, and the stub's KO->EN
phrase map. Consumers abstain honestly (detection returns "unknown", voters
return 0 votes, fitting helpers pass text through); the LLM-based dynamic
replacements are tracked per-feature in `ISSUES/ISSUE-104/`. Product defaults
(`--source-lang`/`--target-lang`, Settings fields, web form) resolve through
`DEFAULT_SOURCE_LANG`/`DEFAULT_TARGET_LANG` constants in the registry.

Also in this pass: per-line verification now applies to `translate_batch`
results (F-060), `.webm` outputs mux VP9+Opus instead of failing on h264+AAC
(F-029), unguarded `import librosa` in voice_identity is guarded (F-072),
whisper `auto` language normalizes before model/align calls (F-038), Edge voice
table is live again via empty `edge_voice` default (F-063), dead code removed
(`_feature_spread`, `clear_clip_cache`, `_show_cfg`, CHOICES constants,
`_token_key`/`_restore_terminal_punct`), terminal-punctuation detection covers
CJK fullwidth stops (F-077), version-baked test filenames renamed, and
`pyproject.toml` version re-synced to this ledger (F-001).

**Review follow-ups fixed in this same version** (code review of this PR, applied before
merge): `source_lang="auto"` (this pass's new default) is now resolved to the real
ASR-detected language before Stage 4 translation runs — NLLB and the other backends have
no "auto" entry, so every line was silently translating to empty text on the tool's own
default configuration; `word_tokens()` (`sync/length.py`) now merges whitespace tokens with
any spaceless-script run inside them instead of discarding one list outright, so a mixed
line like "iPhone 15 Pro 发布了" keeps its Latin content; `translate/verify.py`'s
`_is_interjection` no-adapter fallback and its guard in `verify_translation_line` were dead
code made unreachable by this same pass's `detect_text_language` abstention (and its
docstring wrongly described a `languages.INTERJECTION_WORDS` table that was never added) —
removed; `VERSION`/`pyproject.toml` are bumped to this entry (they were left at 1.17.1 when
this entry was first written, which failed the `validate` CI check).

### 1.17.0 — 2026-12-31

**What this is**: generalize the pipeline off its Korean-source/English-target assumptions
and rename accordingly (branch `lang/generalize-source-target`). The pipeline was built and
tested as Korean->English only; this pass makes the structurally language-agnostic parts
actually language-agnostic and clearly gates/documents the parts that are not, without
validating a new language pair end-to-end this round (that stays out of scope, same as
IndexTTS2.5's untested-on-real-hardware status).

**Clean breaking renames** (pre-1.0-style, no deprecated aliases — nothing external depends
on these names yet): `translate/base.py`'s `compress_english`/`expand_english` ->
`compress_target_text`/`expand_target_text` (now take `target_lang`, no-op for non-English
targets since the underlying word lists are genuinely English-specific — not a pure naming
fix, the original claim that they were language-agnostic turned out false on inspection);
`audio/prosody.py`'s `split_english_on_pauses` -> `split_target_text_on_pauses` (purely a
naming fix, logic was already language-agnostic for space-delimited scripts).

**Removed hardcoded per-language word lists, replaced with LLM-based inference** through a
new single shared adaptor, `translate/llm_adapter.py` (`LLMAdapter`/`RemoteLLMAdapter`/
`LocalLLMAdapter`/`build_llm_adapter`) that `translate/llm.py`'s `LLMTranslator` and
`translate/local_llm.py`'s `LocalLLMTranslator` now both delegate to internally instead of
each keeping a private completion call:
- `audio/speaker_age.py`: the Korean address-term/self-reference word list
  (할아버지/아저씨/학생/꼬마 -> age group) is gone, replaced by `llm_text_age_votes`, a
  per-speaker-cluster LLM call that reads the actual dialogue text in any language.
  Abstains (no vote) when no LLM adaptor is configured — a real, accepted tradeoff
  (latency/cost vs. a free deterministic match) documented in the module docstring.
- `translate/verify.py`: the English-only interjection check now prefers the same LLM
  adaptor (language-agnostic) and falls back to the old small universal token allowlist
  only when no adaptor is configured, so the default no-LLM pipeline does not regress.

**Gated, not deleted, genuinely language-specific logic**: `audio/speaker_age.py`'s module
docstring documents which voters are acoustic (language-agnostic, untouched) vs. the
now-LLM-based text voter; `translate/verify.py`'s literal-gloss check stays explicitly
gated on `target_lang.startswith("en")`, documented as not generalized this pass.

**Extended to any target language** (not just a rename): `audio/intelligibility.py`'s
faster-whisper back-check now picks the multilingual `tiny`/`base` models (with
`language=target_lang`) for any non-English target instead of only ever loading the
English-only `tiny.en`/`base.en`, threaded through `audio/qa.py::compare_vocal_layers` and
both `stages/qa.py` and `stages/synthesize.py` call sites via `settings.target_lang`.

**Known, flagged limitation left as-is**: `sync/variants.py`'s rule-based dialogue-variant
rewriting (`CONTRACTIONS`/`EXPANSIONS`/`COMPRESS_TABLE`/`STOCK_TAILS`) stays English-only;
it was never threaded with `target_lang` and doing so safely was out of scope for this pass
— documented in the module docstring rather than left silent.

### 1.16.0 — 2026-12-31

**What this is**: Phase E — the final phase — of the `pipeline/layer_pipeline` -> `src/autodub`
unification plan (`pipeline/layer_pipeline/UNIFICATION_PLAN.md`). Deletes
`pipeline/layer_pipeline/` (447 files) now that every genuinely-working mechanism it held has a
real, wired home in `src/autodub/`. MINOR, not PATCH: removes a whole superseded source tree and
closes out a 5-phase architectural effort, not a bugfix.

**The 5 phases, in one place, for whoever reads this file without the PR history:**

- **Phase A** (1.12.0) — voice identity & per-character stems: `audio/char_stems.py` (new
  per-character stem separation), `audio/voice_identity.py` (WavLM-SV fingerprint registry,
  replacing the old MFCC+F0 `VoiceBank`), `audio/voice_reference.py` (merged reference
  scoring + two ported quality fixes).
- **Phase B** (1.13.0) — TTS best-of-N selection, identity gate, late-line timing guard:
  `tts/selection.py` (4-gate best-of-N ranking), `tts/timing_guard.py` (the ported
  `150ms` late-tolerance ceiling as a reusable function), `tts/identity_gate.py` (the
  post-TTS re-embed/cosine-compare/rerender loop `src/autodub` had no equivalent for at all).
- **Phase C** (1.14.0) — sync late-tolerance ceiling, overlap-audio split, emotion fusion:
  `SyncConfig.late_tolerance_ms`/`late_line_policy` in `sync/engine.py` (the absolute-timeline
  enforcement Phase B's duration-only guard couldn't provide), `audio/overlap_audio.py`
  (SepFormer overlap-window cleanup), `emotion_fusion.py` + `audio/emotion_dims.py` (ported
  priority-chain multi-model emotion fusion + the audeering dims-model wrapper).
- **Phase D** (1.15.0) — discovery (unsubtitled background speech) + orchestration wiring:
  `discovery/background_speech.py` (re-ASRs and promotes previously-flagged-only
  `unsubtitled` regions into real dialogue), `discovery/nonverbal.py` (a deliberately inert
  interface pending ISSUE-56's still-open classifier-reconciliation question), plus an audit
  that found and fixed `tts/selection.py`'s own orphaned call site from Phase B.
- **Phase E** (this entry) — decommission: deleted `pipeline/layer_pipeline/` entirely after
  verifying the above, moved confirmed research-only material (items 7/13/14/45) and the one
  confirmed ported-but-unwired gap (`char_stems.py`/`overlap_audio.py`, item 102) into
  `ISSUES/ISSUE-<N>/` folders so nothing is silently lost with the tree.

**Pre-deletion verification** (this phase's own checklist, independent of trusting Phases
A-D's PR descriptions): every capability area `UNIFICATION_PLAN.md` section 1 named as
"genuinely layer_pipeline's advantage, worth porting" was cross-checked by grep against
`src/autodub` for both existence *and* a real caller (not just importable-but-orphaned).
Found and confirmed already-known: `audio/char_stems.py`/`audio/overlap_audio.py` are real,
tested, but have no caller in `stages/`/`pipeline.py` — this was already disclosed in Phase
D's own 1.15.0 entry above as a deliberate, documented non-wiring (pending GPU verification),
re-confirmed here and given its own tracking number (`ISSUES.md` item 102 /
`ISSUES/ISSUE-102/README.md`) rather than treated as new information.
Nothing else was found unported. No test in the real `tests/` suite imports
`pipeline.layer_pipeline` or `layer_pipeline` (confirmed by repo-wide grep before deletion).

**Research-only material preserved, not deleted**: `ISSUES/ISSUE-7/SPEED_RESEARCH.md` (GPU
speed/threading research), `ISSUES/ISSUE-13/EMOTION_RESEARCH.md` (cross-lingual SER research),
`ISSUES/ISSUE-14/MULTI_INSTANCE_DESIGN.md` (multi-process single-GPU design), and
`ISSUES/ISSUE-45/EMOTION_AFFECT_CURVE_RESEARCH.md` (the affect-curve-transfer research
`UNIFICATION_PLAN.md` section 4 named explicitly) — none of these were implemented anywhere,
on either side, and are kept verbatim for any future implementer. `ISSUES/ISSUE-56/` (the two
parked non-verbal-classifier implementations) was already created by Phase D and is unchanged
by this phase, just re-confirmed present.

**`experiments/layer_pipeline/`**: does not exist on this branch (or its base,
`feature/clean-versioning`) — it was renamed to `pipeline/layer_pipeline/` in an ancestor
commit, before this unification effort began. It still exists, untouched, on `main` (a
separate, not-yet-merged branch, out of scope for this PR — see `ISSUES.md` item 100's note on
PR #51).

**Dangling-reference sweep**: repo-wide grep for `pipeline/layer_pipeline`/`layer_pipeline`
after deletion found no references in `.github/workflows/*`, `pyproject.toml`, `README.md`, or
`AGENTS.md`. `HANDOFF.md` had several operational shell-command examples pointing at now-deleted
paths; appended a dated note to its own update log marking every `LP/`-prefixed path below that
note as historical rather than rewriting the document's history. `FINDINGS.md`/`ISSUES.md`/this
file's own older entries keep their `pipeline/layer_pipeline` mentions as the historical record
they are — those files are append-only logs of what was true at the time, not operational
instructions expected to resolve against the current tree.

### 1.15.0 — 2026-12-31

**What this is**: Phase D of the `pipeline/layer_pipeline` -> `src/autodub` unification plan
(`pipeline/layer_pipeline/UNIFICATION_PLAN.md`) — discovery (unsubtitled background speech) and
orchestration wiring, plus an audit of Phases A-C's own wiring. MINOR, not PATCH: a new, real
capability (background-speech discovery is now re-ASR'd and promoted into dubbed dialogue, not
just flagged) and a real fix to an orphaned call site from a prior phase, not a bugfix to
already-shipped behavior.

- **New `src/autodub/discovery/` package**:
  - `background_speech.py` — ported `emotion_and_chunking.py:discover_unsubtitled_bg_speech` +
    `multi_character_fixes.py:filter_bg_candidates` (ISSUES.md item 44), decoupled from the
    original's inline LLM-translation call (translation now happens the normal way, through
    `stages/translate.py`, once a candidate is promoted). Deliberately does NOT port any
    non-verbal-vocalization classification into its own quality gate — see below.
  - `nonverbal.py` — deliberately a thin, inert interface (`classify()` always returns
    `checked=False`), NOT a port of either of layer_pipeline's two independently-maintained
    `nonverbal_gate.py` implementations. ISSUES.md item 56 (M1) already investigated this
    specific ambiguity and left it open; this phase did not re-decide it. Full side-by-side
    comparison of both copies: `ISSUES/ISSUE-56/README.md` (plus both files, verbatim, for
    reference).
- **`src/autodub/stages/transcribe.py`** — wires `discovery/background_speech.py` into Stage 2's
  real per-line sequence: after `align_segments_to_vocals` computes `unsubtitled` regions, a new
  `discover_background_speech` setting (default off) re-ASRs each one and promotes the ones that
  pass quality gates into real `DialogueSegment`s, which then flow through the existing
  `classify_vocal_layers` call like any other segment (so the acoustic classifier, not the
  discovery module, decides foreground vs. background-speech vs. ambient-bed).
- **`src/autodub/stages/translate.py`** — the plan's section-1.2 nonverbal-skip guard: an explicit
  per-segment field check (`DialogueSegment.is_nonverbal`, new field, default `False`), not a
  module-global lock. Inert today (nothing sets the field True yet, since `discovery/nonverbal.py`
  is a pass-through), but wired and tested so it stops being a no-op the moment ISSUE-56 lands a
  real classifier.
- **Phase A/B/C orphan audit** (this phase's own instruction to verify, not assume, prior phases'
  wiring): confirmed by `grep` that **`tts/selection.py`'s `select_best_of_n`** (Phase B) was
  ported and unit-tested but never actually called from `stages/synthesize.py`'s real TTS-guard
  loop, which still called `guard.py`'s single-gate `pick_best_take` directly. Fixed here: the
  loop's take-selection call site now goes through `select_best_of_n` (degrades to exactly
  `pick_best_take`'s own ranking when no gate-2/3/4 data is attached per candidate, so this is a
  behavior-preserving fix, not a silent behavior change). Also confirmed, and left as a flagged,
  NOT-fixed gap: **`audio/char_stems.py`** (Phase A) and **`audio/overlap_audio.py`** (Phase C)
  are both genuinely orphaned — built, and in char_stems's case unit-tested, but never called from
  `stages/` or `pipeline.py`. Unlike `emotion_fusion.py` (Phase C), whose own commit message
  explicitly disclosed it as deliberately not wired pending taxonomy reconciliation, neither Phase
  A's nor Phase C's commit message disclosed char_stems/overlap_audio as deliberately deferred.
  They are not wired in this phase: `overlap_speaker_split.py` (char_stems/overlap_audio's
  layer_pipeline source, item 31) is itself still tagged "merged-unverified-on-GPU" in
  `UNIFICATION_PLAN.md` section 3's own risk note, and this sandbox has no GPU to do that
  verification. Wiring a GPU-heavy, unverified stem-separation call path into the main per-line
  flow without that check is exactly the mistake the plan's own discipline warns against; flagging
  it conservatively here instead of forcing it through is the intentional choice, not an oversight.

### 1.14.0 — 2026-12-31

**What this is**: Phase C of the `pipeline/layer_pipeline` -> `src/autodub` unification plan
(`pipeline/layer_pipeline/UNIFICATION_PLAN.md`) — timing/sync late-line ceiling + emotion
fusion architecture. MINOR, not PATCH: new capabilities (a real placement-layer late-tolerance
ceiling, overlap-window analysis-audio separation, a multi-model emotion-fusion architecture,
and a real acoustic dims model), not a bugfix to existing behavior.

- **`src/autodub/sync/engine.py`** — `SyncConfig` gains `late_tolerance_ms` (default 150) and
  `late_line_policy` (`"strict"`/`"legacy"`), the real placement-layer ceiling Phase B's
  `tts/timing_guard.py` left as a pre-placement, duration-only approximation
  (`fits_available_window`) because the Stage 5 TTS-guard loop runs before `plan_placements()`
  computes any line's absolute `placed_start`/`placed_end`. `_enforce_gaps_and_overlap` now
  folds this ceiling in as a dedicated post-check (via `tts.timing_guard.compute_hard_max_end`,
  now parameterized with a `late_tolerance_s` argument instead of a hardcoded constant), applied
  unconditionally -- including for genuinely overlapping distinct-speaker lines, where the prior
  gap-based `max_end` logic deliberately skipped enforcement entirely (exactly item 48's original
  bug shape) -- except when a line's status is `"natural_extend"`: that status means the line
  legitimately borrowed real adjacent silence under `mode="natural"`, a src/autodub capability
  with no equivalent in layer_pipeline's source architecture, and applying the ceiling there
  would silently disable that already-tested feature rather than fix a timing bug. See
  `SyncConfig`'s own docstring comment for the full reasoning, and this phase's PR description
  for why that exemption was the conservative choice on a genuine design ambiguity. New
  regression tests in `tests/test_sync.py` port items 48/69's scenarios at the engine
  integration level (`test_late_tolerance_caps_overlapping_line_item_48`,
  `test_late_tolerance_legacy_policy_allows_looser_overlap_cap`,
  `test_late_tolerance_does_not_suppress_natural_extend`,
  `test_late_tolerance_disabled_when_zero`); the original items 48/69 unit-level cases already
  live in `tests/test_timing_guard.py` since Phase B.
- **`src/autodub/config.py`** / **`stages/synthesize.py`** — `Settings.late_tolerance_ms` (150)
  and `Settings.late_line_policy` (`"strict"`) wired through `sync_config_from_settings`.
- **New `src/autodub/audio/overlap_audio.py`** — ported `pipeline/layer_pipeline`'s
  `v3.x/v3.6/overlap_speaker_split.py` (ISSUES.md item 31): SepFormer-based separation of an
  overlapping-lines' shared audio window, for *analysis* input cleanup (ASR fallback,
  gender/age, emotion, speaker-embedding), not timing/placement -- complementary to
  `sync.engine`'s placement-level overlap allowance. Reuses Phase A's
  `audio/char_stems.py`'s existing SepFormer loader and cache (`load_sepformer`/
  `separate_region`) rather than loading a second, independent separator instance, per this
  phase's own review of Phase A's module. Ported the orchestration (grouping, onset-order
  assignment, 3+-speaker guard, distinctness rejection) and its test cases into
  `tests/test_overlap_audio.py`.
- **New `src/autodub/emotion_fusion.py`** — ported `pipeline/layer_pipeline`'s
  `v3.x/v3.5.3/emotion_fusion.py:fuse_emotion()` (ISSUES.md items 65/76): a priority-chain
  fusion of SenseVoice (category owner), emotion2vec (low-confidence tie-breaker), and
  WavLM-dims (intensity + confidence-gated polarity override via the item 65/76 fix's
  `DIMS_OVERRIDE_MIN_VAL_Z=0.55`, kept as a distinct constant from `dims_polarity()`'s own
  `margin=0.35` -- collapsing them back into one threshold would silently reintroduce the bug).
  Deliberately placed as a flat sibling module, not a `src/autodub/emotion/` package: the
  unification plan's own section-2 tree diagram lists both `emotion.py` (unchanged) and a new
  `emotion/fusion.py` as siblings, which Python's import system cannot represent (a module and
  a package cannot share one name under the same parent); `emotion.py` is imported as a flat
  module from well over a dozen call sites, so renaming it to make room for the literal package
  layout was rejected as unnecessary, risky churn. Does NOT replace or get wired into
  `emotion.py`'s `classify_line_emotion()` (that taxonomy is already wired to this repo's real
  TTS backends); `to_autodub_emotion()` provides the explicit alias mapping the plan calls for,
  reusing `emotion.normalize_emotion()`'s existing fallback rather than inventing a parallel
  one, since `fuse_emotion()`'s real output domain (7 base SER categories + unknown/other) turns
  out to already overlap identically with `EMOTIONS`' real-category members -- the plan's own
  cited taxonomy-mismatch example (`"sarcastic"`/`"determined"`/`"playful"` vs.
  `"pleading"`/`"laughing"`/`"sighing"`) belongs to a *different*, fuller layer_pipeline taxonomy
  (its scene-level/non-verbal classifiers, Phase D scope), not to `fuse_emotion()` itself. New
  tests in `tests/test_emotion_fusion.py` (no upstream test file existed to port; these are new,
  written against the item 65/76 fix's documented behavior).
- **New `src/autodub/audio/emotion_dims.py`** — ported `load_emo_dim_model`/`predict_emo_dim`
  (wrapping `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`), a real learned
  arousal/dominance/valence model with nothing comparable in this repo before (only the
  hand-tuned heuristic `emotion.score_vocal_arousal`). Not wired into any pipeline call site in
  this phase (Phase D). New tests in `tests/test_emotion_dims.py`.
- **Git-history investigation (Korean-timestamp-to-frame-alignment regression check, per the
  repo owner's explicit request this session)**: see this phase's PR description for the full
  write-up and cited commits/diffs.

### 1.13.0 — 2026-12-31

**What this is**: Phase B of the `pipeline/layer_pipeline` -> `src/autodub` unification plan
(`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, PR #83) — TTS backend selection + synthesis.
MINOR, not PATCH: this adds genuinely new capabilities (a multi-gate selector, a post-TTS
identity retry loop, and a late-line timing guard) on top of Phase A's fingerprint registry,
not a bugfix to existing behavior.

- **New `src/autodub/tts/timing_guard.py`** — ported from `pipeline/layer_pipeline`'s
  `v3.x/v3.6/late_line_fix.py` (ISSUES.md items 43/48/50/51): `compute_hard_max_end`,
  `should_accept_hybrid_full_take`, and `identity_rerender_fits_window`, ported verbatim in
  the absolute-timestamp domain (for Phase C's eventual `sync.engine` integration), with their
  original `test_late_line_fix.py` regression cases ported to `tests/test_timing_guard.py`.
  Renamed the ported `timing_rule` strings from `"v3.5.1"`/`"v3.2"` to the enum values
  `"strict"`/`"legacy"` (per this repo's no-version-numbered-names rule and the unification
  plan's own risk note on that exact string). Also adds `fits_available_window`, a
  pre-placement duration-domain cousin of `identity_rerender_fits_window` for the actual Stage
  5 call site (see the "genuine design ambiguity" note below).
- **New `src/autodub/tts/identity_gate.py`** — ported `tts_identity_gate()` (the post-TTS
  re-embed/cosine-compare/rerender retry loop) from `_shared/voice_fingerprint_gate.py`, built
  on Phase A's `audio/voice_identity.py` (WavLM-SV embeddings), NOT layer_pipeline's own
  fingerprint representation. Every accepted rerender is routed through
  `timing_guard.fits_available_window` first — the mandatory wrapper the unification plan
  flagged: porting the fingerprint gate alone, without it, reintroduces the exact late-line
  regression items 48/50/51 already fixed once upstream.
- **New `src/autodub/tts/selection.py`** — a genuine merge, not an append: `tts/guard.py`'s
  existing duration/runaway gate (`TakeScore`/`pick_best_take`) becomes gate 1 of a 4-gate
  waterfall ported from `v3.x/v3.6/tts_backends.py`'s `select_best_of_n()` (timing -> back-ASR
  -> identity -> expression-rank). Gate 2 (back-ASR) hooks into this repo's own real
  `audio/intelligibility.py` check (not a reimplementation — layer_pipeline had no
  src/autodub equivalent to merge against). Gate 3 (identity) hooks into the new
  `identity_gate.py`. Gate 4 (expression rank) is an optional hook (`expr_score: float |
  None`); src/autodub has no expression-quality scorer today, so with no score it falls back to
  gate 1's existing duration-rank tie-break rather than fabricating a metric.
- **`stages/synthesize.py`** — resolves the `# TODO(phase-b)` seam Phase A left in the TTS-guard
  loop: a new `_guard_voice_identity_takes()` runs after the existing duration and
  intelligibility guards, embedding each line's chosen raw take against every character's
  reference-clip fingerprint and rerendering (bounded, via the mandatory timing-guard wrapper)
  on a cross-character mismatch. New `Settings.verify_tts_voice_identity` (default `True`)
  gates it; it is also a safe no-op (one warning, not per-line) when torch/transformers aren't
  installed or fewer than two characters' references can be embedded — same pattern
  `stages/speakers.py`'s registry match already uses.
- **Confirmed redundant, not ported**: layer_pipeline's `energy_envelope_transfer()`
  (`v3.x/v3.6/tts_backends.py`). `src/autodub/audio/envelope.py:transfer_intensity_envelope`
  (already wired into `stages/synthesize.py`) is strictly more capable — median-normalized
  contour matching, gain smoothing/clamping, peak limiting, silence-floor protection — and is
  real production code already in the per-line synthesis path, not a duration-preserving
  RMS-only transfer with none of those safeguards. Porting the layer_pipeline version would
  have created a confusing, weaker duplicate.
- **Genuine design ambiguity, flagged rather than guessed silently** (full writeup in
  `tts/timing_guard.py`'s module docstring and the PR description): layer_pipeline's
  `identity_rerender_fits_window` operates on ABSOLUTE placed-timeline timestamps because its
  synthesis and placement steps are interleaved in one pass. `src/autodub`'s Stage 5 guard loop
  (where this phase's identity gate had to be wired in) runs BEFORE
  `sync.engine.plan_placements()` computes any line's absolute `placed_start`/`placed_end` — at
  that point only a duration budget (`available_window`) and the line's own original source
  duration exist, no absolute timeline position. The conservative choice made here:
  `fits_available_window` translates the same late-tolerance semantic into that duration-only
  domain (reject a rerender that either blows the available placement window, or runs more than
  150ms longer than the line's own original duration under the strict rule) rather than
  inventing a fake absolute timeline. This is an approximation, not a provably-equivalent
  translation — running the identity gate after real placement is a larger restructuring of
  Stage 5's call order than this phase's scope covers; `late_tolerance_ms` landing properly
  inside `sync.engine` itself is Phase C's job.

### 1.12.0 — 2026-12-31

**What this is**: Phase A of the `pipeline/layer_pipeline` -> `src/autodub` unification plan
(`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, PR #83) — voice identity & per-character stems.
MINOR, not PATCH: this adds a genuine new capability (`src/autodub` had none of this before),
not a bugfix to existing behavior.

- **New `src/autodub/audio/char_stems.py`** — per-character audio-source separation, ported from
  `pipeline/layer_pipeline`'s `_shared/char_stems.py`: speech-activity detection, short-window
  WavLM-SV clustering, SepFormer-based overlap-region separation, and the character-stem
  assembly/pruning/merge passes. `src/autodub`'s diarization clusters speakers but never
  separated overlapping audio into individual stems before this.
- **New `src/autodub/audio/voice_identity.py`** — replaces `stages/speakers.py`'s `VoiceBank`
  (a hand-built MFCC+F0 fingerprint, cosine-matched at a hard-coded `threshold=0.94`, written
  once per speaker and never re-checked per line) with a WavLM-SV embedding registry
  (`VoiceIdentityRegistry`), ported from `_shared/voice_fingerprint_gate.py`. Keeps
  `VoiceBank.match()`'s cross-episode-reuse *behavior* (same-gender filter, best-cosine match,
  reuse the matched speaker's reference clip), re-targeted at the new embedding space.
  **`MATCH_COS_THRESHOLD`/`Settings.voice_identity_match_cos` (0.82) is an explicit, documented
  placeholder, not a verified number** — neither layer_pipeline's `0.82` nor `VoiceBank`'s old
  `0.94` is valid in this new embedding space; a real recalibration pass against this repo's own
  voice samples is still needed (see that module's docstring).
- **New `src/autodub/audio/voice_reference.py`** — merges `speakers.py`'s existing reference
  scoring (`best_reference`/`expressiveness`, formerly private `_best_reference`/
  `_expressiveness`) with two ported quality fixes `speakers.py` had no equivalent for:
  `find_misassigned`/`strong_match` (catch a low-F0 outlier inside an otherwise high-pitched
  character, and let a fingerprint match override a disagreeing gender vote) and the
  SNR-based double-denoise pass (`MIN_REF_SNR_DB = 18.0`, layer_pipeline item 25's "robotic
  voice" fix) in `build_reference_audio`.
- `stages/speakers.py` updated to call the new modules (`VoiceIdentityRegistry` in place of
  `VoiceBank`, `voice_reference.best_reference` in place of the old private helpers).
- **Not ported** (left for Phase B per the unification plan): `tts_identity_gate()`'s post-TTS
  retry loop, and the full episode-wide `fallback_reference()` search. A `# TODO(phase-b)`
  marks the seam in `stages/synthesize.py`'s TTS-guard loop.
- `tests/test_batch_b_regressions.py`'s old `VoiceBank` test updated to exercise
  `VoiceIdentityRegistry`'s equivalent gender-gating behavior (via a monkeypatched deterministic
  embedding function, since the real WavLM-SV model needs network/GPU access this sandbox
  doesn't reliably have for a unit test).

### 1.11.4 — 2026-12-31

**What this is**: closes `ISSUES.md` **#85** (monolith breakup of M's entry point), and fixes
**#83** (duplicate SepFormer separation) and **#84** (char-stems-aware fingerprinting) found
while doing it. Re-checks **#98** against the now-split M line. Pure refactor + the two targeted
fixes — no change to phase order, data flow, or external call signatures.

- **#85 — `pipeline/layer_pipeline/v3.x/v3.5.3/layer_dub_pipeline.py` split into one module per
  phase.** The 2,228-line monolith (structured only by "GLOBAL PHASE N" comments) is now a
  258-line orchestrator (`run_pipeline()` builds a `PipelineContext` and calls each phase in
  order) plus a new `phases/` subpackage:
  - `phases/context.py` — `PipelineContext`, a plain attribute bag threaded through every phase.
  - `phases/helpers.py` — standalone functions with no phase-local state (`_det_seed`,
    `synth_tts_v35`, `split_mixed_speaker_cues`, etc.).
  - `phases/phase1_demucs.py` … `phases/phase8_name_pronunciation.py`, one phase per module
    (Demucs separation, model loading, dialogue discovery, anchors + overlap split, voice
    analysis, scene/emotion/voice-lock, TTS model load, name pronunciation).
  - `phases/phase9_synthesis.py` — GLOBAL PHASE 9/9b/10 **kept as one 902-line module, not
    split further.** ~740 lines of closures (`eval_candidate_v35`,
    `_synth_with_indextts25_or_fallback`, `process_section`) close over the same 15-20 shared
    locks/model handles and call each other; splitting further would mean threading all of them
    through explicit params with real mis-wiring risk for no clear phase boundary. Flagged per
    this task's own "genuine ambiguity -> stay conservative" rule rather than forced.
  - `phases/phase11_mixing_export.py`, `phases/phase12_ledger_save.py` — final phases.
  - Verified with a custom AST-based static checker (every phase's `run(ctx)` must reference
    only names it unpacked from `ctx`, its own imports, or local assignments) plus
    `ast.parse`/import-chain testing. 13 existing regression tests did literal source-text
    checks against the old single file; fixed via a new `pipeline_src_for_tests.py` helper
    (concatenates the orchestrator + all phase files **in actual `run_pipeline()` execution
    order**) for the 4 same-directory tests, and bespoke per-test fixes for 3 cross-directory
    v3.6 wiring tests that needed to point at the specific new phase file instead.
  - `preflight_check.py`'s own `check_modules()` self-check only globbed `HERE.glob("*.py")`,
    which doesn't recurse into the new `phases/` subpackage — extended it to also compile+import
    every `phases/*.py` file, so this script stays a real end-to-end sanity check of the split.
  - **End-to-end exercise**: no GPU/`demucs`/model deps are available in this environment, so the
    GPU-box `cpu_dry_run()` path inside `preflight_check.py` can't run here. Running
    `check_modules()` here, however, incidentally imports this repo's own GPU-run driver scripts
    (`run_ablation_ladder.py`, `run_all_gpu_stages.py`, `run_background_speech_test.py`,
    `run_multi_character_test.py`), each of which calls the real `layer_dub_pipeline.run_pipeline()`
    at import time. Every one of them reached `ctx = phase1_demucs.run(ctx)` and failed only at
    `subprocess.run([..., "-m", "demucs", ...])` with "No module named demucs" — confirming the
    new `PipelineContext` construction and the phase1 call wiring are correct for real external
    callers, as far as this environment's missing `demucs` package allows.
- **#83 — shared SepFormer separation.** Item 24 (`char_stems.py`) and item 31
  (`overlap_speaker_split.py`) each loaded their own SepFormer model and ran their own
  region-based separation, unaware of each other. `separate_region()` in both modules now takes
  optional `model=`/`cache=` params (region-containment cache lookup, `_cache_lookup()`,
  duplicated between the two modules on purpose, matching this codebase's existing
  deliberately-duplicated-module convention); `phases/phase4_anchors_overlap_split.py` loads one
  shared SepFormer instance + cache (only when actually needed: char-stems requested, or an
  overlapping dialogue actually exists) and both `overlap_speaker_split.split_all_overlap_groups`
  (phase 4) and `char_stems.build_character_stems` (phase 6) now share it.
- **#84 — char-stems-aware fingerprinting.** Items 41/42's voice-order fingerprinting read raw
  `vocals_mono` even when item 24's cleaner per-character stems were available. In
  `phases/phase6_scene_emotion_voice_lock.py`, the char-stems build block now runs *before* the
  voice-lock/fingerprint block (reordered from the original file, which ran it after — safe
  because that block already snapshots/restores the RNG state around itself, confirmed by
  re-running the full suite). The fingerprint computation then tries a cosine-similarity match
  between the raw-vocals fingerprint and each built character stem's fingerprint; on a confident
  match (`>= 0.45`) it recomputes the fingerprint from that stem's own separated audio instead of
  raw `vocals_mono`, falling back to the original behavior otherwise.
- **#98 (re-checked, not closed)** — see `pipeline/layer_pipeline/v3.x/MD_DIVERGENCE.md`'s new
  "Re-checked during restructure/split-pipeline-entrypoint" section for the full writeup.
  Short version: items 31 and 41/42 turned out **not** to be missing functionality in D at all —
  D already solves both underlying problems with its own, already-working mechanisms
  (`fx353.plan_clean_windows`/`separate_two_speakers` for clean overlap-window analysis;
  `vfp353.tts_identity_gate(..., max_retries=2)` directly on real separated stems for the
  bounded-retry identity gate) that predate or parallel M's. Wiring M's versions into D on top
  would create two competing mechanisms with no reconciliation rule, not close a gap — left
  open, flagged rather than forced. Item 49 (IndexTTS-2.5 backend) does look like a genuine,
  not-yet-ported gap with a structurally plausible insertion point in D's `eval_candidate_v35`,
  but D has zero entry-point wiring regression tests (unlike M's `test_*_wiring_v36.py` suite),
  so it was left open rather than ported without that safety net under this pass's time budget.
- Verified every created/touched file with `ast.parse` (24 files, including all of `phases/*.py`).
  Full M-line + v3.6 suite (`pytest pipeline/layer_pipeline/v3.x/v3.5.3 pipeline/layer_pipeline/v3.x/v3.6 -q`)
  reproduces the exact baseline before and after this pass: **86 passed, 3 skipped**. D-line's
  own test suite (`pytest pipeline/layer_pipeline/v3.x/v3.5.3-dev/code -q`, 4 tests) is untouched
  by this pass and still passes identically (**4 passed**) — confirming #98 being left open
  didn't regress D.

**Why PATCH**: pure refactor (same phase order, same data flow, same external call signatures)
plus two targeted bug fixes with no behavior change visible to a correct caller — the full test
suite reproduces the exact same pass/skip count before and after.

### 1.11.3 — 2026-12-31

**What this is**: consolidates the `v3.5.3` (M) and `v3.5.3-dev/code` (D) duplicate-code-path
problem flagged in `ISSUES.md` items **#88** and **#89** — several modules were hand-maintained
byte-for-byte identical in two places, which already caused one real bug this session (a 4-bit
Qwen quantization change had to be manually re-applied twice because nobody realized both copies
existed). No logic changed; this is a pure code-location/import refactor plus documentation.

- **Consolidated (moved to one shared location, `pipeline/layer_pipeline/v3.x/_shared/`)**,
  after verifying each pair byte-for-byte identical: `baseline_compat.py`, `char_stems.py`,
  `compare_timing_report.py`, `emotion_speaker_detectors.py`, `pipeline_ledger.py`,
  `voice_fingerprint_gate.py`, `voice_reference_fallback.py`. Both lines' entry points
  (`layer_dub_pipeline.py`), the D-line's root-level analysis scripts
  (`analyse_lines.py`/`analyse_lines_extended.py`/`check_bg0004.py`/`dry_run.py`/
  `proto_char_stems.py`/`build_voice_refs.py`), and both lines' pytest collection (via two new
  `conftest.py` files) were updated to add `_shared/` to `sys.path` alongside each line's own
  directory. See `pipeline/layer_pipeline/v3.x/_shared/README.md` for the full import-wiring
  map.
- **Byte-identical but deliberately kept duplicated** (not moved, with the reason documented at
  the top of each file and in `_shared/README.md`): `preflight_check.py` (self-locating via
  `Path(__file__).resolve().parent` — moving it would change which directory it inspects and
  writes to) and `test_nonverbal_classifier.py` (imports the genuinely-diverged
  `multi_character_fixes.py` and is pytest-collected per line — consolidating it would silently
  drop one line's test coverage).
- **Genuinely diverged, kept separate, divergence documented with a note at the top of each
  file** (ISSUES.md #98 context, where applicable): `emotion_and_chunking.py` (M has issue #59's
  `no_asr_segments` fix, not ported to D), `emotion_fusion.py` (M has issues #65/#76's
  `DIMS_OVERRIDE_MIN_VAL_Z` fix, not ported to D), `nonverbal_gate.py` (M has issues #53/#64
  fixes, not ported to D), `voice_reference_resolver.py` (M-only `build_line_level_res` — items
  41/42 adapter; D-only `build_character_dub_stems` — per-character stacking; neither ported to
  the other, by design, since each is built for a different data model), `layer_dub_base.py`,
  `multi_character_fixes.py`, `run_all_gpu_stages.py`, `run_multi_character_test.py` (divergence
  reason not fully determined beyond the shared item-25 fix in `layer_dub_base.py`/
  `test_v353_robotic_fix.py` — flagged for human review rather than guessed).
- **Entry point (`layer_dub_pipeline.py`, both lines) — mapped, not merged**: added
  `pipeline/layer_pipeline/v3.x/MD_DIVERGENCE.md`, a feature-by-feature map of what's wired into
  each line's entry point and not the other (item 31 overlap-speaker-split, items 41/42
  voice-order/fingerprint-retry, item 49 IndexTTS-2.5 backend, and v3.6 `late_line_fix` are
  M-only; D's own `line_assignment.py`/`emotion_text_override.py` and D's full
  build→analyze→resolve→stack per-character-stem wiring are D-only). Actually merging this file
  is item 85 (monolith breakup) territory and out of scope for this pass.
- **ISSUES.md #98 (items 31/41-42/49 not ported to D)**: unchanged by this pass — all three gaps
  are specifically in the entry point's own import/call wiring, which this pass deliberately does
  not touch. See `MD_DIVERGENCE.md` for the detailed status of each.
- Verified every touched file still parses (`ast.parse`, 40 files). Full M-line + v3.6 suite
  (`pytest pipeline/layer_pipeline/v3.x/v3.5.3 pipeline/layer_pipeline/v3.x/v3.6 -q`) reproduces
  the baseline exactly: **86 passed, 3 skipped**. D-line's own pytest-collectible tests
  (`pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/test_v353_robotic_fix.py`, 4 tests) also pass;
  `test_nonverbal_classifier.py` under either line collects 0 pytest items (not actually a pytest
  suite despite its name, true both before and after this pass). `v3.5.3-dev/test_identity_gate_retry.py`
  fails at collection in this environment on an unrelated, pre-existing cause (local `torch`
  2.4.1 vs. the `torch>=2.6` `torch.load` restriction the WavLM speaker-embedding path needs,
  confirmed unrelated to any file this pass touches).

**Why PATCH**: pure code-location/import refactor and documentation; no behavior change — the
full M-line + v3.6 test suite reproduces the exact same pass/skip count before and after.

### 1.11.2 — 2026-12-31

**What this is**: a user-requested structural move, pure mechanical folder relocation with no
logic changes. `experiments/layer_pipeline/` held the actual shipped/real layer-dubbing pipeline
code (`v3.0` through `v3.6`, plus `v3.x/` tooling and tests) -- not a throwaway prototype, despite
being nested under `experiments/`. Moved to a proper top-level location: **`pipeline/layer_pipeline/`**.

- **Why this name**: `src/autodub/` already exists on this branch as a separate, real shipped
  product (the CLI/audio pipeline: `src/autodub/cli.py`, `src/autodub/pipeline.py`, etc.), so
  "the pipeline" is ambiguous between two different things. `pipeline/layer_pipeline/` keeps the
  existing internal name (`layer_pipeline`, used throughout its own docs and code) while moving it
  out from under `experiments/` and making clear it sits alongside, not inside, `src/autodub/`.
- Moved every file and subfolder (`git mv`, history preserved): `v3.0/` ... `v3.5.2`, `v3.x/`
  (including `v3.5.3`, `v3.5.3-dev`, `v3.6`), `scorers/`, `CHANGELOG.md`, `README.md` -- the entire
  subtree, 434 files.
  `experiments/` is now empty (nothing else lived there).
- Updated every literal reference to the old path across the repo: `FINDINGS.md`, `HANDOFF.md`,
  this file, and the handful of in-tree docs/comments that pointed at the old path
  (`pipeline/layer_pipeline/README.md`, `CHANGELOG.md`, `v3.x/tools/run_cpu_scorecard.py`,
  `v3.x/v3.5.3/multi_character_fixes.py`, `v3.x/v3.5.3/test_v353_voice_order.py`,
  `v3.x/v3.6/NOTES.md`, `v3.x/v3.6/tts_backends.py`). `HANDOFF.md`'s `LP/` shorthand legend now
  maps to the new path, so every other `LP/`-prefixed reference in that file is already correct.
  No `.github/workflows/*.yml` or `scripts/*.sh` referenced the old path (checked, none did).
- No Python import, `sys.path.insert`, or test referenced the old path as a string -- every
  `sys.path` manipulation in the moved tree is relative to `__file__`, so no import was broken by
  the move.
- Verified: every moved `.py` file (169 total) still parses (`ast.parse`); the full test suite
  from the new location (`pytest pipeline/layer_pipeline/v3.x/v3.5.3 pipeline/layer_pipeline/v3.x/v3.6`)
  reproduces the exact same **86 passed, 3 skipped** as immediately before the move.
- This is purely the folder move. It does not touch item 85 (splitting `layer_dub_pipeline.py`
  into smaller files) or items 88/89 (merging the `M`/`D` duplicate code paths) -- those stay
  separate, later passes.

### 1.11.1 — 2026-12-31

**What this is**: a batch of smaller, independent, well-specified bug fixes found during the
`docs/issues-tracker` audit (`ISSUES.md`), scoped deliberately to logic fixes made in place (no
folder moves / file renames / module consolidation -- that's the next pass, building on this
fixed baseline). All fixes are in `pipeline/layer_pipeline/v3.x/v3.5.3/` unless noted.

- **#52 (H3)**: `nonverbal_translation_guard_v353` was mutable module-global state on
  `layer_dub_base.py`, so two concurrent `run_pipeline()`-equivalent calls in one process could
  corrupt each other's value. Threaded as an explicit `nonverbal_guard` parameter through
  `translate_source_line()` / `discover_dialogues_from_vocals()` instead.
- **#53 (H4)**: the nonverbal gate (`nonverbal_gate.classify()`) could drop real dialogue when
  source ASR failed (`not src`) and an unrelated SenseVoice event co-occurred with a subtitle that
  actually had real words. Now also requires the source-text "strong" nonverbal signal before
  dropping a line that has real subtitle words.
- **#54 (H5)**: `meaning_gate_v353` declared 4 fact groups (`_FACT_GROUPS`) but only wired
  `death_cause`/`relationship` into the actual check; `daughter`/`suicide` were computed and never
  used. Wired in the same swapped-fact check pattern for that pair.
- **#55 (H6)**: `load_separator_cpu` cached a transient failure forever with no retry and no
  visible log. Now allows one retry (`_SEP_MAX_ATTEMPTS = 2`) and prints a loud `[WARNING]` only
  once retries are exhausted.
- **#57 (M2)**: the module-global lazy-singleton caches for the LUFS meter (`_LUFS_METERS`) and the
  CPU separator (`_SEP_MODEL`) had no lock despite this codebase's documented multi-threaded
  N-instance design. Added a `threading.Lock` around each check-then-set.
- **#58 (M3)**: `BG_MIN_CLEAN_S` (0.35) and `MIN_CLEAN_ANALYSIS_S` (0.30) were two constants for the
  same "minimum clean audio for reliable analysis" concept. Unified on one canonical
  `MIN_CLEAN_ANALYSIS_S = 0.35`.
- **#59 (M4)**: "no ASR segments at all" was folded into a magic `avg_logprob <= -8.9`/`-9.0`
  sentinel float that could also misfire on a genuinely very-low-but-real confidence score. Now an
  explicit `None`/`no_asr_segments` flag, in `multi_character_fixes.py` and
  `emotion_and_chunking.py`.
- **#60 (M5)**: `nonverbal_text_v353`'s "strong" flag could fire from `len(words) >= 2` on any two
  *different* weak tokens, bypassing the detector-confirmation safeguard. Now requires either one
  independently-strong token, or the same weak interjection genuinely repeating (e.g. "하 하 하").
- **#63 (N3)**: the `--natural-pause` placement branch in `simulate_placement_with_natural_pause`
  always reported `trunc_s=0.0` even when the pause+clip actually got truncated by the
  `max_samples` slice. Now computes the real truncation amount.
- **#64 (N4)**: `RECHECK_OVERRIDES["bg_0004"]` matched on the bare dialogue-id alone. Added a
  content fingerprint (`src_contains`) so a different show/episode reusing that id numbering can't
  silently misapply the override. `KNOWN_NAME_RESPELL` and `_FACT_GROUPS` are left in place as
  episode-specific hardcoding with a comment flagging the risk -- moving them to per-show config
  would require porting the config-loading layer that currently only exists in
  `v3.5.3-dev/show_dataset_v353/`, which is bigger than a contained change for this pass.
- **#65 / #76 (N5 / A-MED-3)**: the dims-vs-category emotion polarity override always overrode a
  confident category label with no magnitude threshold. Added a named constant
  `DIMS_OVERRIDE_MIN_VAL_Z = 0.55` in `emotion_fusion.py` gating both override branches.
- **#66 (N6)**: `layer_dub_base.py` had a dead, orphaned `main()` (no `__main__` guard, no caller,
  body ending mid-loop). Confirmed nothing calls it and deleted it.
- **#67 (N7)**: the age/gender, SER, UTMOS and speaker-embedder model loaders silently downgrade on
  a broad `except Exception:` with only a `print()`, never recorded in the pipeline ledger. The
  `run_pipeline()` call site in `layer_dub_pipeline.py` now writes a `model_loader_fallbacks`
  `ledger.freeze_global()` entry whenever any of them actually fell back.
- **#77 (A-MED-5)**: `pre_stack_verified` was frozen per-line in `step_8_metadata_check` before the
  global cross-line overlap correction pass could flip `gate_end`/`gate_timing`, so it could go
  stale with no re-verification and no ledger conflict logged. Now re-verified for every line the
  correction pass actually touched, with `ledger.check_or_log_conflict(...)` recording the change.
- **#78 (A-MED-5, second finding)**: `gender_from_signals` (documented as canonical) was never
  called -- the real pipeline used a separate inline gender ladder that disagreed with it on some
  inputs (when acoustic and w2v disagreed and w2v wasn't confident, the inline ladder preferred the
  acoustic vote over a pitch-only default; the standalone function didn't). Reconciled on the
  inline ladder's ordering and made the pipeline call the single reconciled `gender_from_signals`.
- **#79 (A-LOW-1)**: externally-supplied `--dialogues` JSON wasn't validated as start-time-sorted,
  which could silently corrupt `prev_e`/`next_s` neighbor lookups. Now sorted right after load,
  with a visible `[WARNING]` if the input wasn't already sorted.
- **#80 (A-LOW-2)**: `detect_repetition` only checked n-grams at a fixed stride aligned to index 0,
  missing repeats starting at a non-aligned offset. Now checks every starting offset (cheap at the
  per-line word-count sizes this function runs on).
- **#97**: `test_v353_robotic_fix.py` imported `MAX_EXAG_ROBUST`/`MIN_CFG_W_ROBUST` from the module
  under test instead of pinning the expected literal values, so a regression weakening those caps
  wouldn't be caught. Now hardcodes the expected literals in the test.

**Investigated, no change made**:
- **#56 (M1)**: two independent nonverbal classifiers (`nonverbal_gate.classify()` and
  `multi_character_fixes.classify_nonverbal_v353()`) exist with different input shapes (one is
  duration/density-based, the other has no duration concept) and several existing call sites /
  regression tests depend on each one's exact current behavior. Left open: a real unification
  needs careful behavior-preserving work this pass's scope didn't allow for safely.
- **#61 (N1)**: investigated whether tagging any two consecutive lines with >100ms raw timestamp
  overlap as `is_overlapping` (independent of dash notation) over-fires on ordinary fast dialogue.
  Conclusion: left as-is -- a well-timed subtitle track has sequential timestamps for ordinary
  dialogue, so a genuine >100ms overlap with no dash notation is exactly how undash-tagged
  simultaneous speech would show up, and narrowing to require dash notation would silently stop
  detecting that case. See the inline comment in `emotion_and_chunking.py` for the full reasoning
  and the fallback plan (raise the margin first) if real runs do turn up false positives.
- **#95**: already fixed on this branch (ported with item 31) -- `v3.6/test_overlap_speaker_split.py`
  already prints an explicit `SKIP <name>: <reason>` for every speechbrain-dependent test, verified
  by running the file with speechbrain absent (3 skipped, visibly, not counted as passed).

### 1.11.0 — 2026-12-31

**What this is**: wires 4 pieces of good, already-written code into the real pipeline
(`layer_dub_pipeline.py`) that a deep code review found sitting unused -- no new design, just
correctly connecting existing code (plus one real bug fixed along the way in item 30's
back-ASR check). No change to default output for a run that never hits these paths' edge
cases; all 4 are additive wiring at existing decision points.

- **Finding A (closes item 26 "flat emotion")**: `predict_sensevoice`/`predict_emotion2vec`
  (`emotion_speaker_detectors.py`) were fully implemented but never called anywhere in the
  real pipeline, so `fuse_emotion()`'s `_votes` dict only ever got `dims`/`scene_text`/
  `legacy` -- two of the three detectors the fusion logic is designed to combine never ran,
  even though `resolve_models()` reported `emotion_category_model: "sensevoice"` into the
  ledger as if they had. Both detectors are now loaded (gated on the same
  `emotion_fusion == "auto" and baseline != "v3.2"` condition `fuse_emotion()` itself already
  used) and called per line on a short-lived temp wav of the analysis segment, with their
  votes added to `_votes["sensevoice"]`/`_votes["emotion2vec"]`; either detector failing to
  load/predict falls back to the pre-existing dims/legacy-only fusion (same broad-except
  pattern as the file's other optional detectors). `test_emotion_detector_wiring_v36.py`
  (new, CPU-only, 8/8) proves the votes reach `fuse_emotion()` and that the real pipeline
  source actually calls both `predict_*` functions, not just imports them.
- **Finding B (improves item 30)**: `check_proper_nouns_heard`'s own docstring said "at least
  half of a name's tokens must match" but the code only ever checked `hits != 0` (any single
  token), and that single-token check used a raw substring test (`t in h_norm`) that let a
  short token like "rin" match inside an unrelated word ("ring"). Fixed both: matching is now
  against whole heard words (tokenized, not a substring of the raw string) and the threshold
  is `ceil(len(tokens)/2)`. Separately, `v34.apply_name_respelling` -- which the real pipeline
  already calls for the final TTS-input text (`tts_in = v34.apply_name_respelling(cand_text,
  name_map)`) -- did an unanchored, unordered `str.replace` over the combined name map; it is
  now a word-boundary-safe, longest-key-first replace (same safety properties as
  `multi_character_fixes.apply_name_map_v353`, which the pipeline already uses earlier for
  `ref_text` canonicalization only). `test_name_fix_wiring_v36.py` (new, CPU-only, 8/8) covers
  the rin/ring false positive, a genuine half-or-more-tokens-heard pass, a 1-of-3-tokens now
  correctly failing, and the respelling safety properties; `test_name_fix_v36.py` (existing,
  7/7) still passes unchanged.
- **Finding C**: `multi_character_fixes.drop_bg_same_character` (never stack a background-
  chatter line on a foreground line of the same character) was fully written but called
  nowhere. Wired in right after `cluster_characters_v35` (the first point `character_id` is
  known), dropping lines are marked `has_speech = False` -- the same convention every other
  skip decision in this file already uses -- and a `step_1b_bg_same_character_drop` ledger
  entry records the reason. `test_drop_bg_same_character_wiring_v36.py` (new, CPU-only, 6/6).
- **Finding D (extends item 40)**: `nonverbal_gate.py`'s `classify()`/`split_mixed()`
  implement splitting a segment that mixes real words with a non-verbal sound (e.g. a laugh
  mid-sentence), but were only ever imported by `preflight_check.py`'s import-sanity check and
  their own test file. `classify()` now also runs at the real per-line voice-branch decision
  (next to the existing `fx353.classify_nonverbal_v353` call); when it flags
  `mixed_words_and_vocalisation`, the line's own segment gets a `need_words=True` re-ASR pass
  (same `transcribe_16k_full` call already used elsewhere in this file) to get real word
  timestamps, and `split_mixed()` computes the word/vocalisation spans, recorded on the item
  and frozen to the ledger. **Caveat, not swept under the rug**: this makes the module's logic
  actually reachable and exercised with real data from the real pipeline, as asked -- it does
  NOT yet re-splice the final audio mix to dub only the word spans and keep the vocalisation
  spans original, because the per-line TTS placement system places exactly one clip per whole
  dialogue line; carving that into sub-spans is a design change beyond this wiring fix and was
  intentionally left out rather than forced in. `test_nonverbal_gate_wiring_v36.py` (new,
  CPU-only, 7/7); `test_nonverbal_classifier.py` (existing) still passes unchanged.

### 1.10.0 — 2026-12-31

**What this is**: ports the logic (not just the text diff) of 5 fix PRs that merged into
`main` after this clean-versioning backfill chain was built, on top of the file renames
from `refactor/naming-cleanup`, so this line does not fall further behind `main`'s proven
fixes. Also merges `refactor/naming-cleanup` itself onto this branch's tip, resolving its
conflicts with the already-synced 1.9.0 content.

- **Renaming merge**: `refactor/naming-cleanup` (file/function renames for clarity, e.g.
  `layer_dub_v35.py` -> `layer_dub_pipeline.py`, `v353_char_stems.py` -> `char_stems.py`)
  merged onto this branch's tip. 3 conflicts (`HANDOFF.md`, `VERSION`, `test_late_line_fix.py`)
  resolved by keeping the 1.9.0-synced content and updating it to the renamed file names.
- **Item 24 (per-character stems)**: ported the structural additive-only fix — the
  per-character-stems step now runs strictly after voice-lock (not merely after dialogue
  discovery), on a `.copy()` of the vocals buffer, under an RNG snapshot/restore. New
  `v3.5.3/char_stems.py`; `test_char_stems_additive_v36.py` passes (CPU, no GPU).
- **Item 25 (robotic voice)**: capped Chatterbox `exaggeration<=0.75`/floored
  `cfg_weight>=0.30` at the single `eval_candidate_v35` choke point (`emotion_and_chunking.py`
  + `layer_dub_pipeline.py`, both M and D lines); fixed the pre-stacking gate so a take that
  already failed the UTMOS naturalness check is pulled calmer instead of pushed further off;
  added `estimate_snr_db`/stronger denoise/`noisy_reference` flag to
  `voice_reference_resolver.py` (D only). `test_v353_robotic_fix.py` passes in both lines.
- **Item 31 (overlapping-speaker split)**: new `v3.6/overlap_speaker_split.py` (standalone
  SepFormer separation, reusing `char_stems.py`'s accept/reject logic without its full
  clustering/VAD pipeline), wired into `layer_dub_pipeline.py` GLOBAL PHASE 5 behind
  `--overlap-speaker-split` (default on except `--baseline v3.2`); analysis-only, never
  touches timing/placement/mixing. `test_overlap_speaker_split.py` passes (CPU; the
  SepFormer-backend-mocked tests skip cleanly where `speechbrain`/`torch`/`librosa` aren't
  all installed, same as documented on `main`).
- **Items 41/42 (voice order + fingerprint-gated retries)**: ported `voice_fingerprint_gate.py`
  and `voice_reference_fallback.py` verbatim into `v3.5.3/`, and a trimmed
  `voice_reference_resolver.py` (no `build_character_dub_stems`, needs item 24's full stems;
  adds a `build_line_level_res` adapter so these items don't need them). Wired into
  `layer_dub_pipeline.py` behind `--voice-source dataset_or_clone` (new default outside
  `--baseline v3.2`): per-line voice-order decision frozen and enforced (not just logged) as
  `step_3b_voice_branch`; post-TTS fingerprint identity gate bounded to 2 re-renders as
  `step_8b_voice_identity_gate`, reusing `late_line_fix.identity_rerender_fits_window()` for
  the timing check. Fixed a real bug while wiring this in: the WavLM speaker embedder is now
  kept loaded (not freed for VRAM right after clustering) whenever voice-order cloning is
  active, so the gate can actually run. `test_v353_voice_order.py` passes.
- **Item 49 (IndexTTS-2.5 backend)**: new `v3.6/tts_backends.py` (`TTSBackend` interface,
  `ChatterboxBackend` with zero behaviour change, `IndexTTS25Backend` dual-prompt call shape,
  `select_best_of_n` 4-gate ranking, `energy_envelope_transfer`), wired into
  `layer_dub_pipeline.py` behind `--tts-backend {chatterbox,indextts25}` (default
  `chatterbox`, unchanged) plus `--indextts-emo-alpha`/`--rerank-n`/`--energy-transfer(-strength)`.
  `test_tts_backends.py` passes, 22/22 on CPU (mocked dispatch + pure logic). Real
  IndexTTS-2.5 inference needs a GPU and is not run here.

**Not done in this port**: no CPU scorecard (real ChatterboxTTS) or GPU run for any of the
5 items — every claim above is "CPU-structural / unit-tested", matching how each item is
still described in `HANDOFF.md`. Item 24's own VAD regression (party/dash `bg_0001`/
`party_0002`) is unchanged by this port; it is a structural fix, not a re-verified one.

**Why MINOR**: all five items are additive/corrective behind their own flags (several
default-on, matching `main`'s behavior) and none change `--baseline v3.2`'s reproduction
path, which stays fully disabled for every one of them.

### 1.9.0 — 2026-12-31

**What this is**: syncs in 7 commits (via a merge of `main`) that were real-GPU-verified
earlier in this session but had been sitting unmerged on the side branch
`feat/v3.6-late-line-fix` while this clean-versioning backfill chain (`1.0.0`-`1.8.1`) was
built off the pre-merge `main`. Those commits landed on `main` as PR #49 and are now
brought into this line too, so it isn't missing already-proven work:

- **Item 48 (late-line fix)**: lines whose candidate render overlaps another speaker were
  allowed to run 450ms past their end instead of 150ms; two other checks let long takes slip
  through too. Fixed and wired into `layer_dub_v35.py`; GPU-verified with 0 overlap/late
  violations on real clips, including one that exercises the overlapping-speaker branch.
- **Item 30 (name pronunciation)**: known names (e.g. "Ume Hye-rin") were getting slurred by
  TTS and then failing back-ASR; fixed the respelling used for speech and loosened the name
  check for known names.
- **Item 43 (emotion fusion)**: sad/death-themed lines could still render as a generic
  "fearful"/happy-adjacent emotion from an older polarity-override mechanism that doesn't
  consider topic. Added explicit death/violence-topic detection that forces the correct
  `sad` category; GPU-verified on a real A/B test, including confirming no false positive on
  an unrelated ordinary line.
- **4-bit (NF4) quantized Qwen2.5-7B load**: optional `AUTODUB_LLM_4BIT=1` env-gated path to
  cut LLM VRAM use; off by default, behavior unchanged when unset.

**Why MINOR**: all four are additive/corrective — they fix clearly-wrong prior behavior
without changing any public flag's default meaning (the 4-bit path is opt-in) and don't
break the `v3.2` reproducibility baseline (`HANDOFF.md` item 18).

## How this works

- The `VERSION` file at the repo root holds the version about to be (or just) released,
  e.g. `1.0.0`.
- A PR that is meant to cut a new release bumps `VERSION` and adds a new `### <version>`
  section to the top of the **Versions** list below, following semver: **PATCH** for a
  fix with no behavior change for users, **MINOR** for a backward-compatible feature
  addition, **MAJOR** for a breaking change. The new version must be strictly greater
  than the one it replaces — no skipping back, no re-using a number.
- That PR is checked immediately by `.github/workflows/validate-version.yml`: it fails
  the PR (not just the eventual merge) if `VERSION` isn't plain semver, if no matching
  `### <version>` section exists in this file, or if the version isn't strictly newer
  than the last release — so a bad bump never reaches a release branch in the first
  place.
- On merge to **either `main` or `feature/clean-versioning`**,
  `.github/workflows/release-version.yml` re-runs that same check (in case a PR check
  was bypassed) using the shared `scripts/version_lib.sh`, then creates the git tag
  `app-v<version>` (the `app-v` prefix keeps it unambiguous against the old `v3.x`/
  `exp-*` tags) and publishes a GitHub Release whose notes are that section's text. If
  `VERSION` wasn't bumped (the tag already exists), it does nothing — ordinary commits
  never create spurious tags. Both branches trigger this for different reasons: `main`
  is where ordinary fix/feature PRs land going forward; `feature/clean-versioning` is
  where the historical `v3.2`→`v3.6-rca` backfill (one PR per old tag) lands — see the
  entries below for `1.1.0` onward.
- Exactly one version in this file is marked **Status: current stable** — always the most
  recently released one, unless it was since reverted (then move the marker back to the
  last good version and add a note on the reverted one explaining why).

## Versions

<!-- Newest first. Add new entries directly below this line, above 1.0.0. -->

### 1.17.1 — 2026-12-31

**What this is**: merge of two parallel lines that both branched from 1.16.0 — 1.17.0
(the language-generalization pass below) and 1.16.1 (the documentation-index fix below).
No new behavior beyond what each entry already describes; this entry exists only to mark
the combined tip as current stable.

**Why PATCH**: pure merge, no additional code change.

### 1.16.1 — 2026-12-31

**What this is**: two docs-only fixes. (1) Merging PR #83 (the unification plan doc)
after Phase E's deletion of `pipeline/layer_pipeline/` had already landed accidentally
resurrected a single file at that deleted path — `pipeline/layer_pipeline/
UNIFICATION_PLAN.md`. Moved to `docs/UNIFICATION_PLAN.md`; the resurrected directory is
removed again. (2) Added a full documentation index to `AGENTS.md` — every `.md` file
in the repo, what it's for, and whether it's a living document or a historical record —
plus rewrote the stale "two separate products" section to reflect that
`pipeline/layer_pipeline/` no longer exists. Also adds `AUDIT_LINE_BY_LINE.md`, a new
file-by-file audit checklist template for `src/autodub/` (in progress, not yet filled
in).

**Why PATCH**: docs and a stray-file relocation only, no code behavior change.

### 1.8.2 — 2026-12-31

**What this is**: naming-cleanup refactor of the actively-maintained experimental
pipeline code under `pipeline/layer_pipeline/v3.x/v3.5.3/` (`M`) and
`pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/` (`D`), plus the handful of
dev-session analysis scripts directly under `v3.5.3-dev/`. Every file whose name baked
in a version number or a meaningless numeric prefix (`layer_dub_v34.py`,
`layer_dub_v35.py`, the ~dozen `v353_*.py` / `v352_*.py` / `v35_*.py` modules, and
`analyse_lines_v353.py` / `analyse_v353b.py` / `build_voice_refs_v353.py` /
`dry_run_v353.py` / `make_report_v353.py` / `v353_report_extra.py`) was renamed to a
name that describes what the file actually does, via `git mv` to preserve history. The
v3.6 late-line-fix patcher (`late_line_fix.py:patch_layer_dub_v35_source`) was renamed
to `patch_layer_dub_pipeline_source` to match. `HANDOFF.md`, both `VERSIONS.md` files
and `v3.6/NOTES.md` were updated to the new names. Full old -> new mapping table and
what was verified are in the `refactor/naming-cleanup` PR description.

**Why PATCH**: pure identifier rename with no behavior change — confirmed by running
`pipeline/layer_pipeline/v3.x/v3.6/test_late_line_fix.py` and both
`test_nonverbal_classifier.py` copies (M and D) before and after, all passing
identically, and by `ast.parse`-checking every touched `.py` file. On-disk data-artifact
filenames the renamed scripts read or write (`dry_run_v353.json`, `preflight_v353.log`,
`preflight_v353_report.json`, etc.) were deliberately left unchanged, since those are
behavior, not naming, and changing them would have broken existing box-side caches and
cross-script path assumptions.

**Scope explicitly excluded** (see the PR description for the full reasoning): the
frozen, already-tagged historical snapshots under `v3.1/` ... `v3.5.2/` and `v3.5/`
(each matches its own old `vX.Y` tag; renaming inside a tagged historical release would
misrepresent what that release actually shipped); the one-off, already-applied
`patch_*.py` scripts and `inspect_tmp.py` under `v3.5.3-dev/` (historical records of
patches already applied once, not maintained modules); `FINDINGS.md` (a dated audit
record describing the pre-rename state, left as history); and function/variable-level
identifiers that are dict/JSON-ledger keys or cache-path literals rather than naming
problems (renaming those would risk silently breaking frozen ledger/report JSON for a
debatable clarity gain).

### 1.8.1 — 2026-12-30

**What this is**: corresponds to old tag `v3.6-rca` (commit `233babf`, "Merge v3.6-rca
(PR #46)"): the `HANDOFF.md` document written for Claude's takeover of this project —
docs only, no pipeline code change.

**Why PATCH**: no behavior change at all (documentation-only), so PATCH is the most
honest classification available under semver, even though a docs-only change arguably
wouldn't need a version bump in a stricter scheme. It gets one here because this
backfill's purpose is to give every historical checkpoint its own clean version, with a
one-to-one mapping back to the old tag it replaces.

**This completes the `v3.2`→`v3.6-rca` backfill.** `1.8.1` is the last historical step;
it is marked current stable here. (Real, new work from here — items 24, 25, 28, 31, 41,
42, 43, 49, and so on — targets `main` directly, per the separate "fixes go to main"
decision; it is not part of this backfill chain and does not continue this `1.x`
sequence on `feature/clean-versioning`.)

### 1.8.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.3.5` (commit `b388091`, "Merge v3.5.3.5
(PR #45)"): the non-verbal gate — wordless vocalizations (laughs, etc.) now keep the
original audio instead of being dubbed — handoff item 40.

**Why MINOR**: a feature item per the handoff (new gate/behavior), not a fix. This is
the last of the `v3.5.3.x` sub-series before `v3.6-rca`.

### 1.7.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.3.4` (commit `8910594`, "Merge v3.5.3.4
(PR #44)"): background-line filtering — drops and logs duplicate/garbage/scream lines —
handoff item 44 ("junk background lines are dropped and logged").

**Why MINOR**: a feature item per the handoff (new filtering/logging behavior), not a
fix.

### 1.6.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.3.3` (commit `44af7d6`, "Merge v3.5.3.3
(PR #43)"): wires the name-map and meaning/fact gate into `verify_meaning_batch_v35` —
handoff item 30 ("name map and fact gate").

**Why MINOR**: a feature item per the handoff (new gating behavior, catching
mistranslated names/facts), not a fix.

### 1.5.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.3.2` (commit `096e556`, "Merge v3.5.3.2
(PR #42)"): per-stem level matching (removes the old -19.5 dB floor) plus pitch-distance
telemetry — handoff item 27 ("loudness matched per character's own track").

**Why MINOR**: listed as a feature item in the handoff, not a fix — it changes *how*
loudness matching works per-character, a real behavioral capability addition, even
though the diff itself is small (3 files, ~40 lines). Diff size isn't used as the
MAJOR/MINOR/PATCH signal in this backfill (see `1.3.0`'s note); what the project's own
handoff calls a feature vs. a fix is.

### 1.4.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.3.1` (commit `248090a`, "Merge v3.5.3.1
(PR #41)"): initializes the `v3.5.3` line from `v3.5.2`, adding the full-column
scorecard and the preflight rule (handoff items 29 and 46: "scorecard gate" / "full CPU
scorecard"). This is also where `pipeline/layer_pipeline/v3.x/v3.5.3/` and the
parallel `v3.x/v3.5.3-dev/code/` dev line both begin.

**Why MINOR**: a genuine new capability (the full-column scorecard and a new preflight
check), explicitly listed as a feature item in the project's own handoff, not a fix.

### 1.3.2 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.2` (commit `4cb3af5`, "Merge v3.5.2
(PR #40)"): a silence-hole fix plus gender/split/onset corrections, on top of `1.3.1`.

**Why PATCH**: same reasoning as `1.3.1` — these are defect corrections to existing
`v3.5`-line behavior (silence handling, gender detection, segment splitting, onset
detection), not new capability.

### 1.3.1 — 2026-12-30

**What this is**: corresponds to old tag `v3.5.1` (commit `415e299`, "Merge v3.5.1
(PR #39)"): the Wasim timing rule (the red-mark/early-end detection), directional
debias, and a late-line correction, applied on top of `1.3.0`'s `v3.5` architecture.

**Why PATCH**: these are corrections to `v3.5`'s own behavior (fixing how timing/debias
is enforced), not a new capability surface — no new flag, mode, or pipeline stage is
introduced, so this is a bugfix-class change under this scheme's convention (see
`1.0.0`'s "How this works" note on PATCH vs. MINOR).

### 1.3.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.5` (commit `55886a4`, "Merge v3.5 (PR #38)",
labeled "snapshot"). This is the largest single step in the whole `v3.2`→`v3.6-rca`
history by far (139 files, ~144k lines changed) — it's the real architectural
successor to the `v3.2`-era pipeline: emotion matching, a frozen ledger, threaded
silence-chunking, WavLM-based voice lock, and the per-show character dataset all land
here (`pipeline/layer_pipeline/v3.5/`).

**Why MINOR, despite the size**: semver's MAJOR is reserved for *breaking* changes, not
large ones, and `v3.5` deliberately keeps `--baseline v3.2` working (see `HANDOFF.md`
item 18 and line 156) — the same non-negotiable backward-compatibility rule every other
step in this chain follows. Since nothing is allowed to break under that rule, this
backfill treats raw diff size as not meaningful for the MAJOR/MINOR/PATCH call; only
"does it add a new capability without breaking anything earlier" (MINOR) vs. "is it a
correction with no new capability" (PATCH) matters here.

### 1.2.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.4` (commit `773ef3d`, "Merge v3.4 (PR #37)").
Adds the `v3.4` experimental pipeline snapshot (`pipeline/layer_pipeline/v3.4/`,
`layer_dub_v34.py` and support files) on top of `1.1.0`.

**Why MINOR**: another additive snapshot, same reasoning as `1.1.0` — no behavior change
to anything earlier, `v3.2` reproducibility preserved.

**Audit note**: this version's `layer_dub_v34.py` is an early ancestor of the file that,
much later, ends up duplicated byte-for-byte between the `v3.5.3` and `v3.5.3-dev` trees
(renamed to `layer_dub_base.py` in both places by the `refactor/naming-cleanup` naming
cleanup — see its `VERSIONS.md` entry) — see `FINDINGS.md` §2 for why that duplication
was flagged as a drift risk, not fixed in this backfill.

### 1.1.0 — 2026-12-30

**What this is**: corresponds to old tag `v3.3` (commit `7fdba01`, "Merge v3.3 (PR #36)",
content identical to feature-branch tip `exp-v3.3`). Adds the `v3.3` experimental pipeline
snapshot (`pipeline/layer_pipeline/v3.3/`, `layer_dub_v33.py` and its support files) on
top of the `v3.2`/`1.0.0` baseline.

**Why MINOR**: a new, additive pipeline snapshot — nothing from `1.0.0` was removed or
changed behaviorally, and `1.0.0`'s own `v3.2` reproducibility is untouched (this repo's
own standing rule, `HANDOFF.md` item 18, requires every later version to keep reproducing
`v3.2` — which is why no step in this entire backfill chain is a MAJOR bump: none of them
are allowed to break that baseline by design).

### 1.0.0 — 2026-12-31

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

**Contains**: everything on `main` as of the `v3.2` merge — see
`pipeline/layer_pipeline/v3.2/` for the code, and `HANDOFF.md` line 179 /
`pipeline/layer_pipeline/v3.x/VERSIONS.md` for the original write-up of what `v3.2` is
and why it was the reference point.
