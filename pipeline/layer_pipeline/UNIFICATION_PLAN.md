# AutoDub pipeline unification plan

Status: **planning document, no code moved yet.** This file is the blueprint for the actual
port, to be executed in a later pass (by a different agent/session). It will move or disappear
once that port happens. Produced read-only, in a worktree off `origin/feature/clean-versioning`,
by diffing `src/autodub/` (the shipped CLI/web-UI product) against `pipeline/layer_pipeline/`
(the 447-file experimental pipeline that `ISSUES.md`'s 101 tracked items were fixed against).

The user's decision that this document executes: **reconcile both pipelines into one**, living
inside `src/autodub/`, with **zero version-numbered folders or filenames** anywhere in the
result (no `v3.x`, `v3.5.3`, `_v34`, `_v353`-style names — `AGENTS.md`'s existing naming rule).
Research-only/unproven material goes to `ISSUES/ISSUE-<N>/` for future reference, not into the
real tree. The end state should read as a normal, well-designed production Python package, not
an accretion of experiment folders.

**Top-line finding, stated plainly up front:** this is *not* symmetric. For the product
"skeleton" — translation, mixing/export bus architecture, checkpointing/resume, config/CLI,
timing/placement architecture — `src/autodub` is categorically more mature, and layer_pipeline
contributes little to nothing. For the "hard problems" layer_pipeline's 101 issues were actually
about — voice identity/fingerprinting with post-TTS retry, per-character stem separation,
multi-model emotion fusion, and a handful of specific numeric timing-cap bugs — layer_pipeline
is genuinely ahead and `src/autodub` has real, confirmed gaps. Nobody should walk away from this
plan thinking either side wins everywhere.

---

## 1. Capability-by-capability analysis

### 1.1 ASR / dialogue discovery

**`src/autodub` today:** A mature, integrated stage (`src/autodub/stages/transcribe.py:run_transcribe`,
lines 38-260): WhisperX primary (`_whisperx_transcribe`) with faster-whisper fallback on
CUDA/cuDNN failure, pyannote diarization, internal-pause splitting, hallucination filtering
(`src/autodub/asr/hallucination.py:filter_hallucinated_segments`/`is_hallucinated_segment`,
regex/phrase-list + confidence-threshold guards), vocal-layer classification
(`audio/gating.py:classify_vocal_layers`). Subtitle-first discovery is its own mature subsystem:
`subtitles/discover.py:discover_subtitles` (sidecar + embedded-stream ranking), `subtitles/language.py:verify_cues_language`,
`subtitles/align.py:snap_cues_to_vocals`, `subtitles/crosscheck.py:estimate_cue_offset` (ASR/subtitle
offset cross-check with an `untrusted_cues` lock). `audio/align.py:align_segments_to_vocals` produces
`unsubtitled` vocal regions, but — this is the real gap — **they are only flagged, never re-ASR'd or
promoted into dialogue.**

**`layer_pipeline` today:** `v3.5.3/phases/phase3_dialogue_discovery.py:run()` handles two paths: an
externally-supplied `--dialogues` JSON (with overlap/mixed-speaker-cue splitting via
`split_and_tag_overlaps`/`split_mixed_speaker_cues`), or full audio-only discovery
(`layer_dub_base.py:discover_dialogues_from_vocals` — Silero VAD → language-ID → per-span ASR →
sentence merge → LLM translation). Two capabilities here have no `src/autodub` counterpart at all:
`emotion_and_chunking.py:discover_unsubtitled_bg_speech` (scans VAD gaps for real, uncovered
background speech) + `multi_character_fixes.py:filter_bg_candidates` (rejects
duplicate/garbled/unproven candidates via embedding + separation checks) — maps to ISSUES.md #44;
and a dedicated non-verbal-vocalization classifier, `nonverbal_gate.py:classify`/`split_mixed`
(ISSUES.md #40/#53/#60/#73), which distinguishes zero-word bursts (sighs, screams) from real dialogue
with a "strong signal" gate against false drops.

**Verdict:** Neither side subsumes the other. Keep `src/autodub`'s subtitle-driven discovery and
hallucination guards as the backbone (more rigorous than layer_pipeline's `--dialogues`-JSON
ingestion for the common, subtitle-available case). Port layer_pipeline's **unsubtitled
background-speech discovery and non-verbal-burst classification** as new functions operating on
the `unsubtitled` regions `align_segments_to_vocals` already computes — that is the natural
integration seam, not a rewrite of either side's subtitle logic.

**Target placement:** `src/autodub/discovery/background_speech.py` (port of
`discover_unsubtitled_bg_speech` + `filter_bg_candidates`, decoupled from the LLM dependency it
doesn't structurally need), `src/autodub/discovery/nonverbal.py` (port of `nonverbal_gate.py`).

**Risk:** ISSUES.md #56 (two independent, non-unified nonverbal classifiers in layer_pipeline) was
*deliberately* left unmerged upstream because existing tests encode each classifier's current,
possibly-inconsistent behavior as "correct." Porting either one into `src/autodub` risks silently
picking a winner layer_pipeline's own team declined to pick — flag for human review, don't resolve
it silently during the port.

### 1.2 Translation

**`src/autodub` today:** A full, mature subsystem — `stages/translate.py:run_translate` (242 lines)
orchestrates backend selection (`translate/factory.py:build_translator`: Stub / NLLB /
Local-or-remote-LLM wrapped in a `FallbackTranslator`), VRAM-budget gating (`translate/llm_budget.py`),
per-line caching, condensing-to-window (`translate/base.py:condense_to_window`), a whole-episode
LLM "context pass" with glossary (`translate/context.py:polish_with_context`), and a separate
heuristic-gated "verify/repair" pass (`translate/verify.py`) that only touches lines failing
checks. It also integrates directly with verified subtitle cues (skip-translate when already
target-language).

**`layer_pipeline` today:** One function, `layer_dub_base.py:translate_source_line` — a single
Qwen2.5-7B one-shot LLM call used only inside the no-subtitle discovery path, with a
retry-with-temperature-bump loop and a module-level nonverbal-translation guard. No NLLB, no
batching, no caching, no VRAM gating, no context pass, no verify/repair. None of ISSUES.md's 101
items target translation — confirming it was never layer_pipeline's focus.

**Verdict:** Not close. `src/autodub`'s translation stack is categorically more mature; there is
nothing structural to merge in from layer_pipeline. The only transferable idea is the
nonverbal-translation guard *pattern* (skip translating a line already classified non-verbal) —
implement as an explicit per-segment field check once §1.1's nonverbal module lands, not as a
module-global lock (that pattern was itself flagged as a risk and fixed in layer_pipeline via an
explicit parameter — don't reintroduce the global).

**Target placement:** No change to `src/autodub/translate/*`. Add a one-line nonverbal-skip guard
inside `stages/translate.py`'s per-segment loop when §1.1 lands.

### 1.3 TTS / voice synthesis

**`src/autodub` today:** `tts/factory.py` builds Chatterbox / Chatterbox-Turbo / IndexTTS2 / Edge /
Stub backends. `tts/hybrid.py:HybridExpressiveTTSBackend` routes calm lines to Turbo, high-emotion
lines to IndexTTS2 or Chatterbox. `tts/guard.py` is a **duration/runaway guard only**
(`is_runaway_clip`, `TakeScore`/`pick_best_take`, `tighter_tts_params`, capped at
`MAX_GUARD_RETRIES=2`) — confirmed by grep, it has no fingerprint/identity/cosine logic and no
late-line timing cap anywhere.

**`layer_pipeline` today:** `v3.6/tts_backends.py` (item 49) — `select_best_of_n()`'s 4-gate ranking
(timing → back-ASR → identity → expression-rank) over real candidates, and
`energy_envelope_transfer()`, a genuine duration-preserving RMS-envelope transfer with no
`src/autodub` equivalent. `v3.6/late_line_fix.py` (items 43/48/50/51) — `compute_hard_max_end()`,
`should_accept_hybrid_full_take()`, `identity_rerender_fits_window()`, enforcing a hard
`+150ms` late-tolerance rule even through an identity-driven rerender.

**Verdict:** Backend selection stays `src/autodub`'s (live, tested against real backends;
layer_pipeline's IndexTTS2.5 path was never run on real hardware). Port `select_best_of_n`'s
4-gate *shape* as the target for a new best-of-N selector feeding `tts/guard.py:pick_best_take`
(which today only has a duration gate, no identity or back-ASR gate). Port
`identity_rerender_fits_window()` and the `150ms` constant as a mandatory wrapper around any new
identity-retry call site — **a naive port of the fingerprint gate below, without this wrapper,
reintroduces the exact late-line regression items 48/50/51 already fixed once.** Port
`energy_envelope_transfer` as a new prosody utility.

**Target placement:** `src/autodub/tts/backends/` (existing backend files, renamed location, no
version numbers), `src/autodub/tts/selection.py` (merge of `guard.py` + ported `select_best_of_n`),
`src/autodub/tts/timing_guard.py` (ported late-line logic).

### 1.4 Voice identity & fingerprinting

**`src/autodub` today:** Two non-integrated mechanisms. (1) Gender-gating in `synthesize.py`
(`_line_gender`/`_gender_safe_ref`/`_same_gender_cluster_ref`/`_select_line_refs`) — the thing that
actually runs per line. (2) `stages/speakers.py:VoiceBank` — a real but **hand-built MFCC+F0
fingerprint** (not neural), cosine-matched at `threshold=0.94`, written once per speaker at Stage 3
and **never re-checked per line.** There is no per-line post-TTS identity re-verification anywhere
in `src/autodub`, and no per-character audio-source separation (diarization clusters speakers but
never separates overlapping audio into individual stems).

**`layer_pipeline` today:** `_shared/voice_fingerprint_gate.py` (items 5/41/42) — real WavLM-SV
embeddings, a 3-branch voice-decision policy, and `tts_identity_gate()`: the actual **post-TTS
retry loop** (re-embed rendered audio, cosine-compare to own vs. other characters' fingerprints
with a margin rule, rerender up to `max_retries=2`, ledger PASS/FLAG record). `_shared/char_stems.py`
(item 24) does real per-character SepFormer-based stem separation. Two divergent resolver
implementations exist: M's `voice_reference_resolver.py:build_line_level_res` (operates on shared
raw vocals — a workaround) vs. D's resolver (operates on real separated per-character stems — per
`ISSUES.md` item 98's explicit finding, **D's mechanism is the more correct design**).
`_shared/voice_reference_fallback.py:find_misassigned`/`strong_match` catch low-F0 outliers and
fingerprint-overrides-gender-vote cases `src/autodub` has no equivalent for.
`select_reference()`'s SNR-based double-denoise pass (item 25, "robotic voice" fix,
`MIN_REF_SNR_DB=18.0`) is a concrete quality fix `src/autodub`'s reference-scoring
(`speakers.py`'s RMS/spectral-flux "expressiveness" score) doesn't have at all.

**Verdict:** This is the area with the clearest, most concrete gap in `src/autodub`'s favor of
porting work. Replace `VoiceBank`'s hand-built MFCC vector with the WavLM-SV embedding path, but
keep `VoiceBank.match()`'s cross-episode reuse *behavior*, re-targeted at the new embedding space.
Port `tts_identity_gate()` wholesale as the missing post-TTS retry loop, wired through
`identity_rerender_fits_window()` (§1.3) so it can't reintroduce a late-line regression. **Adopt
D's separated-stem resolution flow as the architectural target, not M's raw-vocals workaround** —
this requires building real per-character stem separation (`char_stems.py`'s approach) into
`src/autodub`, which it does not have today; this is a genuine new capability, not a rename. Port
`find_misassigned`/`strong_match` and the SNR double-denoise pass directly.

**Target placement:** `src/autodub/audio/char_stems.py` (new — per-character separation),
`src/autodub/audio/voice_identity.py` (unified WavLM fingerprinting + registry, replacing
`VoiceBank`), `src/autodub/tts/identity_gate.py` (ported `tts_identity_gate` +
`identity_rerender_fits_window`, called from `synthesize.py`), `src/autodub/audio/voice_reference.py`
(merge of `select_reference`/`resolve_voice_references`/`voice_reference_fallback.py`, replacing
part of `speakers.py`).

**Risks (load-bearing):**
- `MATCH_COS=0.82` is calibrated to layer_pipeline's specific WavLM model and specific show data —
  **do not carry the number forward unchanged.** Likewise `VoiceBank.match()`'s `threshold=0.94` is
  in a different embedding space entirely; neither threshold is comparable to the other, and both
  need re-calibration once one embedding space is chosen as canonical.
- D's `tts_identity_gate` wiring depends on D's own separated-stem rerender plumbing
  (`_make_rerender`/`_rerender`), which does not exist in `src/autodub`. Porting the gate function
  is easy; a working `rerender` callback requires the per-character stem separation to land *first*
  — a real prerequisite-ordering constraint for the phased port below, not a naming detail.
- `res["fingerprints"]`/`res["stems"]` flow through many layer_pipeline function signatures as
  untyped dicts, mutated by convention. Define a real dataclass/schema when porting — don't carry
  the dict-convention forward.
- `settings.use_line_emotion_ref` (src/autodub, single-ref toggle) and layer_pipeline's dual-prompt
  `emo_ref_wav`/`emo_alpha` split are conceptually close but not identical — reconcile explicitly,
  don't silently merge.

### 1.5 Timing / sync

**`src/autodub` today:** A full, modern, rewrite-first system (`src/autodub/sync/`): `engine.py`
(`SyncConfig`, `plan_placements`, `_enforce_gaps_and_overlap`), `frames.py` (frame-accurate
snapping, cut-avoidance), `scenes.py` (scene-cut detection), `turns.py` (ASR-fragment merging),
`rewrite.py`/`length.py`/`variants.py` (rewrite-first duration fitting). This is **not** older or
inferior to layer_pipeline — it has no equivalent at all in layer_pipeline, which only ever
reasons about `placed_start`/`hard_max_end` inside one monolithic phase function.
`engine.py`'s overlap-allowance logic (`allow_overlap`, `_is_foreground`) is a genuine, shipped
mechanism for overlapping speakers, architected at the *placement* layer rather than the
*audio-separation* layer layer_pipeline attacks.

**`layer_pipeline` today:** `late_line_fix.py` (items 48/50/51/69) — `compute_hard_max_end()`
caps a line's end at `ko_end + 0.15s` under the strict rule; item 48 was an `is_overlapping`-checked-
before-`timing_rule` ordering bug that let overlapping lines get a loose `+0.45s` tolerance even
under the strict rule; item 69 was a separate `max()`-vs-`min()` inversion under the legacy rule
that let a take physically overlap the next line's window. `overlap_speaker_split.py` (item 31) is
SepFormer-based per-speaker audio separation for *analysis* input cleanup — complementary to,
not competing with, `src/autodub`'s placement-level overlap allowance.

**Verdict:** `src/autodub.sync.engine`'s placement architecture is canonical and more general —
but it has **no literal fixed-point "never run more than N ms past this line's own source-audio
end" knob**, which is exactly the semantic `compute_hard_max_end`/`LATE_TOLERANCE_S=0.150` encodes.
That's a real, specific gap worth porting as a new named config value, not a wholesale replacement.
`overlap_speaker_split.py` becomes a feature-extraction-time module (feeding
emotion/speaker-embedding), not a timing module — both mechanisms are canonical, for different
jobs.

**Target placement:** Keep `src/autodub/sync/*` as the home; add a `late_tolerance_ms` field to
`SyncConfig` (`engine.py`), applied as an additional ceiling inside `_enforce_gaps_and_overlap`.
New: `src/autodub/sync/overlap_audio.py` (port of `overlap_speaker_split.py`, renamed).

**Risk — do not conflate:** `SyncConfig.min_gap_ms=150` (inter-line gap) and layer_pipeline's
`LATE_TOLERANCE_S=0.150` (lateness past *this line's own* source-audio end) are both coincidentally
"150" but measure different things. The `is_overlapping`-ordering bug (item 48) and the
`max()`/`min()` inversion (item 69) are the two specific landmines to add regression tests against
(layer_pipeline already has `test_late_line_fix.py` — port the test cases, not just the code) when
building the new `late_tolerance_ms` ceiling.

### 1.6 Emotion handling

**`src/autodub` today:** A complete, independently-built stack — `emotion.py` (15-label taxonomy,
different label set from layer_pipeline's own 15 labels — this is a real mismatch, not just a
coincidence of size), `classify_line_emotion()` (lexical-cue + simple acoustic-heuristic fusion,
no model-based category/dims detector at all), `audio/prosody.py` (F0/RMS contour extraction),
`audio/envelope.py:transfer_intensity_envelope` — a production-ready duration-preserving RMS-energy
time-warp. This last one matters: it is **the exact primitive layer_pipeline's own unimplemented
affect-curve research (item 45) says it would need and assumes doesn't exist yet** — confirming
`src/autodub` is already ahead on that specific piece.

**`layer_pipeline` today:** `emotion_fusion.py:fuse_emotion()` — genuine multi-model priority-chain
fusion (SenseVoice owns category, emotion2vec tie-breaks on low confidence, WavLM-dims owns
intensity, with a confidence-gated override: `DIMS_OVERRIDE_MIN_VAL_Z=0.55`, item 65/76's fix for a
previously-unconditional category-flipping bug). `emotion_and_chunking.py:classify_scene_emotions_batch`
is scene-level LLM classification with no `src/autodub` equivalent. The dims acoustic model
(`load_emo_dim_model`, wrapping `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`) is a real
model `src/autodub` has nothing comparable to (only heuristic `score_vocal_arousal`).

**Verdict:** `fuse_emotion()`'s fusion *architecture* (priority chain + confidence gating) is
genuinely more sophisticated than `classify_line_emotion()`'s heuristic blend — port the
architecture, but reconcile rather than replace: `src/autodub`'s 15-label taxonomy and its
TTS-control mapping (`chatterbox_prosody`, `indextts_emotion_vector`) are already wired to this
repo's actual TTS backends and layer_pipeline's taxonomy/mapping isn't a drop-in replacement for
them. The acoustic dims model is worth adding wholesale — it's a real, missing capability, not an
architecture question. `src/autodub`'s RMS-envelope transfer is ahead and stays as-is.

**Target placement:** Keep `src/autodub/emotion.py` + `audio/{prosody,intensity,envelope}.py` as
the base. New: `src/autodub/emotion/fusion.py` (ported priority-chain architecture, reconciled
against `classify_line_emotion`, not replacing it), `src/autodub/audio/emotion_dims.py` (ported
audeering dims-model wrapper).

**Confirmed research-only, not real architecture:** `v3.6/EMOTION_AFFECT_CURVE_RESEARCH.md`
(item 45) — its own header states "research complete, not implemented... nothing in this file has
been coded or tested." No other equally-unproven material was found in the timing/emotion scope;
everything else cited above is live, merged, wired code (though several items — 25, 30, 31, 41,
42, 49 — are tagged "merged-unverified-on-GPU," a verification gap, not a research-only status;
port them, but re-run the same real-GPU-A/B discipline item 43 already got before trusting them).

**Risks (load-bearing):**
- `DIMS_OVERRIDE_MIN_VAL_Z=0.55` is a *separate* tuned threshold from `dims_polarity()`'s own
  `margin=0.35` — both must carry over if the fusion pattern is ported; collapsing them into one
  threshold silently reintroduces the item 65/76 bug.
- Taxonomy mismatch: `src/autodub.emotion.EMOTIONS` and layer_pipeline's 15-label set are
  different lists despite the same size (e.g. "sarcastic"/"determined"/"playful" vs.
  "pleading"/"laughing"/"sighing"). Any fusion port must map through alias/normalization, never
  assume label parity.
- `cfg.timing_rule` string (`"v3.5.1"` vs `"v3.2"`) encodes materially different late-line
  behavior — a unified config needs an explicit enum (e.g. `late_line_policy: "strict"|"legacy"`),
  not a silent default.

### 1.7 Mixing / export

**`src/autodub` today:** `stages/assemble.py:run_assemble` (291 lines) — bleed suppression, cinema
acoustic blend, `audio/mix.py:mix_timeline` (full duck/anchor/SMR-floor mixing across
foreground/background/music/sfx layers), per-layer stem rendering, optional QA repair, SRT export,
loudness resolution, flow reporting, video mux. Backed by a real mixing-bus module set
(`buses.py`, `loudness.py`, `dynamics.py`, `gating.py`, `roomtone.py`, `cinema.py`, `bleed.py`,
`splice.py`, `trim.py`, `ffmpeg.py`, `hwcodec.py`).

**`layer_pipeline` today:** `phases/phase11_mixing_export.py` — exact-timestamp additive stacking
into a single foreground buffer plus a soft limiter. No duck/loudness/bus logic of any kind.

**Verdict:** Not close. `src/autodub`'s mixing-bus architecture is unambiguously canonical; nothing
from layer_pipeline's additive-stack-and-limit approach is worth porting here. No change needed.

### 1.8 Checkpointing / resume

**`src/autodub` today:** `checkpoint.py:CheckpointStore` — real, atomic, fingerprint-aware resume
(`completed_stages`, `mark_complete`, `reset_from`, a mix-only resume path), wired into
`pipeline.py:DubPipeline.run()` and `batch.py` for season-level resume.

**`layer_pipeline` today:** **No real checkpointing/resume exists at all.** `run_pipeline()` runs
phase1→phase12 straight through in one process; a crash in the 902-line synthesis phase means a
full rerun from phase1. This should be said plainly rather than softened.

**Verdict:** No merge needed; `src/autodub`'s `CheckpointStore` is the only real system between the
two. The one adjacent idea worth considering (not a resume mechanism, a different concern) is
layer_pipeline's ledger/freeze audit trail (`_shared/pipeline_ledger.py:PipelineLedger.freeze`/
`check_or_log_conflict`) — tracking *what decision was made and whether a later stage's
observation disagrees*, as a sibling to checkpointing's *what stage finished*. Optional, not
required for the port to succeed.

**Target placement (if pursued):** `src/autodub/pipeline/ledger.py` — new, separate from
`checkpoint.py`, not merged into it.

### 1.9 Config / CLI surface

**`src/autodub` today:** `config.py:Settings` — a full pydantic-settings model (~150+ fields,
env-prefixed, typed Literals), `cli.py` — a full Typer app (`dub`/`batch`/`serve`/...) with ~60
documented flags mapped 1:1 into `Settings`, consumed identically by the CLI, batch runner, and web
server (`server/app.py`/`jobs.py`).

**`layer_pipeline` today:** A flat `argparse.ArgumentParser` (~35 flags) with no typed model, no
env-var layer, no `.env` support, no web UI — `args` (a raw Namespace) flows directly into
`resolve_baseline_config(args)`.

**Verdict:** Not close; `src/autodub`'s config system is unambiguously canonical, no change needed.
The one pattern worth noting (not urgent, no issue demands it) is layer_pipeline's
`baseline_compat.py:resolve_baseline_config()` tri-state-default preset pattern (`--baseline v3.2`
cascades defaults across a dozen flags only where the caller left them `None`) — a reasonable
template if `src/autodub` ever wants a `--profile fast|quality`-style preset flag.

### 1.10 Orchestration / phase-boundary architecture (cross-cutting)

layer_pipeline's `phases/` split (item 85, PR #79) broke a 1400+-line monolith into one file per
phase, each reading/writing a shared `PipelineContext(SimpleNamespace)` — a **plain attribute bag**,
by its own docstring's admission, specifically so phase boundaries don't need a fixed schema. This
is the same "module-global mutable state passed by convention" problem the original monolith had,
just relocated from bare globals to `ctx.whatever = ...` assignments. `src/autodub`'s existing
`stages/` pattern avoids this: `DubPipeline.run()` keeps an explicit, narrow `artifacts: dict`
accumulator, each stage function takes explicit typed parameters, and state crosses stage
boundaries mainly via files on disk, loaded back by name.

**Explicit conclusion: `phases/`'s file-per-concern *layout* is a reasonable thing to imitate; its
`ctx.*` SimpleNamespace state-passing mechanism is NOT and should not be copied.** The unified
`src/autodub/pipeline/` package should use one-module-per-concern (matching §2's tree below) but
keep `src/autodub`'s existing explicit-params/dict-or-file-artifacts discipline, not
layer_pipeline's attribute bag.

---

## 2. Proposed final tree layout (target state, after all phases land)

```
src/autodub/
├── cli.py, config.py, pipeline.py, batch.py, checkpoint.py   # unchanged, canonical
├── server/                                                    # unchanged
├── asr/                                                       # unchanged (hallucination.py etc.)
├── subtitles/                                                 # unchanged (discover/align/crosscheck/...)
├── discovery/                 # NEW — audio-only discovery beyond subtitles
│   ├── background_speech.py       # ported: discover_unsubtitled_bg_speech + filter_bg_candidates
│   └── nonverbal.py                # ported: nonverbal_gate.classify/split_mixed
├── translate/                                                  # unchanged
├── audio/
│   ├── (existing: mix, buses, loudness, dynamics, gating, roomtone, cinema, bleed,
│   │    splice, trim, io, ffmpeg, hwcodec, prosody, intensity, envelope, pitch,
│   │    diarize, speaker_age, speaker_eval, speaker_evidence, neural_gender, face_gender,
│   │    align, vad, qa — all unchanged)
│   ├── char_stems.py           # NEW — per-character stem separation (ported from char_stems.py)
│   ├── voice_identity.py       # NEW — WavLM-SV fingerprint registry (replaces VoiceBank's MFCC)
│   ├── voice_reference.py      # NEW — reference selection/resolution/fallback (merges speakers.py pieces)
│   ├── overlap_audio.py        # NEW — SepFormer overlap-window cleanup (ported overlap_speaker_split.py)
│   └── emotion_dims.py         # NEW — audeering dims-model wrapper
├── emotion.py                                                  # unchanged (taxonomy + TTS-control mapping)
├── emotion/
│   └── fusion.py                # NEW — ported priority-chain fusion, reconciled with emotion.py
├── sync/
│   ├── (existing: engine, frames, scenes, pauses, turns, rewrite, length, variants — unchanged)
│   └── engine.py                # MODIFIED — add SyncConfig.late_tolerance_ms ceiling
├── tts/
│   ├── backends/                # MOVED — chatterbox.py, chatterbox_turbo.py, indextts2.py, edge.py, stub.py
│   ├── selection.py             # NEW — merge of guard.py + ported select_best_of_n 4-gate ranking
│   ├── timing_guard.py          # NEW — ported identity_rerender_fits_window + 150ms constant
│   ├── identity_gate.py         # NEW — ported tts_identity_gate post-TTS retry loop
│   ├── hybrid.py, cache.py, parallel.py, factory.py, base.py, beats.py   # unchanged
├── stages/
│   ├── transcribe.py, translate.py, speakers.py, synthesize.py, assemble.py, qa.py, extract.py
│   │   # unchanged entry points; synthesize.py gains call sites into identity_gate.py/timing_guard.py/selection.py
```

No `v3.x`, `v3.5.3`, `_v34`-style name appears anywhere above.

---

## 3. Proposed port sequencing

Each phase is independently testable and mergeable against `feature/clean-versioning`, same
pattern as this session's restructure passes (#75/#76/#78/#79).

- **Phase A — Voice identity & stems.** Port `char_stems.py` → `audio/char_stems.py`; build the
  WavLM-SV `voice_identity.py` registry (re-calibrating `MATCH_COS` against `src/autodub`'s own
  pipeline, not carrying `0.82` or `0.94` forward unchanged); port `voice_reference_fallback.py`'s
  `find_misassigned`/`strong_match` and the SNR double-denoise pass into `voice_reference.py`.
  Testable in isolation against `stages/speakers.py`'s existing test fixtures. **This phase must
  land before Phase B**, since the identity-gate rerender callback needs real per-character stems
  to exist.
- **Phase B — TTS backend + synthesis.** Port `select_best_of_n`'s 4-gate shape into
  `tts/selection.py`; port `identity_rerender_fits_window` + the 150ms constant into
  `tts/timing_guard.py`; port `tts_identity_gate` into `tts/identity_gate.py`, wired through the
  timing guard; wire all three into `stages/synthesize.py`'s per-line call sites. Port
  `energy_envelope_transfer`.
- **Phase C — Timing/sync + emotion fusion.** Add `SyncConfig.late_tolerance_ms` to
  `sync/engine.py`, with the item-48/item-69 regression tests ported alongside it. Port
  `overlap_speaker_split.py` → `audio/overlap_audio.py`. Port `fuse_emotion`'s architecture into
  `emotion/fusion.py`, reconciled against `emotion.py`'s taxonomy via explicit alias mapping. Port
  the audeering dims-model wrapper into `audio/emotion_dims.py`.
- **Phase D — Discovery + orchestration wiring.** Port `discover_unsubtitled_bg_speech`/
  `filter_bg_candidates` → `discovery/background_speech.py`; port `nonverbal_gate.py` →
  `discovery/nonverbal.py` (flagging item #56's two-classifier ambiguity for human review rather
  than resolving it); add the nonverbal-skip guard to `stages/translate.py`. Wire everything from
  Phases A-C into `pipeline.py`'s stage sequence end-to-end.
- **Phase E — Decommission.** Delete `pipeline/layer_pipeline/` and any `src/autodub/stages/`
  code it replaced; move `v3.6/EMOTION_AFFECT_CURVE_RESEARCH.md` and any other confirmed
  research-only material into `ISSUES/ISSUE-45/` (and equivalent `ISSUE-<N>/` folders) rather than
  deleting it outright.

Each phase should get a real GPU A/B verification pass before being trusted as "proven" — several
of the items being ported (25, 30, 31, 41, 42, 49) are themselves still
"merged-unverified-on-GPU" on the layer_pipeline side; don't let the port silently upgrade their
confidence level without that check.

---

## 4. Summary of what's genuinely research-only

Only one item found in this pass: `pipeline/layer_pipeline/v3.x/v3.6/EMOTION_AFFECT_CURVE_RESEARCH.md`
(ISSUES.md item 45) — explicitly "research complete, not implemented," nothing coded or tested.
Move to `ISSUES/ISSUE-45/` for future reference. No other material in the capability areas
reviewed was found to be similarly unproven; everything else cited in this plan is live, merged,
wired code (modulo the "merged-unverified-on-GPU" caveat above, which is a verification gap, not a
research-only status).
