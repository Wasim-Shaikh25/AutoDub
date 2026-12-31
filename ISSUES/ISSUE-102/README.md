# ISSUE-102 — `char_stems.py`/`overlap_audio.py` ported but not wired into the live pipeline

Status: **real, tested code; genuinely orphaned by design; open.** This is not research-only
material (it is not "unproven" in the sense items 7/13/14/45 are) — it is working, ported,
unit-tested production code in `src/autodub` that simply has no caller in the real per-line
pipeline flow yet. Filed as its own tracked item during Phase E (final phase of
`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, now itself deleted — see `VERSIONS.md`'s 1.16.0
entry) because it is the one capability-port gap found at the "last line of defense before
deletion" check, and needs to stay visible after `pipeline/layer_pipeline/` (its original
source) is gone.

## What exists today

- `src/autodub/audio/char_stems.py` — Phase A (`VERSIONS.md` 1.12.0) port of
  `pipeline/layer_pipeline`'s per-character stem separation (speech-activity detection,
  WavLM-SV window clustering, SepFormer overlap-region separation, stem
  assembly/pruning/merge). Real, unit-tested (`tests/test_char_stems.py` if present, or the
  Phase A test suite notes).
- `src/autodub/audio/overlap_audio.py` — Phase C (`VERSIONS.md` 1.14.0) port of
  `overlap_speaker_split.py` (ISSUES.md item 31), reusing `char_stems.py`'s SepFormer
  loader/cache rather than a second independent one. Unit-tested in
  `tests/test_overlap_audio.py` (3 tests skip when `speechbrain`/`torch`/`librosa` are absent,
  matching CI, rather than silently passing).
- `ISSUES/ISSUE-102/MULTI_CHAR_STEMS_DESIGN.md` — the original design document for
  `char_stems.py`'s approach (moved here verbatim from
  `pipeline/layer_pipeline/v3.x/v3.5.3-dev/MULTI_CHAR_STEMS_DESIGN.md`), kept as reference for
  whoever eventually wires this in — it describes the extract -> analyse individually -> dub
  per character -> stack pipeline shape in more design-level detail than either module's own
  docstring.

## Why neither is called from `stages/` or `pipeline.py`

Confirmed by Phase D's own orphan audit (`VERSIONS.md` 1.15.0) and re-confirmed independently
during Phase E's pre-deletion checklist: both modules are built and tested, but never imported
by any `stages/*.py` file or `pipeline.py`. This was a **deliberate, documented** choice, not an
oversight — `overlap_speaker_split.py` (the `layer_pipeline` source for both modules) is itself
still tagged "merged-unverified-on-GPU" in `UNIFICATION_PLAN.md` section 3's own risk note, and
wiring a GPU-heavy, unverified stem-separation call path into the main per-line flow without
that verification first is exactly the mistake the plan's own discipline warns against.

## What a future wiring pass needs to do

1. Get a real GPU A/B verification pass on `char_stems.py`'s separation quality and
   `overlap_audio.py`'s orchestration, per the same discipline item 43 (emotion fusion) already
   got (`VERSIONS.md`'s PR #86/#code107868 real A/B GPU verification entry) — this item has not
   had that pass yet.
2. Decide the actual call site: per `UNIFICATION_PLAN.md` section 1.5's verdict,
   `overlap_speaker_split.py`/`overlap_audio.py` is a **feature-extraction-time** module (feeding
   emotion/speaker-embedding quality), not a timing module — the natural call site is during
   Stage 2/3 (`stages/transcribe.py` or `stages/speakers.py`), cleaning up overlap-window audio
   before fingerprinting/emotion analysis runs on it, not inside `sync/engine.py`'s placement
   logic (which already has its own, different overlap-allowance mechanism, `allow_overlap`).
3. `char_stems.py`'s real per-character stem separation is the prerequisite Phase A's own PR
   description flagged for "D's separated-stem resolution flow" (`UNIFICATION_PLAN.md` section
   1.4) — wiring it in is also the blocker for ever adopting that architecture over the current
   `voice_reference.py`'s raw-vocals-based resolution (Phase A's own documented scope cut).
