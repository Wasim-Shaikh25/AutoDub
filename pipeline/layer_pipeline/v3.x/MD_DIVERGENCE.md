# layer_dub_pipeline.py: M line vs D line divergence map

This document exists so a future pass (or a human) does not have to re-diff a ~2,300-line file
from scratch. It covers only the main pipeline entry point:

- M: `pipeline/layer_pipeline/v3.x/v3.5.3/layer_dub_pipeline.py` (2,220 lines)
- D: `pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/layer_dub_pipeline.py` (2,309 lines)

**This pass does NOT merge these two files.** That is effectively item 85 (monolith breakup)
territory — too large/risky to combine with the `_shared/` module consolidation done alongside
this document (ISSUES.md #88/#89). This is a map, not a merge.

Method: structural diff (import list, `def` list, `argparse` flags) plus targeted `grep` for
each feature/item number mentioned in `HANDOFF.md` / `ISSUES.md`, cross-checked against the
actual wiring in both files (not just comments). Line numbers below are current as of this pass
and will drift as the files change.

## Features wired into M but NOT into D's entry point

| Feature | Evidence in M | Status in D's entry point |
|---|---|---|
| Item 31 — SepFormer-based overlapping-speaker audio separation (`overlap_speaker_split.py`, v3.6) | M imports `overlap_speaker_split as ovsplit` (line 35) and calls `ovsplit.split_all_overlap_groups(...)` (line 657) when `--overlap-speaker-split` is set or `cfg.baseline != "v3.2"` | No `overlap_speaker_split`/`ovsplit` reference anywhere in D's entry point. **Update (restructure/split-pipeline-entrypoint, ISSUES.md #98 re-check): this is not a gap in coverage, it's a different existing mechanism.** D already cleans the analysis window for an overlapping line with its own, older `fx353.plan_clean_windows()` / `fx353.separate_two_speakers()` path (search D's Phase 5 for `v353_win_plan`/`v353_an_mode`) before M ever grew item 31's SepFormer-based `overlap_speaker_split.py`. Both solve the same problem ("never measure gender/F0/speaker identity on a mixed overlap window") with different separation backends. Porting item 31 into D would mean running BOTH mechanisms on the same region with no reconciliation rule for when they disagree — a design decision, not a mechanical port. Left open. |
| Items 41/42 — voice-order rule + bounded fingerprint identity-retry gate | M calls `vr353.build_line_level_res(snapped, voice_bank, vocals_mono)` (line 924) — the items 41/42 adapter in `voice_reference_resolver.py` that exists **only in M's copy** of that file (see that file's own divergence note) — and implements the item 42 "at most 2 re-renders" bounded retry gate (lines ~1777+). | No `build_line_level_res` call, no items 41/42 markers, no bounded-retry gate matching this description found in D's entry point. **Update (restructure/split-pipeline-entrypoint, ISSUES.md #98 re-check): D already implements the functional requirement, just not under these names.** D resolves voice references straight from its real separated per-character stems (`vr353.resolve_voice_references` on `v353_char["stems"]`, no `build_line_level_res` shim needed because D never had M's "share the raw vocals as every character's stem" problem to work around), looks each one up against the show dataset via `vfp353.lookup_dataset_fingerprint`/`decide_line_voice` (same module M's items 41/42 use), and gates a cloned line's identity with `vfp353.tts_identity_gate(..., rerender=_rr, max_retries=2)` (D's `_make_rerender`/`_rerender`, around line 2093) — the same "at most 2 re-renders, each must still fit the timing window" rule as M's item 42, built directly against D's own stem/rerender plumbing instead of M's. Porting M's `build_line_level_res`-based version in on top would duplicate an already-working, arguably more correct (real separated stems, not raw vocals) mechanism. Left open. |
| Item 49 — optional IndexTTS-2.5 TTS backend via `tts_backends.py` (v3.6) | M imports `tts_backends as v36tts` (line 45), exposes `--tts-backend`, `--tts-emotion-weight`, `--tts-best-of-n`, `--tts-energy-transfer` CLI flags, and wires `v36tts.build_backend`, `v36tts.select_best_of_n`, `v36tts.energy_envelope_transfer`, `v36tts.CandidateMetrics` into the synthesis path (lines ~1267-1330+). | D's entry point still only has the pre-item-49 "is IndexTTS2 installed" benchmark stub (line 186 area) with no `tts_backends` import and no real alternate-backend wiring. Confirms ISSUES.md #98 for item 49. |
| v3.6 hard late-line prevention (`late_line_fix.py`) | M imports `late_line_fix` (line 41) and uses `identity_rerender_fits_window()` from it. | No `late_line_fix` reference in D's entry point. |

## Features wired into D but NOT into M's entry point

| Feature | Evidence in D | Status in M's entry point |
|---|---|---|
| Full per-character stem pipeline (item 24), end to end | D builds stems (`cs353.build_character_stems`, line 509), analyses them per character (`cs353.analyse_character_stems`, line 951), resolves voice references **from the separated per-character stems** via the generic path (`vr353.resolve_voice_references`, line 1024), and stacks the final mix from per-character dub stems (`cs353.stack_final_mix`, line 2201). D also auto-forces `args.char_stems = True` under some condition (line 361). | M's entry point only runs item 24's "STEP 1: per-character source stems" — it builds and saves stem files via `char_stems.py` behind `--char-stems` (around line 1071-1080+) as a side artifact, but voice reference resolution still goes through the non-separated `build_line_level_res` path (items 41/42 adapter, see above) rather than through the separated-stems `resolve_voice_references`/`build_character_dub_stems` path. M's item 24 wiring is a documented *building* step only, not a full build→analyze→resolve→stack pipeline. |
| `line_assignment.py` based line-to-character assignment | D imports `from line_assignment import assign_lines as _assign353` (line 978). | M has no `line_assignment` import or equivalent call; M-only file list confirms `line_assignment.py` exists only under `v3.5.3-dev/code/`. |
| `emotion_text_override.py` | D imports `import emotion_text_override as em353` (line 1269) and records an `"emotion_text_override"` field (line 1309). | M has no `emotion_text_override` import; confirmed D-only file. |

## ISSUES.md #98 status after this pass (items 31 / 41-42 / 49 not ported to D line)

`_shared/` consolidation (this pass) moved 7 modules that were byte-identical between the lines
into one location; it did **not** change any entry-point wiring, since that was explicitly out
of scope (see "This pass does NOT merge these two files" above). So:

- **Item 31 (overlap_speaker_split) — still open for D.** The `overlap_speaker_split.py` module
  itself lives under `v3.x/v3.6/`, already a single shared file imported by path by whichever
  entry point wants it (`sys.path.insert(0, .../v3.6)`); it was never duplicated, so there is no
  "module" gap to close. The gap is specifically that D's entry point never calls it. Still open.
- **Items 41/42 (voice-order + fingerprint retry) — still open for D.** `build_line_level_res()`
  lives only in M's copy of `voice_reference_resolver.py`, which is a genuinely diverged file
  (not consolidated — see that file's own divergence note) specifically because it was written
  against M's non-separated-stems data model. Not ported, and not closed by this pass.
- **Item 49 (IndexTTS-2.5 backend) — still open for D.** `tts_backends.py` (v3.6) is a separate,
  already-single-copy module; the gap is D's entry point never importing/calling it. Not ported,
  and not closed by this pass.

All three gaps are specifically in the entry-point file's own wiring (import + call sites), which
this pass explicitly does not touch. **None of items 31/41-42/49 were closed as a side effect of
the `_shared/` consolidation** — they remain exactly as open as before, now just precisely mapped
above instead of requiring a fresh 2,300-line diff.

### Re-checked during restructure/split-pipeline-entrypoint (ISSUES.md #85/#98)

While splitting M's entry point into `phases/` for item 85, re-read D's equivalent sections to
check whether items 31/41-42/49 were now low-risk to wire into D (the underlying modules are
shared, not duplicated, since the `_shared/` pass above). Verdict: **items 31 and 41/42 are not
actually missing coverage in D** — see the updated table rows above. D solves the same two
problems ("clean analysis audio for an overlapping line" / "gate a cloned voice's identity with
a bounded rerender budget") with its own, already-working mechanisms
(`fx353.plan_clean_windows`/`separate_two_speakers`; `vfp353.tts_identity_gate(..., max_retries=2)`
on real separated stems) that predate or parallel M's item 31/41-42 code. Wiring M's versions in
on top would not close a gap, it would create two competing implementations of the same decision
with no rule for which one wins — exactly the kind of ambiguity to flag rather than force, so
both stay open, now with the *reason* on record instead of "not ported yet".

**Item 49 (IndexTTS-2.5 backend) is the one item of the three that still looks like a genuine,
not-yet-ported gap** rather than a parallel-design case — D's `eval_candidate_v35` has no
backend-selection abstraction at all (no `v36tts` import, no `--tts-backend` flag), and its
`engine_used`/`chosen_tts`/synthesis call shape is structurally close enough to M's that the same
`_synth_with_indextts25_or_fallback`-style wrapper this pass's M-side work left untouched would
plausibly drop in with a small, mechanical diff. It was **not** attempted in this pass: D has no
entry-point wiring regression tests at all (unlike M, which has the `test_*_wiring_v36.py` suite
this pass had to update for the `phases/` split — see VERSIONS.md), so a mistake here would have
no automated guard, and verifying ~2,300 unfamiliar lines by hand under this pass's own time
budget was not realistic to do safely alongside the M-side restructuring + #83/#84 fixes. Left
open; a future pass porting item 49 into D should add a D-side wiring test first, mirroring
M's pattern, before or alongside the port.

## Also worth noting for a future merge pass

- D carries its own `line_assignment.py` and `emotion_text_override.py` that M has no equivalent
  of at all (not a "not ported" gap — these may be D-specific design choices; divergence reason
  not determined from this pass, flagging for human review before assuming they should be
  ported to M).
- M's item 24 wiring and D's item 24 wiring are NOT simply "M is missing a call" — they reflect
  two different design points (M: build-stems-as-side-artifact; D: build→analyze→resolve→stack
  fully wired into voice selection and final mixing). Reconciling them is a design decision, not
  a mechanical port, and should be scoped as part of the eventual monolith-breakup / entry-point
  merge (item 85 territory), not bundled into a quick fix.
