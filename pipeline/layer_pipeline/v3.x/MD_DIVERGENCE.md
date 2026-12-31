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
| Item 31 — SepFormer-based overlapping-speaker audio separation (`overlap_speaker_split.py`, v3.6) | M imports `overlap_speaker_split as ovsplit` (line 35) and calls `ovsplit.split_all_overlap_groups(...)` (line 657) when `--overlap-speaker-split` is set or `cfg.baseline != "v3.2"` | No `overlap_speaker_split`/`ovsplit` reference anywhere in D's entry point. |
| Items 41/42 — voice-order rule + bounded fingerprint identity-retry gate | M calls `vr353.build_line_level_res(snapped, voice_bank, vocals_mono)` (line 924) — the items 41/42 adapter in `voice_reference_resolver.py` that exists **only in M's copy** of that file (see that file's own divergence note) — and implements the item 42 "at most 2 re-renders" bounded retry gate (lines ~1777+). | No `build_line_level_res` call, no items 41/42 markers, no bounded-retry gate matching this description found in D's entry point. |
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
