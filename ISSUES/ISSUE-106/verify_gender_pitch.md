# ISSUE-106 — verify_gender_pitch: root-cause audit vs main's mechanisms

Scope: the three defect classes the owner flagged after watching the first
session-1 dubbed video (`dense.dubbed.mkv`, K2 10-min dense window, ko→en,
`--tts chatterbox-turbo --translator nllb --pick-dense-window 600`):

1. timestamp/layer check — "the check layer where we check target dub against
   original by timestamp so frames match correctly"
2. gender recognition — voices sounding wrong gender for characters
3. character pitch — pitch sounding wrong

(The other session-1 defects in `ISSUES.md` #106 — echo/double dialogue, Korean
leak-through, grinding bg artifact — are audited separately; this file covers
only the three above.)

Method: current code read on `fix/audit-followups` under `src/autodub/`; old
mechanisms read via `git show origin/main:experiments/layer_pipeline/...` —
primarily `v3.x/v3.5.3/layer_dub_v35.py` (the live pipeline), `layer_dub_v34.py`
(shared models), `v3.5.3-dev/code/v353_*.py` (voice order + fixes), and
`v3.5.3-dev/code/compare_metadata_v35.py` (the per-line scorecard — the file
`ISSUES/ISSUE-105/scorecard.py` calls "compare_timing_report"; the on-disk name
on main is `compare_metadata_v35.py`, no `_shared/compare_timing_report.py`
exists). Every claim below carries `file:line` on both sides.

---

## Symptom 1 — timestamp / layer check ("check target dub vs original by timestamp")

### Mechanism on main

Two layers, both real:

- **During the dub (pre-stack verification, `v3.5.3/layer_dub_v35.py`):**
  - Per TTS *candidate*, inside the scoring loop: `end_delta_ms`,
    `within_150ms` (±150 ms of `ko_active_end`), `unfilled_gap_ms`,
    `late_ms`, `crosses_next` (`pl_en > next_boundary − 0.02` for
    non-overlapping lines), `gate_cut`, `gate_timing`, `gate_end`
    (~L1275–1286). These feed `score_candidate_v32` — timing is a *candidate
    selection* input, not just a report (~L1303–1330).
  - Step-8 metadata check after the winning take: `en_minus_ko_onset_ms`
    (placed_start − **detected vocal onset**), `en_minus_sub_onset_ms`
    (placed_start − **subtitle cue start**), `gate_no_early_onset`
    (`en_minus_ko_onset_ms >= −50`), `internal_silence_ms < 80`, then
    `pre_stack_verified` = meaning ∧ back-ASR ∧ gender ∧ timing ∧ trunc ∧
    no-internal-silence ∧ no-early-onset ∧ UTMOS ≥ 3.4 ∧ emo_pass (~L1725–1742,
    recomputed ~L1852–1856, counted at L2008).
  - Global non-overlap re-check after all lines: `crosses_next` if placed_end
    passes the next line's *placed* start or its *cue* start by >5 ms
    (~L1858–1868) — note this counts cross-speaker spills, not just same-speaker.
  - `SPLIT-MIXED-SPEAKER` earlier (~L303–340): a merged cue is split when
    per-cue `w2v_gender` or f0 flips — gender/timestamp correctness enforced
    *upstream* of placement.
- **Post-hoc (`v3.5.3-dev/code/compare_metadata_v35.py`, also at `v3.5.3/`):**
  the per-line scorecard — reads the report JSON + stems, re-checks per line:
  `within_150ms` strict + Wasim early-end pass (start ≤150 ms, not late, no
  cross, meaning complete → pass but **red-marked UNFILLED** gap in ms),
  `TIMING_LATE` >150 ms, `OVERLAP`/`crosses_next`, `EARLY_ONSET` <−50 ms,
  `INTERNAL_SILENCE` ≥80 ms, plus MEANING/BACK_ASR/GENDER/TRUNC/AGE/EMOTION/
  ROBOTIC-UTMOS/PITCH_DISTANCE columns (~L60–115). This is the "check layer"
  the owner remembers — it ran **after** the dub, over persisted per-line
  measurements.

### Mechanism now (`src/autodub`)

- **Placement-time enforcement — wired, runs during the dub:**
  - `original_start/end` = VAD-aligned "true speech bounds" from
    `align_segments_to_vocals` (`stages/transcribe.py:174-179`;
    `sync/engine.py:254` comment: "clip.start/end are true speech bounds").
  - `sync/engine.py:235-336` `plan_placements` anchors `placed_start` to the
    line's own onset minus ≤`max_borrow_before_ms`=250 ms of borrowed silence;
    `sync/engine.py:343-465` `_enforce_gaps_and_overlap` clamps placed_end by
    neighbour-gap `max_end` and by the late-tolerance ceiling
    `compute_hard_max_end` (`tts/timing_guard.py:51-86`,
    `LATE_TOLERANCE_S=0.150`, strict rule — the ported `late_line_fix.py`).
    This **enforces** frames-match during synthesis — stronger than a report.
  - `tts/identity_gate.py:100-118` + `timing_guard.fits_available_window`:
    identity rerenders are rejected if they would blow the window/late budget.
- **Post-mix audit — wired, runs during the dub when `qa_repair` is on**
  (default True, `config.py:149`; invoked `stages/assemble.py:170-183`):
  - `audio/qa.py:68-114` `audit_segment_sync` re-measures every line's
    `placed_start/end` vs `original_start/end`: `start_drift_s`,
    `end_overrun_s`, same-speaker `overlap_s` >0.02 → `qa_report["sync"]`.
  - `audio/qa.py:268-269, 309-312` `compare_vocal_layers` turns
    |drift|>0.25 s (`SYNC_DRIFT_FAIL_S`, qa.py:26) or overrun>0.35 s
    (`SYNC_OVERRUN_FAIL_S`, qa.py:27) into `start_drift`/`end_overrun` reasons →
    `needs_resynth` (qa.py:343-353) → `stages/qa.py:470-599` resynthesizes and
    re-splices the take.
- **The column scorecard** exists only as `ISSUES/ISSUE-105/scorecard.py`
  (draft, self-test green) — a view over `stage5/sync_report.json`,
  `stage6/qa_report.json`, `stage2/speaker_evidence.json` reproducing all 13
  main columns incl. PM150/UNFILLED/TIMING_LATE/EARLY_ONSET. **Nothing in the
  pipeline runs it** (`grep` shows no imports outside the ISSUES folder).

### Deltas that matter

1. **The audit checks the *decision*, not the *rendered audio*.**
   `audit_segment_sync` compares timestamps stored in `sync_report.segments`;
   nothing measures the actual audio onset or silence holes inside the placed
   window of the finished `fg` stem. Main's `internal_silence_ms` (≥80 ms
   digital-silence holes inside the placed audio) and `pauses_ms`
   (`simulate_placement_with_natural_pause`) partially covered that; current
   code has no equivalent — `audio/trim.py` computes trims but does not persist
   gap sizes (scorecard.py marks INTERNAL_SILENCE `n/a` with exactly this
   reason, `_GAP_REASONS` L464). **If the owner hears frames mismatch while the
   report looks clean, this unmeasured layer is the first suspect.**
2. **Audit thresholds sit above the engine's own caps, so they nearly never
   fire.** Drift can only be `−borrowed_before` ∈ [−250 ms, 0] by construction
   and the fail bound is |250 ms|; overrun is engine-capped at +150 ms yet the
   QA fail bound is +350 ms. The check can only catch a catastrophic placement
   bug the engine already prevents — it is effectively a sanity report.
   Main's `EARLY_ONSET` (<−50 ms) has **no current equivalent**: a
   natural-mode borrow placing dubbed speech up to ~250 ms *before* the
   original vocal onset passes both engine and audit silently.
3. **Overlap check is same-speaker only** (qa.py:94-103) vs main's any-direction
   `crosses_next` >5 ms incl. cue-boundary comparison (`en_minus_sub_onset_ms`
   has no current equivalent — subtitle cue times are never compared).
4. **The repair cannot fix placement.** `needs_resynth` on `start_drift`/
   `end_overrun` re-renders audio and re-splices at `fitted_item["start"]`
   (`stages/qa.py:497-567`) — the placed window is never re-decided, so a real
   placement error is reported, never corrected. (`rejected_overlap` only stops
   the repair making things worse.)

### Verdict

**Still present and wired — but different in coverage and calibration, plus the
report layer the owner remembers is unwired.** Placement-time enforcement
(onset anchor + 150 ms late cap) is arguably stronger than main's. The post-hoc
check runs (`qa_repair=True`), but: decision-timestamp-only measurement,
looser fail bounds, no early-onset gate, no subtitle-cue delta, no rendered-
audio onset/silence-hole measurement, and resynth cannot move placement. The
full per-line scorecard is an ISSUE-105 draft nothing executes.

### Suggested fix home (ISSUES/ staging only — no `src/` ports from this audit)

- `ISSUES/ISSUE-105/scorecard.py` — already the check-layer replacement; what
  it needs is a *runner* (e.g. a `stage6.6` hook or batch step that executes
  `build_scorecard` on the work_dir and persists `scorecard.json` next to
  `qa_report.json`). Timing/PM150/EARLY_ONSET/UNFILLED columns would light up
  immediately on a real run's existing reports.
- `ISSUES/ISSUE-106/` (this folder) — draft a **rendered-onset audit**: measure
  actual audio onset + internal silence inside each placed window on the
  `dubbed_fg_vocals` stem (the measurement `internal_silence_ms`/`en_minus_
  ko_onset_ms` made on main), since that is the only check that can see the
  class of frame mismatch audible in a finished video. Also draft the
  early-onset bound (−50 ms) as a QA flag on `start_drift_s < −0.05`.
- Do **not** loosen/tighten `SYNC_DRIFT_FAIL_S` blindly — first record whether
  the owner-heard mismatch lives in (a) placed timestamps, (b) audio-onset
  inside the window, or (c) borrow-early placement; each has a different fix.

---

## Symptom 2 — gender recognition ("voices sounding wrong gender")

### Mechanism on main

- **Per-line source gender**, fused from two estimators on the
  SepFormer-separated single-speaker stream (`layer_dub_v35.py` ~L637–661):
  `ac_g` = acoustic-f0 gender (`analyze_voice_features`), `w2v_g`/`w2v_conf` =
  neural `predict_age_gender` (`layer_dub_v34.py:409-428` — wav2vec2 with a
  **3-class** F/M/child head + age regression). Fusion: agree→use; ambiguous
  f0 band 150–185 Hz + w2v conf ≥0.55 → w2v; w2v conf ≥0.72 → w2v; else ac_g;
  else f0 ≥175 → F (L649–661). Stored per line as `orig_gender`/`orig_f0_hz`/
  `orig_age_band` (~L686–688).
- **Cue hygiene:** `SPLIT-MIXED-SPEAKER` splits a merged cue when adjacent
  cue-level `w2v_gender` flips M↔F or f0 flips band (~L303–340) — a wrong-gender
  *cluster* can't be minted by a merged cue.
- **Voice selection feeds on it:** `voice_bank[cid]["gender"]`;
  `lookup_dataset_fingerprint(_fp, _reg_fps, _g_ch)` is **gender-filtered**
  (~L858–860; `v353_voice_fingerprint.py`); anchors picked by gender+f0
  (`pick_best_anchors_v32`, ~L796); 3-branch voice order
  (`decide_voice_branch`/`decide_line_voice`) with the nonverbal
  keep-original override (~L799–890).
- **Per-take verification:** every TTS candidate re-measured —
  `dub_g = fast_f["gender"]`, `gate_c = dub_g == orig_g` (~L1263–1265) —
  weighted **±300** in `score_candidate_v32` (~L1308,1329): a wrong-gender take
  was heavily penalized *before* selection. `gate_gender_match` required in
  `pre_stack_verified` (~L1729); dubbed age re-voted (`vote_age_band` on the
  take, ~L1708) and conflict-logged against the frozen step-3 decision.

### Mechanism now (`src/autodub`)

- **Per-segment acoustic gender**: `classify_gender` F0+spectral bands
  (male ≤160 / female ≥175 / child ≥300+centroid; 160–175 → unknown),
  `audio/diarize.py:93-126`; applied per segment by `annotate_segment_genders`
  (`diarize.py:320-359`, sets `seg.median_f0_hz` + `seg.gender`, <0.9 s →
  unknown); speaker-level lock `lock_speaker_genders` (`diarize.py:604-658`).
- **Speaker-level fusion — wired**: `fuse_speaker_gender`/`fuse_all_speakers`
  (`audio/speaker_evidence.py:267-349`) votes: f0 (weight ≤2.0×margin),
  LPC-F3 formant (0.8), **text — dead**, plus optional voters; result written
  back to every segment of the speaker (L336-338). `build_optional_voters` is
  registered via `temporary_voters` around `assign_speakers` at
  `stages/transcribe.py:242-258` — real wiring, not vestigial.
- **Optional voter reality on the pod run:** `neural_gender=True` and
  `face_gender=True` by default (`config.py:101-103`), but the neural voter is
  the binary `alefiury/wav2vec2-large-xlsr-53-gender-recognition-audio` HF
  pipeline that *abstains* when weights/transformers are missing
  (`audio/neural_gender.py:28-50`; weight ≤2.0, needs conf ≥0.7, no child
  class), and the face voter needs an InsightFace probe the pod image does not
  ship (GPU_BATCH_RUN.md S3c records the expected abstention). So the effective
  2026-12-31 fusion was most likely **f0 + formant only** — the exact
  pitch-only failure mode `speaker_evidence.py`'s own docstring (L3-7) says
  the module exists to fix.
- **Text channel is dead**: `text_gender_votes` returns `(0, 0)` unconditionally
  (`speaker_evidence.py:141-148`; `KINSHIP_TERMS` deleted in the
  language-agnostic cleanup). Replacement exists but is **unwired**:
  `ISSUES/ISSUE-104/speaker_gender_voter.py` (`llm_text_gender_votes`, mirrors
  the age voter's shape/abstain semantics).
- **Ref-selection gender guards — wired**: `_line_gender` (prefers
  `seg.gender`), `_gender_safe_ref`, `_same_gender_cluster_ref`,
  `_turbo_safe_speaker_ref`, `genders_conflict`/`same_gender_ref_ok`
  (`stages/synthesize.py:1374-1450, 1526-1661`); stage-3 ref purity via
  `gender_pure_segments` and gender-filtered `VoiceIdentityRegistry.match`/
  `put` (`stages/speakers.py:118,133-165`; `audio/voice_identity.py:226-264`).
  Note the amplification risk: these guards enforce *the label* — a wrong
  `seg.gender` makes them reject the right ref and pick a wrong-gender one.
- **Post-TTS per-take gender gate — LOST.** `select_best_of_n` candidates
  carry no gender data (`tts/selection.py:44-59`; the only call site passes
  `CandidateScore(take=t)` at `stages/synthesize.py:1862`). The identity gate
  (`_guard_voice_identity_takes`, synthesize.py:1892-2027, wired at :335)
  checks WavLM-SV *speaker* identity, not gender. Nothing re-measures a take's
  acoustic gender before the mix.
- **Stage-6 gender check — wired but repair-ineffective:**
  `compare_vocal_layers` measures orig vs dubbed gender on the stems
  (`audio/qa.py:238-244`) → `gender_mismatch` reason (L303-304) → resynth —
  but the resynth at `stages/qa.py:511-544` reuses `refs[speaker]` with **no
  gender-safe re-selection and no param change** (the intensity bump at
  L519-522 fires only for prosody/intensity/intelligibility reasons). A wrong-
  gender take gets re-rolled with the *same* voice prompt — the repair can only
  succeed by sampling luck.
- **Voice-order branch 2 — dead.** `decide_voice_branch` is defined in
  `audio/voice_identity.py:115-141` and **never called** (grep confirms zero
  call sites); `discovery/nonverbal.py` is an inert pass-through pending
  ISSUE-56. Wordless vocalizations are translated and re-synthesized into
  words — itself a source of "voice sounds wrong" impressions.

### Verdict

**Still present but unfed at the source, and the two strongest downstream
mechanisms are lost/dead.** The fusion scaffold and ref-selection guards are
wired and correct *given a correct label*; but the label itself is now decided
mostly by F0+formant (text channel deleted, neural/face optional and likely
abstaining on the pod), at speaker-cluster granularity — main additionally had
per-line neural 3-class measurement, cue-level gender-flip splitting, a ±300
per-take gender gate, and a gender-aware repair path. Any of (a) wrong cluster
label → wrong ref → wrong-gender clone everywhere for that character, (b)
right label but a take that rendered wrong-gender — nothing stops it at stage
5 and stage 6 re-rolls with the same ref, or (c) wordless bursts dubbed into
words (branch-2 dead) — produces exactly the reported symptom.

### Suggested fix home (ISSUES/ staging)

- `ISSUES/ISSUE-106/` — draft **per-take gender check** for stage-5 candidate
  scoring (measure the take's gender with the existing
  `estimate_clip_acoustics`, attach to `CandidateScore` or gate before
  `select_best_of_n`) — the `gate_c` rebuild.
- `ISSUES/ISSUE-106/` — draft **gender-aware QA resynth**: on
  `gender_mismatch`, re-derive the ref through the existing
  `_gender_safe_ref`/`_same_gender_cluster_ref` chain (or abstain + flag) —
  never re-roll with the same wrong-gender ref.
- `ISSUES/ISSUE-104/speaker_gender_voter.py` — the text channel; port point is
  `fuse_speaker_gender`'s `Vote("text", …)` weights (`speaker_evidence.py:288-292`),
  gated on ISSUE-104's real-adapter validation.
- `ISSUES/ISSUE-56` — the nonverbal-gate decision is the standing blocker for
  voice-order branch-2; escalating it also fixes this symptom's branch.
- Evidence to pull from the session artifacts before writing fix code:
  `.work_*/stage2/speaker_evidence.json` (which voters actually voted — look
  for `neural`/`face`/`text` vote names), `stage3/speakers.json`
  (`gender_review` flags), `stage6/qa_report.json` layers
  (`gender_mismatch`/`original_gender`/`dubbed_gender` rows), run.log
  "Gender fusion"/"Gender lock" lines.

---

## Symptom 3 — character pitch ("pitch sounding wrong")

### Mechanism on main

- **Measure + gate, never shift.** `orig_f0_hz` per line on the separated
  stream (~L687); anchors picked by gender **and f0**
  (`pick_best_anchors_v32`, ~L796); every take re-measured
  (`dub_f0 = fast_f["f0_med"]`, ~L1263); `pitch_distance_gate` —
  `PITCH_FAIL_SEMITONES = 4.0`, `|12·log2(dub/orig)| ≤ 4 st`
  (`v353_fixes.py:825,862-870`) — recorded into the step-8 ledger as
  `pitch_semitones_dub_vs_src`/`gate_pitch` (~L1729–1742) and surfaced as the
  scorecard's hard-fail **PITCH_DISTANCE** column
  (`compare_metadata_v35.py` ~L96–102). `v353_voice_refs.py` docstring states
  the policy outright: "No synthetic voice fallback, **no pitch shifting**",
  and `no_pitch_shift_verified` is asserted in the report (~L2002).

### Mechanism now (`src/autodub`)

- **Real pitch correction — wired** (a capability main deliberately lacked):
  `apply_dialogue_pitch` (`audio/pitch.py:96-123`) measures the rendered take's
  `median_voiced_f0` and rubberband-shifts it toward `seg.median_f0_hz` (the
  original line's f0 from `diarize.py:350`). Called per fitted line at
  `stages/synthesize.py:729-745` and on QA-resynth takes at
  `stages/qa.py:642-651`. Correction math `combined_pitch_semitones`
  (pitch.py:38-57): global lift +0.8 st (`config.py:72`
  `dialogue_pitch_semitones` default) + toward-source correction **clamped
  ±2 st adults / [−1,+7] child**, total band [−3,+8].
- **f0 recorded but never gated**: `compare_vocal_layers` persists
  `original_f0_hz`/`dubbed_f0_hz` per layer row (`audio/qa.py:325-326`) and
  gates only *flatness* — `pitch_flat` = f0_std collapse to <45 % of original
  (qa.py:276-280) → `prosody_mismatch` → resynth. **Nothing fails on median-f0
  distance** — the ≤4 st rule exists only in the unwired
  `ISSUES/ISSUE-105/scorecard.py:402-411` column.
- **No pitch conditioning of TTS itself**: `map_prosody_to_tts_params` uses
  f0 `tone` only as a ±0.04–0.06 exaggeration nudge
  (`audio/prosody.py:276-279`); the clone gets pitch from the reference clip.
- **Estimator mismatch**: the *target* f0 comes from `diarize.yin_f0_contour`
  (YIN); the *measured* dub f0 uses `prosody.f0_contour` (autocorrelation) via
  `median_voiced_f0` — two different estimators feed one semitone distance.

### Verdict

**Correction still present and stronger than main (which never shifted); the
gate is lost — measured, never enforced.** Three concrete ways "pitch sounds
wrong" ships silently:

1. **Residual after the clamp.** A clone landing >4 st from source (e.g. a
   wrong-gender-adjacent ref, per symptom 2) is corrected by at most 2 st for
   adults — the remaining >2 st error reaches the mix, and no wired check
   flags it. Main would have marked the line PITCH_DISTANCE-fail on the
   scorecard.
2. **The +0.8 st global lift is applied to every line**, including clones
   that already match — it *creates* distance on correct voices (correction=0
   → total +0.8 st). Systematic slight-sharpness on all dialogue.
3. **Bad targets**: `seg.median_f0_hz` from ≤2.5 s YIN on the original slice —
   shouts/noise inflate f0 (also feeding the gender bands above), and the
   correction chases it; orig/dub f0s come from two different estimators, so
   the distance itself is noisy.

Note the inversion vs main: main *measured-and-gated* pitch but never
corrected; current *corrects* (within clamps) but never gates. The audible
defect lives in the gap between them.

### Suggested fix home (ISSUES/ staging)

- `ISSUES/ISSUE-106/` — draft a **post-shift distance re-check** (measure the
  shifted take's f0, flag residual |st| > 4, mark the line in a persisted
  field the scorecard can read) — i.e. wire the measurement that already
  exists into a verdict, plus a policy note on the +0.8 st global default
  (candidate owner decision: keep lift / apply only when correction is
  nonzero / drop).
- `ISSUES/ISSUE-105/scorecard.py` — PITCH_DISTANCE already implemented;
  it will populate as soon as the scorecard runner (symptom-1 fix) exists,
  since `layers[].original_f0_hz/dubbed_f0_hz` are already persisted.
- Same f0-estimator unification note (use `median_voiced_f0`/`prosody.
  f0_contour` on *both* sides, or the YIN contour on both) belongs in the
  ISSUE-106 draft.

---

## Cross-cutting note

`audio/emotion_dims.py` (the audeering arousal/valence/dominance model, ported)
and `emotion_fusion.py` (the multi-voter emotion fusion, ported) are **both
defined and both unwired** — `grep` shows zero pipeline call sites
(`emotion_dims.py:12-13` docstring says so outright). Main measured per-line
dub-side `dub_arousal`/`dub_valence`/`emo_emb` and gated `emo_pass` on them
(~L1702–1705, ~L1846–1856); current substitutes a heuristic
envelope-correlation + arousal-drop + cadence + f0-flatness check
(`audio/qa.py:270-296`). Relevant here because gender/pitch misreads ride on
the same per-line acoustics; the emotion side of the same "check layer" is
also still-present-but-different.

## Status

Audit complete — root causes mapped per symptom with `file:line` on both
branches. No `src/` changes made. Next step per `ISSUES/README.md`: draft the
ISSUE-106 fix modules listed above (rendered-onset audit, per-take gender
gate, gender-aware resynth, post-shift pitch re-check), validate in-folder,
then port per the registry workflow.
