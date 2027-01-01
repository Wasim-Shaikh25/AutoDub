# ISSUE-106 — audio_defects: root-cause audit vs main's mechanisms

Scope: the three **audio** defect classes the owner flagged after watching the
first session-1 dubbed video (`dense.dubbed.mkv`, K2 S01E02 10-min dense
window, ko→en, chatterbox-turbo + NLLB + Qwen LLM):

1. echo / "dialogue plays twice"
2. Korean / original audio leaking through
3. grinding background artifact ("gggrgrgrrg")

(The other session-1 defects in `ISSUES.md` #106 — timestamp/layer check,
gender, pitch — are audited in `verify_gender_pitch.md` in this folder; this
file covers only the audio defects above, plus the audio-side notes that
intersect them.)

Method: current code read on `fix/audit-followups` under `src/autodub/`; old
mechanisms read via `git show origin/main:experiments/layer_pipeline/...` —
primarily `v3.5/layer_dub_v34.py` (placement/mute internals),
`v3.5/v35_emotion_and_chunking.py` (nonverbal gate, overlap tagging,
unsubtitled discovery), and `v3.5.3-dev/code/compare_metadata_v35.py` (the
post-hoc check layer). Every claim carries `file:line` on both sides where a
main-side analog exists.

---

## Symptom 1 — echo / "dialogue plays twice"

### Mechanism now

**Headline finding — `bleed_suppress` is a dead code path.** Stage 6 runs
`suppress_vocal_bleed` into `stage6/bgm_clean.wav` and reassigns `bgm` to it
(`stages/assemble.py:55-61`), but `mix_timeline` only uses the `bgm` buffer in
the *fallback* branch — when the split stems are missing:

- `mix.py:114-130`: `bed = bass + other` (+`drums` at :126-130) whenever
  `used_split_stems` is true. `assemble.py:159-161` always passes
  `stage1/drums.wav`, `bass.wav`, `other.wav`, and `extract.py:136-138` always
  writes them under htdemucs → `used_split_stems` is always true →
  **the bleed-suppressed `bgm_clean.wav` is loaded solely for its length**
  (`mix.py:105`) and never mixed.
- Consequence: the Demucs vocal ghost living inside the non-vocal stems —
  mostly `other.wav` (the grab-bag stem: keys/guitar/fx **plus** htdemucs'
  well-known vocal-harmonic bleed) — plays at **full amplitude** under every
  dubbed line and continues unmasked between lines. That is a literal
  second, delayed-by-nothing Korean copy of the same utterance running
  concurrently with the English dub → heard as "echo"/"dialogue twice";
  in gaps it is the plain Korean leak of symptom 2. The one stage designed
  to remove exactly this ghost (`bleed.py:94-100`, spectral subtract
  `bgm_band − 0.55·voc_band`, floor `GATE_FLOOR=0.25`) computes its output
  and throws it away. (It *does* reach `run_qa_repair` as `bgm_path`,
  `assemble.py:179` — so QA thinks the bed is clean while the mix is not.)
- `music.wav` (extract.py:139-146, = bass+other summed) is written but never
  passed to `mix_timeline` → **no stem double-counting bug** (earlier
  hypothesis refuted; `mix.py:117-125` is explicitly either/or).

**`cinema_blend` slapback echo, on by default.** `config.py:128`
`cinema_blend=True` → `assemble.py:63-111` rewrites every fitted clip through
`blend_clip_for_cinema` → `add_early_reflections` (`cinema.py:111-130`):
wet_buf = `0.55×src` delayed `delay_ms` + `0.28×src` delayed `delay_ms+11ms`,
mixed at `wet=0.08` fg / `0.16` bg (`cinema.py:54-58`: 18 ms fg, 28 ms bg).
That is a real ~18+29 ms early-reflection pair baked into every single line
— on dense dialogue it reads as a per-line echo. `room`-scale reflections are
appropriate for space matching, but nothing A/B-gates this: it ships on by
default for every clip.

**QA resynth splice leaves a ghost of the old take + erases the bed.**
`_resynthesize_failed_qa_segments` (`stages/qa.py:470-599`, cap
`MAX_QA_RESYNTH=24` at `audio/qa.py:31`) → `splice_repaired_clip`
(`audio/splice.py:53-66`):

- `mixed[span] = previous_mixed − previous_fg` where `previous_fg` is the
  **raw** rendered stem — but `previous_mixed` actually contains
  `compress_vocals`→`soft_limit`→`_relevel_layer`→`_anchor_dialogue`
  (mix.py:138-159) processed audio. Subtracting raw from processed does not
  cancel; whatever is left is then *overwritten* anyway by
  `fill_region_with_room_tone` (splice.py:60-62 → roomtone.py:39-68 is an
  overwrite-with-edge-crossfade, not a hole-filler). Net effect under every
  resynth'd line: the real bed is gone, replaced by a looped room grain
  (see symptom 3) — and note the fitted wav `dest` is **already replaced**
  (`qa.py:545-546` `tmp.replace(dest)`) *before* the splice can return
  `rejected_overlap`, so a rejected splice still swaps the stage-5 wav file
  out from under `fitted.json`.
- Resynth churn is amplified by interpolated report rows — see the
  "timestamp layer-check" cross-reference below.

**Subtitle-pinned double placement (conditional).** With
`subtitle_first=True` (config.py:127) and a target-language subtitle track,
unmatched cues mint *new* `DialogueSegment`s at cue bounds
(`subtitles/align.py:94-105`). Those segs then pass through
`align_segments_to_vocals` → `onset_offset_in_window` (`vad.py:97-157`), which
snaps a speechless cue onto the nearest voiced island within ±0.70 s —
potentially the *same* utterance a neighbouring cue already claimed.
`_separate_overlaps` (`align.py:219-239`) then splits the contested window at
the midpoint → two English lines dubbed sequentially over one Korean
utterance = "dialogue plays twice". Conditional on the run actually having a
usable target-side subtitle track — check `sync_report.json`
`subtitle_mode`/`subtitle_cue_count`. Separately, `_separate_overlaps` forces
a ≥40 ms gap between **any** two adjacent dubbed segs *regardless of
speaker* (`align.py:225-238` iterates all `is_dubbed` sorted) — real
overlapping multi-speaker exchanges get serialized, truncating each line's
window and leaving uncovered Korean tails (leak, symptom 2) *and* the
perception of lines stepping on each other.

### What main did differently

- **Two-stem Demucs** (`--two-stems=vocals` → `vocals`/`no_vocals`): the bed
  was a *single* stem; there was no split-stem path for a suppression stage
  to be wired around / orphaned by. Main also had no `suppress_vocal_bleed`
  at all — the ghost existed there too, but nothing *pretended* to fix it,
  and the v8-era aggressive mid-band hole (-23 to -30.5 dB) that our
  `GATE_FLOOR` deliberately avoided (bleed.py comment) at least removed the
  ghost **inside** windows.
- **No early-reflection stage existed at all** — clips were placed dry.
  `cinema_blend`'s slapback has no main analog; it is purely additive risk.
- **Hard truncation, not overlap**: `layer_dub_v34.py:~1251` —
  `cl = wav_44[:min(len, max_samples)]` — a take physically could not cross
  `hard_max_end`; today's `decision.target_duration` is a ±8%-stretch *target*
  and `_place_clips` (mix.py:236-260) sums whatever length results.
- **No QA-resynth splice existed** — main re-rendered whole lines or left
  them; there was no in-mix surgical overwrite.
- **`split_and_tag_overlaps` + `is_overlapping` flags**
  (`v35_emotion_and_chunking.py:421-460`): overlapping cues were tagged and
  *allowed* to overlap (end at natural end) instead of being serialized at a
  midpoint — the opposite of `_separate_overlaps`' unconditional gap
  enforcement.

### Confidence + cheap verification

HIGH on the dead bleed path (pure code reading) — cheapest check:
`solo stage1/other.wav` over a known Korean-dialogue minute of the dense
window and listen for the ghost; or diff `mixed.wav` against a re-render
with `other` removed. For the slapback: re-run Stage 6 only with
`cinema_blend=False` on the existing work dir (settings flag exists) and
A/B. For subtitle doubling: read `*.sync_report.json` `subtitle_mode` and
look for adjacent segs whose aligned bounds share one acoustic island.

### Suggested fix home (ISSUES/ staging, no `src/` ports yet)

- `ISSUES/ISSUE-106/` — **bed-bleed wiring fix**: route `suppress_vocal_bleed`
  onto the stem(s) actually mixed (apply per-stem to `other`/`drums`/`bass`,
  or use `bgm_clean.wav` as the bed and drop the split-stem path). This one
  fix addresses the strongest echo *and* leak vector at once.
- `ISSUES/ISSUE-106/` — cinema-blend A/B note: default-off or per-scene wet
  scaling; at minimum document the two-tap echo parameters.
- `ISSUES/ISSUE-102/` — different-speaker overlap handling belongs here:
  `overlap_audio.py`/`char_stems.py` exist to keep simultaneous speakers
  separable; `_separate_overlaps`' unconditional serialization is the interim
  stand-in causing truncated windows.

---

## Symptom 2 — Korean / original audio leaking through

### Mechanism now

1. **The dead bleed path above** is the largest single vector: `other.wav`'s
   vocal ghost leaks *everywhere*, including inside windows where the vocal
   stem itself is correctly muted.
2. **`recover_nonspeech_vocals` keeps the entire vocal stem outside speech
   windows** (`mix.py:209-221`, `buses.py:34-57`). The only filter is
   `source_speech_leak_mask` (`buses.py:60-93`): a frame is muted only when
   `rms ≥ thresh ∧ f0 ≥ 80 Hz ∧ harmonicity ≥ 0.42 ∧ crest < 6.5` — a
   conjunctive heuristic that whispered/breathy/reverberant/musical Korean
   routinely fails (unvoiced or sobbed speech has low harmonicity and high
   crest; sung lines have f0 but may trip any single gate). Everything that
   survives plays at unity. Windows are `seg ± 0.35 s` (`align.py:70-92`,
   `config.py:109 vad_pad_s=0.35`) plus padded `unsubtitled` regions
   (`align.py:61-67`) — 80 ms fade edges (config.py:132 `vocal_fade_ms`)
   additionally pass ~40 ms of Korean onset/tail at every window boundary.
3. **Unsubtitled Korean is muted, never dubbed** — `discover_background_speech`
   defaults `False` (`config.py:115`), so `transcribe.py:180-184` only adds
   padded mute windows; if `detect_speech_regions` (`align.py:40`,
   `vad.py:58-95`) misses a quiet/music-masked stretch it is neither covered
   nor discovered → fully kept.
4. **ASR segments classified `ambient_bed` are not dubbed** (models.py
   `is_dubbed` = foreground + background_speech; `gating.py:59-60,70` unintel-
   ligible → ambient). Their bounds become `unsubtitled` regions → muted —
   but only where the stem VAD saw them as speech; residue around them stays.
5. **Overlap serialization leaks tails** (symptom 1, item 4): truncated
   windows leave uncovered Korean edges. `audio/overlap_audio.py` +
   `audio/char_stems.py` are ported but unwired (ISSUE-102) — no per-character
   stem separation exists for simultaneous speakers.
6. **`discovery/nonverbal.py` is inert** (ISSUE-56): always `nonverbal=False`
   → wordless vocalizations are never positively gated — they just ride the
   heuristic in (2).
7. **Ruled out**: the "TTS fail → keep_original" hypothesis.
   `_fallback_line_audio` writes **silence** (`synthesize.py:1138-1148`),
   and `assemble.py:41,113-122` places only `stage5/fitted/*.wav` — `raw/` is
   never muxed; `secondary.wav` is a clone ref, not mixed. Korean cannot
   enter via a kept-original path — it enters only through the beds above.

### What main did differently

- **`detect_nonverbal_bursts`** (`v35_emotion_and_chunking.py:462-511`): the
  original vocal stem was kept **only** for bursts that (a) sit in uncovered
  gaps, (b) are 0.15–0.85 s long, (c) survive a Whisper transcribe returning
  **zero lexical characters** — a hard language-agnostic guarantee that no
  spoken word could leak, capped at 12 bursts. Today's
  `recover_nonspeech_vocals` inverts the default: everything is kept unless a
  signal heuristic catches it.
- **`discover_unsubtitled_bg_speech`** (`v35_emotion_and_chunking.py:513-560`)
  ran by default: VAD over uncovered gaps → tonal-SFX reject → source Whisper
  with `no_speech_prob ≤ 0.50` + hallucination list → LLM translate → dubbed
  as `is_bg_speech` lines at original RMS (`bg_orig_rms_db`). Unsubtitled
  regions got an English dub; today they get a mute hole plus any VAD-missed
  residue.
- **`split_and_tag_overlaps`** (above) kept overlapped speakers overlapping
  instead of truncating windows into leaked tails.

### Confidence + cheap verification

HIGH on the dead path + pass-through design (code read). Verify cheaply:
play `stage1/vocals.wav` and `stage1/other.wav` solo between two dialogue
minutes — anything spoken there is what `recover_nonspeech_vocals` and the
un-suppressed bed re-add. `qa_report.json` + `vad_alignment.json`
`unsubtitled_regions` counts bound the size of vector (3).

### Suggested fix home

- `ISSUES/ISSUE-106/` — **wordless-gate fix**: port the *semantics* of
  `detect_nonverbal_bursts` (zero-lexical-word Whisper gate, bounded burst
  length, capped count) as a draft module replacing/augmenting
  `source_speech_leak_mask`; keep it language-agnostic per the ISSUE-104
  cleanup rules. Same fix pulls in the inert `discovery/nonverbal.py`
  (ISSUE-56) design intent.
- `ISSUES/ISSUE-106/` — the dead bleed-wiring fix above doubles as the
  primary leak fix.
- `ISSUES/ISSUE-102/` — overlap speaker separation for the residual case
  (simultaneous-speaker Korean under/inside fg windows).

---

## Symptom 3 — grinding background artifact ("gggrgrgrrg")

### Mechanism now

1. **Bed erased and replaced by a 0.35 s loop under every QA-resynth'd
   line** — the strongest candidate. `splice_repaired_clip`
   (`audio/splice.py:55-62`) calls `sample_room_tone(room_source=mixed_st,
   sr, span_len)` with **no `exclude_windows`** — the "quietest" 0.35 s grain
   of the *whole finished mix* (`roomtone.py:101-138`) can be a quiet music
   bar, a speech remnant, or a Demucs artifact — then tiles it
   (`_loop_grain`, roomtone.py:141-146: `concatenate([grain]*reps)`) over the
   entire span, and `fill_region_with_room_tone` **overwrites** the bed
   (roomtone.py:39-68 — edge-crossfaded full replacement, confirmed; the
   just-reconstructed `mixed − old_fg` residual it was protecting is
   discarded). A tiled 0.35 s grain repeats at ~2.9 Hz → periodic
   buzz/muttering texture — literally "gggrgrgrrg" if the grain contains a
   voiced fragment — plus a hard bed-dropout (music vanishes) under every
   repaired line. Up to `MAX_QA_RESYNTH=24` lines per run.
2. **Every muted vocal-stem hole ≥0.12 s is filled with a tiled grain too** —
   `recover_nonspeech_vocals` → `_fill_silent_runs` (buses.py:50-56,
   115-136): `sample_room_tone` on the *vocal stem* excluding speech windows
   → quietest 0.35 s of a Demucs vocals stem is vocal-stem *residual* (the
   model's characteristic metallic between-utterance noise), tiled across
   every hole → a constant faint cyclic grind underneath all dialogue-adjacent
   gaps.
3. **Phantom music doubling** — `recovered` adds back the vocal stem outside
   windows, but that stem also carries Demucs' *residual music* assigned to
   "vocals" — a correlated-but-not-coherent second copy of the score summed
   over the true bass+other+drums bed → chorusy, gritty roughness, worst in
   music-heavy passages. (Same physics makes any surviving vocal ghost in
   `other.wav` doubly present: once clean in `other`, once mangled through
   the vocal stem.)
4. **`repair_segment_mix` residual subtraction** (`audio/qa.py:455-465`):
   `residual = mixed − raw_fg` includes the processed−raw clip ghost;
   `duck_gain` then rides on that granular difference → rough halo around
   every balance-repaired window.
5. **Refuted**: (a) music.wav double-counting — `music.wav` is never loaded
   (`mix.py:114-130`, `assemble.py:159-161`); (b) spectral-subtraction
   "musical noise" from `bleed.py` as a *heard* artifact — its output never
   reaches the mix (symptom 1). Both stay on the list as fixed-in-the-same-
   pass items, not as causes.
6. Secondary: `room_tone_pause` fills (roomtone.py:71-80) and silent
   fallback takes (`_write_silence`) create dead holes with edge clicks at
   low probability; `compress_vocals`+`master_bus` glue (mix.py:138-140,
   buses.py:96-112) can pump a noisy bed. `atempo` fallback stretch
   (stretch.py:70-72) can warble long lines.

### What main did differently

- **No room-tone fill existed at all.** Main muted inside windows and left
  it; there was no tiled-grain painter (`sample_room_tone`/`_loop_grain` are
  new). Its nonverbal keep was the zero-word-gated burst mechanism above —
  kept audio was *real* audio (laughs/breaths), not tiled residue.
- **No QA splice** → no bed replacement, no grain loops under lines, no
  residual subtraction artifacts.
- Main's harsher v8 bleed gate did create its own "hole" complaint history —
  but the artifact class was a *dropout*, not a periodic grind.

### Confidence + cheap verification

HIGH for (1) and (2) — both are deterministic code paths, not model
behavior. Verify: read `*.qa_report.json` `repairs[].type == "resynth"` count
— every one is a guaranteed bed-erase + loop; scrub `mixed.wav` at any
`repairs[].segment_id` window for the dropout+loop signature. For (2),
solo-render `mixed − (fg+bg)` or just `stage6` window edges; the tiled grain
is measurable via autocorrelation peak at ~0.35 s lag.

### Suggested fix home

- `ISSUES/ISSUE-106/` — **splice bed-preservation fix**: keep the
  `mixed − old_fg` residual instead of overwriting with tiled room tone;
  if fill is truly needed, use a longer, decorrelated fill (e.g. bed
  mirrored from adjacent non-window audio, not a 0.35 s tile, and never
  sourced from the mix itself without excluding speech).
- `ISSUES/ISSUE-106/` — same constraint for `_fill_silent_runs`: gate the
  fill by grain-content check (reject grains with voiced/harmonic content)
  or source room tone from the *bgm* stem, not the vocal stem.
- `ISSUES/ISSUE-106/` — phantom-bed note: optionally high-pass/attenuate the
  recovered vocal-stem bed or drop `preserve_ambient_bed` to a
  last-chunk-only mode.

---

## Cross-reference — the "timestamp layer-check" intersects here

`verify_gender_pitch.md` owns that symptom; one audio-side consequence worth
recording: `run_qa_repair` iterates `report["segments"]` rows that are
**per-cue interpolations** of turn placements (`expand_turn_window`,
`sync/turns.py:187-205`, applied at `synthesize.py:773-786`), while `fitted`
clips are **per-turn** (`fitted["start"]=decision.placed_start`,
`fitted["duration"]=decision.target_duration`, synthesize.py:755-770).
Consequences:

- `audit_segment_sync` (`audio/qa.py:68-114`) computes `start_drift`/
  `end_overrun` for inner cues against interpolated shares of the turn
  window → systematic false `start_drift`/`end_overrun` → `needs_resynth`
  (`qa.py:268-269,343-353`) → resynth → bed-erase (symptom 3) and a fresh
  take that may itself introduce artifacts — churn generated by a reporting
  artifact, not a real placement error.
- `compare_vocal_layers` slices `fg[placed_start:placed_end]` at interpolated
  bounds → the dub slice can start/end mid-word → WER/prosody/envelope
  metrics polluted.
- `_resynthesize_failed_qa_segments` looks up `fitted_by_id.get(seg_id)`
  directly (`qa.py:499`) — cue ids ≠ turn ids are silently skipped
  (`skipped_missing_clip`); only rows whose `segment_id == turn_id` resynth
  — inconsistent coverage.
- Dense-cut context: `dense.py:72-88` cuts with `-c copy` (keyframe boundary)
  then `normalize_container_pts` + warns on A/V offset >30 ms; Stage 1
  realigns the audio timeline and `_video_start` deliberately returns 0.0
  (`pipeline.py:354-370`) — so all placement/QA timestamps assume the
  realigned origin; frame-accurate matching was never a guarantee of the
  current layer-check design.
- What main had: `compare_metadata_v35.py` — an acoustic per-1 s sweep for
  leak/silence windows plus per-line MEANING/BACK_ASR/TIMING/etc. columns
  over *persisted* placements; and `check_cue_speech_presence` +
  `snap_to_vocals` (`layer_dub_v34.py:1144-1155,1172-1190`) gating cues on
  actual vocal-stem energy *before* placement. The current layer-check is a
  different (interpolated, non-acoustic-sweep) design.

---

## Ranked verdict

| # | Most likely cause | Defects it explains | Evidence class |
|---|-------------------|---------------------|----------------|
| 1 | `suppress_vocal_bleed` output never reaches the mix (split-stem bed bypasses it) | echo/double + Korean leak | Deterministic code path — `mix.py:114-130` vs `assemble.py:55-61` |
| 2 | `recover_nonspeech_vocals` keeps all out-of-window vocal stem; heuristic-only leak mask | Korean leak + bed grind | Design inversion vs main's zero-word gate — `buses.py:34-93` |
| 3 | Tiled 0.35 s room grain: under resynth'd lines (full bed overwrite) + in every vocal-stem hole | grinding "gggrgrgrrg" | Deterministic — `splice.py:55-66`, `buses.py:50-56`, `roomtone.py:141-146` |
| 4 | `add_early_reflections` slapback on every clip, on by default | echo | `cinema.py:54-64,111-130`, `config.py:128` |
| 5 | Phantom music copy via vocal-stem residual bed | grinding | Known htdemucs property + `mix.py:215-221` |
| 6 | Interpolated per-cue QA rows → false flags → resynth churn | echo (old+new take around repairs), grinding, noisy check | `synthesize.py:773-786`, `qa.py:220-254,497-510` |
| 7 | subtitle_first unmatched-cue placement / `_separate_overlaps` serialization | double lines, leaked tails | Conditional on `subtitle_mode`; `align.py:94-105,219-239` |

## Status

Audit complete — root causes mapped per symptom with `file:line` on both
branches; no `src/` changes made. Findings 1–3 are deterministic code reads;
4–7 need the flagged cheap verifications on the existing `dub_10min` work
dir before drafting fix modules. Next step per `ISSUES/README.md`: draft the
ISSUE-106 fix modules listed above (bed-bleed wiring, wordless-gate,
splice bed-preservation) in this folder, validate in-folder, then port per
the registry workflow.
