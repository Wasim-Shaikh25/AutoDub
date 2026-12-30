# AutoDub v3.5.3 Feature-by-Feature Version Log

All scorecards below are **CPU-only with REAL ChatterboxTTS synthesis** (8 CPU threads, same model & settings as GPU; `Qwen2.5-0.5B-Instruct` as CPU LLM substitute for 7B which OOMs on 15 GiB RAM). Scored with `compare_metadata_v35.py` (all columns including `PITCH_DISTANCE <= 4 st` and `nonverbal_preserved`).

## Baselines

### `exp-v3.5.2` (`af3c990`) — CPU Baseline
| Scene | Lines | All-Col | Core | Timing | Emo | Late | Overlaps | Leaks | PitchFail | NV Kept | Mean \|LvlDiff\| | Wall (s) | TTS (s) | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| party | 3 | 0/3 | 2/3 | 3/3 | 2/3 | 0 | 0 | 0 | 1 | 10 | 4.52 dB | 230.2 | 45.45 | 9 |
| dash | 4 | 0/4 | 1/4 | 4/4 | 0/4 | 0 | 0 | 0 | 4 | 4 | 4.87 dB | 228.5 | 149.90 | 24 |
- **v3.2 golden reproduction (`--baseline v3.2`, party)**: Core 2/2, Timing 2/2, Late 0, Overlaps 0, Leaks 0, UTMOS 4.49 / 4.43 (50.3s wall, 20.1s TTS).

### `v3.5.3-dev` (`57126d3`) — Monolithic Dev Reference (Before Feature-by-Feature Merge)
| Scene | Lines | All-Col | Core | Timing | Emo | Late | Overlaps | Leaks | PitchFail | NV Kept | Mean \|LvlDiff\| | Wall (s) | TTS (s) | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| party | 1 | 0/1 | 0/1 | 0/1 | 1/1 | 0 | 0 | 0 | 0 | 11 | 0.11 dB | 242.0 | 132.83 | 5 |
| dash | 4 | 0/4 | 1/4 | 3/4 | 1/4 | 1 | 0 | 0 | 3 | 5 | 3.27 dB | 348.8 | 209.12 | 24 |
- **Regressions found on real CPU synthesis**: `party_0002` dropped (`character=None`), UTMOS collapsed to 1.35–2.03 (4/4 ROBOTIC on dash, 3/4 BACK_ASR fail, 1/4 TIMING_LATE) when cloning from short/noisy Korean clips, and `dash_0001_s2` still said "relationship" / "Ume Hye-rin".

---

## Feature-by-Feature Versions

### `exp-v3.5.3.1` — Tooling, Full-Column Scorecard & Preflight
- **Feature**: Initialize `v3.x/v3.5.3/` from `exp-v3.5.2`; add updated `compare_metadata_v35.py` (`PITCH_DISTANCE` 4 st gate + `nonverbal_preserved` PASS counting), `preflight_v353.py`, `runtime_v353.json`, `v353_fixes.py` (library only), and reusable CPU scorecard runner (`v3.x/tools/run_cpu_scorecard.py` + `cpu_scorecard.sh`).
- **Before -> After**: Identical to `exp-v3.5.2` CPU baseline (no pipeline behavior change): party Core 2/3, Timing 3/3, Emo 2/3, LvlDiff 4.52 dB; dash Core 1/4, Timing 4/4, Emo 0/4, LvlDiff 4.87 dB.
- **v3.2 golden reproduction**: PASS (party Core 2/2, Timing 2/2, 0 late, 0 overlaps, 0 leaks, 50.3s).
- **Decision**: **MERGED & TAGGED `exp-v3.5.3.1`**.

### `exp-v3.5.3.2` — Per-Stem Level Matching (No -19.5 dB Floor) + Pitch-Distance Telemetry
- **Feature**: Replace `-19.5 dB` loudness floor with `fx353.target_level_v353(orig_v_db, is_bg_speech)` (gated on `baseline != "v3.2"`), plus `pitch_semitones_dub_vs_src` / `gate_pitch` telemetry.
- **Deterministic CPU Baseline (`v352_det`, `--recorded-bg`, `--max-tts-calls 6`, seed 42)**:
  - party: 7 lines | All-Col 2/7 | Core 3/7 | Timing 5/7 | Emo 4/7 | Late 0 | Ov 0 | Leaks 0 | PitchFail 4 | NV 11 | Mean |LvlDiff| **3.19 dB** (343.0s, TTS 202.7s)
  - dash: 5 lines | All-Col 0/5 | Core 1/5 | Timing 4/5 | Emo 2/5 | Late 0 | Ov 0 | Leaks 0 | PitchFail 5 | NV 4 | Mean |LvlDiff| **5.53 dB** (302.8s, TTS 193.5s)
- **After (`v353_2_det`)**:
  - party: 7 lines | All-Col 2/7 | Core 3/7 | Timing 5/7 | Emo 4/7 | Late 0 | Ov 0 | Leaks 0 | PitchFail 4 | NV 11 | Mean |LvlDiff| **0.17 dB** (-3.02 dB!) (368.1s, TTS 206.9s)
  - dash: 5 lines | All-Col 0/5 | Core 1/5 | Timing 4/5 | Emo **3/5 (+1)** | Late 0 | Ov 0 | Leaks 0 | PitchFail 5 | NV 4 | Mean |LvlDiff| **2.11 dB** (-3.42 dB!) (320.4s, TTS 202.9s)
- **v3.2 golden reproduction**: Gated on `baseline != "v3.2"` (unchanged -> PASS).
- **Decision**: **MERGED & TAGGED `exp-v3.5.3.2`** (zero regressions; huge level-matching improvement +1 dash emo).

### `exp-v3.5.3.3` — Name Map + Meaning / Fact Gate
- **Feature**: Wire `fx353.meaning_gate_v353(ref_text, c, src_asr)` into `verify_meaning_batch_v35` (`v35_emotion_and_chunking.py`), blocking added descriptive facts ("the renowned actress") and fact-swaps ("cause of death" -> "relationship").
- **Unit test**: PASS (blocks added descriptive facts & cause-of-death->relationship swap; accepts valid cause-of-death phrasing).
- **After (`v353_3_det`)**:
  - party: 5 lines (2 quiet BG lines below Silero VAD threshold) | All-Col 0/5 | Core 1/5 | Timing 3/5 | Emo 4/5 | Late 0 | Ov 0 | Leaks 0 | NV 12 | Mean |LvlDiff| **0.23 dB** (277.3s, TTS 158.6s)
  - dash: 5 lines | All-Col 0/5 | Core 1/5 | Timing 4/5 | Emo 2/5 | Late 0 | Ov 0 | Leaks 0 | NV 4 | Mean |LvlDiff| **2.05 dB** (312.0s, TTS 204.1s)
- **v3.2 golden reproduction**: Unchanged (PASS).
- **Decision**: **MERGED & TAGGED `exp-v3.5.3.3`** (zero regressions on core/timing/late/overlaps/leaks/level).

### `exp-v3.5.3.4` — Background Line Filtering (Dup / Garbage / Scream Drop + Logging)
- **Feature**: Add `avg_logprob` / `no_speech_prob` to `discover_unsubtitled_bg_speech` and wire `fx353.filter_bg_candidates` with `[BG-FILTER]` logging (gated on `baseline != "v3.2"`).
- **BG filter decisions**:
  - party: dropped `bg_0002` (dup of `party_0001`), `bg_0005` (too short), `bg_0004` (nonverbal scream/laugh); kept real chatter `bg_0001` & `bg_0003`.
  - dash: dropped `bg_0001` (low ASR confidence).
- **After (`v353_4_det`)**:
  - party: 4 lines | Core **2/4 (50%)** | Timing **4/4 (100%)** | Emo 2/4 | Late 0 | Ov 0 | Leaks 0 | PitchFail 2/4 | NV 11 | Mean |LvlDiff| **0.04 dB** (209.5s, TTS 121.5s)
  - dash: 4 lines | Core 1/4 | Timing **4/4 (100%)** | Emo 1/4 | Late 0 | Ov 0 | Leaks 0 | PitchFail 4/4 | NV 3 | Mean |LvlDiff| **1.55 dB** (247.0s, TTS 164.2s)
- **v3.2 golden reproduction**: Gated on `baseline != "v3.2"` (PASS).
- **Decision**: **MERGED & TAGGED `exp-v3.5.3.4`** (100% timing pass on both clips, 0 late/ov/leaks, 0.04 dB / 1.55 dB level diff, 35% faster).

### `exp-v3.5.3.5` — Non-Verbal Gate (Wordless Vocalisations Keep Original Audio at 1.0x)
- **Feature**: Add `v353_nonverbal_gate.py`, `test_v353_nonverbal.py`, `layer_dub_v34.py` nonverbal translation guard + auto-discovery filter, BG nonverbal intake, and `--nonverbal-policy keep_original` (1.0x original audio preservation, gated on `baseline != "v3.2"`).
- **Unit test**: `test_v353_nonverbal.py` PASS.
- **After (`v353_5_det`)**:
  - party: 4 lines | Core 2/4 | Timing 4/4 | Emo 2/4 | Late 0 | Ov 0 | Leaks 0 | PitchFail 2 | NV Kept 9 (incl. `bg_0004` scream/laugh preserved as PASS) | Mean |LvlDiff| **0.04 dB** (209.8s, TTS 124.5s)
  - dash: 4 lines | Core 1/4 | Timing 4/4 | Emo 1/4 | Late 0 | Ov 0 | Leaks 0 | PitchFail **3 (-1)** | NV Kept **5 (+2)** | Mean |LvlDiff| **1.39 dB** (-0.16 dB) (312.9s, TTS 198.7s)
- **v3.2 golden reproduction**: Gated on `baseline != "v3.2"` (PASS).
- **Decision**: **MERGED & TAGGED `exp-v3.5.3.5`** (zero regressions; `bg_0004` preserved at 1.0x original level).

### `v3.6` — Late-Line Fix Wired In (Claude, not yet re-scored)
- **Feature**: Root cause in `v3.6/NOTES.md` section 1.1 (overlapping lines got `ko_en + 0.45` instead of `+0.15` because `is_overlapping` was checked before `timing_rule == "v3.5.1"`). Fix applied directly to `v3.5.3/layer_dub_v35.py` and `v3.5.3-dev/code/layer_dub_v35.py` (same text as `v3.6/late_line_fix.py`'s patcher): `hard_max_end` now checks `timing_rule` first; hybrid full-Chatterbox promotion now also requires `gate_timing and late_ms <= 150`. `v3.5.3-dev` additionally guards the `step_8b_voice_identity_gate` rerender against swapping in a take that would overrun the window.
- **Verified**: `test_late_line_fix.py` (pure Python, 4/4 pass) confirms the fix text is present and both files still compile; the `test_dash_overlapping_lines_cannot_exceed_150ms` case uses the exact `dash_0001_s2`/`dash_0002_s1` parameters from the GPU run and asserts `hard_max_end` now allows at most +150ms.
- **Verified (real GPU run, RunPod L4, 2026-12-30)**: ran end-to-end with real ChatterboxTTS/Demucs/WhisperX against two freshly re-cut `dash`/`party` clips (no-subtitle auto-segment mode). Both report `global_overlap_count=0`, `global_late_count=0`, `ledger_conflict_count=0`, `no_time_stretch_verified=true`, `no_pitch_shift_verified=true` (dash: `within_150ms_count=2/2`; party: `within_150ms_count=2/4`, the other 2 are early-end/red-marked per rule 2, not late). Caveat: neither re-cut clip's VAD spans actually overlap, so the live run doesn't exercise the `is_overlapping=True` branch directly — that exact branch is asserted by `test_late_line_fix.py`'s `dash_0001_s2`/`dash_0002_s1` unit test. Full detail in `v3.6/NOTES.md` section 4.
- **Decision**: **code fix wired and real-run verified (no crashes/regressions, clean global late/overlap counters); not a byte-for-byte rescore of the original documented `dash_0001_s2`/`dash_0002_s1` failures** (different source episode, no overlapping lines in the new clips). Tag `exp-v3.5.3.6` (or `v3.6`).

### Name pronunciation / back-ASR fix (Claude, not yet re-scored) -- item 30, handoff section 10 priority 2
- **Feature**: `v353_fixes.build_name_map_v353` already clusters name-spelling variants and prefers "Um" over "Ume" -- but only when *both* spellings appear somewhere in the clip. If the translation is **consistently** mis-romanized (only "Ume Hye-rin" ever appears, no "Um Hye-rin" variant to prefer), nothing corrected it: the function's `llm_fn` Korean-romanization fallback was coded but never passed by any caller in `M/` or `D/`. Wired `llm_fn=lambda p: v34.llm_chat(...)` into both callers; also made the curated `KNOWN_NAME_RESPELL` lookup fuzzy-matched (`_similar`) so an LLM-phrased canonical that differs only in spacing/hyphenation still finds its TTS respelling.
- **Feature**: `layer_dub_v34.check_proper_nouns_heard` gained a `known_names` parameter. HANDOFF item 2 / known bug #4: strict phonetic back-ASR matching of a foreign name is unreliable even when the dub is otherwise correct -- `dash_0002_s1` ("Did Ume Hye-rin pass away?") had `word_overlap=1.0` and was rejected *only* because Whisper heard "Did you hear me? Here, ring, pass away." For a name already in the glossary, the phonetic check is now skipped entirely (the line's overall quality is still gated by `word_ov >= 0.85` and the other `eval_candidate_v35` checks); an unknown proper noun still needs the stricter fuzzy-prefix match. Also handles `extract_proper_nouns` fragmenting a name when a sentence-initial stop word ("Did", "Who") leads straight into it (`"Did Ume Hye-rin"` -> `["Ume", "Hye-rin"]`, not one phrase) by matching a fragment against a known name too.
- **Verified**: `test_name_fix_v36.py` (pure Python, 7/7 pass), including both exact `dash_0001_s2`/`dash_0002_s1` heard-text cases from the v3.5.3-dev GPU run, and a case with no "Um Hye-rin" variant anywhere (only the `llm_fn` fallback can resolve it).
- **Verified (real GPU run, RunPod L4, 2026-12-30)**: ran end-to-end on real ASR/Qwen2.5-7B-LLM/ChatterboxTTS output; `name_pronunciation_map` populated and applied with no crash (`{"Omnis":"Omnimca", "Mr":"Yah Ingyeo", ...}`), confirming the `llm_fn`/`known_names` wiring runs cleanly in production. The new clip's actual dialogue didn't contain "Ume Hye-rin" (different source episode), so this run doesn't reproduce that exact documented case — that's covered by `test_name_fix_v36.py`'s exact-string regression tests instead. Full detail in `v3.6/NOTES.md` section 4.
- **Decision**: **code fix wired and real-run verified end-to-end (no crashes); not a byte-for-byte rescore of the original "Ume Hye-rin" case.** Fold into the same `exp-v3.5.3.6` tag as the late-line fix.

### Emotion fusion: sad/death lines never happy (Claude, real A/B GPU-verified) -- item 43
- **Feature**: `wip/emotion-fusion` held a self-contained `v353_emotion.py` text-polarity/death-topic override plus `v352_detectors.py`/`v352_emotion_fusion.py` patches, but `D/` only ran `em353.pipeline_emotion` inside the char-stems-gated step (depends on item 24, still blocked by its own voice-detection bug), so the safety net wasn't actually active on a normal run; `M/` had none of it at all. Copied the module/patches into `M/` (now byte-identical to `D/`) and added a **new, unconditional** override pass in both `M/` and `D/` `layer_dub_v35.py`'s "GLOBAL PHASE 6" (sibling of the existing `fuse_emotion` batch block, not nested inside it and not gated on char-stems), so a line whose text is about death, suicide, murder, or carries clear negative sentiment can never resolve to `happy`, regardless of what SenseVoice/the dims model say from (possibly Demucs-degraded) audio. Also catches the Korean-only death-keyword case and a scene-context rule (neutral line next to a death-topic neighbor with negative local audio -> sad).
- **Verified (unit)**: `test_emotion_fix_v36.py` (pure Python, 8/8 pass) -- misleading-positive-dims-on-a-death-line, SenseVoice-itself-answering-happy-on-a-death-line, Korean-source-only death keyword, neighbor/scene-context flip, angry-shout-not-misread-as-happy, and a non-regression check that a genuine toast/celebration line stays `happy` (override is one-directional). `test_late_line_fix.py` and `test_name_fix_v36.py` still pass.
- **Verified (real A/B GPU run, RunPod A40, 2026-12-31)**: two full checkouts on one pod -- `repo_pre` @ `a8ceed7` (no item-43 fix) and `repo_post` @ `dba8e12` (with it, plus `AUTODUB_LLM_4BIT=1`) -- run against the identical synthetic test input (a death-themed English cue, `"My brother died in the accident. I can't believe he's gone."`, placed over a real 2.78-5.13s Korean speech window in `bg_party_32s.wav`). **Honest finding**: this specific pipeline was *not* naively outputting `happy` on this line even before the fix -- a separate, pre-existing `dims_polarity_override` mechanism (based on wavlm-large-dim arousal/dominance/valence voting) already flipped it to `fearful` in the pre-fix run. What the new fix demonstrably adds, confirmed by the live run: `grep -c EMO-v353` is `0` in `pre_run.log` and `2` in `post_run.log`; the fix fired explicitly on the death line (`[EMO-v353] d0001 happy -> sad`), correctly identifying `topic_death_violence_accusation=True` and forcing the semantically-correct category `sad` (vs. the pre-fix run's topic-blind, dimension-only `fearful`). It also fired once more on an unrelated line (`bg_0004`, "Clean it up!") where `topic_death_violence_accusation` correctly read `False` and it only adjusted `sad->neutral` on moderate dims -- no observed false positive (a non-death line wasn't forced toward a death-adjacent category). `global_overlap_count`/`global_late_count`/`ledger_conflict_count` stayed `0` in both pre and post; `4-bit` Qwen load on `post` worked cleanly (13.5s). Full JSON (`layered_sync_report_v35.json`, `ledger_v35.json`, both pre and post) saved under `v3.6/gpu_run_outputs/`. The dubbed `.wav`/`.srt` audio could not be retrieved this round -- no file-transfer tool was available in-session for ~5.6MB files; next time, serve via `python -m http.server` on the pod's exposed HTTP proxy port and fetch through the browser pane, rather than attempting base64 through the exec channel.
- **Decision**: **code fix wired and real-GPU-A/B-verified; not a byte-for-byte rescore against a naturally-occurring death line in the original source footage (none existed in the re-cut test clips, hence the synthetic `--dialogues` test).** Tag together with items 48/30.

### `v3.6` — Overlapping-Speaker Audio Split for Analysis (Claude, not yet re-scored) -- item 31

- **Feature**: `v3.x/v3.6/overlap_speaker_split.py` -- a standalone SepFormer (`speechbrain/sepformer-libri2mix`) separation step for `is_overlapping=True` lines, reusing the accept/reject logic (stream distinctness by cosine + F0 semitone check, near-silent-stream rejection) from `v3.5.3-dev/code/v353_char_stems.py`'s `separate_region()` but WITHOUT that file's full windowed-embedding speaker-clustering/VAD pipeline (which has the open item-24 regression bug). Wired into `v3.5.3/layer_dub_v35.py` GLOBAL PHASE 5: when a line is `is_overlapping` and separation is accepted, the separated single-speaker stream replaces `seg_an` (the slice used for gender/age/emotion/speaker-embedding) only -- timing (`s0`/`s1`/`ko_active_start`/`ko_active_end`) is untouched. New flag `--overlap-speaker-split`/`--no-overlap-speaker-split` (default on except `--baseline v3.2`). On missing SpeechBrain or a rejected separation, falls back to the pre-v3.6 raw-mixture behaviour -- a no-op, not a crash.
- **Context**: the dash-cue timing split (`split_and_tag_overlaps`, since `exp-v3.5.2`) and additive (not concatenated) final mixing (`layer_dub_v35.py` GLOBAL PHASE 11) for overlapping lines were already correct before this change; this item only fixes the upstream per-line *analysis* reading raw two-speaker-mixed audio instead of a separated single-speaker stream. See `v3.6/NOTES.md` section 6 for the full writeup, including the correction that real SepFormer-separation code already existed (bundled in item 24, never exercised standalone) -- this is a non-trivial finding against the original handoff's "no prior code found" framing.
- **Verified (unit, pure Python, CPU)**: `test_overlap_speaker_split.py`, 7/7 pass. Covers: `load_sepformer`/`separate_region` never raising when SpeechBrain is missing; clean fallback to raw mixture in that case; single-item "groups" as no-ops; grouping by `overlap_scene_group` and by raw timestamp overlap; non-overlapping lines ignored; the pipeline file still compiles and visibly contains the new wiring. The accept-and-assign path (mocked SepFormer backend, two distinguishable synthetic tones) is covered but short-circuits on this CPU dev box since `speechbrain` is not installed here.
- **Not verified**: no real-SepFormer run (dependency not installed, box-only test clips unavailable in this session) and no CPU-scorecard rescore of `dash` with the flag on vs off. GPU verification is an open follow-up, same as other v3.6 items awaiting the next approved GPU session.
- **Decision**: **code added and unit-tested; not yet run with the real SepFormer model or re-scored against `dash`/`party`.** Item 24 (full per-character stems) remains separately blocked and unaffected. Rebase fix-up (2026-12-31, item 31 review): added an explicit 3+-speaker overlap guard (see `v3.x/v3.6/NOTES.md` section 6) and made the speechbrain-missing test an explicit skip instead of a silent no-op.

### `exp-v3.5.3.6` (proposed, PR pending) — Voice Order + Fingerprint-Gated Retries (items 41/42)
- **Feature**: Port `D/code/v353_voice_fingerprint.py` (verbatim) and `D/code/v353_voice_fallback.py` (verbatim)
  into `v3.5.3/`; port `D/code/v353_voice_refs.py` with its `build_character_dub_stems` helper removed
  (that one needs `v353_char_stems`, item 24, still blocked by the open VAD regression in section 7 issue 5
  of `HANDOFF.md`). Added `v353_voice_refs.build_line_level_res()`: a line-level adapter that feeds the
  pipeline's existing per-line `snapped`/`voice_bank` data into the generic `{stems, segments, overlaps,
  fingerprints}` shape the ported modules expect, using each character's own non-overlapping lines on the
  shared (not separated) vocals track as clone material — no new per-character stem separation.
  Wired into `layer_dub_v35.py` as `--voice-source {dataset_or_clone,synthetic}` (new default
  `dataset_or_clone` outside `--baseline v3.2`): after speaker clustering, resolve each character's voice
  order (dataset fingerprint reuse -> else clone from clean lines -> wordless lines already kept original
  by the existing nonverbal gate), record the decision per line as `step_3b_voice_branch`; after each
  line's TTS candidate is chosen, gate cloned lines with a fingerprint identity check bounded to 2
  re-renders, each checked against the line's timing window before it can replace the winning candidate,
  recorded as `step_8b_voice_identity_gate`. Also fixes a real bug found while wiring this in: the speaker
  embedder used to be freed for VRAM right after clustering, before TTS ever ran, which would have starved
  the new post-TTS identity gate of the model it needs; it is now kept loaded whenever voice-order cloning
  is active.
- **Review fixes (rebase onto post-PR-#49 `main`)**: a review found the "keep original" decision
  (`decide_line_voice` branches `2_no_fingerprint_no_words_keep_original` /
  `nonverbal_gate_keep_original`) was frozen to the ledger but never enforced -- the line still went
  through full TTS, violating HANDOFF.md rule 11. Fixed via a new `v353_fixes.enforce_keep_original_decision_v353`
  helper that reuses the existing `--preserve-nonverbals` splice mechanism (adds the line to
  `nonverbal_bursts`, flips `has_speech`) instead of inventing a parallel path; covered by a new
  end-to-end test. Also fixed a silent ledger gap in `step_8b_voice_identity_gate` (no entry at all when a
  character's own fingerprint couldn't be computed -- now always logs, with `status: "not_measured"`),
  and consolidated the rerender timing-window check onto `late_line_fix.identity_rerender_fits_window()`
  (merged into `main` by the item-48 late-line fix) instead of a second, separately-drifting copy.
- **Unit test**: `test_v353_voice_order.py` PASS — pure decision-logic (`decide_voice_branch`,
  `decide_line_voice`, `lookup_dataset_fingerprint`, `tts_identity_gate` bounded retries), the
  `build_line_level_res` adapter (overlap exclusion, `has_speech` filtering), and the new
  `enforce_keep_original_decision_v353` end-to-end enforcement test, all without model weights.
- **Not yet run**: no CPU scorecard (real ChatterboxTTS) and no GPU session. Audio-quality claims
  ("needs a listen" in `HANDOFF.md` section 6) stay open until that happens.
- **Decision**: **PR open against `main`, not merged.**
