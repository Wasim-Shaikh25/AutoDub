# Feature audit — speakers, emotion, TTS backends (ISSUE-106)

Read-only audit of every scored row in `FEATURES.md` sections
**"Speakers & multi-character" (rows 55–70)**, **"Emotion" (71–84)** and
**"TTS backends & take selection" (85–100)** — 43 scored rows plus 3 merged rows.

**Method.** Each row's "old" mechanism was located on `origin/main` under
`experiments/layer_pipeline/` (mainly `v3.x/v3.5.3/` + `v3.x/v3.6/`; the dev line
`v3.x/v3.5.3-dev/code/` is cited where a mechanism was only ever wired there) via
`git show origin/main:<path>` / `git ls-tree`. Current status was verified by
grep/read over `src/autodub/` on `fix/audit-followups`: a function only counts as
"present" if real code calls it — a ported module with zero `src/` call sites is
`present-but-unfed`, not `present+wired`.

**Verdict vocabulary**

| verdict | meaning |
|---|---|
| `present+wired` | mechanism exists in `src/autodub/` and is called on the real path |
| `present-but-unfed` | code was ported but nothing calls it, or it is called without the data that makes it work (always-abstains / degrades to a no-op) |
| `abstains` | the row describes something never implemented on either side (research docs, failed POCs, blocked designs) — parity, not regression |
| `lost` | mechanism existed and ran on `origin/main`; no equivalent exists in `src/autodub/` |
| `changed-tool` | capability survives under a different mechanism/flags; deltas listed |

Severity: **high** = audible regression risk on real dubs; **medium** = reduced
coverage / auditability; **low** = tooling or parity nuance.

---

## 1. Speakers & multi-character (rows 55–70)

| # | Feature | Main mechanism + path | Verdict | src location | Sev | Note |
|---|---------|--------------------|---------|--------------|-----|------|
| 55 | Per-speaker reference clips (6–12 s, same-gender, expressive-over-loud, SNR double-denoise, `find_misassigned`/`strong_match`) | `v353_voice_refs.py` (`REF_MIN_S=6`/`REF_MAX_S=15` L19-20, `select_reference` L175, `build_reference_audio` L296, `resolve_voice_references` L357) + `v353_voice_fallback.py` (`find_misassigned` L44, `strong_match` L106, `fallback_reference` L289); called `layer_dub_v35.py:806` | **present-but-unfed** | `audio/voice_reference.py`; only `best_reference` (:45) is called — `stages/speakers.py:126,142` | high | `build_reference_audio` (:282), `estimate_snr_db`/`denoise`/`MIN_REF_SNR_DB=18` (:40,199,230), `find_misassigned` (:118), `strong_match` (:180) all have **zero src call sites**; `fallback_reference` (episode-wide WavLM-SV search) never ported. The item-25 "noisy ref → robotic/slurred dub" defence is only half alive. |
| 56 | Cross-episode voice bank / voice-lock (WavLM-SV registry, same-gender filter) | `ShowDataset` registry `v35_emotion_and_chunking.py:881`; `--voice-source`/`--show-dataset` flags `layer_dub_v35.py:257,288` | **present+wired** | `audio/voice_identity.py` `VoiceIdentityRegistry`; `stages/speakers.py:29-30,130,146-161` | low | `MATCH_COS_THRESHOLD=0.82` (`config.py:95`) is a documented uncalibrated placeholder; same-gender match filter at speakers.py:146-152. CLI `prepare-voice-bank` exists. |
| 57 | Fragment merge to 6–10 speakers | `cluster_characters_v35` `v35_emotion_and_chunking.py:692` | **present+wired** | `audio/diarize.py` `consolidate_fragmented_speakers` :512 (called :410), `lock_speaker_genders` :604 (called :411), `_reattach_short_fragments` | low | — |
| 58 | Gender evidence fusion (F0+formant+text+optional neural/face; disagreement → review file; `--speaker-overrides`) | `predict_age_gender`/`analyze_voice_features`/`vote_age_band` `layer_dub_v34.py:258,409,431`; called `layer_dub_v35.py:157,315,643-690` | **present+wired** (reduced) | `audio/speaker_evidence.py` `fuse_all_speakers` → `diarize.py:428-436`; voters via `build_optional_voters`/`temporary_voters` `transcribe.py:242-249`; overrides `speakers.py:73-75` | medium | **Effective voters = f0 + F3 formant only.** Kinship text voter deleted → `ISSUES/ISSUE-104/speaker_gender_voter.py` draft (unwired). Neural/face voters gated by `neural_gender`/`face_gender` (both default True, `config.py:101-104`) but abstain when weights/InsightFace absent → abstains in practice. |
| 59 | Age groups (child/teen/young adult/adult/senior) | `vote_age_band` `layer_dub_v34.py:431` | **present+wired** | `audio/speaker_age.py` `fuse_all_ages` → `diarize.py:444` (behind `age_estimation=True`, `config.py:104`); voters: `child_rule_vote` :201, LLM text voter :127-133 | low | LLM voter needs `llm_adapter` (built only when `age_estimation` on, transcribe.py:248); unvalidated on real footage. |
| 60 | Child-voice ban + F0 pitch clamps (adult ±2 st; child +6/+7 st) + global +0.8 st lift | `PITCH_FAIL_SEMITONES=4.0` gate `v353_fixes.py:825,862-870`, applied `layer_dub_v35.py:1729-1742` → scorecard col `:104`; child clone-ref ban `v353_voice_refs.py:_child_status` :157 | **changed-tool** | `audio/pitch.py` `combined_pitch_semitones` :38 (adult ±2, child [−1,+7], band [−3,+8]), `apply_dialogue_pitch` :96 → `synthesize.py:729-745`, `stages/qa.py:642-651`; global lift `dialogue_pitch_semitones` `config.py:72` | high | **≤4 st PITCH_DISTANCE *gate* is lost**: pitch is shifted but the dub-vs-source semitone distance is never checked — only a `pitch_flat` QA heuristic remains (`audio/qa.py:276-279`; f0 recorded :323-326 but not gated). Child clone-ref ban not found in `voice_reference.py`/`speakers.py` — children get refs like adults. Two different f0 estimators feed pitch math (YIN in diarize vs autocorrelation in prosody). |
| 61 | Post-TTS voice-identity gate (re-embed take, own-vs-other cosine, ≤2 rerenders) | `tts_identity_gate` `v353_voice_fingerprint.py`; `step_8b_voice_identity_gate` ledger `layer_dub_v35.py:1638,1691`; rerender-fit via `late_line_fix.py` | **present+wired** | `tts/identity_gate.py` → `synthesize.py:2003` (`_guard_voice_identity_takes`), `verify_tts_voice_identity=True` `config.py:100`, `MAX_IDENTITY_RETRIES=2`, rerender bounded by `fits_available_window` (`tts/timing_guard.py`) | low | No-ops when <2 embeddable refs; needs GPU validation. |
| 62 | Per-character stems: extract→analyze→dub→stack (VAD→WavLM-SV cluster→SepFormer) | `v353_char_stems.py` (`build_character_stems` :191, `separate_region` :106, `cluster_windows` :143, `prune_fragment_stems` :461); opt-in `--char-stems` `layer_dub_v35.py:295`, called :932-971,1894-1940 | **present-but-unfed** | `audio/char_stems.py`, `audio/overlap_audio.py` — **zero src call sites** (only tests + `ISSUES/gpu_batch.sh` + ISSUE-45 POC import them) | high | Worse than "unwired": on main it was behind a flag but functional; here **no flag exists** (`char_stems`/`char-stems` absent from `config.py`/`cli.py`/`stages/`) — it cannot be enabled at all. ISSUE-102 pending GPU A/B. |
| 64 | Voice order: dataset fingerprint → wordless keep-original → clone own lines | `v353_voice_fingerprint.py` `decide_line_voice`/`decide_voice_branch`/`lookup_dataset_fingerprint`/`stem_fingerprint`; **wired** `layer_dub_v35.py:799-890` (`v353_voice_order` track: `stem_fingerprint` :847, `lookup` :859, `decide_line_voice` :869, `enforce_keep_original_decision_v353` :881, `step_3b_voice_branch` ledger) | **lost** | `voice_identity.py:115 decide_voice_branch` ported but **never called** | high | Per-line 3-branch decision + keep-original enforcement gone. Src approximates branch 1 via registry match (speakers.py:146) and branch 3 via refs; branch 2 (wordless keep-original) routes to `discovery/nonverbal.py` which is an **inert stub** (`checked=False` always, ISSUE-56) — so wordless vocalisations go through TTS. |
| 65 | Per-show character dataset (registry JSON, auto-registration, WavLM cosine ≥0.82, translation refs) | `ShowDataset` `v35_emotion_and_chunking.py:881`; `--show-dataset` `layer_dub_v35.py:257`; glossary reuse for name map :1032 | **changed-tool** | replaced by voice bank (#56) | medium | Voice persistence survives; the dataset's secondary uses (name glossary, translation refs) have no equivalent. |
| 66 | Frozen per-line decision ledger (10 steps, freeze/conflict log) | `v35_ledger.py` `PipelineLedger` :27, `freeze` :40, `freeze_global` :102; ~15 `ledger.freeze` sites in `layer_dub_v35.py` | **lost** | none | medium | `ISSUES/ISSUE-105/decision_ledger.py` built (self-test green) but **unwired**. No per-line step history in src — regressions can't be traced stage-by-stage. |
| 67 | Full-column scorecard + CPU scorecard runner | `v3.5.3/compare_metadata_v35.py` (311 ln; fails cols :90-109, summary :183-202) + `v3.x/tools/run_cpu_scorecard.py` | **lost** | `qa_report`/`sync_report`/`speaker_eval` are different tools | medium | 13-column per-line verdict table (MEANING/BACK_ASR/GENDER/TRUNC/OVERLAP/TIMING_LATE/EARLY_ONSET/INTERNAL_SILENCE/PITCH_DISTANCE + UTMOS/emo) gone; `ISSUES/ISSUE-105/scorecard.py` built, unwired. |
| 68 | `speaker_eval` CLI vs hand-written cast list | n/a (src-native tool) | **present+wired** | `audio/speaker_eval.py` (stage2 `speaker_evidence.json` vs `cast.json`) | low | Needs real-episode run. |
| 69 | Gender/pitch from each character's own track (item 28) | never completed — blocked on item 24 | **abstains** | n/a | low | Parity: never built on either side; partially covered by #62 once wired. |
| 70 | `drop_bg_same_character` (bg chatter never stacked on own fg line) | `v353_fixes.py:660`; **wired only in the dev line** — `v3.5.3-dev/code/layer_dub_v35.py:1194,1258`; never called by the released `v3.5.3/layer_dub_v35.py` | **lost** | none | medium | `ISSUES/ISSUE-105/drop_bg_same_character.py` built (self-test green), unwired. Note: even on main this was dev-line-only wiring. |
| 63 | merged into #62 | — | — | — | — | not scored |

**Section summary (15 scored):** present+wired 6 · present-but-unfed 2 · changed-tool 2 · lost 4 · abstains 1.

---

## 2. Emotion (rows 71–84)

| # | Feature | Main mechanism + path | Verdict | src location | Sev | Note |
|---|---------|--------------------|---------|--------------|-----|------|
| 71 | 15-label taxonomy + per-line emotion/intensity → TTS controls | `emotion_to_tts_controls_v35` `v35_emotion_and_chunking.py:81-98`; LLM batch `classify_scene_emotions_batch` :255 | **present+wired** | `emotion.py` (15-label `EMOTIONS`, `_INDEX_VECTORS`, `_CHATTERBOX` :48-64, `chatterbox_prosody` :160-174, `indextts_emotion_vector` :150, `infer_emotion_offline` :124) | medium | Wired widely (`translate/nllb.py:120,145`, `translate/llm.py:319`, `translate/stub.py:45`, `stages/translate.py:184`, `tts/chatterbox.py:72`, `tts/indextts2.py:141`). **Delta:** lexical cue tables deleted → `infer_emotion_offline` is punctuation-only (emotion.py:127 comment; `:130-146`) — offline/NLLB path tags almost nothing; `ISSUES/ISSUE-104/emotion_tagger.py` draft unwired. |
| 72 | Speaker-relative acoustic intensity scoring | acoustic+textual scoring (v8) | **present+wired** | `emotion.py` `score_vocal_arousal` :216-237 (`speaker_median_rms`, f0 std/slope, cadence), `intensity_from_waveform` :177, `blend_emotion_intensity` :200, `classify_line_emotion` :240 | low | Called `synthesize.py:1357-1366`, `stages/qa.py:359-368`; `audio/qa.py:372-376` feeds f0/cadence/arousal. |
| 73 | Multi-model emotion fusion (SenseVoice → emotion2vec → WavLM-dims; `DIMS_OVERRIDE_MIN_VAL_Z=0.55` gate) | `v352_emotion_fusion.py` `fuse_emotion` :137, `resolve_models` :50, `dims_polarity` :120; called `layer_dub_v35.py:422-424` + per-line fusion :740-745 | **present-but-unfed** | `emotion_fusion.py` — **zero src call sites** (only its test imports it) | high | Ported priority-chain sits dead; the live path uses LLM tag + acoustic arousal only. |
| 74 | audeering wav2vec2 A/D/V dims model | `load_emo_dim_model`/`predict_emo_dim` `v35_emotion_and_chunking.py:146,188`; alt `v352_detectors.py:10` | **present-but-unfed** | `audio/emotion_dims.py` — **zero src call sites** | high | No learned arousal/valence anywhere in the live path; `intensity_from_waveform` heuristics stand in. |
| 75 | Death/violence-topic + negative-text polarity override (sad/death can never render `happy`) | `v353_emotion.py`: `TEXT_RULES` :23, `apply_text_override` :~125, `NEGATIVE_WORDS`/`TOPIC_WORDS`/`KOREAN_DEATH` :~109-167, `pipeline_emotion` :~171; **unconditional** per-line pass `layer_dub_v35.py:750-778` (item 43) | **lost** | none — no polarity/topic guard anywhere in src | high | **The only real-GPU A/B-verified emotion fix.** An LLM tag of `happy` on a death-topic line now flows straight to TTS. Rebuild tracked in ISSUE-105; ISSUE-104 `emotion_tagger.py` + ISSUE-45 curve are semantic partial covers, both unwired. |
| 76 | Expressive-emotion routing (`HybridExpressiveTTSBackend`) | `--hybrid-tts` `layer_dub_v35.py:252` + `v3.6/tts_backends.py` `build_backend` :271 | **present+wired** | `tts/hybrid.py:35-155` (`route_name` :87, `is_high_emotion` gate, IndexTTS2-first fallback Chatterbox :66-83); `factory.py:43-46` behind `hybrid_expressive=True` `config.py:160` | low | Shape differs from main (per-line routing vs Turbo-fit-test+full-final) — src's is the better design; needs GPU listen. |
| 77 | Turbo paralinguistic cues `[laugh]`/`[sigh]`/`[gasp]` | n/a (src-native) | **present+wired** | `tts/chatterbox_turbo.py:196,285` `inject_turbo_paralinguistics`; `factory.py:41` behind `turbo_paralinguistics` `config.py:156` | low | **Default off + CLI-only** (no server field → F-069) — effectively dormant on the web path. |
| 78 | Intensity-envelope transfer | `energy_envelope_transfer` `v3.6/tts_backends.py:364` (`--energy-transfer` flag, default off) | **present+wired** | `audio/envelope.py` `transfer_intensity_envelope` → `synthesize.py:710-728`, `envelope_transfer=True` `config.py:118` | low | Ahead of main: on-by-default here vs opt-in flag there. |
| 79 | Emotion prosody (intensity/F0/cadence → TTS params) | — | **present+wired** | `audio/prosody.py` `extract_prosody`/`map_prosody_to_tts_params` → `synthesize.py:~276-279` | low | Applied as tone nudge (±0.04–0.06 exaggeration). |
| 80 | Continuous arousal/valence affect-curve transfer | research doc + kill test | **abstains** | `ISSUES/ISSUE-45/EMOTION_AFFECT_CURVE_RESEARCH.md`; POC imports the orphan `emotion_dims` | low | Never implemented either side. |
| 81 | Shared-Space Calibrated Emotion Metric | research doc | **abstains** | `ISSUES/ISSUE-13/EMOTION_RESEARCH.md` | low | Known cross-lingual SER bias accepted as intensity-only signal. |
| 82 | Expression-match score 0–100 | `v3.x/tools/expression_metric.py` (`ExpressionScorer`: audeering dims + 1024-d emo embedding) | **lost** | hook remains: `tts/selection.py:59` `expr_score` — always `None` | medium | Gate-4 of `select_best_of_n` can never fire (see #90). No expression scorer exists anywhere in src. |
| 83 | Directional valence debias (`ko_val > dub_val` only) | `compute_emotion_match` `v35_emotion_and_chunking.py:225`; `--debias-valence` `layer_dub_v35.py:246-247` | **lost** | none | medium | Whole dims-based emo-match pipeline was deleted with the tree. |
| 84 | Detector benchmark + `--emotion-model`/`--speaker-model`/`--emotion-fusion` flags | `layer_dub_v35.py:282-286`; `v352_detectors.py` (SenseVoice :35, emotion2vec+ :79, wavlm-large dim :10, speaker bundles :100-148) | **lost** | none — no selectable detector surface | medium | Src is hardwired to heuristic/LLM emotion + WavLM-base-plus-sv identity. |

**Section summary (14 scored):** present+wired 6 · present-but-unfed 2 · lost 4 · abstains 2.

---

## 3. TTS backends & take selection (rows 85–100)

| # | Feature | Main mechanism + path | Verdict | src location | Sev | Note |
|---|---------|--------------------|---------|--------------|-----|------|
| 85 | Chatterbox zero-shot voice cloning | `ChatterboxBackend` `v3.6/tts_backends.py:101` | **present+wired** | `tts/chatterbox.py` → `factory.py:54-64` | low | Production default. |
| 86 | Chatterbox-Turbo (350M, ≥5.2 s prompt pad/loop, per-line fallback) | same module | **present+wired** | `tts/chatterbox_turbo.py` → `factory.py:32-41` | low | — |
| 87 | IndexTTS2/2.5 backend (dual prompt, emotion vector, duration_factor) | `IndexTTS25Backend` `v3.6/tts_backends.py:152` + `DryRunIndexTTS25Backend` :225 | **present+wired** | `tts/indextts2.py` → `factory.py:19-30`; `indextts_emotion_vector` `emotion.py:150` | medium | **Real inference never run** — checkpoints + `install_indextts2.sh` only; item-49-scale risk remains. |
| 88 | Edge-TTS (CPU-debug path) | — | **present+wired** | `tts/edge.py` → `factory.py:17-18` | low | Debug-only; voice table re-enabled 1.18.0. |
| 90 | 4-gate best-of-N take selection | `v3.6/tts_backends.py` `CandidateMetrics` :287, `gate1_timing`/`gate2_back_asr`/`gate3_identity` :304-320, `select_best_of_n` :322; `--rerank-n` `layer_dub_v35.py:271` | **present-but-unfed** | `tts/selection.py` wired at `synthesize.py:1862` | high | Every candidate is built as `CandidateScore(take=t)` — `intelligibility_ok`, `identity_*`, `expr_score` are always `None` (selection.py:56-59), so gates 2–4 pass everyone and it **degrades to `pick_best_take`'s duration/runaway ranking**. The call site is real; the data isn't. |
| 91 | Runaway/hallucinated-take guard | guarded retry in take loop | **present+wired** | `_guard_runaway_takes` `synthesize.py:1764`, `is_runaway_clip` (`tts/guard.py`), tighter-param retries | low | — |
| 92 | Per-line take cache + fingerprint resume | `seg_XXXX.wav` cached takes | **present+wired** | `tts/cache.py` `cache_wav_path` :71-72, `segment_fingerprint` :35, `load_cached_segment` :84, `save_cached_segment` :114; resume `synthesize.py:283-291` | low | — |
| 93 | VRAM-sized parallel TTS worker pool | `--threads` + `ThreadPoolExecutor` `layer_dub_v35.py:253,1822` | **present+wired** | `tts/parallel.py` spawn pool (OOM `step_down_workers` :186,207) + `plan_tts_workers`/`resolve_tts_workers` `synthesize.py:170-183` | low | Stronger than main (spawn isolation + live VRAM clamp). |
| 94 | 1-word-line crash retry w/ safer variants | retry phrasings in take loop | **present+wired** | `tts/chatterbox.py:179,196` (`safer phrasings for 1-word crashes`, punctuation-only); `safer_retry_temperature` `synthesize.py:2126` | low | English carrier phrases deleted → punctuation variants only; `ISSUE-104/llm_text_fit.py` draft. |
| 95 | `TTSBackend` abstraction + `--tts-backend`/`--indextts-emo-alpha`/`--rerank-n`/`--energy-transfer` | `v3.6/tts_backends.py` `TTSBackend` Protocol :70, `build_backend` :271; flags `layer_dub_v35.py:265-277` | **changed-tool** | `tts/base.py` `TTSBackend` + `tts/factory.py` `build_tts` (`settings.tts`) | low | Abstraction survives; flag surface differs — no `emo_alpha`/`rerank`/`energy-transfer` fields exist in `config.py`/`cli.py` (verified). Energy transfer lives on as `envelope_transfer` (#78); `rerank-n` has no equivalent (see #90). |
| 97 | CosyVoice3 backend | GPU POC failed (env conflict) | **abstains** | none | low | Never integrated in either tree. |
| 98 | Fun-CosyVoice3 | GPU POC failed | **abstains** | none | low | Same. |
| 99 | Emotional reference anchors + per-line emo ref | `load_precached_anchors_v35` `layer_dub_v35.py:126-195` (6-style anchors), `pick_best_anchors_v32`, `locked_anchor` :793 | **present+wired** | `stages/speakers.py` `line_emotion_ref`; `synthesize.py:900,1013,1351,1431,1570-1632`; `use_line_emotion_ref=True` `config.py:159`, forced for indextts2 `synthesize.py:1573` | low | Anchors concept folded into refs+hybrid; line's own Korean take serves as the emotion prompt. |
| 100 | Exaggeration/cfg robustness caps (≤0.75 / ≥0.30) + calmer-retry | `MAX_EXAG_ROBUST=0.75`/`MIN_CFG_W_ROBUST=0.30` `v35_emotion_and_chunking.py:77-78`, applied `_clamp` :97-98; also `v353_voice_refs.py` | **lost** | `chatterbox_prosody` `emotion.py:160-174` clamps exag [0.25, **1.25**], cfg [**0.18**, 0.80] | high | Src's mapping **can reach the item-25 robotic zone** main's caps were built to forbid (e.g. `excited` 0.82+0.38·intensity → ~1.0+ exag; cfg floor 0.18 < 0.30). Combined with #55's unwired SNR denoise this is the loudest regression pair in the file. |
| 89, 96 | merged into #76 / #78 | — | — | — | — | not scored |

**Section summary (14 scored):** present+wired 9 · present-but-unfed 1 · changed-tool 1 · lost 1 · abstains 2.

---

## Totals

| verdict | count | rows |
|---|---|---|
| present+wired | 21 | 56,57,58,59,61,68 · 71,72,76,77,78,79 · 85,86,87,88,91,92,93,94,99 |
| present-but-unfed | 5 | 55,62 · 73,74 · 90 |
| changed-tool | 3 | 60,65 · 95 |
| lost | 9 | 64,66,67,70 · 75,82,83,84 · 100 |
| abstains (never built / research) | 5 | 69 · 80,81 · 97,98 |
| **scored total** | **43** | (+3 merged rows: 63, 89, 96) |

vs. `FEATURES.md` self-report: it claims ~26 "in src/autodub" rows in these
sections. Verified: 21 are actually wired today; the other ~5 are
unfed/lost/different, and FEATURES.md's own "Today" text already flags most of
them — this audit **confirms** its hedges and adds file:line evidence for each.

## Top regressions (ordered by audible risk)

1. **#75 death/polarity override — lost.** The only GPU-A/B-verified emotion fix;
   a `happy` tag on a death-topic line reaches TTS unfiltered.
   (`v353_emotion.py` wired unconditionally at main `layer_dub_v35.py:750-778`.)
2. **#100 exag/cfg caps — lost.** `chatterbox_prosody` allows exag→1.25/cfg→0.18,
   past main's item-25 robotic caps 0.75/0.30 (`emotion.py:171-173`).
3. **#55 ref-quality half — present-but-unfed.** SNR double-denoise,
   `find_misassigned`, `strong_match`, episode `fallback_reference` all dead code
   (`audio/voice_reference.py:118,180,199,282`; zero call sites).
4. **#64 voice order — lost.** No per-line fingerprint→keep-original→clone
   decision; `decide_voice_branch` (`voice_identity.py:115`) uncalled and the
   wordless branch is inert (ISSUE-56).
5. **#73+#74 emotion dims/fusion — present-but-unfed.** No learned arousal/valence
   or detector fusion on the live path (`emotion_fusion.py`,
   `audio/emotion_dims.py` orphans).
6. **#90 take-selection gates 2–4 — present-but-unfed.** `select_best_of_n` is
   called but fed take-only candidates → duration ranking (`synthesize.py:1862`).
7. **#62 char stems — present-but-unfed**, and worse than main: no flag can even
   enable it (`audio/char_stems.py`, `audio/overlap_audio.py`; ISSUE-102).
8. **#60 PITCH_DISTANCE ≤4 st gate — lost** inside an otherwise-wired pitch
   feature; pitch is shifted but never verified against source.
9. **#66+#67 ledger+scorecard — lost.** Per-line decision audit trail and the
   13-column pass/fail table are gone (rebuilds exist in ISSUE-105, unwired).
10. **#58 gender fusion degraded** — text kinship voter deleted, neural/face
    abstain → effective voters f0+formant only.
11. **#70 drop_bg_same_character — lost** (dev-line-only even on main;
    ISSUE-105 rebuild unwired).

## Notes & caveats

- Everything marked "needs GPU validation" in FEATURES.md remains true — this
  audit verifies wiring, not audio quality.
- Several `present+wired` rows carry real deltas (documented per-row): #58 fewer
  voters, #71 punctuation-only offline cues, #77 off-by-default CLI-only,
  #94 no carrier phrases, #95 renamed flag surface.
- `ISSUES/ISSUE-105/` already contains built-but-unwired replacements for three
  lost rows (`decision_ledger.py`, `drop_bg_same_character.py`, `scorecard.py`);
  `ISSUES/ISSUE-104/` holds drafts covering #58/#71/#94 gaps. Wiring those is the
  cheapest path to closing ~30% of the lost/abstain rows.
- Sibling reports: `ISSUES/ISSUE-106/verify_gender_pitch.md` (symptom-level
  gender/pitch deep-dive — do not duplicate), `audio_defects.md`, `speed_plan.md`.
