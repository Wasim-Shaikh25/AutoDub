# ISSUE-106 — feature_audit_text_timing: row-by-row mechanism audit vs `origin/main`

Scope: every row in the four `FEATURES.md` sections that concern text and timing —
`## ASR & hallucination guards` (rows 1–12), `## Translation & verify` (rows 13–31),
`## Sync & length fitting` (rows 32–45), `## Subtitles & discovery` (rows 46–54).
Speakers/voice, emotion, and mix/ops rows are covered by the sibling audits
(`feature_audit_voice_emotion.md`, `feature_audit_mix_ops.md`).

Method: each row's claimed mechanism was located on `origin/main`'s deleted tree
(`experiments/layer_pipeline/`, extracted copy in `.qa-temp/main_tree/` — v3.5.3
filenames: `layer_dub_v34.py`, `layer_dub_v35.py`, `v353_fixes.py`,
`v35_emotion_and_chunking.py`, `v3.6/overlap_speaker_split.py` …) and then
re-found (or confirmed absent) in `src/autodub/` on `fix/audit-followups`, with
the wiring call site checked — a function that exists but nothing calls is not
"present".

## Status vocabulary used below

- **present+wired** — code exists and a production path calls it.
- **present-but-unfed** — code exists and is callable, but a required input
  (flag, evidence field, caller) is missing so it cannot actually fire for users.
- **abstains+draft** — the old heuristic is gone; the code path now no-ops or
  abstains, and an unwired LLM replacement draft exists in `ISSUES/ISSUE-104/` or
  `ISSUES/ISSUE-105/` (named per row).
- **lost** — deleted with the tree; nothing in `src/autodub` does this.
- **changed-tool** — the goal is still met, by a materially different mechanism.
- **merged / n/a** — the row points at another canonical row or was never built.

Gap severity = how much a real defect can slip through because of the delta
(none / low / medium / high). "main path" cites `experiments/layer_pipeline/`
files; "src" cites `src/autodub/`.

---

## ASR & hallucination guards (rows 1–12)

| # | Feature | main mechanism + path | current status | src location | gap | note |
|---|---------|----------------------|----------------|--------------|-----|------|
| 1 | WhisperX turbo + wav2vec2 align, FW fallback | faster-whisper `src_asr` per-VAD-span ASR, `load_source_whisper`/`transcribe_16k_full` — `layer_dub_v34.py` | present+wired | `stages/transcribe.py:515-546` (WhisperX+align), `:550+` (FW fallback); default `config.py:63` | none | Delta: whole-vocals single pass vs per-span ASR — feeds row 9 delta. |
| 2 | Whisper hallucination guards | `_WHISPER_HALLUCINATIONS`/`_is_hallucination_text` `layer_dub_v34.py:1208,:1469` + confidence floors | present+wired — list half abstains+draft | `asr/hallucination.py:14-16` (0.65/-1.2/2.4 gates), `:127-158` (repeat loops), `:161-175` (nonsense tokens); wired `transcribe.py:62,:153` | medium | `HALLUCINATION_PHRASES=()` (`:21`) + credit regex deleted → KO/EN credit-spam passes; draft `ISSUE-104/transcript_corrector.py`. |
| 3 | Internal-pause split >0.9 s | take-level clause split at word gaps — `layer_dub_v34.py:1245-1290` (synth stage, not segment stage) | present+wired | `sync/pauses.py` + `stages/transcribe.py:60`; acoustic second pass `audio/align.py:130` (`INTERNAL_GAP_SPLIT_S=0.90` `:22`); `config.py:108` | none | Same goal, earlier stage in src — strictly better placement. |
| 4 | Ungated acoustic diarization fallback | MFCC+F0 speaker vector `layer_dub_v34.py:529-553` + `cluster_characters_v35` `v35_emotion_and_chunking.py:691` + gender guards | present+wired | `audio/diarize.py` `assign_speakers`; wired `stages/transcribe.py:239-247` (no `HF_TOKEN` / pyannote fail / 1-speaker collapse) | none | Needs GPU validation (accuracy unmeasured). |
| 5 | Vocal-layer 3-way classification | layering was the architecture (fg/`is_bg_speech`/ambient bed) + `_looks_like_laugh_or_murmur` forced-ambient rule | present+wired | `audio/gating.py:20`; wired `transcribe.py:90,:139,:185`; layers `models.py:18-21,:61-70` | low | Delta: laugh/murmur rule deleted → classified by SNR/confidence alone; vocalization flag drafted in `ISSUE-104/transcript_corrector.py`. |
| 6 | `unsubtitled` vocal-region detection | `discover_unsubtitled_bg_speech` scanned VAD-vs-dialogue gaps — `v35_emotion_and_chunking.py:575-601` | present+wired | `audio/align.py:61` `uncovered_speech_regions` + pads `:62-66`; meta count `transcribe.py:227` | none | Src computes uncovered regions once, feeds bleed + discovery — cleaner plumbing. |
| 7 | Background-speech discovery (re-ASR → promote) | same fn, always-on — `v35_emotion_and_chunking.py:575-601`; inline LLM translate per span | **present-but-unfed** | `discovery/background_speech.py:139-203`; wired `stages/transcribe.py:180-182`; gate `config.py:115` | **high** | `discover_background_speech` default False **and exposed nowhere** — no CLI flag, no server Form, no env; only `tests/test_transcribe_background_speech_wiring.py` sets it. The standing rule is unreachable. Deltas: candidates carry source text to Stage 4 (no inline LLM translate); no embedding-distinctness filter; `no_speech` 0.55→0.50. |
| 8 | Junk bg-line filter | confidence/embedding/dup gates + `[BG-FILTER]` log — `v35_emotion_and_chunking.py` (+`filter_bg_candidates` `v353_fixes.py:517`) | present+wired* | `filter_bg_candidates` `discovery/background_speech.py:248-305`: no-ASR-segments, `no_speech>0.50`, garble/compression/logprob, overlap-dup jaccard 0.45, moderate-confidence-on-overlap; decision log `[BG-SPEECH]` `transcribe.py:328` | medium | *Inherits row-7's unreachable flag. Nonverbal-burst + embedding-distinctness gates not ported. |
| 9 | `discover_dialogues_from_vocals` audio-only discovery | VAD spans → lang-ID vote → per-span ASR → merge → inline LLM translate — `layer_dub_v34.py:1611-1700+` | changed-tool | no equivalent module | medium | Src: whole-file WhisperX/FW ASR covers "no subtitles" + optional row-7 discovery. Lost along the way: tonal-SFX/halluc span filters, per-span nonverbal pass, inline LLM translate, merge-close-fragments. |
| 10 | `--dialogues` external JSON ingestion | `dlg_path`/`json.loads` + sorted-on-load guard — `layer_dub_v34.py:1782+` | **lost** | nothing (no flag in `cli.py`) | medium | Hand-supplied line lists unusable; item-79 unsorted-JSON corruption guard gone with it. |
| 11 | `auto` language normalization | (post-audit fix, both lines) | present+wired | `transcribe.py:483-487` + `_apply_detected_source_lang` `:469-476`, applied `:529,:595` | none | — |
| 12 | Per-span language ID | `detect_source_language_by_voting` — `layer_dub_v34.py:1559-1608` (per-span votes + 28 s concat) | **lost** | whole-file `_apply_detected_source_lang` `transcribe.py:469` only | medium | Deleted with the discovery path; no code-mix line handling (confirms the row's `(unverified)`). |

## Translation & verify (rows 13–31)

| # | Feature | main mechanism + path | current status | src location | gap | note |
|---|---------|----------------------|----------------|--------------|-----|------|
| 13 | NLLB-200 translator | main had no offline MT — per-span LLM translate inside discovery | present+wired | `translate/nllb.py:69-122` (batch), `:124-146` (line); `factory.py:22,:105` | low | Delta: `translate` returns `out or text` (`nllb.py:67`) — an empty decode emits the **source** line, and with row-22 abstaining it can pass verify and get dubbed. |
| 14 | Subtitle-first target text | trusted `sub_cues` verbatim — `layer_dub_v35.py:306,:677` | present+wired | `stages/translate.py:41` (`target_subs`), `:88-90,:180-189` (locked verbatim), `:233` (`locked_ids`); snap mode `transcribe.py:113` | low | Delta: `looks_like_source_language` sanity check on locked cues is now vacuous (`:48,:86`) — a wrong-language cue is locked as-is. |
| 15 | Whole-episode LLM context pass | none — main LLM use was per-span translate + name map (`layer_dub_v35.py:1032-1070`) | present+wired (LLM-gated) | `translate/context.py:177+` `polish_with_context`, `WINDOW_LINES=6` `:27`, speaker/gender labels + word budgets `:80-86,:199`; wired `stages/translate.py:283-366` | none | Src-originated. Abstains cleanly with no adapter. |
| 16 | Emotion+intensity in same pass | n/a (per-line emotion lived in v35_emotion module, not translate) | present+wired | `context.py:107,:125,:156-158` parse+normalize; applied `:230-233` | low | Fallback `infer_emotion_offline` is punctuation-only (lexical cue lists deleted 1.18.0) → `ISSUE-104/emotion_tagger.py` draft. |
| 17 | `--llm-verify` repair of suspicious lines | `--llm-verify` existed in `layer_dub_v35.py` flags | present+wired | `_verify_suspicious_translations` `translate.py:369-456`; auto-enable `_resolve_stage4_llm_verify` `:459-512` + VRAM guard | low | Suspicion heuristics thinner: source-lang/literal-gloss/meta-phrase detectors abstain (rows 21-22). |
| 18 | `--one-shot-llm` local 4-bit | n/a src-side feature | present+wired | `translate/local_llm.py` + `llm_adapter.py:139-152` NF4; `translate/llm_budget.py`/`gpu.py:36-38,:199-206` `local_llm_allowed` (≥10 GiB total/7.5 GiB free) + `apply_llm_vram_guard` `factory.py:20` | none | Needs GPU validation. |
| 19 | Remote OpenAI-compatible LLM | n/a src-side feature | present+wired | `translate/llm.py` → `llm_adapter.py` remote adapter; env-key-only-to-default-endpoint `config.py:225-235` | none | B1 fix verified — `OPENAI_API_KEY`/`AUTODUB_LLM_API_KEY` never sent to arbitrary `llm_base_url`. |
| 20 | Shared `llm_adapter` | n/a | present+wired | `translate/llm_adapter.py:48-258`; used `llm.py:42`, `local_llm.py:35`, `build_llm_adapter` for non-translator voters | none | PR #91. Abstains when absent, as designed. |
| 21 | `verify_translation_line` | verify batch + `meaning_gate_v353` `v353_fixes.py:1021-1066` | present+wired — reduced | `translate/verify.py:74-119`: bullets/fences, repetition loops, extreme bloat/truncation, no-spoken-words | medium | Meta-phrase, script-leak, literal-gloss regexes deleted → `ISSUE-104/llm_verify_checks.py` (`check_meta_chatter`, `check_literal_gloss`). |
| 22 | `looks_like_source_language` | script-leak regex in v353 verify batch | **abstains+draft** | `asr/hallucination.py:110-124` still defined; callers `verify.py:99,:143`, `translate.py:48,:86,:193`, `export.py:22` — all no-ops because `detect_text_language`→`""` (`subtitles/language.py:47-53`) | **high** | Target text in source script is never rejected anywhere. Drafts: `ISSUE-104/line_lang_router.py` + `check_source_language_leak`. Compounds rows 13/14/47/51. |
| 23 | `--whisper-draft` second opinion | n/a src-side feature | present+wired | `translate/whisper_draft.py:31-78`; `translate.py:315-336` gated `whisper_translate_supports` (en target); `alts` → `context.py:212` | none | Off by default; fake-tested only → needs GPU validation. |
| 24 | Duration sizing at translate time | `calibrate_wps` per speaker + `_tgt_syl` target-syllable request `layer_dub_v35.py:1488` | present+wired | `sync/length.py:34-37` (`MIN/MAX_WPS` 2.0–3.4, pace 0.85–1.20 `:114-116`); `translate/base.py:106-114` (upfront 2.6 clamp); `context.py:173,:199` budgets | none | v9 per-line actor-rate port — finer granularity than main's per-speaker value. |
| 25 | Translator fallback chain | n/a src-side feature | present+wired | `translate/fallback.py:13-179`; `factory.py:47` `FallbackTranslator(primary, nllb)`; per-line + batch verify before fallback `:55-67,:96-121` | low | Shape is 2-leg (remote **or** local → NLLB), not the 4-leg remote→local→NLLB→stub the row implies; `StubTranslator` is debug-only (`factory.py:18`), never a chain leg. |
| 26 | Meaning/fact gate (`_FACT_GROUPS`) | `meaning_gate_v353` + `_FACT_GROUPS` + added-fact/number-drop checks — `v353_fixes.py:1021-1066` | **abstains+draft** | zero src trace | **high** | "Death"→"relationship" class of swaps passes unchecked; only prompt-level "never invent facts" (`context.py:101`). Draft `ISSUE-104/llm_verify_checks.py:145` `check_fact_preservation` (tracked under ISSUE-105). |
| 27 | Name respell + back-ASR name check | `KNOWN_NAME_RESPELL` `v353_fixes.py:906` + `apply_name_respelling`/`layer_dub_v34.py:1440-1461` LLM romanization + proper-noun back-ASR; wired `layer_dub_v35.py:1032-1070` | **abstains+draft** | zero src trace | medium | `--glossary` (row 28) is the partial replacement. Draft `ISSUE-105/name_respell.py` (stub-tested). |
| 28 | `--glossary` names/terms | show-dataset glossary `layer_dub_v35.py:1035-1068` | present+wired | `cli.py:74` → `config.py:54` → `translate.py:345` `load_glossary` → prompt injection `context.py:46-58,:110-112` | none | — |
| 29 | merged into #107 | — | n/a | — | — | — |
| 30 | English literal-gloss / contraction / discourse-marker tables | (src-side rule tables, deleted 1.18.0) | **abstains+draft** | `sync/variants.py:199-207` `_tighten`/`_expand` return unchanged; `translate/base.py:131-138,:174-183` strip-only | **high** | Draft `ISSUE-104/llm_text_fit.py` (`compress_line_llm`, `expand_line_llm`, `variants_llm`). |
| 31 | `condense_to_window` | (same deleted tables) | **abstains+draft** | `translate/base.py:141-157` = whitespace/punct cleanup only — does not shorten even for English (FEATURES "en/es/fr/de/pt-gated" is stale); called `translate.py:196`, `nllb.py:115,:140` | medium-high | Wired but inert: over-window NLLB lines now reach Stage 5 uncondensed; `predicted_duration`/upfront budgets still measured so the sizing math is intact. |

## Sync & length fitting (rows 32–45)

| # | Feature | main mechanism + path | current status | src location | gap | note |
|---|---------|----------------------|----------------|--------------|-----|------|
| 32 | Rewrite-first sync, stretch ≤±8% | **ZERO** time-stretch doctrine — `layer_dub_v34.py:4,:1249`; "never time-stretch!" `layer_dub_v35.py:1518`; `no_time_stretch_verified` `:2001` | present+wired | `sync/engine.py:25` `max_stretch_pct=8.0`; `sync/rewrite.py:49-54` `capped_speed`; statuses `ok/polish/capped/short/natural_extend`; `needs_rewrite`/`line_fits_window` `engine.py:199-226` | low | Deliberate relaxation vs main's zero-stretch doctrine — documented, but means bounded stretching ships where main rewrote-only. |
| 33 | Onset anchor, borrow caps 0.25/0.35, no cascade | snap to own start + hard end cap at next fg start (PR #19-era src history); main anchored to cue/vocal onset, no borrowing | present+wired | `engine.py:349,:371-377` (anchor to own onset, "never cascade"); `SyncConfig` `:31-32` + `compute_slacks` `:152-184`; end cap `:386-387,:412-424`; `natural`/`exact` modes `:22,:378-387` | none | `natural_extend` (silence borrowing) is a src-side extension documented at `engine.py:47-54`. |
| 34 | Overlap allowance for distinct speakers | `split_and_tag_overlaps`/`split_all_overlap_groups` + dual-ASR on separated overlap audio — `v3.6/overlap_speaker_split.py`, wired `layer_dub_v35.py:576,:592-599` | **present-but-unfed** | gate exists `engine.py:33,:339-340,:358-368` (`allow_overlap` + `_original_overlap` + different speaker) | **high** | Upstream `audio/align.py:219-239 _separate_overlaps` splits every overlapping dubbed window at the midpoint → clip pairs reaching `engine` never overlap → the gate can only fire for bg-promoted segments appended post-align. Additionally `audio/overlap_audio.py` (the port of `overlap_speaker_split.py`) has **no production caller** (tests only), and `BackgroundCandidate.is_overlapping`/`overlap_segment_id` (`background_speech.py:124-125,:199-200`) are dropped by `promote_to_segments` (`:308-340`). Item-31-class bug: genuinely simultaneous speakers are serialized. |
| 35 | 150 ms late-tolerance ceiling | `compute_hard_max_end` strict/legacy — ported Phase C | present+wired | `tts/timing_guard.py:51-86` wired `engine.py:426-465` — runs unconditionally **including** overlapped lines (item-48 shape, comment `:416-424`); `fits_available_window` `:159-177`; `late_tolerance_ms`/`late_line_policy` `config.py:84-85` (strict default) | none | `natural_extend` exempted by design (documented `engine.py:47-54`). Item-69 max/min semantics verified. Needs GPU validation. |
| 36 | Frame snap + scene-cut avoidance | none (main's `--snap-mode` was v3.2 clamp semantics, unrelated) | present+wired | `sync/frames.py:20-101` `snap_decisions_to_frames` + `:104-177` `snap_cut_safe_frames` wired `synthesize.py:635-656`; `sync/scenes.py:34-65` `detect_scene_cuts` + `:72-117` `avoid_cut_straddle` (≤0.35 s) wired `pipeline.py:334-340`; flags `cli.py:66,:68` / `config.py:88-89` | none | Src-originated. |
| 37 | Global A/V `start_time` realignment | none (main had no `-c copy` mux path) | present+wired | `media/ffmpeg.py:117-146` `probe_av_timing`, `:167-202` `align_extracted_audio_to_video` trim/pad, `:214-239` mux-delay pad/trim + `-avoid_negative_ts` | none | Src-originated. |
| 38 | Same-speaker turn merge ~1.0 s | complementary guard `split_mixed_speaker_cues` (never merge ACROSS speakers) `layer_dub_v35.py:300-353` | present+wired | `sync/turns.py:148-184` `merge_speaker_turns` (`SAME_SPEAKER_TURN_GAP_S=1.00` `:22`, `DRAMATIC_SILENCE_S=1.20`, different-speaker never shares `:121-125`) + `expand_turn_window` `:187-218`; wired `synthesize.py:207,:780` | none | Main's cue-merge direction was split-mixed; src's is merge-same — same goal "one thought = one take". |
| 39 | Dialogue variants (≤2 synths) | v35 alternate-seed fast retry `layer_dub_v35.py:1518-1530` | present+wired — rule half abstains+draft | `_synthesize_dialogue_variants` `synthesize.py:1156-1265` wired `:377`; `variants.py:179-196` `request_llm_variants` (only when `not verified_target and _translator_uses_local_llm`); `cli.py:63` `max_variant_synths=2` | medium | Without local LLM the rule path collapses (all variants identical → dedup → single variant = one rewrite shot, the row's original problem). Draft `ISSUE-104/llm_text_fit.py`. |
| 40 | Beat/pause split + pause reinsert (≤0.6 s room tone) | `simulate_placement_with_natural_pause` — `layer_dub_v34.py:1244-1290` (placement-sim level) | present+wired | `tts/beats.py:25-90` `synthesize_with_pauses` + `:93-120` `insert_pauses_into_take` (room tone via `audio/roomtone.py`); `audio/prosody.py:159-188` `detect_internal_pauses` `MAX_INTERNAL_PAUSE_S=0.60` `:155`; wired `synthesize.py:552,:1673` | none | Different layer (post-synthesis vs placement simulation) — same goal, covers digital-zero holes. |
| 41 | Per-take fit loop | end-timing precision loop (±150 ms, −36 dB active end, internal-pause insertion, graded rewrites, ≤5 TTS calls) — `layer_dub_v34.py:4,:149`; `retry_on_late` `layer_dub_v35.py:1557` | present+wired | `audio/trim.py:13-110` (silence trim + internal-gap compress 0.35→0.20 keeping original pauses) via `_trim_wav_path` `synthesize.py:1737-1760`; `_guard_runaway_takes` `:1764+` (`tts/guard.py:62-74`, `MAX_GUARD_RETRIES=2`, `tighter_tts_params` `:86-103`, `pick_best_take` `:106-109`); `_guard_unintelligible_takes` `:326`; 4-gate best-of-N `tts/selection.py` | low | Equivalent coverage, different internals: main measured the take's active end vs ±150 ms; src uses runaway/intelligibility/window gates. |
| 42 | merged into #67 | — | n/a | — | — | Scorecard rebuild → `ISSUE-105` (out of section). |
| 43 | Pre-TTS per-speaker syllable calibration | `calibrate_wps` per speaker — 3.00→1.83 takes/line | changed-tool | `sync/length.py:93-121` `speaker_median_rates` + `line_words_per_second` per-line pace scaling | low | Same goal (fewer wasted takes), different axis — per-line budgets rather than a calibrated per-speaker constant. |
| 44 | `natural_pause` sim + 5 tuning flags | `simulate_placement_with_natural_pause` `layer_dub_v34.py:1244`; `--snap-mode`/`--scoring-mode`/`--retry-on-late`/`--debias-valence`/`--hybrid-tts` `layer_dub_v35.py:235-252` | **lost** (partially covered) | none of the flags exist | low-medium | Coverage map: `retry_on_late` → rewrite loop + late cap (row 35); `natural_pause` sim → beats.py reinsertion (row 40); `hybrid-tts` → `--hybrid-expressive` (different semantics — expressive routing, not fit tests); `snap/scoring-mode` → no equivalent; `debias-valence` → row 73 (unwired anyway). |
| 45 | Emergency concise rewrite | v3.6 NOTES proposal | n/a — never implemented anywhere | — | — | Historical row; keep. |

## Subtitles & discovery (rows 46–54)

| # | Feature | main mechanism + path | current status | src location | gap | note |
|---|---------|----------------------|----------------|--------------|-----|------|
| 46 | Subtitle discovery (explicit/sidecar/embedded/slice) | cues came via `--dialogues` JSON `sub_cues` (`layer_dub_v35.py:306,:677`); embedded-track ranking is src-side | present+wired | `subtitles/discover.py:21-59` `discover_subtitles`, `:62-124` sidecar ranking, `:127-262` embedded track, `:343-456` slice offsets; wired `transcribe.py:104-113` | none | Src-originated machinery; strictly broader than main's. |
| 47 | Track language verification | script+stopword detect before subtitle-first | **abstains+draft** | `subtitles/language.py:66-148` `verify_cues_language` — `detect_text_language`→`""` `:47-53` → und-tag governs `:89-115`; untagged tracks vacuously accepted (`cue_matches_language` True-on-empty `:56-63`) | **high** | Korean/mixed subs can again be treated as English. Draft `ISSUE-104/line_lang_router.py`. |
| 48 | Cue→vocal snapping, monotonic 1:1 | cue trust + `split_mixed_speaker_cues` gender/f0 guards `layer_dub_v35.py:300-353` | present+wired | `audio/align.py:10-134` `snap_cues_to_vocals`: monotonic 1:1 `_monotonic_vocal` `:200-241`, energy-minimum splits `:154-197`, `meaning_mismatch` pin `:137-151`; wired `transcribe.py:130` | none | — |
| 49 | Dash-dialogue cue split | `split_from_dash` + v3.6 overlap tag `overlap_speaker_split.py` (also fed audio separation) | present+wired | `subtitles/parse.py:84-111` `split_dash_dialogue`/`_cues_from_lines` | low | Split itself works; the tag's downstream use (per-speaker audio separation) is the unwired part — see row 34. |
| 50 | Offset + meaning crosscheck | src-originated | present+wired | `subtitles/crosscheck.py:43-92` `estimate_cue_offset`/`shift_cues` wired `transcribe.py:114-119` (`crosscheck_subtitles` default True `config.py:55`); `untrusted_cues` `:119-139` → `subtitle_crosscheck.json` `transcribe.py:195-213` → unlock path `translate.py:261-280` (default off `config.py:59`) | low | LaBSE leg optional + fake-tested → needs GPU validation; offset-shift leg fully live. |
| 51 | Leak-proof subtitle export | exported `layered_dub_*.srt` raw — `layer_dub_v35.py:1953` | present+wired — leak filter degraded | `subtitles/export.py:10-46` `dubbed_export_segments`/`dubbed_subtitle_text` wired `assemble.py:194-202` | medium | Both leak predicates (`looks_like_source_language`, `cue_matches_language`) are vacuous now — a source-language cue text would export clean (consequence of rows 22/47 abstaining). |
| 52 | "Cue w/o audio gets no dub" (rule 4) | dialogues bound to vocal windows | present+wired | unmatched cues → ambient demotion via `classify_vocal_layers` (`align`-bound); when not subtitle_first no segment is created at all | none | No subtitle-only mode — real gap tracked ISSUE-105 (`subtitle_only_mode.md` + `subtitle_only_plan.py` skeleton). |
| 53 | `--no-subtitles` | n/a src-side | present+wired | `cli.py:83` → `config.py:171` `use_subtitles` → `transcribe.py:107` | none | — |
| 54 | `--pick-dense-window` / `find-dense-window` | n/a src-side | present+wired | `dense.py:17-59` `find_dense_window`; `cli.py:18,:86,:311-321`; `pipeline.py:62-67` | none | — |

---

## Summary counts

Classifiable rows: **51** (54 total − merged rows #29, #42 − never-implemented #45).

| Status | Rows | Count |
|--------|------|-------|
| present+wired | 1–6, 8, 11, 13–21, 23–25, 28, 32, 33, 35–41, 46, 48–54 | **38** |
| present-but-unfed | 7, 34 | **2** |
| abstains+draft | 22, 26, 27, 30, 31, 47 | **6** |
| lost | 10, 12, 44 | **3** |
| changed-tool | 9, 43 | **2** |

Rows counted present+wired but carrying an abstaining sub-check (noted in table):
2 (phrase list), 5 (laugh/murmur rule), 14 (locked-cue lang check), 17 (suspicion
heuristics), 21 (script/gloss/meta regexes), 39 (rule-variant path), 51 (leak
predicates).

## Top regressions worth staging fixes for

Ordered by blast radius. All already have drafts or obvious ports — none need new
design.

1. **Row 34 — overlap evidence destroyed before it reaches the gate (high).**
   `_separate_overlaps` (`audio/align.py:219-239`) midpoint-splits every
   overlapping window, so `SyncConfig.allow_overlap`/`_original_overlap` can
   never fire for real simultaneous speakers — the exact defect v3.6 item 31 was
   built to fix. Fix shape: port `audio/overlap_audio.py` into Stage 2 (it is
   already tested, just uncalled) and/or carry `is_overlapping` through
   `promote_to_segments` so the engine's overlap branch is reachable.

2. **Row 7 — `discover_background_speech` unreachable (high).**
   Fully wired code behind a flag nothing can set. One-line fix (CLI flag +
   server Form) — plus decide the nonverbal/embedding gates that were skipped
   in the port.

3. **Rows 22/47/51 (+13/14) — language detection abstention cluster (high).**
   `detect_text_language`→`""` makes the source-leak check, track verification,
   export leak filter, locked-cue sanity check and part of llm-verify suspicion
   all vacuous at once; combined with `nllb.py:67` `return out or text`, a
   failed decode ships the **source line** as the dubbed line. The
   `ISSUE-104/line_lang_router.py` draft unblocks the whole cluster — it is the
   single highest-leverage draft to wire.

4. **Rows 30/31/39 — text-fit abstention cluster (medium-high).**
   `condense_to_window`/`_tighten`/`_expand` no-ops mean over-window translations
   arrive at Stage 5 unfitted and non-LLM runs get a single rewrite shot (the
   original row-39 problem). `ISSUE-104/llm_text_fit.py` is designed for all
   three call sites.

5. **Row 26 — fact gate (high severity, narrow trigger).**
   Only prompt-level "never invent facts" stands between NLLB/LLM and
   death→relationship-class swaps; `check_fact_preservation` draft exists.

6. **Row 10 — `--dialogues` ingestion lost (medium).**
   No way to hand a curated line list; sorted-on-load guard gone with it. Small
   standalone port (load+sort+warn), no LLM needed.

7. **Row 12 — per-span language ID lost (medium).**
   Whole-file detection cannot catch language-mixed sources; the voting function
   (`layer_dub_v34.py:1559-1608`) is a self-contained port candidate if code-mix
   inputs matter.

Not regressions but worth noting in the register: row 32's ±8% band is a
deliberate relaxation of main's zero-stretch doctrine (check before "restoring"
stricter behaviour); row 36/37 are src-originated and have no main counterpart.
