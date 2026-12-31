# Line-by-Line Deterministic Code Audit — `src/autodub/`

**Status: COMPLETE.** Every file under `src/autodub/` — **119 files, ~27,700 lines** — was
read in full on branch `audit/line-by-line`, base `feature/clean-versioning` @ `6559e50`
(post-PR-#90 doc index, post-PR-#91 `lang/generalize-source-target` merge). `git log --follow -p`
was run for every file (archived in `.qa-temp/file-histories.txt`) and inspected wherever a
function implements a numeric rule/threshold or shows porting-era history. Audit-only: nothing in
`src/` or `tests/` was modified. Findings carry stable IDs `F-###` with severity / confidence /
category per the taxonomy below. Scratch per-file notes: `AUDIT_NOTES.md`.

**File count is 119, not the 118 this template was written for** — PR #91 added
`src/autodub/translate/llm_adapter.py` (258 lines), which has its own row below.

## Finding taxonomy

- **Severity:** `critical` / `high` / `medium` / `low` / `nit`
- **Confidence:** `confirmed` (traced, sure) / `suspected` (off, not fully verified)
- **Category:** `business-logic-regression`, `bug`, `dead-code`, `duplication`,
  `hardcoded-value`, `naming`, `doc-mismatch`, `other`

**Verified-true context from the template** (re-checked, all still accurate):
`emotion_fusion.py` orphan (only its test imports it); `overlap_audio.py` + `char_stems.py`
orphans pending ISSUES.md #102; `nonverbal.py` wired but inert (`classify()` always
`checked=False`); `ISSUES.md` tracks the deleted `pipeline/layer_pipeline/` tree, not this code.
PR #91 is now MERGED (not "in progress") — its flagged gaps were audited as named items.

---

## Package: root-level modules

History check: most root files trace to the v4 rewrite (`dd7e6d9`/`489a7af`) plus the chunked-
mode PRs (#26/#28). No silent constant drift found in `git log -p` for the threshold-bearing
files (retry.py, gpu.py, config.py).

| File | Lines | Read? | Purpose (1 line) | Findings (or "none found") |
|---|---|---|---|---|
| `src/autodub/__init__.py` | 3 | [x] | Package docstring + `__version__` | **F-001** (low, confirmed, hardcoded-value/doc-mismatch): `__version__="0.4.0"` and `pyproject.toml:7` `version="0.4.0"` vs `VERSION` file/`VERSIONS.md` current stable `1.17.1` and `app-v*` tags — package metadata diverged from the clean semver ledger; installed package reports 0.4.0 |
| `src/autodub/__main__.py` | 4 | [x] | `python -m autodub` → `cli.app` | none found |
| `src/autodub/batch.py` | 112 | [x] | Season batch runner; stage-major loop; `batch_summary.json`; RunPod auto-stop | Header "then unload" comment verified real (`pipeline.unload()` runs after every stage — F-002 resolved). `resume` honored for stage 1, forced later — correct for stage-major resume. none found |
| `src/autodub/checkpoint.py` | 74 | [x] | `checkpoint.json` store; atomic save; stage tracking | `STAGE_NAMES` contiguous 1..6 confirmed in models.py — `next_stage` assumption holds. none found |
| `src/autodub/chunks.py` | 995 | [x] | `--chunks` mode: silence/keyframe-snapped cut planning, shared prepare pass, per-chunk runs, crossfade merge + join report | **F-003** (**high**, confirmed, bug/business-logic-regression): `make_prepare_seeder.seed()` copies `vad_alignment.json`, `subtitle_meta.json`, `subtitle_crosscheck.json` **verbatim** into the chunk's `stage2/` while `segments.json` rows are shifted by `-k`. Consumers read chunk-relative times: `assemble.py:48 load_bleed_windows` applies whole-episode bleed windows to the chunk's 0-based timeline → suppression at wrong offsets + real bleed missed (the "vad_alignment missing → fall back to segment windows" fallback never triggers because the file exists). Confirmed end-to-end against the producer (`audio/align.py`) and consumer (`stages/assemble.py`). **F-005** (nit, confirmed, other): `_shared_translation_key` imports private `pipeline._FINGERPRINT_EXCLUDED`/`_MIX_ONLY` — private-name coupling. Mini SRT parser duplicated here vs `subtitles/parse.py` (cross-file F-080). `parse_chunk_spec` 0/1-based ambiguity documented; string-vs-float artifacts tolerated by `pipeline._duration` (F-004 resolved) |
| `src/autodub/cli.py` | 383 | [x] | typer CLI: `dub`, `batch`, `find-dense-window`, `prepare-voice-bank`, `merge-chunks`, `serve` | **F-006** (medium, confirmed, bug): `--translator llm` silently forces `one_shot_llm=True` (:105, :263 `one_shot_llm or translator=="llm"`) — with the post-PR-91 remote-LLM design (`--llm-base-url`), choosing the llm translator drags in local-4-bit one-shot semantics that the flag name no longer describes. **F-007** (low, confirmed, other): `batch` lacks `--bg-speech-snr-db`, `--preserve-ambient-bed`, `--retry-attempts`, `--pick-dense-window`, `--voice-bank`, `--subtitle`, and the `--chunks` family — season runs can't tune those. **F-008** (nit, confirmed, other): bare `except Exception: pass` :195 swallowing QA-summary print errors (display-only). `serve --allow-open` correctly gated through `serve_exposure_problem` |
| `src/autodub/config.py` | 335 | [x] | `Settings` (pydantic-settings, 115 fields, `AUTODUB_*` env), validators, `apply_settings_overrides`, `get_settings` | **F-009** (medium, confirmed, bug): `extra="ignore"` + `apply_settings_overrides` — any override key not in `Settings.model_fields` is silently dropped; a mistyped key from CLI/server/job-config is a silent no-op. `chunks.py:733` already defends by filtering on `model_fields` — the hazard is known but only patched at one call site. **F-010** (nit, confirmed, duplication): `apply_settings_overrides` :322-325 re-checks `one_shot_llm→translator="llm"` although `_openai_env_fallbacks` (mode=after validator) already does it on every `model_validate`. `keep_ambient_bed` = `preserve_ambient_bed AND preserve_bg_vocals` — matches mix.py's use (ambient bed gated on bg-vocals flag, intentional). `hf_token` bypasses `AUTODUB_` prefix intentionally (undocumented nit) |
| `src/autodub/cost.py` | 68 | [x] | GPU cost estimate + RunPod stop/terminate REST helper | `response.text[:500]` can embed provider error bodies in summary (acceptable). none found beyond nits |
| `src/autodub/dense.py` | 184 | [x] | `--pick-dense-window`: densest dialogue window via cue overlap else energy; `cut_window` ffmpeg slice | Signature defaults `source_lang="ko"`, `target_lang="en"` (lang section). `_load_cues` probes `video.with_suffix(".srt")` in addition to `discover_subtitles` — partially redundant fallback (harmless). `cut_window` `except: pass` on normalize/probe — cosmetic warning path only |
| `src/autodub/device.py` | 47 | [x] | `cuda_available`, `resolve_device`, `compute_type_for` | **F-011** (nit, confirmed, other): `resolve_device("cuda")` silently downgrades to CPU with only a log warning — explicit `--device cuda` doesn't fail hard (defensible UX call, noted) |
| `src/autodub/emotion.py` | 333 | [x] | 15-label taxonomy, KO/EN lexical cue tables, IndexTTS2/Chatterbox mapping, acoustic arousal + line classifier | **F-016** (medium, confirmed, hardcoded-value/lang): `infer_emotion_offline` applies `_KO_CUES`+`_EN_CUES` to any text with **no lang parameter at all** — Korean substring cues can tag non-Korean lines and English cues other languages. Not in PR-91's flagged gap list — a real remaining hardcoding. **F-017** (nit, confirmed, dead-code): `classify_line_emotion` :313-315 — inside the `shouted` branch `or shouted` is always True → emotion always `"angry"`; the following `if emotion=="neutral"` is unreachable. Calibration constants carry rationale comments; no silent drift in `git log -p` |
| `src/autodub/emotion_fusion.py` | 278 | [x] | Ported 4-vote emotion fusion (Phase D port; orphan — only its own test imports it) | Orphan **re-confirmed** (zero src call sites). **F-018** (low, confirmed, bug+dead-code): `_show_cfg` (:250-259) references `Path` and `json`, neither imported → guaranteed `NameError` if ever called. **F-019** (nit, confirmed, dead-code): `EMOTION_CHOICES`/`SPEAKER_CHOICES`/`FUSION_CHOICES`/`WAVLM_LARGE_COS_MIN` exported, nothing consumes them. `fuse_emotion(lang="ko")` default — dead module, but inconsistent with the generalization direction. Priority chain internally consistent with its docstring (DIMS_OVERRIDE_MIN_VAL_Z=0.55 gate present, distinct from the 0.35 polarity margin) |
| `src/autodub/gpu.py` | 481 | [x] | GPU probing, VRAM-based TTS worker planning, local-LLM VRAM gates, OOM handling | `LOCAL_LLM_MIN_TOTAL_GIB=10.0` matches CLI's "below 10 GiB" help claim ✓. `_share_with_chunks` /`chunk_workers` is always /1 on GPU because `run_chunked_episode` only parallelizes under `backend=="stub"` — consistent but confusing (nit). `tts_budget_for_backend` name table duplicates `normalize_tts_name` (cross-file F-081). CHATTERBOX_TURBO_* constants live in vram.py while TTS_*/INDEXTTS_* live here — arbitrary split (F-082) |
| `src/autodub/languages.py` | 57 | [x] | Language-code maps (NLLB, Edge voices, Whisper names) + resolvers | **F-014** (medium, confirmed, hardcoded-value/lang): silent defaults in shared resolvers — `nllb_code(lang or "en")`, `whisper_code(lang or "ko")`, `edge_voice_for(lang or "en")`, `EDGE_VOICES.get(...,"en-US-JennyNeural")` — empty/unknown input silently becomes English/Korean instead of an error; exactly the class PR #91 removed from function signatures but not from this map layer. **F-015** (low, confirmed, other): `EDGE_VOICES` covers 7 langs vs `NLLB_CODES`' 16 → e.g. `--target-lang ar` silently gets the English voice (see also F-063 which makes the table dead anyway). History: untouched since `489a7af` — these are original-pipeline constants, not drift |
| `src/autodub/models.py` | 169 | [x] | `STAGE_NAMES`, `DialogueSegment`, `SyncDecision`, `JobRecord` | `STAGE_NAMES` contiguous 1..6 ✓. Legacy `layer`/`role` duplicate fields kept in sync by `to_dict`/`from_dict` for on-disk compat (duplication nit, documented). `gender` doubles as age signal ("child") — quirk, matches speaker_evidence's use. `is_nonverbal` documents the ISSUE-56 inert pass-through ✓ |
| `src/autodub/pipeline.py` | 381 | [x] | 6-stage orchestrator: checkpoint/resume fingerprinting, preseed hook, mix-only stage-6 re-run, per-stage retry + VRAM unload | **F-020** (low, confirmed, doc-mismatch+dead-code): `_video_start` docstring says "Container video start_time" but the body probes it, discards it (`_ = start`), and always returns `0.0` — deliberate per inline comment, making the probe dead work and the name a lie (rename or delete). **F-022** (nit, confirmed, other): subtitle fingerprint uses path+size+mtime while glossary/overrides use content hash — a resave of the same SRT triggers full re-run; inconsistent identity schemes. Seeded-chunk logic `(resume or (seeded and stage<=4))` correct; `unload()` after each stage satisfies batch.py's comment. `STAGE_NO_RETRY` includes FFmpegError (documented). "keeping tiny.en for QA" comment — see F-032 dormant-defaults family |
| `src/autodub/proc.py` | 43 | [x] | `run_capture` subprocess wrapper; long-timeout global | **F-012** (nit, suspected, other): `_long_timeout` is module-global mutable state set per pipeline run — in `serve` mode concurrent jobs could race on it (jobs.py runs a single worker today, so latent) |
| `src/autodub/retry.py` | 93 | [x] | `retry_call` bounded retries; NEVER_RETRY; transient-WinLock; CUDA-OOM cache cleanup | **F-013** (nit, confirmed, other): GPU-error heuristic `"cuda" in str(exc).lower()` substring-matches paths/messages containing "cuda" → pointless cache clears (harmless). NEVER_RETRY ordering + `_is_transient_lock` exemption correct |
| `src/autodub/vram.py` | 95 | [x] | CUDA memory snapshot/release; in-place CPU offload on unload | CHATTERBOX_TURBO_* here vs TTS_*/INDEXTTS_* in gpu.py — arbitrary split (F-082). `_torch_modules` del-trap documented. none found |

## Package: `asr/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `asr/__init__.py` | 17 | [x] | Re-export hallucination helpers | none found |
| `asr/cuda_runtime.py` | 170 | [x] | pip-NVIDIA lib discovery + `LD_LIBRARY_PATH` + ctypes RTLD_GLOBAL preload; torch 2.6 weights_only workaround | **F-023** (low, confirmed, other): `allow_trusted_torch_checkpoint_loads` sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` process-wide via `os.environ.setdefault` — disables torch safe-load for *every* later `torch.load`, not just WhisperX/pyannote. Documented and caller-overridable; still a broad knob worth listing |
| `asr/hallucination.py` | 208 | [x] | Whisper hallucination guards — phrase/regex lists, repeat-loop detection, confidence gates | **F-024** (low, confirmed, duplication/hardcoded-value): `DEFAULT_MAX_NO_SPEECH=0.65`/`DEFAULT_MIN_LOGPROB=-1.2`/`DEFAULT_MAX_COMPRESSION=2.4` duplicate `Settings.asr_*` — all production call sites verified to thread settings, so these are dormant footguns (a future caller relying on defaults silently ignores user-tuned values). `HALLUCINATION_PHRASES`/`_CREDIT_RE` KO/EN-only, applied unconditionally — coverage gap for other source languages (lang note). `looks_like_source_language(target_lang="en")` default — dormant, call sites thread settings |

## Package: `audio/` (35 files — largest package)

History check: porting-era commits (Phases A–D) added `char_stems`, `overlap_audio`,
`emotion_dims`, `voice_identity`, `speaker_evidence`; the v6–v9 fix trains reshaped `diarize`,
`mix`, `align`, `qa`, `intelligibility`. Constants carry provenance comments; where comments and
code disagreed it is logged below.

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `audio/__init__.py` | 18 | [x] | Re-exports | none found |
| `audio/align.py` | 253 | [x] | Snap ASR segments to acoustic bounds via VAD; split on gaps; separate overlaps; emit `vad_alignment.json` | Producer side of **F-003** (writes whole-episode times; chunk seeder copies verbatim → high). **F-026** (low, confirmed, duplication): module constants `DEFAULT_PAD_S=0.35`/`search_s=0.70`/`DEFAULT_MIN_GAP_S=0.04`/`INTERNAL_GAP_SPLIT_S=0.90` duplicate `Settings.vad_pad_s`/`vad_search_s`/`same_speaker_gap_ms`/`pause_split_s` — production call sites thread settings, so dormant footguns. Stale "unsubtitled Korean" comment :62 (cosmetic, F-083) |
| `audio/bleed.py` | 188 | [x] | Vocal-bleed suppression on BGM stem: spectral gate + time-domain subtraction | Constants carry v8-hole-regression rationale. `np.hanning` safe under pinned `numpy<2`. `_resample_stereo` is one of ~5 local linear resamplers (cross-file F-084). none found beyond notes |
| `audio/buses.py` | 187 | [x] | Non-speech vocal recovery (laughs/breaths), room-tone hole fill, master-bus glue, leak mask | "leftover Korean speech" docstring — stale wording (F-083). `load_optional_stem` resampler — F-084. Leak-detector thresholds documented. none found |
| `audio/char_stems.py` | 750 | [x] | Per-character overlap separation (VAD→WavLM-SV→SepFormer→stems); **confirmed orphan, ISSUES.md #102** | **F-027** (low, confirmed, bug — latent): `load_sepformer` hardcodes `run_opts={"device":"cpu"}` — whenever wired (ISSUE-102) SepFormer runs CPU-only even on GPU pods. Orphan re-confirmed. `speechbrain`/`librosa` lazy imports undeclared (F-073) |
| `audio/cinema.py` | 158 | [x] | Per-clip cinema blend — spectrum match, air rolloff, early reflections, edge fades | Two more nearest-neighbor resamplers (F-084). Constants documented. none found |
| `audio/diarize.py` | 1416 | [x] | Ungated acoustic speaker clustering — YIN F0 (+CUDA path), MFCC vectors, gender guards, fragment consolidation | **F-028** (nit, confirmed, dead-code): `TARGET_SPEAKER_MIN=6` and `_feature_spread()` never referenced. PR-91 `llm_adapter` wiring **verified real** at both call sites (transcribe.py:245-249, speakers.py:61-69). `consolidate_fragmented_speakers` `or`/`and` predicate without parens — intended but fragile (**F-040** nit). CPU/CUDA F0 paths duplicate the cmnd scan (necessary-evil) |
| `audio/dynamics.py` | 164 | [x] | Feed-forward comp (soft knee), tanh limiter, envelope followers, RMS norm | none found (math verified) |
| `audio/emotion_dims.py` | 132 | [x] | audeering wav2vec2 A/D/V + 1024-d embedding; neutral fallback, never raises (unwired by design, Phase D) | `safetensors`/`huggingface_hub` lazy imports undeclared (F-073); `torch.load` fallback relies on the process-wide weights_only exemption (F-023 note). Head state keys assumed — failure caught by never-raises contract (neutral 0.5s) |
| `audio/envelope.py` | 96 | [x] | Intensity-envelope transfer original→TTS with bounded gain | none found |
| `audio/face_gender.py` | 132 | [x] | InsightFace gender+age voter; abstains gracefully | none found (insightface optional — F-073) |
| `audio/ffmpeg.py` | 636 | [x] | ffmpeg/ffprobe wrappers w/ retry+timeout, PTS alignment, loudnorm two-pass, mux chain, atempo builder | **F-029** (medium, confirmed, bug): `mux_video` :475 `audio_codec="aac" if suffix in {.mp4,.m4v,.mov} else "aac"` — dead conditional; for `.webm` outputs AAC is invalid (WebM accepts opus/vorbis only) → mux fails and the re-encode fallback reuses `aac` → fails again. **Reachable**: `assemble.py:186` preserves the input suffix and `.webm` is in `VIDEO_EXTS` — a webm input runs the whole pipeline then dies at the final mux. `retries_exhausted` + FFmpegTimeout no-retry consistent; t=0-first-frame convention consistent with dense.py/pipeline.py |
| `audio/flow.py` | 142 | [x] | Per-minute flow report (levels, voice switches, drift, clicks) | none found |
| `audio/gating.py` | 179 | [x] | 3-layer classification (foreground/bg-speech/ambient) from active-RMS SNR + ASR intelligibility | **F-030** (low, confirmed, duplication/hardcoded-value): defaults `asr_min_logprob=-1.0`/`asr_max_no_speech=0.45` — a *third* value set for the same quantities (Settings −1.2/0.65, hallucination defaults −1.2/0.65); all three transcribe.py call sites thread settings → dormant footgun. `_looks_like_laugh_or_murmur` token list English-only (F-083). `classify_vocal_roles` compat alias — dead (F-041) |
| `audio/hwcodec.py` | 73 | [x] | lru_cached NVDEC/NVENC probes + encoder pick | none found |
| `audio/intelligibility.py` | 373 | [x] | Post-TTS back-check — WER/overlap via injected/faster-whisper/signal transcribers; take picking | **F-031** (**high**, confirmed, bug/lang): `_WORD_RE=[A-Za-zÀ-ÿ0-9']+` is Latin-only → `normalize_words` returns `[]` for ko/ja/ar/ru/hi/th → ref=[]&hyp=[] → `word_error_rate`=0.0, `word_overlap_ratio`=1.0 → `ok=True`, score=1.0 — **the verify-tts intelligibility gate silently auto-passes every non-Latin target** regardless of what TTS actually said; `_signal_fallback`'s blabber bounds inherit the same bias. **F-032** (low, confirmed, lang): three surviving `target_lang: str="en"` defaults PR #91 missed (:137, :303, :347) + `compare_vocal_layers` :232 — dormant today (every call site threads `settings.target_lang`) but contradicts the "no silent English default" rule. History: `912b0cb` (PR-91) touched this file and left the regex — confirmed gap |
| `audio/intensity.py` | 140 | [x] | RMS/dB helpers, active-speech RMS, layer-aware targets | none found |
| `audio/io.py` | 66 | [x] | soundfile WAV read/slice/write + mono/stereo helpers | none found |
| `audio/loudness.py` | 75 | [x] | ebur128 integrated-LUFS + true-peak measure; target resolution | **F-039** (low, confirmed, bug): `resolve_target_lufs` :57 `mode=="fixed" or explicit_lufs is not None and mode=="fixed"` — redundant second clause (`A or A·B ≡ A`); an explicit LUFS is silently ignored in `match` mode. `match_loudness` — no src callers (F-041) |
| `audio/mix.py` | 560 | [x] | Multi-bus mix: bed + bg/fg dialogue layers, ducking, relevel, anchor lift, recovered laughs, master bus, two-pass loudness | **F-041** (low, confirmed, dead-code): `_duck` (:527) never called; `classify_vocal_roles` (gating) and `match_loudness` (loudness) likewise have zero src callers. **F-033** (nit, confirmed, dead-code): `clear_clip_cache()` is a no-op called at mix_timeline:103 (cache is mtime-tokened in `_load_clip`). `_place_mask_only` loads full clip for length only (nit). `_box_sum_same` convolve-claim off half a sample for even widths (harmless). "background English"/"leftover Korean" docstrings stale (F-083) |
| `audio/neural_gender.py` | 81 | [x] | Optional HF wav2vec2 gender voter; abstains when unavailable | none found |
| `audio/overlap_audio.py` | 322 | [x] | SepFormer separation inside overlap windows, analysis-only; **confirmed orphan (with char_stems)** | Ungrouped-item bucketing is pairwise-anchored not transitive — A∩B + B∩C leaves C ungrouped (nit, analysis quality only). 3+-speaker rejection correctly guarded |
| `audio/pitch.py` | 177 | [x] | Semitone math, child-voice clamps, rubberband→pyrubberband→resample fallback | none found (`pyrubberband` guarded — F-073) |
| `audio/prosody.py` | 376 | [x] | Per-line prosody (intensity/f0/cadence/pauses) + TTS-param mapping + pause-aware splitting | `split_target_text_on_pauses` whitespace-only — **docstring honestly documents** the non-space-script limitation (ja/zh/th); honest docs, contrast F-034's undocumented same-class issue |
| `audio/qa.py` | 527 | [x] | Per-line dubbed-vs-original comparison → needs_resynth; mix-region repair; sanity checks | **F-034** (medium, confirmed, bug/lang): `translation_sanity` word-count gates use `stripped.split()` (whitespace) — for spaceless targets (ja/zh/th) every line counts ≤1 word → `word_count_mismatch` false-positives fire on any ≥2.0s line (→ resynth loops) and the over-count gate can never fire (under-detection). Same dependency as prosody's but **undocumented**. `compare_vocal_layers` `target_lang="en"` default — dormant (call site :375 threads settings; folds into F-032). `audit_segment_sync` same-speaker-only overlap rule documented |
| `audio/roomtone.py` | 163 | [x] | Quietest-grain room tone; region fill; digital-zero hole detection | none found |
| `audio/speaker_age.py` | 383 | [x] | Per-speaker age fusion — child rule, **LLM text-cue voter (PR-91 rewrite)**, neural/face voters | PR-91 voter **verified honest**: `llm_text_age_votes` reads real dialogue via `llm_adapter.complete_json`, abstains on None/failure, weight=min(3,1.5·conf). `_WORD_AGES`/`label_to_group` parse English HF *model labels*, not transcripts — correctly scoped, not a lang violation |
| `audio/speaker_eval.py` | 125 | [x] | CLI scoring of fused gender/age vs hand-written cast file | none found |
| `audio/speaker_evidence.py` | 408 | [x] | Multi-voter gender fusion (F0, F3 LPC, text kinship terms, neural, face, overrides) | **F-036** (medium, confirmed, hardcoded-value/lang): Korean kinship regexes `오빠\|언니`/`형\|누나` remain hardcoded and applied unconditionally — for non-Korean sources the gender text voter silently contributes zero votes while the *age* voter got a language-agnostic LLM path in PR-91 → asymmetric depth of generalization (docstring honestly says "source-language text"). `temporary_voters` age/gender partition via `is_age_voter` correct |
| `audio/splice.py` | 106 | [x] | QA-repair region splice into stems | none found |
| `audio/stretch.py` | 74 | [x] | Time-stretch dispatch: rubberband→pyrubberband→resample | none found (guarded optional dep — F-073) |
| `audio/trim.py` | 220 | [x] | Silence trim + internal-gap compression with fade margins | none found |
| `audio/vad.py` | 286 | [x] | Energy/onset VAD — envelopes, adaptive threshold, regions, snapping, subtraction | "real Korean speech" docstring stale (F-083). `uncovered_speech_regions`'s no-op `cover_ratio` param honestly annotated |
| `audio/voice_identity.py` | 263 | [x] | WavLM-SV voice registry + 3-branch per-line decision + collision checks (replaces VoiceBank) | **F-072** (medium, confirmed, bug/packaging): `librosa` imported **unconditionally** at :95-97 inside `embed_speaker` whenever `sr!=16000` — torch/transformers ARE guarded (:88-91) but librosa is not, and it is declared nowhere in pyproject → hard `ModuleNotFoundError` on the common non-16kHz path in a wired module (verify-tts voice gate). MATCH_COS=0.82 recalibration caveat honest and load-bearing |
| `audio/voice_reference.py` | 306 | [x] | Reference-clip selection + expressiveness scoring + mis-assignment flags + SNR double-denoise | none found (constants carry provenance) |

## Package: `discovery/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `discovery/__init__.py` | 6 | [x] | Package doc; honestly labels background_speech wired, nonverbal thin | none found |
| `discovery/background_speech.py` | 360 | [x] | Re-ASR unsubtitled vocal regions, quality-gate, promote survivors into DialogueSegments | **F-025** (medium, confirmed, bug/lang — one of the 6 named audit files): `_WORD_CHARS_RE`/`_WORD_CHAR_RE` cover Latin+Hangul+Kana+CJK only → for ar/ru/hi/th sources every re-ASR'd candidate scores 0 word-chars → `MIN_SRC_CHARS` rejects ALL background speech as `source_too_short`; generalized off Korean but not script-complete. Also hardcodes `compression_ratio>2.4` while `Settings.asr_max_compression` exists (F-024 family). `nonverbal_gate.classify` correctly gated on `nv.checked` |
| `discovery/nonverbal.py` | 59 | [x] | Deliberately inert `classify()` interface pending ISSUE-56 | none found — matches template's known-context exactly (wired, inert, honestly documented) |

## Package: `server/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `server/__init__.py` | 3 | [x] | Re-export `app` | none found |
| `server/app.py` | 417 | [x] | FastAPI UI backend — token auth, media-root browsing w/ traversal guard, uploads, job CRUD, SSE, downloads | Contract verified: cfg dict is a subset of `JOB_SETTING_KEYS` (+`resume`/`pick_dense_window` job params); `scene_cuts` form → `scene_cut_avoid` key :306 ✓. **F-069** (low): `turbo_paralinguistics` has a Settings field + CLI flag but no Form field → web UI can't enable it. **F-070** (low): `JOB_SETTING_KEYS` lists `bg_speech_snr_db`, `retry_attempts`, `ffmpeg_timeout_s` but cfg never sets them and no Form fields exist — dead allowlist entries; `fg_snr_db` exposed but `bg_speech_snr_db` not (asymmetric). **F-071** (low): `min_gap_ms` web-UI-only knob, no CLI flag — reverse parity gap. Nits: auth cookie `secure=False` (LAN tradeoff, samesite=strict+httponly), no rate-limit on `/api/auth` token brute force |
| `server/jobs.py` | 252 | [x] | In-process single-worker job queue + disk persistence + redaction | **F-037** (low, confirmed, bug): `_persist` writes `public_job_dict(job)` whose config is **redacted** — a queued job resubmitted after server restart loses a *custom* `llm_api_key` (resolve falls back to server key/empty); degradation, not a leak. `resolve_job_llm_credentials` verified correct both directions (client URL + no key → empty key, never the server's key at someone else's host); `settings_from_job_config` re-asserts the resolved key after env-refill — the load-bearing comment is real |

## Package: `stages/` — the real pipeline call graph

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `stages/__init__.py` | 17 | [x] | Re-exports | none found |
| `stages/assemble.py` | 291 | [x] | Stage 6 — bleed suppression, cinema blend, mix_timeline, QA hook, SRT exports, mux, flow report, outputs | Consumer side of **F-003** (`load_bleed_windows` :48 on the verbatim-copied file). `clip_fade_ms=settings.cinema_fade_ms if cinema_blend else 12` — clip edge fade piggybacks on the cinema setting (nit). Flow report correctly runs AFTER QA repairs. `resolve_target_lufs` call consistent with F-039's redundant-clause semantics |
| `stages/extract.py` | 152 | [x] | Stage 1 — audio extract + Demucs 4-stem split + stub mode | OOM→CPU retry real; refuses source-language-mix fallback (honest fail). none found |
| `stages/qa.py` | 822 | [x] | Stage 6.5 — duration/clarity/intensity/layer compare, region repairs, bounded resynth via `build_expressive_tts`, splice, report | `compare_vocal_layers` correctly passes `target_lang=settings.target_lang` (:375) — F-032 family dormant. Resynth bounded by `MAX_QA_RESYNTH`; re-translate path verifies via `verify_translation_line` with correct langs. `emotion="angry"` guess for intensity/prosody mismatches — heuristic nit |
| `stages/speakers.py` | 235 | [x] | Stage 3 — reuse stage-2 clustering, overrides, refs, line clips, VoiceIdentityRegistry | none found (registry same-gender + conflict guard; chunk-aware `speakers_needing_review only=` filter) |
| `stages/synthesize.py` | 2254 | [x] | Stage 5 — prosody/refs/emotion prep, parallel TTS, runaway/intelligibility/voice-identity guards, variants, rewrite loop, fit, placement, sync_report | `select_best_of_n` **genuinely wired** (:1862) with honest degrades-to-`pick_best_take` comment — gates 2-4 unfed, exactly as both docstrings admit. `target_lang` threaded via `settings.target_lang` everywhere (zero literals — PR-91 verified end-to-end). Turbo→chatterbox per-line fallback real (load-failure and line-failure paths). `_guard_voice_identity_takes` properly gated on `verify_tts_voice_identity` + routes rerenders through `fits_available_window`. The 38 `except Exception` blocks: each reviewed — all either log, fall back to a documented degraded path, or guard optional features; none silently swallows a *required* invariant. **F-042** (nit): `_resynthesize_paused_line` discards its `tts` param (`_ = tts`) then rebuilds via the cached helper — misleading dead param. QA-resynth exaggeration=0.78/cfg=0.38 calibrated nit. "Keep tiny.en cached" stale wording (F-083) |
| `stages/transcribe.py` | 613 | [x] | Stage 2 — whisperx→faster-whisper ASR, hallucination filter, 3-layer classify, subtitle discovery/crosscheck, VAD align, bg-speech discovery, speaker assignment + evidence | **F-038** (medium, suspected, bug): `_faster_whisper_transcribe` passes `language=language` where `source_lang="auto"` maps to literal `"auto"` via `whisper_code` — faster-whisper rejects `"auto"` (`_bg_transcribe_fn` correctly maps auto→None; this path doesn't). All three `classify_vocal_layers` call sites thread settings → F-030 dormant. `llm_adapter`→`assign_speakers` verified (PR-91). `_stub_transcribe` hardcoded Korean text — stub-only, acceptable |
| `stages/translate.py` | 558 | [x] | Stage 4 — batched translation + cache, nonverbal skip, condense, context polish, LLM verify | `(settings.target_lang or "en").lower().startswith("en")` gate on `condense_to_window` (:194) — deliberate en-only gate, lang-section item. `apply_llm_vram_guard` called twice (:37,:493) — verified idempotent, harmless. `_resolve_stage4_llm_verify` mutates `settings.llm_verify` — safe on per-job copy. `_repair_is_worse` whitespace word-counts — F-034 family. Whisper-draft call site (:311) runs for any target — see F-061 |

## Package: `subtitles/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `subtitles/__init__.py` | 12 | [x] | Re-exports | none found |
| `subtitles/align.py` | 268 | [x] | Cue→vocal window binding (timing/overlap-driven); named lang-audit file | **Verdict: binding is purely timing-driven — no silent language assumptions in the core logic.** `meaning_mismatch` `len(cue.text.split())>=8` — whitespace words, spaceless cues never trip it (F-034 family). "shifted English line / Korean window" comment stale (F-083). `_split_window` compat wrapper — test-only callers |
| `subtitles/crosscheck.py` | 143 | [x] | Offset estimator + optional sentence-transformers meaning check + leak-proof export filter | `sentence_transformers` optional, logs-and-skips (F-073). none found |
| `subtitles/discover.py` | 468 | [x] | Sidecar/embedded discovery, language verify, slice-offset handling | **F-078** (low, confirmed, hardcoded-value/lang): `LANG_ALIASES` covers only en/ko/ja/zh/es/fr/de — ISO-3 tags for ar/ru/hi/th/id/vi/pt ("rus","ara","vie"...) don't normalize → tag matching degrades to "unknown"; cue-text check rescues most cases. `_read_slice_meta` missing → `Path("").parent`="." added to search dirs (harmless nit) |
| `subtitles/export.py` | 46 | [x] | Leak-proof target-subtitle export | none found |
| `subtitles/language.py` | 239 | [x] | Script-first detection + stop-word voting + track verify | **F-055** (medium, confirmed, bug/lang): `vi`/`id` are in `LATIN_LANGS` but have **no stopword list** → `detect_text_language` returns `"latin"` for them and `cue_matches_language` accepts `"latin"` for ANY Latin-script target → a Vietnamese/Indonesian track is accepted as e.g. an English track; same for any unlisted Latin-script language |
| `subtitles/meta.py` | 25 | [x] | Subtitle metadata model | none found |
| `subtitles/models.py` | 77 | [x] | Cue/track models | none found |
| `subtitles/parse.py` | 155 | [x] | SRT/ASS/VTT parsing + cue cleaning (tags, SDH, speaker prefixes) | **F-054** (**high**, confirmed, bug/lang): `_is_nonspeech` (:153-155) keeps only A-Za-z+Hangul+kana+CJK — a cue in Arabic, Cyrillic, Devanagari, Thai, Hebrew tokenizes to empty → cue **dropped at parse time** as "nonspeech". `language.py`'s `SCRIPT_LANGS` detects those scripts fine — the parse layer silently discards what the detect layer accepts. `_SDH_PAREN` English SDH token list and `_SPEAKER_PREFIX` ASCII-only — non-English cues survive cleaning (minor, same family) |

## Package: `sync/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `sync/__init__.py` | 21 | [x] | Re-exports | none found |
| `sync/engine.py` | 482 | [x] | Placement planning (natural/exact), slack borrow, gap+overlap+late-tolerance enforcement | Independently re-verified per template instruction (didn't trust the earlier finding): `compute_hard_max_end`/`late_tolerance_ms` wired with extensive honest docs; `natural_extend` exemption deliberate; `min_gap` vs `late_tolerance` both 150 by documented coincidence. **F-043** (nit): `_ = n` dead binding :183. No unintentional regression found in `git log -p` — Phase-C commit `1b293d6` changes are commented as ported |
| `sync/frames.py` | 177 | [x] | Frame-snap | Independently re-verified; ordering (snap→cut-fix→re-snap) consistent with synthesize.py. none found |
| `sync/length.py` | 84 | [x] | Per-line word budget scaled by the actor's own syllable pace | **F-056** (medium, confirmed, bug/lang): `count_syllables` covers Hangul/kana/Han/Latin-vowels only → ru/ar/th/hi source text scores 0 → pace-adaptive sizing silently falls back to flat 2.6 wps — graceful but the feature silently doesn't apply; docstring still says "English word budget" |
| `sync/pauses.py` | 46 | [x] | Pause detection helpers | none found |
| `sync/rewrite.py` | 54 | [x] | Rewrite-attempt bookkeeping | none found |
| `sync/scenes.py` | 117 | [x] | Scene-cut avoidance | none found |
| `sync/turns.py` | 282 | [x] | Merge continuation cues into speaker turns | **F-077** (low, confirmed, bug/lang): `TERMINAL_PUNCT_RE` misses CJK `。！？` → ja/zh turns merge more aggressively via the no-terminal-punct path; `starts_as_continuation` `islower()` never fires for caseless scripts; `word_count` whitespace-based (F-034 family) |
| `sync/variants.py` | 295 | [x] | Tight/standard/expanded variant generation, ranking, LLM variants — **PR-91 focal file** | PR-91 gates **verified**: `target_lang` required (no default), threads `generate_rule_variants`→`_tighten`/`_expand`→`compress/expand_target_text`; English rule tables no-op for non-en (docstring admits). **Three residuals the docstring does NOT admit** — **F-057** (medium): `estimate_syllables`/`predicted_duration`/`speaker_syllable_rate` Latin-only (`[A-Za-z']+`,`[aeiouy]+`) → non-Latin target predicts 0.12s floor → `rank_variants` overrun/underrun scoring meaningless → variant ranking effectively arbitrary. **F-058** (medium): `meaning_overlap` Latin-only → empty source set → returns 1.0 for any non-empty candidate → meaning-preservation penalty vacuous for non-Latin targets. **F-059** (medium): `llm_variant_prompt` still says "Rewrite this spoken **English** dialogue" and never injects `target_lang` — for target=ja the LLM is told the line is English. `parse_llm_variants` fallback hardcodes `window_s=2.0` (nit). History: `3959839`/`912b0cb` confirm PR-91 touched exactly this file and left these |

## Package: `translate/` — 14 files (incl. new PR-91 file)

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `translate/__init__.py` | 3 | [x] | Re-exports | none found |
| `translate/base.py` | 427 | [x] | Translator ABC + compress/expand/condense text-fitting helpers — PR-91 focal | **Verified**: `compress_target_text`/`expand_target_text` take REQUIRED `target_lang`, no-op for non-en (documented). `condense_to_window` extended to en/es/fr/de/pt — the contraction/discourse tables are English regexes that harmlessly no-op on es/fr/de/pt text (budget check + punct cleaning still act — acceptable). `_token_key`, `_restore_terminal_punct` dead (already flagged in ARCHITECTURE_PROPOSALS.md — confirms that doc's list) — **F-041** family |
| `translate/context.py` | 252 | [x] | Whole-episode LLM context pass (gender/emotion/draft edits) | **F-061** (medium, confirmed, bug/lang): `{target_lang} second opinion (from the audio)` label wraps `whisper_draft` output — which is **always English** (Whisper's translate task is en-only). For target≠en the LLM prompt mislabels English text as the target language; and `stages/translate.py:311` runs whisper_draft for any target — wasted large-v3 pass for non-en targets. Real PR-91 miss. Locked human-sub lines protected; every edit re-verified; `_worse` whitespace-word guard (F-034 family) |
| `translate/factory.py` | 118 | [x] | remote→local→NLLB→FallbackTranslator chain; verifier/context builders | Verified consistent; `build_llm_verifier`/`build_context_llm` mirror correctly. none found |
| `translate/fallback.py` | 150 | [x] | FallbackTranslator — primary→secondary chain | **F-060** (low, suspected, bug): `translate_batch` returns primary results **without** the per-line `verify_translation_line` that `translate_line` applies — a future batching LLM primary would silently skip the verify gate (today's LLM backends don't batch; latent) |
| `translate/llm.py` | 320 | [x] | LLMTranslator — delegates to shared adapter (PR-91) | PR-91 delegation verified; prompts interpolate `{source_lang}`/`{target_lang}` properly. none found |
| `translate/llm_adapter.py` | 258 | [x] | **NEW FILE (PR #91, commit `912b0cb`)** — shared `complete_raw`/`complete_json` adaptor: RemoteLLMAdapter + LocalLLMAdapter, `build_llm_adapter` remote→local→None | Clean. Retries via `retry_call`; both translators delegate internally; speaker_age wiring confirmed; `temperature=0.0`+`do_sample` edge is unreachable from real call sites. none found |
| `translate/llm_budget.py` | 96 | [x] | LLM token/VRAM budget helpers | `apply_llm_vram_guard` verified idempotent (the stages/translate.py double-call is harmless). none found |
| `translate/local_llm.py` | 64 | [x] | LocalLLMTranslator — local 4-bit via shared adapter | Nit: `__init__` builds an unused `RemoteLLMAdapter("")` in `super().__init__` before overriding — harmless. none found |
| `translate/nllb.py` | 198 | [x] | NLLB-200 translator + rewrite paths | All rewrite paths thread `target_lang` ✓; Call-911→119 regression-guard comment real. none found |
| `translate/result.py` | 24 | [x] | TranslationResult model | none found |
| `translate/stub.py` | 88 | [x] | Stub translator | Korean phrase table + `"en"` literals — stub-only by design (note). none found |
| `translate/verify.py` | 326 | [x] | `verify_translation_line` — per-line translation sanity gate | **F-062** (**high**, confirmed, bug/lang): `_SPOKEN_RE` accepts Latin+Hangul+kana+Han only → ar/ru/hi/th candidate text fails `no_spoken_words` (:99) → verification **rejects all output in those scripts**; `_is_repetition_loop` tokenizer excludes the same scripts → loop check silently off for them. Same `{Latin+Hangul+kana+Han}` allowlist as F-054 — this is a **pattern**, not a one-off. `_is_interjection` en-only fallback and `literal` gloss en-gate are explicitly documented ✓ |
| `translate/whisper_draft.py` | 78 | [x] | Whisper audio-translation second draft | Root of F-061 — docstring honestly says it "writes English directly". `language=source_lang` passed unguarded — `source_lang="auto"` fails the same way as F-038 (minor, same class) |

## Package: `tts/`

| File | Lines | Read? | Purpose (1 line) | Findings |
|---|---|---|---|---|
| `tts/__init__.py` | 3 | [x] | Re-exports | none found |
| `tts/base.py` | 29 | [x] | TTSBackend protocol | none found |
| `tts/beats.py` | 120 | [x] | Beat-duration line splitting | Whitespace word counting (F-034 family nit). none found |
| `tts/cache.py` | 158 | [x] | TTS take cache keyed by content digest | Fingerprint includes `target_lang` ✓; digest = size+mtime+content sound. none found |
| `tts/chatterbox.py` | 220 | [x] | Standard Chatterbox backend | **F-064** (medium, confirmed, hardcoded-value/lang): `_chatterbox_lang` maps en/ko/ja/zh/es/fr/de → `"en"` for **all** other targets (ar/ru/hi/th/id/vi/pt get `language_id="en"` on the multilingual model) + `(language or "en")` double-default — silent wrong-language hint. **F-065** (low, confirmed, bug/lang): `utterance_candidates` injects English `"Well, {stem}."`/`"{stem} now."` retry phrasings into non-English lines on the crash-retry path |
| `tts/chatterbox_turbo.py` | 379 | [x] | Chatterbox-Turbo backend (350M 1-step) | **F-066** (medium, confirmed, bug/lang): `language` param accepted at :47 then **silently dropped** — `_TURBO_BLOCKED_KWARGS` includes `language_id`; non-English text goes to an English-only model with no warning when `language!="en"`. Per-line turbo→chatterbox fallback verified real (load-failure and line-failure); prompt-looping for <5.2s refs verified |
| `tts/edge.py` | 57 | [x] | Edge-TTS backend | **F-063** (medium, confirmed, bug/dead-code): `settings.edge_voice` defaults to non-empty `"en-US-JennyNeural"` → `edge_voice_for`'s override branch always wins → the `EDGE_VOICES` per-language table is **dead in default config**; `--tts edge --target-lang ko` uses an English voice unless the user also passes `--edge-voice` |
| `tts/factory.py` | 67 | [x] | Backend factory — turbo→chatterbox fallback, indextts2, hybrid wrap | `settings.backend` verified a **live** field (config.py:33 `BackendProfile`) — not dead legacy. Turbo→chatterbox fallback real; indextts2 init unguarded (raises raw — asymmetric vs turbo's logged fallback, nit); chatterbox failure → honest "Edge-TTS fallback is disabled" RuntimeError ✓; `hybrid_expressive=True` wraps turbo by default |
| `tts/guard.py` | 128 | [x] | Runaway/hallucination take guard | `_WORD_RE` Latin-only again **but** `spoken_word_count` falls back to whitespace tokens and `expected_spoken_duration` has a char-count bound → for CJK the expected duration is biased LOW → runaway threshold laxer but still fires (F-034 family with partial mitigation). SEC_PER_WORD band honestly documented as English-conversational |
| `tts/hybrid.py` | 200 | [x] | Hybrid expressive routing — high-emotion lines → IndexTTS-2.5 else Chatterbox | **Truthfulness verified**: routing predicate reachable; absent-model fallback logs + degrades to standard Chatterbox exactly as CLI help claims; `indextts_checkpoints_available` counts ANY file in dir → IndexTTS2Backend may still fail → warning + fallback ✓ safe; `build_expressive_tts` never returns flat turbo for QA repairs ✓ |
| `tts/identity_gate.py` | 131 | [x] | Voice-identity rerender gate | Wired from synthesize.py (:2003) via `fits_available_window` ✓. `identity_rerender_fits_window` + `should_accept_hybrid_full_take` — **F-076** (low, confirmed, dead-code): zero src callers (ported for tests/Phase-C use; docstring admits it). "Design ambiguity" note on the duration-domain approximation is honest |
| `tts/indextts2.py` | 186 | [x] | IndexTTS2/2.5 backend — inspect-driven kwargs building | `_indextts_lang`: ko→"EN", unlisted→"EN" — model has no ko/ar/ru modes, silent fallback (**F-079** low, lang). `duration_factor_for` whitespace-words + 0.36s/word English calibration (F-034 family). `**` marker added by `_generate_param_names` but never checked by `_accepts` — dead marker (nit) |
| `tts/parallel.py` | 261 | [x] | VRAM-sized parallel TTS workers, OOM step-down, crash recovery | `gpu_assignments` always returns `count`-length list → `assignments[0]` at :244 safe ✓. none found |
| `tts/selection.py` | 115 | [x] | 4-gate `select_best_of_n` take selection | **WIRED** (synthesize.py:1862) — resolves the orphan question; gates 2-4 receive no data at the call site today → degrades to `pick_best_take` ranking, admitted openly by both docstrings ✓ truthful |
| `tts/stub.py` | 45 | [x] | Stub TTS | none found |
| `tts/timing_guard.py` | 177 | [x] | `fits_available_window` + hybrid take timing acceptance | `should_accept_hybrid_full_take` (:89) — **F-076** family: zero call sites; only `fits_available_window` is wired. Honest docstrings |

---

## Cross-File Findings

- **F-080** (nit, confirmed, duplication): two mini SRT parsers — `chunks.py` `_read_srt`/`_parse_ts`/`_ts` vs `subtitles/parse.py`'s real parser.
- **F-081** (nit, confirmed, duplication): `gpu.py tts_budget_for_backend` name table duplicates `normalize_tts_name`'s alias table.
- **F-082** (nit, confirmed, other): TTS VRAM constants arbitrarily split — `CHATTERBOX_TURBO_*` in `vram.py`, `TTS_*`/`INDEXTTS_*` in `gpu.py`.
- **F-083** (low, confirmed, doc-mismatch): stale Korean/English wording left by the generalization — `align.py:62` "unsubtitled Korean", `buses.py` "leftover Korean speech", `vad.py` "real Korean speech", `mix.py` "background English"/"leftover Korean", `synthesize.py` "Keep tiny.en cached", `subtitles/align.py` "English line/Korean window", README "subtitle-first English"/"Multi-beat English lines"/"Layer 2 English". Cosmetic; the code paths are lang-parametrized — but it is PR-91's flagged docs gap, confirmed present.
- **F-084** (nit, confirmed, duplication): ~5 independent inline linear/nearest resamplers — `bleed.py _resample_stereo`, `buses.py load_optional_stem`, `cinema.py` ×2, `diarize.py _resample_linear`, `speaker_evidence.py _resample_lowpass` (plus `chunks._merge_wavs` inline) — no shared helper.
- **F-024/F-026/F-030 cluster** (low, confirmed, duplication/hardcoded-value): three different default value sets for the same ASR-confidence quantities — Settings (−1.2/0.65/2.4), `hallucination.py` defaults (−1.2/0.65/2.4 — same), `gating.py` defaults (−1.0/0.45 — *different*), `align.py` constants, `background_speech.py`'s hardcoded `2.4`. All production call sites thread settings → dormant footguns, but a future call relying on defaults silently gets a third gate.
- **F-073** (low, confirmed, other/packaging): optional deps imported lazily but declared nowhere — `pyrubberband` (stretch.py:55, pitch.py:143 → False fallback), `safetensors` (emotion_dims:66), `sentence_transformers` (crosscheck.py:99), `huggingface_hub` (emotion_dims:56 — only in the `indextts` extra but emotion_dims is not indextts-specific), `insightface` (face_gender:89 — documented optional), `speechbrain`+`librosa` (char_stems — orphan). All guarded except F-072.
- **F-074** (nit, suspected, other): `av` declared in pyproject `dependencies` but zero `import av` in `src/` — possibly dead declared dependency.
- **Settings↔surface parity cluster** (F-069/F-070/F-071): `turbo_paralinguistics` unreachable from web UI; `bg_speech_snr_db`/`retry_attempts`/`ffmpeg_timeout_s` dead JOB_SETTING_KEYS entries; `min_gap_ms` web-only with no CLI flag.

---

## Language-Generalization Verification (targeted check — its own subsection)

Scope: every `target_lang`/`source_language` parameter, every hardcoded `"en"`/`"ko"`/`"english"`/`"korean"` literal, and every call site of the PR-91 renamed functions.

**Call-site check — PASS, zero literals.** `compress_target_text`, `expand_target_text`,
`condense_to_window`, `generate_rule_variants`, `request_llm_variants`, `parse_llm_variants`,
`_tighten`, `_expand`: every call site passes `settings.target_lang` or a threaded
`target_lang=` variable. Verified at synthesize.py:1190-1295, stages/translate.py:194-195,
llm.py:111/127/175/208, nllb.py:115/140/162/170/184/192, stub.py:76/88, variants.py internal.

**Param-threading check — PASS.** Every function that takes `target_lang`/`source_language`
uses it to gate/select behavior, with two real exceptions: `chatterbox_turbo.py` accepts
`language` then drops it (F-066), and `emotion.py`'s `infer_emotion_offline` has *no* lang
parameter at all (F-016).

**Literal sweep — every remaining hit accounted for.** Legitimate classes: (a) user-facing
defaults `cli.py`/`config.py`/`server/app.py`/`dense.py` `source_lang="ko"`, `target_lang="en"`;
(b) explicitly-gated English heuristics with honest docstrings (variants.py, base.py,
verify.py `_is_interjection`); (c) language maps (languages.py, language.py, LANG_ALIASES);
(d) stub backends. Everything else is a logged finding.

**The systematic residual class — `{Latin+Hangul+kana+Han}` allowlists.** The same script
allowlist shape appears in **four independent places**, each silently broken for
ar/ru/hi/th/he etc.: `parse.py` `_is_nonspeech` (**F-054**, high — drops cues),
`verify.py` `_SPOKEN_RE` (**F-062**, high — rejects all translations),
`background_speech.py` `_WORD_CHARS_RE` (**F-025**, medium — rejects all bg speech),
`intelligibility.py` `_WORD_RE` (**F-031**, high — vacuous gate). This is the single most
important pattern the generalization left behind: detection layers accept these languages,
processing layers silently drop them.

**Whitespace-word family (F-034):** `qa.py translation_sanity`, `stages/translate.py
_repair_is_worse`, `context.py _worse`, `subtitles/align.py meaning_mismatch`,
`sync/turns.py word_count`, `sync/variants.py estimate_syllables` (F-057), `tts/beats.py`,
`tts/indextts2.py duration_factor_for` — spaceless-script targets misbehave.

**Dormant English defaults (F-032 family):** `intelligibility.py` ×3, `qa.py
compare_vocal_layers`, `hallucination.looks_like_source_language` — every call site verified
to thread `settings.target_lang`; the defaults are latent footguns, not live bugs.

**PR-91 itself verified honest** where it claims completeness: `compress/expand_target_text`
no-op for non-en; `_tighten`/`_expand` no-op for non-en; `llm_adapter` delegation real;
`speaker_age` LLM voter abstains cleanly; `target_lang` required everywhere it claimed.

**PR-91's residuals it did NOT claim:** F-057/F-058/F-059 (variants.py), F-061
(whisper_draft mislabeled + runs for non-en), F-063 (edge voice table dead),
F-064/F-065/F-066 (chatterbox language hints), F-036 (Korean kinship gender voter),
F-016 (emotion cues unparametrized), F-055/F-056/F-077/F-078 (subtitle/sync coverage gaps),
F-014/F-015 (languages.py resolver defaults).

---

## CLI ↔ Server ↔ Settings Surface (targeted check — added item)

- **turbo_paralinguistics** — Settings field (config:155) + CLI flag (:115,:273) + threaded to
  backend, but **no web Form field** → web UI cannot enable it. **F-069** (low).
- **min_gap_ms** — web Form field + JOB_SETTING_KEYS, **no CLI flag** → CLI cannot set it.
  **F-071** (low).
- **JOB_SETTING_KEYS dead entries** — `bg_speech_snr_db`, `retry_attempts`, `ffmpeg_timeout_s`
  are in the allowlist but no Form field and no cfg entry → never settable via web.
  **F-070** (low). `fg_snr_db` exposed but `bg_speech_snr_db` not — asymmetric.
- **`--translator llm` forces `one_shot_llm`** — **F-006** (medium), semantics drift post-PR-91.
- **`batch` command option gaps** — **F-007** (low).
- Everything else verified clean: all `dub` options reach `get_settings`; cfg dict ⊂
  JOB_SETTING_KEYS (+job params); `scene_cuts`→`scene_cut_avoid` mapped; pick/resume/media_path
  are job params, correctly not Settings fields.

## Packaging / Dependency Consistency (targeted check — added item)

- **F-072** (medium, confirmed): unguarded `import librosa` at `voice_identity.py:95` on the
  `sr!=16000` path — librosa declared nowhere → hard crash in a wired module.
- **F-073** (low): six optional deps lazily imported but declared nowhere (guarded — see
  Cross-File). Runtime `ImportError`-as-skip instead of install-time declaration.
- **F-074** (nit, suspected): `av` in `dependencies` but never imported in `src/`.
- `Dockerfile`/`install_indextts2.sh` `INSTALL_INDEXTTS` path: `indextts2.py` uses lazy
  `import indextts` guarded by `indextts_checkpoints_available` — consistent with
  "extra only if asked" design ✓.
- `pyproject version = "0.4.0"` vs VERSIONS.md `1.17.1` — **F-001**.

## Tests/ Naming-Convention Consistency (targeted check — added item)

- **F-075** (low, confirmed, naming): **10 version-baked test filenames** remain —
  `test_batch_b_regressions.py`, `test_pr20_v8_fixes.py`, `test_pr21_review_fixes.py`,
  `test_v4_redesign.py`, `test_v7_fixes.py`, `test_v8_fixes.py`, `test_v9_age_eval.py`,
  `test_v9_gender_evidence.py`, `test_v9_small_fixes.py`, `test_v9_translation_context.py`.
  The AGENTS.md naming rule was applied to `src/` but never propagated to `tests/`.
  (`test_batch_cost.py`'s "batch" names the batch feature — not a violation.)
- **Zero stale imports**: AST check of every `from autodub.* import X` in `tests/` against the
  actual top-level symbols of all 119 modules — **all resolve**; no references to
  `compress_english`/`expand_english`/other pre-rename names remain.
- Function-level names inside test files are descriptive (no `_vN`/`_prN` inside).
- `test_v9_age_eval.py` already references the new `llm_text_age_votes` — consistent.

## Documentation Staleness (targeted check)

- AGENTS.md "living vs historical" labels **verified accurate** — ARCHITECTURE_REVIEW,
  ARCHITECTURE_PROPOSALS, V9_ANALYSIS_AND_PLAN, UNIFICATION_PLAN, HANDOFF, ISSUES.md,
  ISSUES_AND_SOLUTIONS, FINDINGS all correctly historical (their `compress_english`/
  `expand_english` mentions are consistent with that status).
- **F-067** (low, confirmed, doc-mismatch): README retains English/Korean-specific wording
  for now-generalized behavior (see F-083).
- **F-068** (nit, confirmed, doc-mismatch): RUNPOD_GUIDE's every example hardcodes `ko→en`;
  nowhere notes other pairs are supported.
- VERSIONS.md is the ledger; `pyproject.toml` never followed it (**F-001**).

---

## Settings / Config Field Audit (`config.py`'s `Settings` — 115 fields)

Every field was grep'd for a read site in `src/` and `tests/`: **all 115 are read somewhere —
zero dead config fields.** Rows below list only fields with something worth saying; unlisted
fields read cleanly with sane defaults matching their readers.

| Field | Read anywhere? | Default sane? | Notes |
|---|---|---|---|
| `edge_voice` | ✓ | **No** | Non-empty default makes `EDGE_VOICES` table dead — **F-063** |
| `turbo_paralinguistics` | ✓ | ✓ | CLI-only; web UI can't set it — **F-069** |
| `min_gap_ms` | ✓ | ✓ | Web-only; no CLI flag — **F-071** |
| `backend` | ✓ | ✓ | Verified live (`BackendProfile`) — resolves the dead-field question |
| `asr_min_logprob`/`asr_max_no_speech`/`asr_max_compression` | ✓ | ✓ | Duplicated by hallucination.py/gating.py/background_speech.py defaults — **F-024/F-030** |
| `vad_pad_s`/`vad_search_s`/`same_speaker_gap_ms`/`pause_split_s` | ✓ | ✓ | Duplicated as align.py constants — **F-026** |
| `source_lang`/`target_lang` | ✓ | ✓ | `"ko"`/`"en"` — legitimate UX defaults (lang section class-a) |
| `keep_ambient_bed` (property) | ✓ | ✓ | `preserve_ambient_bed AND preserve_bg_vocals` — matches mix.py |
| `loudness_mode`/`loudness_lufs` | ✓ | ✓ | `resolve_target_lufs` redundant clause ignores explicit LUFS in match mode — **F-039** |
| `cinema_fade_ms` | ✓ | ✓ | Doubles as clip edge fade when cinema_blend on (assemble.py nit) |
| `llm_verify` | ✓ | ✓ | Mutated by `_resolve_stage4_llm_verify` — safe on per-job copy |
| `extra="ignore"` (model config) | n/a | **No** | Silently drops unknown override keys — **F-009** |

---

## Summary

- **Total files read: 119 / 119** (template said 118; +`translate/llm_adapter.py` from PR #91)
- **Findings by severity:** critical **0**, high **4** (F-003, F-031, F-054, F-062), medium **19**, low **~30**, nit **~20**
- **Findings by category:** business-logic-regression **1** (F-003), bug **~18**, dead-code **~9**, duplication **~6**, hardcoded-value **~7**, naming **1** (F-075), doc-mismatch **~6**, other/lang-family **~25**
- **The 5 highest-priority findings, ranked:**
  1. **F-031** (`audio/intelligibility.py`) — the post-TTS verify gate **vacuously passes every non-Latin target**: Latin-only `_WORD_RE` → WER=0, overlap=1.0, `ok=True` regardless of output. The safety net does nothing for ko/ja/zh/ar/ru/hi/th.
  2. **F-062** (`translate/verify.py`) — `_SPOKEN_RE` rejects **all** ar/ru/hi/th translation output as `no_spoken_words`; with mandatory-LLM-verify on by default, those targets effectively can't pass Stage 4.
  3. **F-054** (`subtitles/parse.py`) — Arabic/Cyrillic/Thai/Devanagari/Hebrew subtitle cues silently dropped as "nonspeech" at parse time; the subtitle-first path is broken for those languages before detection even runs.
  4. **F-003** (`chunks.py`→`align.py`→`assemble.py`) — chunk-mode seeding copies `vad_alignment.json`/`subtitle_meta.json`/`subtitle_crosscheck.json` verbatim: whole-episode bleed/subtitle windows applied to a chunk's shifted timeline → wrong-time suppression + missed real bleed. The only business-logic-regression found — silent, and invisible to any test running whole-episode mode.
  5. **F-057+F-058+F-059** (`sync/variants.py`, ranked as one cluster) — PR-91's headline file still has three undocumented Latin-only paths: variant ranking mispredicts, meaning-overlap is vacuous, and the LLM variant prompt tells the model the line is English. Variant generation silently degrades for every non-Latin target.

**Honorable mentions:** F-009 (`extra="ignore"` silently drops mistyped override keys — a
config silent-failure vector), F-072 (unguarded `librosa` import → hard crash in the voice gate
on non-16kHz input), F-029 (`.webm` input runs the whole pipeline then dies at mux),
F-063 (edge voice table dead in default config), F-061 (whisper_draft English output mislabeled
as `{target_lang}` and run for every target).

**Bottom line:** the codebase is well-documented and honest about its own limits — the big
structural checks (selection wiring, fallback chains, PR-91 threading, test imports, doc
labels) all verified true. The dominant real problem is a **systematic script-coverage gap**:
the language-generalization work correctly threaded `target_lang` through signatures and call
sites, but left a repeating `{Latin+Hangul+kana+CJK}` allowlist class (F-031/F-054/F-062/F-025)
plus Latin-only measurement helpers (F-034/F-056/F-057/F-058) that silently degrade or
outright break every non-{en,ko,ja,zh} path — and `Edge-TTS`, `Chatterbox`, `IndexTTS2`, and
`Chatterbox-Turbo` each keep their own silent English-voice/language fallback (F-063..F-066).
