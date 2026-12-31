# AUDIT_NOTES.md — running scratch for the line-by-line audit

**Audit base:** `feature/clean-versioning` @ `6559e50` (post-PR#90 doc index, post-PR#91
`lang/generalize-source-target` merge). Audit-only: no source changes.

**Method:** every file under `src/autodub/` read in full; `git log --follow -p` run where a
function implements a numeric rule/threshold or shows porting-era history. Findings get
stable IDs `F-###` (severity, confidence, category per the template taxonomy in
`AUDIT_LINE_BY_LINE.md`). Cross-file items collected at the bottom.

**Template drift already visible:** the shipped file table is missing
`src/autodub/translate/llm_adapter.py` (258 lines, added by PR #91) — added as a row in the
final report. Line counts for PR-91-touched files shifted: speaker_age 340→383,
variants 278→295, base 407→427, verify 255→326, llm 334→?, local_llm 143→?, nllb 198→?,
stub 88→?, diarize/intelligibility/prosody/qa/stages touched too.

---

## Package: root-level modules

### `__init__.py` (3 lines)
- Purpose: package docstring + `__version__`.
- Git: n/a (trivial).
- **F-001** (low, confirmed, doc-mismatch/hardcoded-value): `__version__ = "0.4.0"` and
  `pyproject.toml:7` `version = "0.4.0"` vs repo `VERSION` file = `1.17.1` and `app-v*` tags
  up to `1.17.1`. Two divergent version sources; installed package reports 0.4.0.

### `__main__.py` (4 lines)
- Purpose: `python -m autodub` entry → `cli.app`.
- Git: n/a. Findings: none found.

### `batch.py` (112 lines)
- Purpose: season batch runner; stage-major loop via `pipeline.run(stop_after=stage)` per
  episode; writes `batch_summary.json`; optional RunPod auto-stop.
- Findings:
  - **F-002** (nit, suspected, doc-mismatch): header comment "finish a GPU stage for the
    whole season, then unload, then continue" — no unload call in this file; if unload
    happens it must be inside `pipeline.run`. Verify when reading `pipeline.py`; if not,
    the comment overstates what this loop does.
  - Note: `resume=True if stage > 1 else resume` — stage-1 honors caller flag, later stages
    force resume. Correct for stage-major resume.
  - `episode_times` only measures `pipeline.run` wall time, not per-stage attribution — fine.

### `checkpoint.py` (74 lines)
- Purpose: `checkpoint.json` store — load/save (atomic via tmp+replace), completed-stage
  tracking, artifact dict, `reset_from`, `next_stage`.
- Findings:
  - `load()` re-reads + re-parses the file on every accessor call (`is_complete` →
    `completed_stages` → `load`). Cheap file, fine.
  - `next_stage()` assumes `STAGE_NAMES` keys are contiguous 1..N — verify in `models.py`.
  - `mark_complete` sets `stage_name` only on the state dict it saves — stale `stage_name`
    persists if a later `save` overwrites without it. Cosmetic.
  - none found worth a finding ID beyond the STAGE_NAMES contiguity assumption (verify).

### `chunks.py` (995 lines) — read in full
- Purpose: chunked parallel dubbing — silence-snapped cut planning, keyframe snapping,
  shared prepare pass (extract/transcribe/speakers/translate/loudness once), per-chunk
  pipeline runs seeded from prepared artifacts, merge with crossfades + join report.
- Findings:
  - **F-003** (medium, suspected, bug): `make_prepare_seeder`'s `seed()` copies
    `vad_alignment.json`, `subtitle_meta.json`, `subtitle_crosscheck.json` verbatim into the
    chunk's `stage2/`, but shifts `segments.json` rows by `-k`. If downstream consumers read
    those sidecar files expecting chunk-relative timestamps, they see whole-episode times —
    off-by-`k` data corruption. Verify who reads `vad_alignment.json` (transcribe stage?)
    and `subtitle_meta.json`/`subtitle_crosscheck.json` (translate/QA stage?).
  - **F-004** (low, suspected, other): seeder writes stage-1 artifacts as strings
    (`"duration": str(chunk_duration)`, `"0.0"`) — compare with `stages/extract.py`'s real
    artifact types; if real ones are floats, a mixed resume (seeded stage-1 + real rerun)
    could hit `float()` on already-float values (fine) or string concat (bug). Verify.
  - **F-005** (nit, confirmed, other): `_shared_translation_key` imports private
    `pipeline._FINGERPRINT_EXCLUDED`/`_MIX_ONLY` — private-name coupling across modules.
  - `parse_chunk_spec`: "accept both 0-based and 1-based" means `0/6` and `1/6` BOTH map to
    chunk 0 — ambiguous but harmless duplication (documented).
  - `chunk_offsets`: if any chunk's footage length is unprobeable, ALL offsets fall back to
    planned starts — consistent all-or-nothing, correct.
  - `merge_chunks` swallows concat-copy failure and re-tries with re-encode — reasonable.
  - `_read_srt`/`_parse_ts`/`_ts` — mini SRT parser duplicated here; compare with
    `subtitles/parse.py` (likely cross-file duplication → cross-file findings).
  - `check_joins`/`_speech_level_db` — diagnostics only, `except: pass` by design.
  - Magic constants: `plan_chunks` (0.4, 0.25, 45.0, 8.0), `snap_cuts_to_keyframes`
    (lookback 30/lookahead 10/margin 0.05), `_merge_wavs_crossfade` (fade_ms 25),
    `check_joins` (3.0s/4.0dB/0.12s), `_speech_level_db` (-80dBFS, -60). All have rationale
    in comments; hardcoded-value nits at most.

### `cli.py` (383 lines) — read in full
- Purpose: typer CLI — `dub`, `batch`, `find-dense-window`, `prepare-voice-bank`,
  `merge-chunks`, `serve`.
- Findings:
  - **F-006** (medium, confirmed, bug/other): `--translator llm` silently forces
    `one_shot_llm=True` (`one_shot_llm=one_shot_llm or translator == "llm"`, lines 105/263).
    With the post-PR91 remote-LLM design (`--llm-base-url`), picking the llm translator
    drags in local-4-bit one-shot semantics — verify in `translate/factory.py` +
    `stages/translate.py` whether `one_shot_llm` still means what the flag claims.
  - **F-007** (low, confirmed, other): `dub` vs `batch` option asymmetry — `batch` lacks
    `--bg-speech-snr-db`, `--preserve-ambient-bed`, `--retry-attempts`,
    `--pick-dense-window`, `--voice-bank`, `--subtitle`, and the whole `--chunks` family.
    Season runs can't tune bg-speech SNR / ambient bed / retries, and can't chunk long
    episodes. (CLI↔Settings contract check item.)
  - **F-008** (nit, confirmed, other): bare `except Exception: pass` at line 195-196
    swallowing QA-summary print errors — display-only, tolerable.
  - `source_lang`/`target_lang` CLI defaults still `"ko"`/`"en"` — see lang-generalization
    section (PR#91 removed function-signature defaults, not UX defaults — verify claim).
  - `--llm-verify` help claims "Ignored on CPU or GPUs below 10 GiB" — verify in stage code.
  - `serve` correctly gates `--allow-open` through `serve_exposure_problem`.

### `config.py` (335 lines) — read in full
- Purpose: `Settings` (pydantic-settings, ~100 fields, env `AUTODUB_*`), validators,
  `apply_settings_overrides`, `get_settings`.
- Findings:
  - **F-009** (medium, confirmed, bug/other): `extra="ignore"` + `apply_settings_overrides`
    — any override key not in `Settings.model_fields` is silently dropped (payload.update →
    model_validate ignores unknowns). A mistyped override from CLI/server is a silent no-op.
    `_chunk_worker` in chunks.py:733 already defends against this by filtering on
    `model_fields` — proving the hazard is known but only patched at one call site.
  - **F-010** (nit, confirmed, duplication): `apply_settings_overrides` lines 322-325
    re-check `one_shot_llm → translator="llm"` even though `_openai_env_fallbacks`
    (model_validator, mode=after) already does it on every `model_validate` — redundant
    second validation pass.
  - `keep_ambient_bed` property requires `preserve_ambient_bed AND preserve_bg_vocals` —
    verify mix.py's use matches intent (ambient bed gated on bg-vocals flag is odd).
  - `Settings.target_lang`/`source_lang` defaults remain `"en"`/`"ko"` — see lang section.
  - `_env_key_may_go_to` allowlist logic correct; `hf_token` uses `HF_TOKEN` alias —
    bypasses `AUTODUB_` prefix intentionally (documented? no comment — nit).
  - `media_root`, `port`, `host`, `api_token`, `auto_stop_pod`, `gpu_hourly_usd` —
    check read-sites in Settings audit table.

### `cost.py` (68 lines)
- Purpose: GPU cost estimate + RunPod pod stop/terminate REST/GraphQL helper.
- Findings:
  - `stop_runpod_pod` GraphQL fallback interpolates `pod_id` into a mutation string — env-
    sourced, low risk. `response.text[:500]` stored in batch summary — could embed provider
    error bodies; acceptable.
  - `terminate` path has no CLI surface (only `stop` via `auto_stop_pod`) — fine.
  - none found beyond nits.

### `device.py` (47 lines)
- Purpose: `cuda_available` (lru_cached), `resolve_device`, `compute_type_for`,
  `describe_device`.
- Findings:
  - **F-011** (nit, confirmed, other): `resolve_device("cuda")` silently downgrades to CPU
    with only a log warning — explicit `--device cuda` doesn't fail hard. Defensible;
    note for UX.
  - `lru_cache` on `cuda_available` — fine for CLI; in server mode a long-lived process
    can't re-detect (n/a practically).

### `proc.py` (43 lines)
- Purpose: `run_capture` subprocess wrapper returning rc=124 on timeout; long-timeout
  global for whole-episode ffmpeg.
- Findings:
  - **F-012** (nit, suspected, other): `_long_timeout` is module-global mutable state set
    per-pipeline-run — in the `serve` process, concurrent jobs could race on it. Verify
    server/jobs.py concurrency model.
  - none else.

### `retry.py` (93 lines)
- Purpose: `retry_call` bounded retries; NEVER_RETRY list; transient-WinLock exception;
  `retries_exhausted` anti-nesting; CUDA-OOM cache cleanup.
- Findings:
  - **F-013** (nit, confirmed, other): GPU-error heuristic `"cuda" in str(exc).lower()` —
    substring match can false-positive (paths/messages containing "cuda"), triggering
    pointless cache clears. Harmless.
  - `NEVER_RETRY` ordering + `_is_transient_lock` exemption correct.
  - `retry_settings` defaults sane.

---
### `dense.py` (184 lines) — read in full
- Purpose: find densest dialogue window (subtitle-cue overlap, else speech-energy sliding
  window); `cut_window` ffmpeg copy-slice with container-PTS normalization.
- Findings:
  - `_best_energy_window` sliding-sum loop bounds verified correct (last valid start included).
  - Signature defaults `source_lang="ko"`, `target_lang="en"` — lang-section note.
  - `_load_cues` runs `discover_subtitles` and then ALSO probes `video.with_suffix(".srt")`
    directly — sidecar fallback probably duplicated inside discover (verify there).
  - `cut_window` swallows normalize/probe errors (`except: pass`) — cosmetic warning path only.

### `languages.py` (57 lines) — read in full
- Purpose: language-code maps (NLLB codes, Edge voices, Whisper names) + resolvers.
- Findings:
  - **F-014** (medium, confirmed, business-logic/other — lang-generalization): silent
    language defaults in shared resolvers: `nllb_code(lang or "en")`, `whisper_code(lang or
    "ko")`, `edge_voice_for(lang or "en")` plus `EDGE_VOICES.get(..., "en-US-JennyNeural")`
    fallback. Empty/unknown input silently becomes English or Korean instead of an error —
    exactly the class of silent assumption PR #91 set out to remove.
  - **F-015** (low, confirmed, other): `EDGE_VOICES` covers 7 langs vs `NLLB_CODES`' 16 —
    e.g. `--target-lang ar` silently gets `en-US-JennyNeural` (wrong-voice, not an error).
  - `whisper_code` passes unknown keys through unchanged — Whisper decides; fine.

### `models.py` (169 lines) — read in full
- Purpose: `STAGE_NAMES`, `DialogueSegment`, `SyncDecision`, `JobRecord`.
- Findings:
  - STAGE_NAMES contiguous 1..6 — checkpoint.py's `next_stage` assumption holds.
  - `from_dict` maps legacy `layer=="background"`→`ambient_bed`; gender set includes
    "child" (gender field doubles as age signal — quirk worth noting; verify
    speaker_evidence's use).
  - `is_nonverbal` field — documents ISSUE-56 inert pass-through; matches template's
    known-context claim for nonverbal.py (verify when reading it).
  - `role` and `layer` duplicated fields kept in sync by `to_dict`/`from_dict` — legacy
    field kept for on-disk compat; note as duplication nit.

### `emotion.py` (333 lines) — read in full
- Purpose: 15-label emotion taxonomy, KO/EN lexical cue tables, IndexTTS2 vector +
  Chatterbox prosody mapping, acoustic arousal scoring + line classifier.
- Findings:
  - **F-016** (medium, confirmed, business-logic/other — lang-generalization):
    `infer_emotion_offline` applies `_KO_CUES`+`_EN_CUES` to any text regardless of
    `source_lang`/`target_lang` — the function has no lang parameter at all. Korean
    substring cues can tag non-Korean lines and vice versa (e.g. English "love" inside
    another language's text). Not in PR #91's flagged gap list — a real remaining
    hardcoding.
  - **F-017** (nit, confirmed, dead-code): `classify_line_emotion` lines 313-315 — inside
    the `shouted and (...)` branch, `or shouted` in the conditional is always True so
    emotion is always set `"angry"`; the following `if emotion == "neutral"` is then
    unreachable dead code.
  - `HIGH_EMOTIONS` includes "shouting"/"crying" which aren't in EMOTIONS — handled by
    `is_high_emotion`'s pre-normalization raw check; intentional.
  - Many magic constants (arousal weights, thresholds 0.48/0.72, cadence 5.8/6.2, f0 28/12)
    — calibration values; check git log for drift (see file-histories).

### `emotion_fusion.py` (278 lines) — read in full
- Purpose: ported 4-vote fixed-priority emotion fusion (SenseVoice/emotion2vec/WavLM-dims/
  scene-text); NOT wired into pipeline (Phase D scope) — orphan confirmed (only
  tests/test_emotion_fusion.py + a docstring reference in audio/emotion_dims.py).
- Findings:
  - **F-018** (low, confirmed, bug+dead-code): `_show_cfg` (lines 250-259) references
    `Path` and `json` — neither imported (only `normalize_emotion` is). Calling it raises
    `NameError`. Not in `__all__`, never called — dead AND broken.
  - **F-019** (nit, confirmed, dead-code): `EMOTION_CHOICES`/`SPEAKER_CHOICES`/
    `FUSION_CHOICES`/`WAVLM_LARGE_COS_MIN` exported but nothing in src consumes them.
  - `fuse_emotion(votes, lang="ko")` — default lang "ko" hardcoded (dead module, but
    inconsistent with the lang-generalization direction); SENSEVOICE_LANGS {"zh","en",
    "yue","ja","ko"} gates the category owner.
  - Priority-chain logic internally consistent vs its own docstring (item 65/76 fix: the
    DIMS_OVERRIDE_MIN_VAL_Z=0.55 gate is present and correctly distinct from the 0.35
    polarity margin).

### `gpu.py` (481 lines) — read in full
- Purpose: GPU probing, VRAM-based TTS worker planning, local-LLM VRAM gates, CPU/ffmpeg
  worker caps, OOM detection/cache clearing.
- Findings:
  - `LOCAL_LLM_MIN_TOTAL_GIB=10.0` matches CLI's "below 10 GiB" llm-verify help claim.
  - `_share_with_chunks` divides GPU workers by chunk_workers — but
    `run_chunked_episode` only parallelizes when `backend=="stub"`, so on GPU this is
    always /1. Consistent but confusing (nit).
  - `budget_gb()` adds +0.25 GiB optimism to free memory — documented fudge.
  - `tts_budget_for_backend` aliases turbo names duplicating `normalize_tts_name`'s table
    (cross-file duplication note).
  - Constants split across files: CHATTERBOX_TURBO_* in vram.py vs TTS_*/INDEXTTS_* here —
    arbitrary split (cross-file note).
  - `parse_worker_setting` shared by config validator — consistent.

### `pipeline.py` (381 lines) — read in full
- Purpose: 6-stage orchestrator — checkpoint/resume keys (settings+video fingerprint),
  preseed hook for chunks, mix-only Stage-6 re-run, per-stage retry + VRAM unload.
- Findings:
  - **F-020** (low, confirmed, doc-mismatch+dead-code): `_video_start` docstring says
    "Container video start_time" but the body probes it, discards it (`_ = start`), and
    always returns `0.0`. Intentional per inline comment, but then the probe call is dead
    work and the name/docstring lie — should be renamed or deleted.
  - **F-021** (low, confirmed, other — lang-generalization): post-Stage-5 comment
    "keeping tiny.en for QA" — the back-ASR intelligibility model is `tiny.en`
    (English-only Whisper) — verify audio/intelligibility.py actually loads a
    language-appropriate model for non-English `target_lang`; if it loads tiny.en always,
    verify-tts is wrong-language for non-EN targets.
  - **F-022** (nit, confirmed, other): subtitle fingerprint uses path+size+mtime while
    glossary/overrides use content hash — a resave of the same SRT triggers full re-run;
    inconsistent identity schemes.
  - `_clear_resume_caches` deletes only stage4/stage5 on fingerprint change; stage1-3
    dirs stay on disk (state reset handles it; stale wavs re-overwritten) — note.
  - Seeded chunks: `(resume or (seeded and stage <= 4))` correct; `_duration` does
    `float(artifacts["duration"])` so the seeder's string artifacts are tolerated —
    downgrades chunks.py F-004 to observation only.
  - `unload()` after each stage satisfies batch.py's "then unload" comment — F-002
    resolved (mechanism is refcount-drop + empty_cache, fine).
  - Retry wiring: STAGE_NO_RETRY includes FFmpegError — documented reasoning.

### `vram.py` (95 lines) — read in full
- Purpose: CUDA memory snapshot/release, in-place CPU offload of torch modules on unload.
- Findings:
  - `CHATTERBOX_TURBO_*` constants here but TTS_*/INDEXTTS_* in gpu.py — arbitrary split
    (cross-file note).
  - `_torch_modules` handles both raw nn.Module and wrapper objects — documented del-trap.
  - none found worth an ID.

**Root package complete: 19/19 files read.**

---
## Package: `asr/`

### `asr/__init__.py` (17 lines)
- Purpose: re-export hallucination helpers. Findings: none.

### `asr/cuda_runtime.py` (170 lines) — read in full
- Purpose: pip-NVIDIA lib discovery + LD_LIBRARY_PATH prepend + ctypes RTLD_GLOBAL preload;
  PyTorch 2.6 weights_only workaround; CUDA .so error classifier.
- Findings:
  - **F-023** (low, confirmed, other): `allow_trusted_torch_checkpoint_loads` sets
    `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` process-wide via `os.environ.setdefault` —
    disables torch's safe-load for every later torch.load in the process (any checkpoint,
    not just WhisperX/pyannote). Documented and caller-overridable; still a broad security
    knob worth listing.
  - LD_LIBRARY_PATH mutation at runtime acknowledged as post-start ineffective (dlopen
    preloads do the real work) — honest comments.

### `asr/hallucination.py` (208 lines) — read in full
- Purpose: Whisper hallucination guards — phrase/regex credit-outro lists, repeat-loop
  detection, confidence gates.
- Findings:
  - **F-024** (medium, confirmed, duplication+hardcoded-value): `DEFAULT_MAX_NO_SPEECH=0.65`,
    `DEFAULT_MIN_LOGPROB=-1.2`, `DEFAULT_MAX_COMPRESSION=2.4` duplicate
    `Settings.asr_max_no_speech/asr_min_logprob/asr_max_compression` (same values today).
    If any caller relies on these defaults instead of threading Settings, a user-tuned
    value silently doesn't apply — verify stages/transcribe.py passes them explicitly.
  - `HALLUCINATION_PHRASES`/`_CREDIT_RE` are Korean+English-only, applied unconditionally —
    other source languages get no phrase coverage (lang-section note; arguably out of
    scope since coverage-per-language is a feature, not a bug).
  - `looks_like_source_language(text, source_lang, target_lang="en")` — `target_lang`
    param has a literal "en" default; used correctly (detected != tgt). Check all call
    sites pass settings values — lang-section check item.
  - `is_hallucinated_segment` treats `avg_logprob == 0.0` as "missing" and skips the gate —
    deliberate convention.
  - Repeat-loop + nonsense-token heuristics internally consistent.

## Package: `discovery/`

### `discovery/__init__.py` (6 lines)
- Purpose: package doc; honestly labels background_speech as wired port, nonverbal as thin
  interface. Findings: none.

### `discovery/nonverbal.py` (59 lines) — read in full
- Purpose: deliberately inert `classify()` interface pending ISSUE-56; always returns
  `checked=False, nonverbal=False`.
- Findings: none — matches the template's known-context description exactly (wired but
  inert; `models.py`'s `is_nonverbal` comment agrees). Template claim RE-CONFIRMED.

### `discovery/background_speech.py` (360 lines) — read in full
- Purpose: re-ASR unsubtitled vocal regions, quality-gate them, promote survivors into
  `DialogueSegment`s for the normal translate/dub path (ISSUES.md item 44 port).
- Findings:
  - **F-025** (medium, confirmed, business-logic/other — lang-generalization, flagged
    file): `_WORD_CHARS_RE`/`_WORD_CHAR_RE` cover only Latin+Hangul+Kana+CJK. For
    Arabic/Cyrillic/Devanagari/Thai/etc. source audio, every re-ASR'd candidate counts 0
    word chars → `MIN_SRC_CHARS` rejects ALL background speech as `source_too_short`.
    Generalized off Korean but not actually script-complete.
  - `_asr_text_quality` hardcodes `compression_ratio > 2.4` while
    `Settings.asr_max_compression` exists at the same value — not read from settings
    (cross-file note with F-024).
  - `nonverbal_gate.classify` call correctly gated on `nv.checked` — inert today, ready
    for ISSUE-56. Overlap-duplicate Jaccard 0.45 threshold documented.
  - `promote_to_segments` placeholder `speaker="SPEAKER_BG"` documented as reassigned
    later.

**asr/ + discovery/ complete: 6/6 files read.**

---
## Package: `audio/` (part 1)

### `audio/__init__.py` (18 lines) — re-exports; none found.

### `audio/align.py` (253 lines) — read in full
- Purpose: snap ASR segments to true acoustic bounds via VAD; split on internal gaps;
  separate overlaps; compute bleed windows; vad_alignment.json read/write.
- Findings:
  - **F-003 CONFIRMED → HIGH**: `vad_alignment.json` is produced here (whole-episode
    times) and consumed by `stages/assemble.py:48 load_bleed_windows(work_dir)`. The
    chunks seeder copies it verbatim into a chunk's stage2 while segments.json is shifted
    by -k → chunk runs apply whole-episode bleed windows to a 0-based timeline:
    suppression at wrong times + missed real bleed. Real business-logic bug in chunk mode.
    Same concern for subtitle_meta.json / subtitle_crosscheck.json / asr_telemetry.json
    copies (consumers checked later).
  - **F-026** (medium, confirmed, duplication/hardcoded-value): module constants
    `DEFAULT_PAD_S=0.35`, `search_s=0.70`, `DEFAULT_MIN_GAP_S=0.04`,
    `INTERNAL_GAP_SPLIT_S=0.90` duplicate Settings fields `vad_pad_s`, `vad_search_s`,
    `same_speaker_gap_ms` (40ms), `pause_split_s` — verify transcribe.py passes settings;
    if not, those Settings fields are dead config (see Settings audit).
  - nit: line 62 comment "Pad unsubtitled Korean" — stale Korean-specific wording post-
    generalization (cosmetic; lang-section note).
  - `_speech_pieces_in_window` a==0 start-offset quirk verified harmless (<10ms).

### `audio/bleed.py` (188 lines) — read in full
- Purpose: vocal-bleed suppression on BGM stem — vocal-aware spectral gate + time-domain
  subtraction blended 62/38 inside padded windows.
- Findings: constants carry rationale comments (v8 hole regression documented).
  np.hanning OK under pinned numpy<2. `_resample_stereo` linear interp — duplicated
  resample helper (cross-file note: also buses.py, cinema.py x2, diarize._resample_linear,
  chunks _merge_wavs... roughly 5 local resamplers).

### `audio/buses.py` (187 lines) — read in full
- Purpose: non-speech vocal recovery (laughs/breaths kept, residual speech muted), room-
  tone hole filling, master-bus glue comp+limiter, leak mask.
- Findings:
  - `source_speech_leak_mask` docstring says "leftover Korean speech" — stale wording
    (lang-section cosmetic).
  - `load_optional_stem` resample = 2nd duplicated linear resampler.
  - Leak-detector thresholds (f0≥80, harmonic≥0.42, crest<6.5, thresh*1.15) — calibrated
    constants, documented.

### `audio/char_stems.py` (750 lines) — read in full (CONFIRMED ORPHAN, ISSUES #102)
- Purpose: per-character overlap separation (VAD windows → WavLM-SV clustering →
  SepFormer overlap splits → per-character stems) + dub-side stem stacking.
- Findings:
  - **F-027** (low, confirmed, bug — latent): `load_sepformer` hardcodes
    `run_opts={"device": "cpu"}` — whenever this gets wired (ISSUE-102), SepFormer runs
    CPU-only even on GPU pods. Deliberate or oversight? Latent until wired.
  - Orphan status re-confirmed: no production call sites (per template + repo docs).
  - Calibrated constants carry "not yet recalibrated" caveats — honest.
  - SpeechBrain SepFormer import is lazy; check packaging: is `speechbrain`/`librosa`
    in pyproject deps? (packaging item.)

### `audio/cinema.py` (158 lines) — read in full
- Purpose: per-clip cinema blend — spectrum match to original, air rolloff, early
  reflections, edge fades.
- Findings:
  - `blend_clip_for_cinema` silently keeps native sr when caller passes mismatched
    sample_rate — documented.
  - Two more inline nearest-neighbor resamplers (ref path) — same duplication note.
  - Per-layer constants (wet 0.08/0.16, air 0.18/0.28, delay 18/28ms) documented.

### `audio/diarize.py` (1416 lines) — read in full
- Purpose: ungated acoustic speaker clustering — YIN F0 (+CUDA batch path), MFCC feature
  vectors, gender guards, fragment consolidation, gender locks, evidence fusion hookup.
- Findings:
  - **F-028** (nit, confirmed, dead-code): `TARGET_SPEAKER_MIN=6` and `_feature_spread()`
    defined but never referenced anywhere.
  - `assign_speakers(..., llm_adapter=None)` forwards to `speaker_age.fuse_all_ages` —
    verified both call sites (transcribe.py:245-249, speakers.py:61-69) pass
    `build_llm_adapter(settings) if settings.age_estimation else None`. PR-91 wiring REAL.
  - `consolidate_fragmented_speakers` `fragment` predicate mixes `or`/`and` without
    parens — reads as `dur<=2.4 or (lines<=2 and dur<4.0)` — intended, but fragile (nit).
  - CPU YIN `_yin_frame` vs CUDA `_f0_from_cmnd` duplicate the cmnd scan logic —
    necessary-evil duplication (note).
  - `_split_bucket`/`_split_mixed_gender_clusters` gender guards internally consistent.

### `audio/dynamics.py` (164 lines) — read in full
- Purpose: feed-forward comp (soft knee), tanh soft limiter, envelope followers, RMS norm.
- Findings: none found (soft-knee math verified).

### `audio/emotion_dims.py` (132 lines) — read in full (unwired by design — Phase D)
- Purpose: audeering wav2vec2 A/D/V + 1024-d embedding wrapper; neutral fallback, never
  raises.
- Findings:
  - `torch.load(pytorch_model.bin)` fallback path — fine under the repo's
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD env, worth noting (weights-unverified-by-torch path).
  - head state keys `classifier.*` assumed — unverified mapping but failure is caught by
    the never-raises contract; downstream sees neutral 0.5s (note, not a bug).

### `audio/envelope.py` (96 lines) — read in full
- Purpose: intensity-envelope transfer original→TTS with bounded gain + floor rescue.
- Findings: none found.

### `audio/face_gender.py` (132 lines) — read in full
- Purpose: InsightFace gender+age voter over single-face frames; OpenCV seek per sample;
  abstains gracefully.
- Findings: none found (cache keyed by 10ms quanta; `voter.close` attached for cleanup).

### `audio/ffmpeg.py` (636 lines) — read in full
- Purpose: ffmpeg/ffprobe wrappers w/ retry+timeout, AV-start-time probing/alignment,
  loudnorm two-pass, mux (copy→re-encode→NVENC→libx264 chain), atempo filter builder.
- Findings:
  - **F-029** (low, confirmed, dead-code+bug): `mux_video` line 475
    `audio_codec = "aac" if suffix in {".mp4",".m4v",".mov"} else "aac"` — both branches
    identical (dead conditional); and for `.webm`/`.mkv` outputs AAC is still passed —
    mkv accepts AAC, but **WebM does not** (opus/vorbis only) → mux fails, re-encode
    fallback uses the same codec → fails again. Verify if any output path can produce
    .webm (check assemble.py output suffix).
  - retries_exhausted flag + FFmpegTimeout in no_retry — consistent nested-retry design.
  - `delay_wav_for_video_start`/`normalize_container_pts`/`align_wav_to_video_timeline`
    verified consistent with the t=0-first-frame convention the rest of the repo uses.

### `audio/flow.py` (142 lines) — read in full
- Purpose: per-minute flow report (dialogue/music levels, voice switches, drift, clicks).
- Findings: none found.

### `audio/gating.py` (179 lines) — read in full
- Purpose: 3-layer segment classification (foreground/bg-speech/ambient) from active-RMS
  SNR + ASR intelligibility; sets original_db/target_db.
- Findings:
  - **F-030** (medium, confirmed, duplication/hardcoded-value): defaults
    `asr_min_logprob=-1.0`, `asr_max_no_speech=0.45` — a THIRD set of values for the same
    quantities (Settings: -1.2/0.65; hallucination defaults: -1.2/0.65; here: -1.0/0.45).
    If the caller doesn't thread Settings, these are silently different gates. Verify
    transcribe.py's call. `fg_snr_db`/`bg_speech_snr_db` do match Settings (8.0/3.0).
  - `_looks_like_laugh_or_murmur` token list is English-only, applied unconditionally —
    lang-section note (laugh/murmur detection blind for non-EN transcripts).
  - `classify_vocal_roles` compat alias — check for remaining callers (possible dead).

### `audio/hwcodec.py` (73 lines) — read in full
- Purpose: lru_cached NVDEC/NVENC probes + encoder pick.
- Findings: none found.
### `audio/intelligibility.py` (373 lines) — read in full
- Purpose: post-TTS back-check — WER/overlap via injected/faster-whisper/signal
  transcriber; take picking; safer-retry temperature.
- Findings:
  - **F-031** (HIGH, confirmed, lang-generalization): `_WORD_RE = [A-Za-zÀ-ÿ0-9']+` is
    Latin-only → `normalize_words` returns [] for Korean/Japanese/Arabic/etc. Then:
    ref=[] & hyp=[] → `word_error_rate` returns 0.0; `word_overlap_ratio` returns 1.0;
    transcript non-empty → no reasons → `ok=True`, score=1.0. **The intelligibility
    gate silently auto-passes every non-Latin target** regardless of what TTS said.
    Directly undermines the lang-generalization goal. Module docstring addresses the
    model-name choice but not the tokenizer.
  - **F-032** (medium, confirmed, lang-generalization): THREE surviving
    `target_lang: str = "en"` defaults PR #91 missed —
    `check_intelligibility` (:137), `_load_whisper_model_locked` (:303),
    `_whisper_transcribe` (:347). Contradicts PR #91's "no silent English default"
    claim (same class as asr/hallucination.py:140). Whether they matter depends on
    call sites threading settings.target_lang — check synthesize.py.
  - `_signal_fallback` expected-duration math uses the same Latin-only `normalize_words`
    → wrong blabber bounds for non-Latin lines (minor; folds into F-031).
  - `safer_retry_temperature` — verify caller exists (check selection/synthesize).

### `audio/intensity.py` (140 lines) — read in full
- Purpose: RMS/dB helpers, active-speech RMS, layer-aware dialogue target dB, match.
- Findings: none found (floor/SMR constants carry rationale comments).
### `audio/io.py` (66 lines) — read in full
- Purpose: soundfile WAV read/slice/write + mono/stereo helpers.
- Findings: none found (`save_wav` peak-normalizes >1.0 — documented behavior).

### `audio/loudness.py` (75 lines) — read in full
- Purpose: ebur128 integrated-LUFS + true-peak measure; target LUFS resolution.
- Findings:
  - nit (suspected): `resolve_target_lufs` line 57 `mode == "fixed" or
    explicit_lufs is not None and mode == "fixed"` — second clause redundant
    (A or A·B ≡ A); explicit_lufs silently ignored in "match" mode — possible
    intent for it to always win. Low.
  - `match_loudness` uses single-pass `apply_loudnorm`, whose own docstring in
    ffmpeg.py flags dynamic pumping — check which caller uses single vs two-pass.

### `audio/mix.py` (560 lines) — read in full
- Purpose: multi-bus mix (music/SFX bed, bg + fg dialogue layers, ducking, relevel,
  anchor lift, recovered laughs, master bus, two-pass loudness).
- Findings:
  - Module docstring + comment say "background English"/"leftover Korean speech" —
    stale language-specific wording post-generalization (doc-mismatch nit; listed in
    lang section).
  - **F-033** (nit, confirmed, dead-code): `clear_clip_cache()` is a no-op returning
    None — called at mix_timeline:103 but does nothing (cache invalidated by mtime
    tokens in `_load_clip` instead). Vestigial.
  - `_duck` helper (line 527) appears uncalled within the file — verify call sites.
  - `_place_mask_only` loads full clip audio just for length — waste (nit).
  - `_box_sum_same` "equivalent to np.convolve(...,'same')" claim is off by a half-
    sample for even widths (left/right pad asymmetry) — harmless for masks (nit).
## Package: `audio/` (part 2)

### `audio/neural_gender.py` (81 lines) — read in full
- Purpose: optional HF wav2vec2 gender classifier voter; abstains when unavailable.
- Findings: none found (label parsing tolerant; conf gate; resample helper shared).

### `audio/overlap_audio.py` (322 lines) — read in full (unwired by design — analysis input)
- Purpose: SepFormer per-stream separation inside overlapping-dialogue windows, for
  feature extraction only; reuses char_stems' model/cache; every rejection path falls
  back to raw mixture.
- Findings:
  - nit (suspected): ungrouped-item bucketing in `split_all_overlap_groups` is
    pairwise-anchored, not transitive — A∩B and B∩C with A∩C=∅ leaves C ungrouped.
    Edge case; only affects analysis quality, not timing.
  - The fixed-2-source model's 1:1 rejection for 3+-speaker groups is correctly
    guarded; embedding refinement has mutual exclusion.

### `audio/pitch.py` (177 lines) — read in full
- Purpose: semitone math, child-voice clamps, rubberband→pyrubberband→resample fallback.
- Findings: none found (fallback is duration-preserving by construction; documented).

### `audio/prosody.py` (376 lines) — read in full
- Purpose: per-line prosody features (intensity class, f0 contour/tone, cadence,
  internal pauses) + TTS-param mapping + pause-aware text splitting.
- Findings:
  - `split_target_text_on_pauses` whitespace-only — docstring explicitly documents the
    non-space-delimited-script limitation (ja/zh/th). HONEST doc — contrast with qa.py
    which has the same dependency undocumented (F-034).

### `audio/qa.py` (527+2 lines) — read in full
- Purpose: per-line dubbed-vs-original comparison (WER/intelligibility, gender, pace,
  drift, prosody, intensity) → needs_resynth; mix-region repair; sanity checks.
- Findings:
  - **F-034** (medium, confirmed, lang-generalization): `translation_sanity`'s
    word-count gates use `stripped.split()` (whitespace). For non-space-delimited
    targets (ja/zh/th) every line → ≤1 word → `word_count_mismatch` false-positives
    on any line ≥2.0s (→ needs_resynth loops), and the over-word-count gate can never
    fire (under-detection). Same class as prosody's splitting limit, but undocumented.
  - **F-035** (low, confirmed, lang-generalization): 4th surviving
    `target_lang: str = "en"` default — `compare_vocal_layers` (:232). It does forward
    to `check_intelligibility`, so wrong only if the caller omits the arg; check
    caller in assemble/qa stage.
  - `audit_segment_sync` overlap only counted when `same_speaker` — deliberate
    (different speakers may overlap by design); documented behavior.

### `audio/roomtone.py` (163 lines) — read in full
- Purpose: quietest-grain room tone, region fill with equal-power edges, digital-zero
  hole detection.
- Findings: none found.

### `audio/speaker_age.py` (383 lines) — read in full (PR-91 rewritten voter)
- Purpose: per-speaker age-group fusion — child rule, LLM text cues, optional
  neural/face voters; MIN_AGE_EVIDENCE gating.
- Findings:
  - PR-91 LLM voter verified: `llm_text_age_votes` reads real dialogue text through
    `llm_adapter.complete_json`, abstains on None/failure, weight = min(3, 1.5*conf).
    Honest implementation, matching its docstring's stated tradeoffs.
  - `_WORD_AGES`/`label_to_group` are English — but they parse HF model LABELS, not
    transcripts — correct scoping, not a lang violation (verified).
  - `voter.is_age_voter` attribute routing used by `temporary_voters` ✓.

### `audio/speaker_eval.py` (125 lines) — read in full
- Purpose: CLI scoring of fused gender/age vs a hand-written cast file.
- Findings: none found.

### `audio/speaker_evidence.py` (408 lines) — read in full
- Purpose: multi-voter gender fusion (F0, formant F3 LPC, text kinship terms, neural,
  face, overrides).
- Findings:
  - **F-036** (medium, confirmed, lang-generalization asymmetry): Korean kinship-term
    regexes `오빠|언니`/`형|누나` remain hardcoded and applied unconditionally to segment
    text. For non-Korean sources they silently contribute zero votes — so the gender
    text voter exists only for Korean input while PR #91 gave the *age* voter an
    LLM-based language-agnostic path. Inconsistent depth of generalization; docstring
    still says "source-language text" (honest), so classified as incomplete
    generalization rather than a hidden bug.
  - `temporary_voters` correctly partitions age vs gender voters via `is_age_voter`.
  - `_resample_lowpass` anti-aliasing rationale documented (real past bug).

### `audio/vad.py` (286 lines) — read in full
- Purpose: energy/onset VAD — frame envelopes, adaptive threshold, region detection,
  onset/offset snapping, window subtraction.
- Findings: docstring "real Korean speech" — stale wording (lang-section cosmetic).
  `uncovered_speech_regions` keeps `cover_ratio` param as no-op for call-site compat —
  honest annotation.

### `audio/voice_identity.py` (263 lines) — read in full
- Purpose: WavLM-SV voice registry + 3-branch per-line decision + collision/identity
  checks. Replaces VoiceBank.
- Findings: RECALIBRATION caveat is honest and load-bearing (MATCH_COS=0.82 named
  placeholder). `put` appends without dedup — per-episode fine (nit). WavLM load
  cached at module level.

### `audio/voice_reference.py` (306 lines) — read in full
- Purpose: reference-clip selection + expressiveness scoring + mis-assignment/f0
  outlier flags + SNR double-denoise (item-25 fix).
- Findings: none found (constants carry provenance; denoise uses scipy, gated).
## Package: `server/`

### `server/__init__.py` (3 lines) — re-export `app`; none.

### `server/app.py` (417 lines) — read in full
- Purpose: FastAPI UI backend — token auth (header/cookie), media-root browsing with
  traversal guard, upload handling, job CRUD, SSE events, artifact downloads.
- Findings:
  - **Contract check (CLI↔server↔Settings)**: `create_job`'s config dict is a subset
    of `JOB_SETTING_KEYS` plus `resume`/`pick_dense_window` (consumed by jobs.py
    directly, not Settings) — correct. `scene_cuts` form → `scene_cut_avoid` key ✓.
    JOB_SETTING_KEYS also supports `retry_attempts`, `ffmpeg_timeout_s`,
    `bg_speech_snr_db` (not form-exposed — plumbing superset, fine).
    Form defaults `source_lang="ko"`, `target_lang="en"` — UI defaults, acceptable.
    Cross-check each JOB_SETTING_KEYS entry exists as a real Settings field
    (extra="ignore" drops unknowns silently — F-001) → Settings audit section.
  - nit (low, security): auth cookie `secure=False` — intentional for a LAN/HTTP
    tool but token rides plaintext if exposed; documented tradeoff (samesite=strict
    + httponly mitigate CSRF/XSS).
  - nit: `/api/auth` POST has no rate-limiting on token brute force (LAN product).

### `server/jobs.py` (252 lines) — read in full
- Purpose: in-process single-worker job queue with disk persistence + redaction.
- Findings:
  - **F-037** (low, confirmed, bug): `_persist` writes `public_job_dict(job)` whose
    config is redacted — a queued job resubmitted after server restart loses a
    *custom* `llm_api_key` (resolve falls back to server key/empty). Degradation,
    not leak (custom URL never receives server key — the guard holds both ways).
  - `resolve_job_llm_credentials` verified: client URL + no key → empty key, never
    the server's key at someone else's host. And `settings_from_job_config`
    re-asserts the resolved key after env-refill — the load-bearing comment is real.
  - `settings_from_job_config` called twice (create-time validation + run-time) —
    consistent.
## Package: `stages/`

### `stages/__init__.py` — re-exports; none.

### `stages/extract.py` (152) — read in full
- Purpose: stage 1 — audio extract + Demucs 4-stem split + stub mode.
- Findings: OOM→CPU retry is real; refuses Korean-mix fallback (honest fail). Music bus
  = bass+other when stems exist (mix.py treats missing stems correctly). none found.

### `stages/assemble.py` (291) — read in full
- Purpose: stage 6 — bleed suppression, cinema blend, mix_timeline call, QA hook,
  SRT exports, mux, flow report, outputs.
- Findings:
  - `clip_fade_ms=settings.cinema_fade_ms if cinema_blend else 12` — clip edge fade
    piggybacks on the cinema setting; check cinema_fade_ms default vs 12ms clip
    norm (suspected nit — a long cinema fade eats line edges).
  - `speech_windows` falls back to segment windows when vad_alignment missing ✓ —
    but in chunk mode the *copied* vad_alignment.json exists with whole-episode
    times (F-003 — the fallback never triggers, wrong windows used).
  - Flow report runs AFTER QA repairs (mixed is the repaired file) ✓ correct order.
  - `resolve_target_lufs(mode=settings.loudness_mode, explicit=…only if fixed)` —
    consistent with loudness.py's dead clause (F-029-adjacent nit holds).

### `stages/speakers.py` (235) — read in full
- Purpose: stage 3 — reuse stage-2 clustering, apply overrides, build refs, write
  line clips, optional VoiceIdentityRegistry.
- Findings: none found (registry same-gender + conflict guard; chunk-aware
  speakers_needing_review `only=` filter; honest docstring about moved code).

### `stages/transcribe.py` (613) — read in full
- Purpose: stage 2 — whisperx→faster-whisper ASR, hallucination filter, 3-layer
  classify (×3 call sites, all threading settings), subtitle discovery/crosscheck,
  VAD align, bg-speech discovery, speaker assignment + evidence.
- Findings:
  - `_stub_transcribe` emits hardcoded Korean text — stub-only, acceptable (note).
  - `_faster_whisper_transcribe` passes `language=language` where language may be
    `"auto"` (whisper_code("auto")→"auto"); faster-whisper rejects "auto" —
    `_bg_transcribe_fn` correctly maps auto→None but this path does not.
    Suspected bug for source_lang="auto" (medium-suspected, F-038).
  - `classify_vocal_layers` defaults (-1.0/0.45) never used in production — all
    three call sites thread settings (-1.2/0.65) → F-030 downgraded to footgun.
  - `is_hallucinated_segment` re-check on target-sub lines correctly threads
    settings thresholds ✓.
  - `llm_adapter` wired to assign_speakers when age_estimation ✓ (PR-91 verified).

### `stages/translate.py` (558) — read in full
- Purpose: stage 4 — batched translation + cache + nonverbal skip + condense +
  context polish + LLM verify.
- Findings:
  - `(settings.target_lang or "en").lower().startswith("en")` — another `or "en"`
    literal gating condense (harmless — English-specific condenser; the gate is
    the point). Lang-section item.
  - `_repair_is_worse` whitespace word counts — same non-space-script issue (folds
    into F-034 class).
  - `apply_llm_vram_guard(settings)` called at :37 and again :493 — check
    idempotence in llm_budget (nit).
  - `_resolve_stage4_llm_verify` mutates settings.llm_verify — per-job settings
    copy makes it safe; note.

### `stages/synthesize.py` (2254) — read in full
- Purpose: stage 5 — prep (prosody/refs/emotion), parallel TTS, runaway/
  intelligibility/voice-identity guards, dialogue variants, rewrite loop, fit
  (stretch+level+envelope+pitch), placement planning, sync_report.
- Findings:
  - `select_best_of_n` IS wired (line 1862) — with an accurate comment: no
    gate-2/3/4 data attached yet so it currently degrades to pick_best_take's
    ranking. Answers the user's selection question: real call site, gates
    unfed. tts_identity_gate IS wired too (Phase B done per docstring).
  - `check_intelligibility`/`compare_vocal_layers` call sites all pass
    `target_lang=settings.target_lang` → F-032/F-035 dormant defaults.
  - All variant/rewrite calls thread `target_lang=settings.target_lang` — no
    literals (PR-91 verified end-to-end).
  - `_resynthesize_paused_line` discards its `tts` param (`_ = tts`) then calls
    the batch helper without it → builds cached TTS anyway; misleading dead
    param (nit).
  - Turbo intelligibility retry: `attempt >= retries` → last attempt switches to
    standard Chatterbox (asymmetric fallback, documented in comment ✓).
  - `_paused_line_needed` whitespace word-count gate (minor, F-034 class).
  - Comment "Keep tiny.en cached" — stale EN wording (cosmetic).
  - QA-resynth exaggeration=0.78/cfg=0.38 hardcoded — calibrated constant (nit).

### `stages/qa.py` (822) — read in full
- Purpose: stage 6.5 — duration match, clarity/intensity/layer compare, region
  repairs, bounded resynth via build_expressive_tts, splice, report.
- Findings:
  - `repair_translations_before_tts` verified: sanity→retranslate→verify chain.
  - splice keeps fg/mixed stems consistent; rejected-overlap path honored.
  - `emotion = "angry"` guess for intensity/prosody mismatches — heuristic (nit).
## Package: `subtitles/`

### `subtitles/__init__.py`, `models.py`, `meta.py` — none found.

### `subtitles/parse.py` (155) — read in full
- Purpose: SRT/ASS/VTT parsing + cue-text cleaning (tags, SDH, speaker prefixes).
- Findings:
  - **F-054 (lang-generalization)**: `_is_nonspeech` accepts only A-Za-z + Hangul +
    kana + CJK — a cue in Arabic, Cyrillic, Devanagari, Thai, or Hebrew tokenizes
    to empty → cue dropped at parse time. Language-agnostic claim breaks for
    ru/ar/hi/th subtitles even though language.py's SCRIPT_LANGS detects them.
  - `_SDH_PAREN` is an English SDH token list (sighs, music, laughs...) —
    non-English parenthesised cues survive cleaning (lang note, minor).
  - `_SPEAKER_PREFIX` ASCII-only — non-Latin speaker labels pass through (minor).

### `subtitles/language.py` (239) — read in full
- Purpose: script-first language detection + stop-word voting + track verify.
- Findings:
  - **F-055 (lang)**: vi/id are in LATIN_LANGS but have no stopword entries —
    detect_text_language returns "latin" for them and `cue_matches_language`
    accepts "latin" for ANY Latin target → a Vietnamese/Indonesian track is
    accepted as e.g. English. Same for any unlisted Latin-script language.
    Mislabeled-track acceptance gap (medium-suspected).
  - SCRIPT_LANGS itself is fine for its covered langs.

### `subtitles/crosscheck.py` (143), `export.py` (46) — read in full
- Offset estimator + optional sentence-transformers meaning check + leak-proof
  export filter. Both params threaded; none found.

### `subtitles/discover.py` (468) — read in full
- Purpose: sidecar/embedded discovery, language verify, slice-offset handling.
- Findings:
  - LANG_ALIASES covers only en/ko/ja/zh/es/fr/de — ISO-3 tags for ar/ru/hi/th/
    id/vi/pt ("rus","ara","vie"...) don't normalize → tagged-match degrades to
    "unknown"; cue-text fallback still rescues most cases (minor, lang).
  - `_read_slice_meta` missing → `Path("").parent` = "." added to search_dirs —
    harmless (dedup by `seen`), nit.

### `subtitles/align.py` (268) — read in full [one of the 6 named lang files]
- Verdict: cue→vocal binding is purely timing/overlap-driven — no silent
  language assumptions in the core. Two nits:
  - `meaning_mismatch` `len(cue.text.split()) >= 8` — whitespace words; a spaceless
    ja/zh cue never trips this check (F-034 class).
  - Comment "a shifted English line cannot steal a neighbour's Korean window" —
    stale framing (cosmetic).
  - `_split_window` compat wrapper — check test-only callers.

## Package: `sync/`

### `sync/__init__.py`, `pauses.py`, `rewrite.py` — none found.

### `sync/length.py` (84) — read in full
- Purpose: per-line target word budget scaled by the actor's own syllable pace.
- Findings:
  - **F-056 (lang)**: `count_syllables` covers Hangul/kana/Han/Latin-vowels only —
    ru/ar/th/hi source text → rate 0 → pace-adaptive sizing silently degrades to
    flat 2.6 wps for those sources. Graceful, but the feature silently doesn't
    apply; docstring still says "English word budget" (cosmetic).
  - MIN_WPS/MAX_WPS calibrated constants (fine).

### `sync/engine.py` (482) — read in full
- Purpose: placement planning (natural/exact), slack borrow, gap + overlap +
  late-tolerance enforcement.
- Findings: `_ = n` dead binding :183 (nit). Otherwise coherent; extensive honest
  comments about ported constants (min_gap vs late_tolerance both 150 by
  coincidence — documented).

### `sync/frames.py` (177), `scenes.py` (117) — read in full
- Frame-snap + cut-avoidance; consistent ordering (snap → cut-fix → re-snap per
  synthesize.py). None found.

### `sync/turns.py` (282) — read in full
- Purpose: merge continuation cues into speaker turns.
- Findings:
  - `TERMINAL_PUNCT_RE` misses CJK "。！？" → ja/zh turns merge more aggressively
    via the no-terminal-punct path (lang, minor).
  - `starts_as_continuation` islower() never fires for caseless scripts (minor,
    same area).
  - `word_count` whitespace-based (F-034 class).

### `sync/variants.py` (295) — read in full [PR-91 focal file]
- Purpose: tight/standard/expanded variant generation, ranking, LLM variants.
- Verified: `target_lang` is REQUIRED (no default) and threads generate_rule_
  variants→_tighten/_expand→compress/expand_target_text; English rule tables
  correctly no-op for non-en (docstring admits this openly ✓).
- Findings (RESIDUALS the docstring does not admit):
  - **F-057 (lang)**: `estimate_syllables`/`predicted_duration`/
    `speaker_syllable_rate` are Latin-only (`[A-Za-z']+`, `[aeiouy]+`). For a
    non-Latin TARGET (ko/ja/zh/ar/ru/hi/th) estimate_syllables→0 → predicted
    duration floors at 0.12s → rank_variants' overrun/underrun scoring is
    meaningless → variant ranking effectively arbitrary for non-Latin targets.
  - **F-058 (lang)**: `meaning_overlap` tokenizes `[A-Za-z']+` only → empty src
    set → returns 1.0 for any non-empty candidate → the meaning-preservation
    penalty in score_fitted_variant is vacuous for non-Latin targets (same class
    as F-031's _WORD_RE, different consequence).
  - **F-059 (lang)**: `llm_variant_prompt` still says "Rewrite this spoken
    ENGLISH dialogue" — `target_lang` is accepted by request_llm_variants but
    never injected into the prompt; for target=ja the LLM is told the line is
    English (medium — prompt may produce English variants).
  - `parse_llm_variants` fallback hardcodes window_s=2.0 (nit).
## Package: `translate/`

### `translate/__init__.py`, `result.py` — none found.

### `translate/llm_adapter.py` (258) — NEW FILE (PR #91), read in full
- Purpose: single shared LLM completion adaptor (remote OpenAI-compatible +
  local 4-bit HF), one retry site, `build_llm_adapter` mirrors factory routing.
- Verified: LLMTranslator/LocalLLMTranslator both delegate internally ✓;
  speaker_age wiring confirmed earlier ✓. Honest docstring.
- Findings: none of note (LocalLLMAdapter falls back to bare prompt when no chat
  template — acceptable; do_sample=True would error at temperature=0.0 but the
  only 0.0 call site is _is_interjection via complete_json → fine, generates).

### `translate/base.py` (427) — read in full [PR-91 focal]
- Verified: compress/expand_target_text take REQUIRED target_lang, no-op for
  non-en (documented openly). condense_to_window allows en/es/fr/de/pt — the
  contraction/discourse tables are English regexes that harmlessly no-op on
  es/fr/de/pt text; only budget check + punct cleaning act (acceptable, note).
- Findings: `_token_key`, `_restore_terminal_punct` dead (already flagged in
  ARCHITECTURE_PROPOSALS.md — confirms that doc's list).

### `translate/stub.py` (88) — stub Korean phrase table + "en" literals —
  stub-only by design (note, same class as _stub_transcribe).

### `translate/factory.py` (118) — read in full
- Verified: remote→local→NLLB→FallbackTranslator chain; build_llm_verifier /
  build_context_llm mirror correctly. apply_llm_vram_guard idempotent → the
  double-call in stages/translate.py is harmless (resolves earlier nit).

### `translate/fallback.py` (150) — read in full
- **F-060**: translate_batch returns primary results WITHOUT per-line
  verify_translation_line — the batch path skips the verification translate_line
  applies. LLM backends that don't batch (base class loops translate_line) are
  unaffected; a future batching LLM primary would silently skip the gate
  (suspected, low-medium).

### `translate/llm.py` (320), `local_llm.py` (64) — read in full
- PR-91 delegation verified; prompts interpolate source_lang/target_lang ✓.
- Nit: LocalLLMTranslator.__init__ builds an unused RemoteLLMAdapter ("" url)
  in super().__init__ before overriding — harmless.

### `translate/llm_budget.py` (96) — read in full; clean.

### `translate/nllb.py` (198) — read in full; all rewrite paths thread
  target_lang ✓; comment documents the Call-911→119 regression guard.

### `translate/context.py` (252) — read in full
- Verified: locked human-sub lines protected; every edit re-verified +
  `_worse` whitespace-word guard (F-034 class).
- **F-061 (lang)**: `{target_lang} second opinion (from the audio)` label wraps
  whisper_draft output — which is ALWAYS English (Whisper translate task is
  en-only). For target≠en the prompt mislabels English text as the target
  language. And stages/translate.py:311 runs whisper_draft for any target —
  wasted large-v3 pass for non-en targets. Real PR-91 miss.

### `translate/verify.py` (308) — read in full
- **F-062 (lang)**: `_SPOKEN_RE` accepts Latin+Hangul+kana+Han only → ar/ru/hi/th
  candidate text fails `no_spoken_words` at line 99 → translation verification
  rejects ALL output in those scripts. Same systematic {Latin+Hangul+kana+Han}
  allowlist as F-054 — this is the pattern, not a one-off.
- `_is_repetition_loop` tokenizer also excludes ar/ru/th → loop check silently
  off for those (minor).
- `_is_interjection` en-only fallback — explicitly documented deviation ✓.
- `literal` gloss check en-gated ✓.

### `translate/whisper_draft.py` (78) — docstring honestly says "writes English
  directly" (the F-061 root). `language=source_lang` passed unguarded — source
  "auto" would fail the same way as F-038 (minor, same class).

## Package: `tts/`

### `tts/__init__.py`, `base.py`, `stub.py` — none found.

### `tts/edge.py` (57) + `languages.py` interaction — **F-063**:
  `settings.edge_voice` defaults to "en-US-JennyNeural" (non-empty) →
  `edge_voice_for`'s override branch always wins → EDGE_VOICES per-language
  table is DEAD in default config. `--tts edge --target-lang ko` uses the
  English voice unless user also passes --edge-voice. Fix would be default "".

### `tts/factory.py` (67) — read in full [truthfulness check]
- Verified: `settings.backend` is a LIVE field (config.py:33 BackendProfile,
  not a dead legacy field). turbo→chatterbox fallback real; indextts2 unguarded
  (raises raw if init fails — asymmetric vs turbo's logged fallback; nit);
  chatterbox failure → honest "Edge-TTS fallback is disabled" RuntimeError;
  hybrid_expressive=True wraps turbo by default.

### `tts/hybrid.py` (200) — read in full [truthfulness check]
- Verified: routing = is_high_emotion → IndexTTS2-if-checkpoints else standard
  Chatterbox; absent-model fallback logs + degrades (matches CLI help claim).
  `indextts_checkpoints_available` counts ANY file in dir as available →
  IndexTTS2Backend then may fail → warning + Chatterbox fallback ✓ safe.
- build_expressive_tts never returns flat turbo for QA repairs ✓.

### `tts/selection.py` (115) — read in full
- Verified WIRED (synthesize.py:1862) — resolves the orphan question. Gates
  2-4 receive no data at the call site today so it degrades to pick_best_take
  ranking — both the module docstring and the call-site comment admit this
  openly ✓ truthful.

### `tts/guard.py` (128) — read in full
- `_WORD_RE` Latin-only again BUT `spoken_word_count` falls back to whitespace
  tokens and expected_spoken_duration has a char-count bound → for CJK the
  expected duration is biased LOW (~0.8s floor) → runaway threshold laxer for
  CJK text (lang, minor-moderate; F-034 family but with partial mitigation).
- SEC_PER_WORD band explicitly documented as English conversational (honest).

### `tts/timing_guard.py` (177), `tts/identity_gate.py` (131) — read in full
- Verified: identity rerenders gated by fits_available_window ✓ wired from
  synthesize.py:2003. The module's own "design ambiguity" note honestly flags
  the duration-domain approximation.
- `should_accept_hybrid_full_take` + `identity_rerender_fits_window` — zero src
  callers (ported for tests/Phase-C use; docstring admits it). Check tests use.

### `tts/indextts2.py` (186) — read in full
- `_indextts_lang`: ko→"EN", unlisted → "EN" default (en fallback; IndexTTS has
  no ko/ar/ru modes — model limitation, but silent). `duration_factor_for`
  whitespace-words + 0.36s/word English calibration (lang, minor).
- `_generate_param_names` adds "**" marker that `_accepts` never checks —
  dead marker (nit).
- inspect-driven kwargs building is careful and honest.

### `tts/parallel.py` (261) — read in full; OOM step-down + crash recovery
  coherent; `gpu_assignments` always non-empty → `assignments[0]` safe.

### `tts/chatterbox.py` (220) — read in full
- **F-064 (lang)**: `_chatterbox_lang` maps en/ko/ja/zh/es/fr/de → "en" for ALL
  other targets (ar/ru/hi/th/id/vi/pt get language_id="en" on the multilingual
  model) — silent wrong-language hint. Also `(language or "en")` double-default.
- **F-065 (lang)**: `utterance_candidates` injects English "Well, {stem}." and
  "{stem} now." retry phrasings into non-English lines on the crash path.

### `tts/chatterbox_turbo.py` (379) — read in full
- **F-066 (lang)**: `language` param accepted then dropped — Turbo generate has
  no language_id (`_TURBO_BLOCKED_KWARGS`). Non-English target text hits an
  English-only model silently; no warning when language != "en".
- Per-line turbo→chatterbox fallback is real (both load-failure and
  line-failure paths) ✓; prompt-looping for <5.2s refs verified.

### `tts/beats.py` (120), `tts/cache.py` (158) — read in full
- beats: beat-duration split uses whitespace words (minor, F-034 class).
- cache: fingerprint includes target_lang ✓; digest = size+mtime+content ok.
## Verification pass results

### Language-literal sweep (whole src/ grep for "en"/"ko"/"english"/"korean")
Every hit is either (a) a legitimate user-facing default (cli.py/config.py/
server/app.py/dense.py source_lang="ko", target_lang="en" — documented
defaults, fine), (b) an explicitly-gated English heuristic with an honest
docstring (variants.py, base.py, verify.py, intelligibility.py:298), (c) a
language MAP (languages.py, subtitle language/discover aliases — maps are
supposed to contain lang codes), or (d) a finding already logged (F-032/F-035
defaults, F-038, F-054..066). `emotion_fusion.py lang="ko"` default — dead
module anyway (orphan F-00X). No UNlogged silent literal found.

### Renamed-function call-site check (required by the audit prompt)
compress_target_text / expand_target_text / condense_to_window /
generate_rule_variants / request_llm_variants / parse_llm_variants /
_tighten / _expand — ALL call sites pass `settings.target_lang` or the
threaded `target_lang=` param. ZERO literals. Verified: synthesize.py:1289-1295,
:1190-1200; translate.py:195; llm.py:111,127,175,208; nllb.py:115,140,162,170,
184,192; stub.py:76,88; variants.py:214,234 internal.

### tests/ naming-convention check (67 files)
- Version/PR/batch-baked FILENAMES (10): test_batch_b_regressions.py,
  test_pr20_v8_fixes.py, test_pr21_review_fixes.py, test_v4_redesign.py,
  test_v7_fixes.py, test_v8_fixes.py, test_v9_age_eval.py,
  test_v9_gender_evidence.py, test_v9_small_fixes.py,
  test_v9_translation_context.py — AGENTS.md naming rule applied to src/ but
  never propagated to tests/. (test_batch_cost/test_audio_only "batch" names
  refer to the batch feature, not a version — not violations.)
- Function-level names inside test files: descriptive, no _vN/_prN inside.
- STALE IMPORTS: pure-AST check of every `from autodub.* import X` in tests/
  against actual top-level symbols of all 119 modules → ZERO unresolved/stale
  imports. No references to compress_english/expand_english/old names.
- test_v9_age_eval.py's docstring already references the new
  llm_text_age_votes symbol — consistent.

### Still-open check items
- Docs staleness sweep (root .md + docs/) — next.
- CLI↔server↔Settings threading — next.
- Packaging/dependency check — next.
## Verification pass — docs / CLI-server-Settings / packaging

### Documentation staleness
- AGENTS.md doc-index labels VERIFIED accurate: ARCHITECTURE_REVIEW,
  ARCHITECTURE_PROPOSALS, V9_ANALYSIS_AND_PLAN, UNIFICATION_PLAN, HANDOFF,
  ISSUES.md, ISSUES_AND_SOLUTIONS, FINDINGS all correctly labeled historical.
  Their stale `compress_english`/`expand_english` mentions are consistent with
  "historical" status — not mislabeled.
- F-XXX (packaging/doc): pyproject.toml `version = "0.4.0"` but VERSIONS.md's
  current stable = 1.17.1. The package metadata never followed the clean
  semver scheme VERSIONS.md is the ledger for. [low]
- F-XXX (docs): README.md retains English/Korean-specific wording that is now
  functionally generalized — "subtitle-first English", "Multi-beat English
  lines", "Layer 2 English at original quiet intensity", "source-language
  lines are translated" mixing with "English" as the literal target. This is
  PR-91's self-flagged docs gap, confirmed present. [low]
- F-XXX (docs): RUNPOD_GUIDE.md command examples hardcode ko->en in every
  sample; harmless as examples but nowhere notes that other pairs are now
  supported. [info]

### CLI <-> server <-> Settings threading (new section required by prompt)
- F-XXX (feature-gap): `turbo_paralinguistics` exists in Settings (config:155)
  and CLI (--turbo-paralinguistics, threaded at cli.py:115,273) but has NO
  Form field and no cfg entry in server/app.py and is NOT in JOB_SETTING_KEYS
  -> web UI cannot enable it. CLI/web parity gap. [low]
- F-XXX (dead-config): JOB_SETTING_KEYS lists `bg_speech_snr_db`,
  `retry_attempts`, `ffmpeg_timeout_s` (jobs.py:37-49) but server/app.py's
  cfg dict never sets them and no Form fields exist -> dead allowlist entries.
  `fg_snr_db` IS exposed but `bg_speech_snr_db` is not -- asymmetric. [low]
- F-XXX (feature-gap): `min_gap_ms` is a web-UI-only knob (Form field,
  app.py:182) with no CLI flag -> CLI cannot set it. Reverse parity gap. [low]
- Verified correct: scene_cuts form -> scene_cut_avoid Settings key
  (app.py:306); pick_dense_window/resume/media_path are job params not
  Settings (correct); every CLI option reaches _settings_from_flags/get_settings.

### Packaging / dependencies (new section required by prompt)
- F-XXX (bug/packaging): `librosa` imported unconditionally at
  audio/voice_identity.py:95-97 inside embed_speaker when sr != 16000 -- the
  torch/transformers import IS guarded (:88-91) but librosa is not, and
  librosa is declared nowhere in pyproject -> hard ModuleNotFoundError on the
  common non-16kHz path in a WIRED module (verify-tts voice gate). [medium]
- Undeclared-but-guarded (runtime-graceful, still undocumented):
  pyrubberband (stretch.py:55, pitch.py:143 -> False fallback OK),
  safetensors (emotion_dims:66 guarded), sentence_transformers
  (crosscheck.py:99 logs-and-skips), huggingface_hub (emotion_dims:56 guarded
  try; note: only in `indextts` extra but emotion_dims is not indextts-specific),
  insightface (face_gender:89 documented optional in CLI help),
  speechbrain + librosa in char_stems (orphan module, dead anyway).
- `av` IS declared (deps) but I saw zero `import av` in src/ -> possible dead
  declared dependency. [info]
