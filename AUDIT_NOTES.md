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
