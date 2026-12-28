# AutoDub architecture review and proposals

Scope: main @ 1eb16cb (v9, PRs #21 and #22 merged). This is a proposals document. The combined PR that lands it also raises the face-age vote minimum to 5 frames (`min_frames=5`); otherwise no runtime code is changed.

Evidence tags used throughout:

- **[C]** confirmed: I read the code at the cited file:line, ran a grep whose output I saw, or ran a repro.
- **[S]** suspected: follows from reading, but I did not demonstrate it.
- **[N]** not verified: needs a GPU, real models or a real episode (see section 8).

Method: AST scripts for the import graph, function sizes and unreferenced symbols; `git grep` for every "dead" claim; direct reading of `pipeline.py`, `checkpoint.py`, `retry.py`, `vram.py`, `config.py`, `server/*`, `stages/extract.py`, `tts/parallel.py`, `tts/cache.py`, `stages/speakers.py`, `audio/speaker_evidence.py`, parts of `audio/diarize.py`, `audio/ffmpeg.py`, `audio/mix.py`, `audio/gating.py`, the Dockerfile, `docker-compose.yml`, `scripts/`, the CI workflow and `pyproject.toml`. I did NOT read all 33k lines line by line. Section 8 lists what was only skimmed or grepped.

Test suite: `pytest -q -p no:cacheprovider` on this worktree, Python venv with CPU deps (no torch GPU, no ffmpeg models): **all tests passed, 1 skipped, 0 failed** (about 352 test items, 53 test files). I saw no flaky failure on this run. [C]

---

## 1. Executive summary and top 10 proposals

AutoDub works as a chain of 6 stages, each of which is a large function that mixes orchestration, I/O, model lifecycle and algorithm. Almost every bug in the 21 PRs so far came from one of three structural causes: (a) no single owner for model/VRAM lifecycle, (b) a resume key that covers 31 of 110 settings, (c) algorithms and stages that decide quality with hand-tuned heuristics that are never measured on ground truth. The patches were mostly correct and the test suite is healthy, but each patch widened `stages/synthesize.py` (2085 lines, `run_synthesize` = 625 lines) and `Settings` (110 fields) instead of reducing them.

One security-relevant bug that the PR #9 fix was meant to close is open again (section 6, B1: server `OPENAI_API_KEY` is attached to a client-chosen LLM URL). Gender is decided from heuristics. *Update after #22:* `audio/speaker_age.py` (age groups from address terms, self cues, the child rule and optional face/neural votes) and `audio/speaker_eval.py` (scores gender/age against a cast list, per-voter agreement) now exist on main, but neither has been run on a real episode yet, so voter weights are still untuned.

Top 10 proposals, ranked by value/risk (effort S/M/L):

| # | Proposal | Value | Risk | Effort |
|---|---|---|---|---|
| 1 | Fix B1 (LLM key leak through the Settings env fallback) and stop copying secrets into job/worker payloads | Security | Very low | S |
| 2 | Resume key = hash of the stage's declared inputs (per-stage `StageConfig` dataclass + input file digests incl. video size/mtime), not a hand-written list of 31 of 110 settings | Correctness of every re-run | Low | M |
| 3 | `ModelManager` (one owner for load/unload/VRAM, context-manager API) replacing the no-op `vram.unload()` and ad-hoc `.unload()` calls scattered over 8 files | Robustness (OOM) | Medium | M |
| 4 | Run the `speaker_eval` added in #22 on one real episode with a known cast, extend it (confusion matrix, abstain rate, calibration, a CI fixture) and tune voter weights from the result; make `review=True` (gender and age) actually gate (ask for overrides) | Quality, measurable | Low | M |
| 5 | Split `stages/synthesize.py` and `stages/qa.py` into `sync/`-style pure modules + thin stage; break the `synthesize <-> qa` and `diarize <-> speaker_evidence` cycles | Maintainability | Medium | L |
| 6 | One `run_command()` subprocess helper (utf-8, timeout, kill tree, no triple retry) used by all 12 `subprocess.run` sites | Robustness, Windows | Low | S |
| 7 | Per-stage typed settings (`ExtractCfg`, `AsrCfg`, `TranslateCfg`, `SyncCfg`, `TtsCfg`, `MixCfg`) generated from one table; derive CLI options and Web form from it (kills the 116-option cli.py and 55-field `create_job`) | Maintainability, parity | Medium | L |
| 8 | Replace hand-built 32-dim voice features with a learned speaker embedding for clustering and the voice bank; keep F0/formant as votes | Quality | Medium (needs GPU eval) | M |
| 9 | Dependency and image cleanup: drop unused `aiofiles`, `gradio`, `gdown`, `pyloudnorm`, duplicate torch install, orphan `constraints-docker.txt`; move `edge-tts` to an extra; fix model-cache script (large-v3 vs large-v3-turbo) | Build time, size | Low | S |
| 10 | Remove proven-dead code (section 5) and dead settings (`smooth_stretch_max`, `cautious_stretch_max`, discarded `vocal_duck_db` path) | Hygiene | Very low | S |

---

## 2. Issue history: every fix to date

Sources: `ISSUES_AND_SOLUTIONS.md`, `docs/ARCHITECTURE_REVIEW.md` (reviewed at 2c09c80), `docs/V9_ANALYSIS_AND_PLAN.md`, `git log` and the merged PRs (#1-#22; #15 does not appear in the merged list). #22 added age groups and `speaker_eval`; section 3.5 is updated to match. "Structural" = removed the cause; "patch" = treats the symptom while the cause remains.

| # | Issue | Fixed in | Root cause | Fix type | Remaining risk |
|---|---|---|---|---|---|
| 1 | Flat robotic Edge-TTS voice | #1, #8 | Wrong TTS class (fixed voice) | Structural (cloning TTS) | Edge TTS still importable as a fallback (`tts/edge.py`, `tts/factory.py`); keep CPU-debug only |
| 2 | Stretch ruined cadence | #1 | Timing solved by stretch, not rewrite | Structural (rewrite-first) | Rewrite quality is heuristic/LLM-dependent, not measured |
| 3 | Korean bleed at line edges | #3, #20 | Subtitle windows lagged acoustics; Demucs residue | Patch (VAD pad + gating) | Bleed measured only on one clip; no regression metric |
| 4 | Missing crowd/ambient layer | #1, #7, #20 | Everything treated as dialogue | Structural (4-bus mix) | Layer classification (`audio/gating.py`) is threshold-based |
| 5 | Subtitle language mismatch | #1, #12 | No language check on sidecar tracks | Structural | LaBSE crosscheck is optional and fake-model-tested only [N] |
| 6 | Multi-GPU intensity inconsistency | #5, #14 | Workers spread over GPUs | Structural (single-GPU rule) | Rule enforced by convention + env, no assertion at startup |
| 7 | Wrong-gender voices | #6, #10, #16, #21 | Single F0 estimate used everywhere | Patch, then partly structural in v9 (vote fusion) | Age groups added in #22 (weak cues, optional neural/face votes); thresholds and weights unvalidated; `review` flag never gates (section 3.5) |
| 8 | 40 fragmented speakers | #16 | Ungated clustering | Patch (merge thresholds) | Clustering on hand-built 32-dim features, O(n^3) |
| 9 | One sentence split across voices | #10, #17 | Cue treated as TTS job | Structural (turn merge) | Merge gaps (0.58 s/1.0 s) are constants |
| 10 | 241 CUDA OOMs, per-line reloads | #11, #14, #16 | No model owner, unbounded workers | Patch (singletons, step-down) | Still no ModelManager; `vram.unload()` is a no-op (section 3.2) |
| 11 | NLLB overwrote verified English | #12, #16, #17 | Heuristic treated clean text as suspect | Patch (verified = authoritative) | Authority flag lives in per-segment state, not an artifact contract |
| 12 | Quiet -28.8 LUFS output | #7, #16 | No floor | Patch (floor -23) | `apply_loudnorm_two_pass` is one ebur128 measure + linear gain, not loudnorm two-pass (`audio/ffmpeg.py:366`); peak cap can leave it below target silently |
| 13 | Shallow QA | #7, #16, #19 | Only loudness checked | Structural (per-line layer compare) | Repair can still regress; thresholds not calibrated |
| 14 | cuDNN 9 / CTranslate2 mismatch | #13, #17 | pip pulled `*-cu13` wheels | Patch (pin+assert in Dockerfile) | torch installed twice in Dockerfile (L41 and L65); `constraints-docker.txt` contradicts it and is unused |
| 15 | tiny.en reloaded 49x | #17, #19 | No cached model | Patch (module singleton + lock) | Singleton in `audio/intelligibility.py:262` is yet another lifecycle owner |
| 16 | Verified "Call 911" re-translated | #17 | Rewrite path ignored provenance | Patch | Provenance is a string flag |
| 17 | Dockerfile heredoc parse error | #18 | Syntax | Structural (CI test parses Dockerfile) | Image is still never built in CI before publish on PRs (build job runs only on non-PR) |
| 18 | 1.88 s video/audio offset | #19 | Stream-copy start_time ignored | Structural (probe + align) | `pipeline._video_start()` always returns 0.0 (section 6, B6) |
| 19 | Per-line start/end drift | #19, #20 | Unbounded borrow, cascading gap loop | Structural (onset-anchored lines, caps) | Overrun policy = rewrite; no timing fallback if rewrite fails |
| 20 | Flat anger / expression | #19 | Turbo drops exaggeration/cfg; calm cluster ref | Patch (routing to IndexTTS/Chatterbox) | Needs GPU listening test [N] |
| 21 | Slow Stage 5/6 (>15 min/10 min) | #14, #19, #20, #21 | Serial loops, reloads, per-sample Python loops | Patch per hotspot | No timing budget test; no profile in CI |
| 22 | QA repair splice left tails, digital zeros | #20 | Splice wrote slice without clearing | Structural (room-tone fill, crossfade) | Needs real audio check [N] |
| 23 | Music pumping, crushed SFX, raw Korean in gaps | #20 | Bleed suppression hole, vocal bed re-added | Structural (4-bus design) | Same |
| 24 | Equal-length cue splits | #20, #21 | `_split_window` equal slices | Structural; the old helper is still in the file as dead code (section 5) | Energy-minimum snap only fake-tested |
| 25 | Dubbed pitch low / child 6.8 st low | #20 | No F0 matching | Patch (global +0.8 st and per-speaker clamp) | Constant +0.8 st default is unvalidated |
| 26 | Stale resume after option change | #21 | Key = stem + tts + lang | Patch (31-setting fingerprint) | 79 settings not in key (section 6, B2) |
| 27 | Ducker per-sample loop | #21 | Python loop | Structural for that function | Other numpy-over-python loops not audited [S] |
| 28 | Gender by F0 only | #21 | Single estimator | Structural direction (votes), unmeasured | Section 3.5 |
| 29 | Translation had no episode context | #21 | Line-by-line NLLB/LLM | Structural (context pass) | LLM availability guard can silently turn it off [S, from V9 doc N3] |
| 30 | Lip-sync complexity | #21 | Scope | Removed (2.2k lines) | Leftovers: `stage=7` in jobs.py:222, `checkpoint.next_stage` range(1,8), `.stage-7` tolerances |
| 31 | LLM API key leak via job config | #9 | Server key stored/echoed | Patch | **Re-opened by Settings env fallback (B1)** |
| 32 | `model_copy` skipped validation | #9, #10 | Pydantic misuse | Structural (`apply_settings_overrides`) | 4 `model_copy(update=...)` sites remain (extract.py:63, synthesize.py:124,1964, parallel.py:45); safe only because values are hard-coded |
| 33 | Edge-case review items from ARCHITECTURE_REVIEW (compress_english deleting words, verify rejecting "No, no, no, no!") | #17, #21 | Heuristics | Patch | Re-checked here: `verify_translation_line` accepts all five sentences from that review; `compress_english` leaves the three sample sentences unchanged. [C] repro |

Pattern: 11 of 33 items are patches over a structural cause that is still present: no model manager (7, 10, 15), no typed artifact/provenance model (11, 16), no calibrated evaluation (3, 7, 20, 25), and the resume key (26).

---

## 3. Module-by-module findings

Effort: S < 1 day, M 1-3 days, L > 3 days. Verify = how to show the proposal worked.

### 3.0 Cross-cutting structure (import graph, size, config)

Layer intent: `models/config -> audio, sync, translate, tts, subtitles, asr -> stages -> pipeline -> cli/server/batch`.

Facts from an AST scan of `src/autodub` [C]:

- No algorithm package imports `stages`, `pipeline`, `cli` or `server`. The direction is clean at module top level.
- Cycles (all broken by function-local imports, i.e. hidden, not removed): `audio.diarize <-> audio.speaker_evidence` (`diarize.py:416` imports `speaker_evidence`, `speaker_evidence.py:31` imports `diarize`), `audio.ffmpeg <-> audio.loudness` (`ffmpeg.py:374` / `loudness.py:10`), `stages.synthesize <-> stages.qa` (`synthesize.py:197` imports `qa`, `qa.py:42` imports `synthesize`), plus `face_gender`/`neural_gender` in the same cycle through `speaker_evidence`.
- Algorithm code reading infrastructure: `audio/diarize.py:336` and `audio/ffmpeg.py:30` import `autodub.gpu`; `ffmpeg.py` imports `autodub.retry` at 4 sites. `translate/factory.py`, `tts/factory.py`, `tts/hybrid.py`, `tts/parallel.py`, `translate/llm_budget.py` and `audio/speaker_evidence.py:99` take a whole `Settings`. Factories reading Settings is acceptable; `speaker_evidence.build_optional_voters` is a factory living in an algorithm module.
- Biggest files: `stages/synthesize.py` 2085 lines (51 module-level defs), `audio/diarize.py` 1402 (57 defs), `stages/qa.py` 820, `audio/ffmpeg.py` 587, `audio/mix.py` 564, `stages/translate.py` 541.
- Biggest functions: `run_synthesize` 625 lines (`synthesize.py:185`), `run_qa_repair` 415 (`stages/qa.py:51`), `run_assemble` 242, `run_transcribe` 222, `run_translate` 212, `mix_timeline` 184, `server/app.py create_job` 155, `cli.py dub` 155.
- Config: `Settings` has 110 fields (`config.py`), CLI has 116 `typer.Option` declarations in `cli.py` (the same options are re-declared in `dub` and `batch`), `server/app.py create_job` re-declares 55 form fields with defaults, `server/jobs.py JOB_SETTING_KEYS` lists 50 names. Default drift between the form and Settings: `llm_verify` ("auto" vs `None`) and `llm_model` ("" vs "Qwen/..."); both are intentionally coerced later, but this is how parity bugs start. Checked programmatically for scalar defaults: no other drift [C].
- Settings that are set but never read: `smooth_stretch_max`, `cautious_stretch_max` (0 reads of `settings.<name>` in `src`; `synthesize.py:157-158` computes both from `max_stretch_pct`). `vocal_duck_db` is read at `stages/assemble.py:142,152` and passed to `mix_timeline`, which discards it (`mix.py:228` comment: "kept for API compatibility only").

**Proposal 3.0-A (M, risk low):** introduce `src/autodub/domain/` (current `models.py`, `emotion.py`, `languages.py`) and `src/autodub/infra/` (`gpu.py`, `vram.py`, `device.py`, `retry.py`, `subprocess` helper, `cost.py`). Move the two accidental infra imports out of `audio/` by passing `threads=` and `retry=` parameters. Break the three cycles by moving shared constants (`GENDER_*`, `Vote`) to `domain/speaker.py` and `loudness.measure` into `audio/ffmpeg.py`'s caller.
**Verify:** an import-linter test (`tests/test_layers_imports.py`) with the rules in section 4; run the existing suite.

### 3.1 Extraction / Demucs (`stages/extract.py`, `audio/ffmpeg.py`)

Purpose: ffmpeg audio extract, align to first video frame, Demucs 4-stem split, write `vocals/bgm/drums/bass/other/music`.

Problems:
- Fail-hard on non-OOM Demucs error is now correct (`extract.py:61-71`) [C]. Earlier review item 15 is fixed.
- `_demucs_separate` loads the whole episode as one tensor and `apply_model(..., split=True)` returns all four stems on the same device (`extract.py:112-120`). Memory scales with episode length: about 0.6 GB input and 2.5 GB output per 60 min stereo float32 at 44.1 kHz, plus Demucs activations. [S] (not measured; GPU needed).
- `unload(model, sources, tensor)` at `extract.py:150` is a no-op: `vram.unload` does `del obj` on its own local reference (`vram.py:64-69`) so nothing is released; only the later `torch.cuda.empty_cache()` helps, and only after local references go out of scope when the function returns. [C]
- Seven wavs are written (`vocals, bgm, drums, bass, other, music` plus `audio`) uncompressed; `bgm` equals `drums+bass+other` and `music` equals `bass+other`, so `bgm` and `music` can be derived instead of stored [C by reading L123-147].

Note: `extract.py:120` already calls `apply_model(..., split=True, overlap=0.25)`, so separation is already chunked with overlap; the memory cost comes from `tensor.to(device)` putting the whole episode on the GPU and from the output stems living on the GPU. First step (S, low risk): keep `tensor` on the CPU, pass `device=device` so Demucs moves each chunk, and write stems from CPU memory; measure peak VRAM before writing any manual overlap-add. [S] (reasoned from the call and Demucs' `apply_model` behaviour; not measured, needs a GPU).

Proposal (only if the first step is not enough): chunked separation with overlap-add (Demucs `segment` + manual stitching) behind a `Separator` interface returning stem file paths; store only `vocals, drums, bass, other` and compute bgm/music on demand. Effort M, risk medium (audio quality at joins; verify with a null test: sum of stems vs input RMS error < -50 dB, and A/B on one episode [N]).

### 3.2 Pipeline, checkpoint, VRAM lifecycle (`pipeline.py`, `checkpoint.py`, `retry.py`, `vram.py`, `gpu.py`)

Purpose: run 6 stages, skip completed ones, retry, free GPU between stages.

Problems:
- Resume key covers 31 of 110 settings (see B2 for list). `pipeline.py:165-251`. The stage `complete` flag is the only thing consulted on resume: `ckpt.is_complete(stage)` (`pipeline.py:119`); it does not check that the output files still exist or match the key per stage. A change to anything omitted skips the stage. [C]
- Key uses `Path(video).stem` only (`pipeline.py:167`): replacing `ep01.mp4` with a different cut of the same name resumes into the old work (no size/mtime/hash of the video). [C]
- `_clear_resume_caches` clears only `stage4` and `stage5` (`pipeline.py:253-257`); stages 1-3 outputs are overwritten by re-running, fine, but `stage6` outputs and `_mix_tmp` are not cleared. [S for stale stage-6 files]
- `CheckpointStore.load` calls `json.loads` with no corruption handling (`checkpoint.py:28`); a truncated checkpoint after a pod kill raises and the run cannot start without manual deletion. `save` uses tmp+replace, so truncation is unlikely on a clean POSIX fs; on Windows `Path.replace` over an open file can fail [S].
- `reset_from` and `next_stage` are never called (grep over `src` and `tests`: only their definitions); `next_stage` still loops `range(1, 8)` for the removed lip-sync stage (`checkpoint.py:71`). [C]
- `retry_call` wraps each whole stage with 3 attempts (`pipeline.py:139`), and `run_ffmpeg` wraps each ffmpeg call with 3 attempts (`ffmpeg.py:57`), and `retry_on=(Exception,)` by default. A deterministic failure (bad file, validation error) is executed 3x at stage level and 3x per ffmpeg call: up to 9 identical failures and a full re-run of a multi-minute stage. [C]
- `vram.unload()` is called with no arguments after every stage except 5 (`pipeline.py:149`); it only runs `gc.collect()` and `empty_cache()`. Models are freed only if each stage drops its own references. Tiny.en is held in a module global (`intelligibility.py:262`), WhisperX/NLLB/LLM in stage-local objects. There is no registry, so no one can answer "what is on the GPU right now". [C]
- `_video_start()` always returns 0.0 (`pipeline.py:280-295`, `_ = start`), yet it is passed as `start_time=` to `run_synthesize` (L128). It is dead logic with a misleading name. [C]
- `DubPipeline.run` is 126 lines and mixes dense-window slicing, checkpoint policy, stage table, retry, progress and unloading. The stage table is a list of lambdas capturing `artifacts`, `video`, etc., so stage inputs/outputs are implicit (`stages` list at L99-106).

Proposals:
1. **Stage protocol** + **artifact store** (section 4): each stage declares `inputs`, `config`, `outputs`, `run(ctx)`. The runner computes `stage_key = hash(stage_version, stage_config_dump, input_digests)`, stores it per stage, and skips only when key and output files match. Effort M, risk low (keep old checkpoint tolerant; add test "change loudness_mode -> only stage 6 reruns"). Verify with the fingerprint test in section 7.
2. **ModelManager** (section 4): `with models.use("whisperx", device) as m:`; registry knows loaded models, unload order, and logs `torch.cuda.memory_allocated` before/after; it also asserts the single-GPU rule at startup (today only a convention, issue table row 6) so the multi-GPU regression cannot come back silently; `vram.unload()` removed. Effort M, risk medium (touches 8 files; migrate stage by stage).
3. **Retry policy**: retry only on an explicit allow-list of transient errors (CUDA OOM after cache clear, `ConnectionError`/`TimeoutError`, and `OSError` only for the transient errnos `EAGAIN`, `EINTR`, `EIO`, `EBUSY`), and never on `ValueError`, `ValidationError`, `FileNotFoundError`, `PermissionError` or `IsADirectoryError`. Note `FileNotFoundError` is a subclass of `OSError`, so classify by errno, not by class alone; remove the stage-level wrapper or reduce to OOM only. Effort S, risk low. Verify: unit test that a `ValueError` stage runs once.
4. Corrupt-checkpoint tolerance (treat as "no checkpoint", log). Effort S.

### 3.3 WhisperX transcription, VAD, hallucination guard (`stages/transcribe.py`, `audio/vad.py`, `asr/*`)

Purpose: ASR with word alignment, optional pyannote diarization when HF token present, speech-window refinement, subtitle snap.

Problems:
- `run_transcribe` is 222 lines with ASR, subtitle discovery, vocal-window snapping, speaker assignment and SRT writing in one function (`transcribe.py:38`). [C]
- Diarization requires `hf_token` and `whisperx.DiarizationPipeline` (`transcribe.py:393-395`); without it speaker identity comes only from the handcrafted-feature clustering (section 3.5). [C]
- `_guess_video` re-reads `checkpoint.json` to find the video path (`transcribe.py:263-274`): stage code depends on the pipeline's on-disk state format. [C]
- `asr_*` thresholds (`asr_min_logprob`, `asr_max_no_speech`, `asr_max_compression`) are not part of the resume key (B2).
- `pandas`, `nltk`, `matplotlib`, `pyannote.audio==3.3.2` are installed in the Dockerfile for WhisperX; `pyproject` pins `whisperx==3.3.1` only in the `whisperx` extra, while the Dockerfile installs it `--no-deps`, so extras and image can drift. [C]

Proposal: `AsrBackend` interface (`transcribe(audio) -> list[WordSeg]`), a separate `SpeechWindows` module for VAD/snap, and a `SpeakerAssigner` interface (section 3.5). Effort M, risk medium. Verify: golden JSON from the stub backend unchanged; on real audio compare `segments.json` before/after on one clip [N].

### 3.4 Subtitles (`subtitles/*`)

Purpose: discover sidecar/embedded subs, language check, offset estimate, LaBSE meaning check, snap cues to speech.

Problems:
- `subtitles/align.py:_split_window` (equal-length split) is still defined and has zero references (grep proof section 5). [C]
- `subtitles/discover.py:select_embedded_stream` is referenced only by a test. [C]
- Sidecar subtitle probing and `ffmpeg` extract use `subprocess.run` without timeout (`discover.py:144`). [C]
- `crosscheck.py` needs `sentence-transformers`, which is not declared in any extra in `pyproject.toml` nor installed in the Dockerfile (grep: only `config.py` and `subtitles/crosscheck.py` mention it). In the shipped image the check silently degrades to "skipped" if import fails; default `crosscheck_subtitles=True`. [C for missing dependency; S for the exact degrade message]

Proposal: declare `sentence-transformers` in a `subs` extra and install it in the image, or switch the default to False and say so; make the degrade visible in `sync_report.json` (`crosscheck: skipped (reason)`). Effort S, risk low.

### 3.5 Diarization and speaker evidence: gender and age (`audio/diarize.py`, `audio/speaker_evidence.py`, `audio/neural_gender.py`, `audio/face_gender.py`, `stages/speakers.py`)

Purpose: cluster lines into speakers, label gender (and "child") and age group, choose a clone reference per speaker.

Direct answer to "can we check gender and age effectively?": **gender is checked by 3 always-on weak votes plus 2 optional ones; age groups are estimated since #22 from weak text cues, the child rule and optional face/neural votes. Neither has been validated against labels on real footage.** [C] (This section was first written against main before #22; the age and evaluation items below are updated to match.)

- Age (after #22): `audio/speaker_age.py` fuses child/teen/young_adult/adult/senior per speaker from the next speaker's vocative address terms (할아버지, 아저씨, 학생, 꼬마 ...), self-reference cues in the speaker's own lines, the child rule below, optional InsightFace face age (one midpoint frame per segment; `min_frames=5` so speakers with fewer than 5 usable single-face segments abstain; at exactly 5 frames, 4 of 5 must agree to decide alone because weight is `1.5 * share` and `MIN_AGE_EVIDENCE = 1.0`) and an optional neural voice-age model (`neural_age_model`, off by default; label mapping and the default choice of model are untested). A group is named only when the winning group's weight reaches `MIN_AGE_EVIDENCE = 1.0`, so most speakers will stay `unknown` (treated as adult); `age_estimation=False` skips it and clears stored ages. Remaining gaps: no acoustic age model by default, weights unvalidated, and `age_review` is only a flag, nothing consumes it. [C code; no accuracy measured]
- Before #22 the only age-like class was `GENDER_CHILD` (still the basis of the child vote), assigned from F0 >= 300 Hz plus spectral centroid >= 1700 Hz and high-band ratio >= 0.08 (`diarize.py:40-44`, `_is_child_voice` L130-145). It cannot represent teen, elderly, or a child with an adult-range voice. `speaker_evidence._adult_class` folds child into female in the tally (`speaker_evidence.py:215`, tally at L272), so a boy is counted as a "female" vote and only the F0 rule can keep the `child` label (L282-283). [C]
- Votes: F0 (`diarize.classify_gender`: <=160 Hz male, >=175 Hz female, between unknown), formant F3 (`speaker_evidence.py:133-134`, thresholds 2650/2900 Hz, fixed weight 0.8), Korean address terms (오빠/언니 -> female speaker, 형/누나 -> male speaker; weight min(3, hits)), optional wav2vec2 gender classifier (`neural_gender_model` default `alefiury/wav2vec2-large-xlsr-53-gender-recognition-audio`), optional InsightFace on-screen vote. [C]
- Defects in the votes:
  - Formants are computed after a **linear-interpolation downsample to 10 kHz with no low-pass** (`speaker_evidence.py:161`, `np.interp`), which aliases energy above 5 kHz into the band the LPC then analyses; for 44.1 kHz input this is a real signal-processing error. [C code; S effect size]
  - F3 thresholds 2650/2900 Hz are not derived from data in the repo (no dataset, no script) and F3 has weak gender separation for children and for high male voices. [C no evidence; S inaccuracy]
  - Fusion weights (`0.8`, `clean_s/3` clamped 0.5-2.0, text `min(3,hits)`) and `review` rule (`speaker_evidence.py:279`: loser >= 0.8 and confidence < 0.8) are constants with no calibration. [C]
  - `GenderDecision.review` is only logged and written to `speaker_evidence.json`; nothing reads it (grep `\.review` in `src`: only the dataclass use inside `speaker_evidence.py`). The pipeline proceeds with the fused label. [C]
  - Text votes: a female speaker says 오빠/언니 about others, so the vote is attached to the **speaker**, correct. But the regex also matches 형/누나 inside quoted speech about third parties, and "오빠" is used by women only to address, never self-reference; no negative evidence is used. [S]
- Clustering: 32-dim hand-built feature (`diarize._feature_vector`, L1354) with average linkage; `_average_linkage_labels` rebuilds `dist[np.ix_(idx, idx)]` inside a `while True` loop (`diarize.py:927-931`), which is O(n^3). `ARCHITECTURE_REVIEW.md` measured 1.7 s for 100 lines, 27.6 s for 250, 113 s for 400 on the earlier code; the loop is unchanged in this form. [C code; the timing is from that earlier doc and was not re-measured]
- Voice bank: cosine on a handcrafted vector with threshold 0.94 and F0 gate 28 Hz (`stages/speakers.py:255-287`); the earlier review measured 83% of male-vs-female pairs above a 0.92 threshold on the earlier fingerprint. Not re-measured; the gender check in `match` reduces the damage. `index.json` is written non-atomically (`speakers.py:252`) and unlocked; two batch workers would race (`chunk_workers` > 1). [S]
- `stages/speakers.py` now reuses stage-2 evidence (`speakers.py:55-58`) so the old double-assign (V9 N7) is fixed. [C]

Proposals:
1. `speaker_eval` tool (a first version landed in #22 as `python -m autodub.audio.speaker_eval --work-dir ... --cast cast.json`: per-speaker table, gender/age accuracy, review-flag recall and per-voter agreement; still to add: confusion matrix, abstain rate, calibration curve and a CI fixture). The full target computes per-voter and fused accuracy, confusion matrix (male/female/child), abstain rate, and a calibration curve from `speaker_evidence.json`. Labels come from a small hand-labelled set (10-20 speakers per language, 1 file). Effort M, risk low. This is the prerequisite for tuning anything else; `speaker_eval` can measure gender accuracy, but nothing has measured it on labelled real footage yet.
2. Age groups (`child` / `teen` / `young_adult` / `adult` / `senior`) already exist as a field separate from `gender` (#22). Remaining work: add or enable a default acoustic age vote (wav2vec2 age-gender models exist) with its own abstain, and validate the weights on labelled footage. Effort M, risk medium (model licence and GPU eval [N]).
3. Fix the aliasing: use `scipy.signal.resample_poly` or ffmpeg-resampled audio for formants. Effort S, risk low. Verify: synthetic vowel test with known F3.
4. Make `review=True` actionable: write `speaker_overrides.template.json` with flagged speakers, and with `--strict-speakers` stop after Stage 3. Effort S.
5. Replace the cluster feature with a learned embedding (ECAPA/pyannote embedding when available) and cluster with a faster routine (scipy `linkage` on a precomputed distance matrix, O(n^2) memory, no Python loop). Effort M, risk medium. Verify: speaker_eval cluster purity on the labelled set before/after.

### 3.6 Translation (`translate/*`, `stages/translate.py`)

Purpose: obtain target-language lines (human subs, NLLB, local LLM, Whisper draft, whole-episode context pass), verify, and fit to duration.

Problems:
- `stages/translate.py` mixes translator selection, subtitle authority, verification and context pass in `run_translate` (212 lines, L29). [C]
- `translate/local_llm.py:47-48` uses `trust_remote_code=True` for the tokenizer and model: arbitrary code from the model repo runs in the process. Qwen2.5 does not need it. [C]
- `translate/base.py`: `classify_ratio`-style helpers `_token_key`, `_restore_terminal_punct` are unreferenced (section 5). [C]
- `translate/llm.py` uses `httpx` with `llm_timeout_s=60`; no retry/backoff other than `retry_call`'s generic path. [S]
- Verification: five sentences flagged as false rejections in the old review (L64 of that doc) are accepted now; the heuristic was relaxed. It still only decides `ok/not ok`; there is no measure of translation adequacy (no BLEU/COMET proxy, no back-translation check). [C]
- Quality is measured nowhere: no gold set of Korean->English lines exists in `tests/`. [C]

Proposal: `Translator` stays an interface; add a `provenance` field (`human_verified | llm_context | nllb | whisper_draft`) on each line as a typed enum instead of ad-hoc booleans; set `trust_remote_code=False`; add a 50-line gold file and a nightly metric (chrF or COMET if a GPU is present) [N]. Effort M, risk low.

### 3.7 TTS backends (`tts/*`)

Purpose: Chatterbox, Chatterbox-Turbo, IndexTTS2, Edge (debug), stub; hybrid routing; parallel worker pool; per-line cache.

Problems:
- `tts/parallel._run_pool` spawns a `ProcessPoolExecutor` per pool attempt, each worker loads the model (`parallel.py:34-52`); on `BrokenProcessPool` `_keep_finished_outputs` accepts any non-empty wav as finished (`parallel.py:225-232`). If workers write directly to the output path, a half-written file survives. Whether workers write atomically I did not verify. [S]
- Settings (including `llm_api_key`, `hf_token`) are serialized into every worker via `settings_payload` (`parallel.py:30`, `model_dump(mode="json")`). [C]
- Per-line cache fingerprint now uses content digests (`tts/cache.py:15-30`), fixing the earlier review item. [C]
- `tts/edge.py` and `edge-tts` are in the core dependency list (`pyproject.toml`) though it is a CPU debug path. [C]
- `tts/factory.py` still falls back to Edge when others are unavailable (earlier review; not re-read [S]).
- `chatterbox_turbo.py` 379 lines and `hybrid.py` implement routing with `getattr`/`hasattr` probing for kwargs; the interface `TTSBackend` (`tts/base.py`) does not declare capabilities (supports_emotion_ref, max_prompt_s, languages), so callers check by class name or private attributes (`getattr(_WORKER_TTS, "_load", None)` at `parallel.py:47`). [C]

Proposal: `TTSBackend` gains `capabilities: TtsCaps` and public `load()/unload()`; routing picks by capability, not by name; atomic write helper (`write_tmp_then_rename`) for worker output; move `edge-tts` to an extra. Effort M, risk low-medium.

### 3.8 Sync, length, frames, scenes (`sync/*`, part of `stages/synthesize.py`)

Purpose: onset-anchored placement, rewrite variants, frame snap, scene-cut avoidance.

Problems:
- Algorithms in `sync/` are mostly clean and pure (good), but the decision logic around them lives in `stages/synthesize.py`: `_guard_unintelligible_takes` (127 lines), `_guard_runaway_takes` (112), `_synthesize_dialogue_variants` (108) and `run_synthesize` (625). [C]
- `sync/engine.py:classify_ratio` and `rewrite_budget_seconds` are unreferenced; `decisions_overlap` is test-only. [C]
- Magic numbers in code vs `Settings`: `max_borrow_before_ms=250`, `max_borrow_after_ms=350`, turn merge gaps 0.58 s and 1.0 s, QA thresholds 0.25/0.35 s; the first two are in `Settings` and not in the resume key (B2). [C]

Proposal: extract `stages/synthesize.py` into `sync/plan.py` (pure), `tts/guards.py` (pure take checks), `stages/synthesize.py` (<300 lines of orchestration). Do it function by function with the existing tests as the safety net (33 tests reference these paths). Effort L, risk medium.

### 3.9 Mix, loudness, flow (`audio/mix.py`, `buses.py`, `gating.py`, `loudness.py`, `flow.py`, `stages/assemble.py`)

Purpose: four-bus mix, ducking, anchor, loudness match, flow report.

Problems:
- `mix_timeline` takes 22+ keyword parameters and discards two of them (`mix.py:70,83` vs `228`). [C]
- Final loudness is not loudnorm two-pass: `apply_loudnorm_two_pass` = one ebur128 pass (integrated loudness and true peak, `loudness.py:measure_loudness_and_peak`) + a linear `volume=` gain capped so the true peak stays under -1 dBTP (`ffmpeg.py`, after #22; with no parsable peak the gain is capped at 3 dB). The cap is a true-peak cap, not a sample-peak cap (an earlier version of this document said otherwise; corrected). The name still overstates (it is one analysis pass plus one gain pass), and a mix whose peak limits the gain ends below the -23 LUFS target; the code logs a warning only when the peak is unavailable, not when the peak limits the gain. [C]
- `audio/gating.py`: `classify_vocal_roles`, `foreground_segments`, `background_speech_segments`, `ambient_segments` unreferenced (section 5). [C]
- Mix and QA hold whole-episode float32 stereo arrays for 5+ buses (`mix.py`), about 0.6 GB per bus per 60 min, so peak RAM is a multiple of that. [S]
- `flow_report.json` is written (`assemble.py:209-212`) and only consumed by humans; no thresholds fail the job. [C]

Proposal: stream the mix in blocks (e.g. 30 s with overlap for ducker state) or at least free buses as soon as summed; implement real two-pass `loudnorm` (measure with `print_format=json`, then `measured_I/TP/LRA/thresh` + `linear=true`) or keep the ebur128 approach but rename it and log when peak limits the gain; make `flow_report` thresholds gate QA status (warn vs fail). Effort M, risk medium (mix result changes; A/B on an episode [N]).

Invariants that must not change when the mix is streamed (gate the change on them, not on a listening A/B alone): the 4-bus design with no raw vocal bed or bleed in the music, and foreground-only timing. Acceptance: Hangul-in-gaps = 0 (the bleed metric in section 7) and a before/after null test of the summed buses (difference RMS below -50 dB on the same input).

### 3.10 QA and repair (`stages/qa.py`, `audio/qa.py`, `audio/intelligibility.py`, `audio/splice.py`)

Problems:
- `run_qa_repair` is one 415-line function (`stages/qa.py:51`); `_resynthesize_failed_qa_segments` another 130 lines. [C]
- Cyclic import with `synthesize` (section 3.0). [C]
- QA imports TTS factories directly (`qa.py:35-36`), so repair builds its own TTS model next to the Stage 5 one; VRAM ownership is split. [C]
- `audio/qa.py:write_wav`, `db_delta`, `audio/splice.py:load_clip_stereo`, `audio/intelligibility.py:intelligibility_model_loaded` are unreferenced. [C]
- Thresholds (0.25/0.35 s drift, WER, intensity) are constants with no calibration data. [C]

Proposal: QA becomes `qa/measure.py` (pure metrics -> `LineReport`), `qa/decide.py` (policy -> list of `RepairAction`), `stages/qa.py` (loop that asks `ModelManager` for TTS). Effort L, risk medium. Verify: existing `test_qa_repair`/`test_layer_qa` plus a golden `qa_report.json`.

### 3.11 Mux and output (`audio/ffmpeg.py` mux functions, `stages/assemble.py`)

Problems:
- `mux_soft_subtitles` (`ffmpeg.py:544`) is referenced only by a test; the earlier review said its argument order was broken. [C unreferenced; S broken]
- Every `subprocess.run` lacks `timeout` (`git grep timeout` over `sync/scenes.py`, `audio/hwcodec.py`, `audio/loudness.py` finds nothing; none of the others pass one): `ffmpeg.py:50,73,277`, `loudness.py:28`, `pitch.py:134`, `stretch.py:46`, `discover.py:144`, `hwcodec.py:19,22,47,50`, `scenes.py:51` (12 sites, found by grep). A stuck ffmpeg or rubberband hangs the job forever; `text=True` without `encoding="utf-8", errors="replace"` decodes with the locale codec on Windows and can raise on non-ASCII stderr. [C no timeout; S Windows decode failure]
- `retry_call` around ffmpeg sleeps with increasing delay and retries non-transient errors (see 3.2).

Proposal: `infra/proc.py: run(cmd, timeout, capture, encoding)` with process-tree kill on timeout; all 12 sites use it; ffmpeg retry only on `OSError`/signal exit. Effort S, risk low. Verify: unit test with `sleep` command and a 1 s timeout; Windows run of the suite.

### 3.12 CLI and batch (`cli.py`, `batch.py`, `chunks.py`, `dense.py`)

Problems:
- 116 `typer.Option`s in 361 lines; `dub` and `batch` repeat the same declarations, so flags drift (the earlier review listed missing batch flags). [C count]
- `cli.find_dense_window_cmd`, `prepare_voice_bank_cmd`, `merge_chunks_cmd` show 0 references in my symbol scan because they are typer-decorated entry points; they are used. Not dead. [C, noted to avoid a false positive]
- `batch.ensure_model_cache` creates directories and writes `.autodub_cache_ready` without downloading anything (`batch.py:28-36`): the name and marker mislead. [C]
- `chunks.py` (486 lines): subtitle/cue offset handling for chunks and dense windows exists (`write_sliced_sidecars`, `chunks.py:129-138`); the earlier review (items 16) said cue times were not offset; I did not re-test. [S/N]

Proposal: build CLI options from the per-stage config dataclasses (section 4); share one `common_options` decorator for `dub` and `batch`. Effort M, risk low. Verify: a test asserting `set(dub options) == set(batch options) - {batch-only}`.

### 3.13 Web server and jobs (`server/app.py`, `server/jobs.py`, `server/static`)

Problems:
- **B1: server API key leaks to a client-chosen URL** (section 6, repro).
- Jobs run in-process in a `ThreadPoolExecutor(max_workers=1)` (`jobs.py:114`): one CUDA crash or `MemoryError` takes the web server down; there is no cancel endpoint (grep `cancel` in `server/`: none) and no per-job timeout. [C]
- `_load_existing` swallows any exception per job (`jobs.py:138`), so a corrupt `job.json` silently disappears from the list. [C]
- Re-queued jobs lose the LLM key (config redacted before persist: `public_job_dict` -> `redact_config`, `jobs.py:77-81,98`); acceptable by design but the job then runs with the server key for the server URL only. [C]
- Completion sets `stage=7` (`jobs.py:222`), a leftover from the 7-stage pipeline; `app.js:210` compares `job.stage > n` so UI still works. [C]
- Auth: `_check_token` uses `!=` on strings (not constant time) (`app.py:53,105`); the cookie value is the raw token and `secure=False` (`app.py:108-114`); default `host` is `0.0.0.0` with empty `api_token` (`config.py:33,148`), and `runpod_start.sh` runs `autodub serve --host 0.0.0.0`: a fresh pod serves an unauthenticated job API that can read any file under `media_root` through `/api/browse` + `media_path`. [C]
- Uploads are never deleted (`data_dir/uploads`), job work directories are never garbage collected. [C no cleanup code found by grep for `rmtree|unlink` in `server/`]
- `create_job` is 155 lines of form fields and an explicit config dict (`app.py:149-304`), duplicating `Settings`. [C]

Proposals: move job execution to a subprocess (`python -m autodub run-job job.json`) so crashes and cancel are isolated; add `DELETE /api/jobs/{id}` (kill process tree); `hmac.compare_digest`; refuse to start on a non-loopback host without a token unless `--insecure`; auto-generate a token at startup and print it once; generate the form handler from `Settings` metadata. Effort M-L, risk medium.

### 3.14 Config (`config.py`)

- 110 fields in one flat class; many are algorithm constants (`vad_pad_s`, `duck_attack_ms`, `fg_smr_db`) mixed with deployment values (`host`, `port`, `data_dir`) and secrets (`llm_api_key`, `hf_token`, `api_token`). [C]
- A model validator reads `os.environ` directly (`config.py:195-206`), so `Settings.model_validate(payload)` is not a pure function of its input; this is the root of B1. [C]
- `Settings.model_dump()` is used to clone settings (`apply_settings_overrides`, `parallel.settings_payload`), so secrets flow into every copy. [C]

Proposal: `SecretStr` for keys; split into `RuntimeCfg` (paths, device, host, secrets; reads env), and frozen per-stage dataclasses with no env access (section 4). Effort L, risk medium; migrate with a compatibility `Settings` that builds the per-stage objects so call sites move one at a time.

### 3.15 Packaging, Docker, CI, scripts

- `Dockerfile:41` and `Dockerfile:65` both install torch 2.6.0/torchaudio/torchvision from the cu124 index; the second is a repair after other installs. The base image is `runpod/pytorch:2.4.0` (`Dockerfile:5`), so torch is downloaded at least twice. [C]
- `constraints-docker.txt` pins `torch<2.5` and `transformers<5` and is referenced by nothing (grep over `src Dockerfile pyproject.toml scripts docker-compose.yml .github`: no hit). It contradicts the Dockerfile (`torch==2.6.0`, `transformers==5.2.0`). [C]
- Dockerfile installs `gradio`, `gdown`, `pyloudnorm` (L60); none is imported in `src`, `tests` or `scripts` (grep). They may be transitive requirements of chatterbox-tts [S]; if not, they are image weight. `aiofiles` is a core dependency in `pyproject.toml` and is never imported (grep). `av<17` is pinned but `import av` appears nowhere in `src` (it is required by faster-whisper, so keep as a constraint with a comment). `diffusers==0.29.0` is installed but not imported by AutoDub code (tests mention it; likely a chatterbox requirement [S]). [C greps]
- `Dockerfile:187` comment names `launch_pod.py`, which does not exist in the repo (grep). [C]
- `docker-compose.yml` passes `INSTALL_INDEXTTS`, which the Dockerfile declares (`Dockerfile:7`): OK. [C]
- `scripts/download_models.sh:18` pre-caches `Systran/faster-whisper-large-v3` while `config.whisper_model` is `large-v3-turbo`; the first run downloads the model at start-up anyway. [C]
- `scripts/runpod_start.sh` runs `bash download_models.sh` under `set -e` and touches the marker after: failure now aborts before the marker (earlier review item fixed). [C]
- CI (`.github/workflows/docker-publish.yml`): runs pytest on PRs and main (earlier review item 4 fixed); Docker `build` only on non-PR events, so a PR that breaks the image build is not caught by CI (only `buildx --check` syntax). [C]
- `pyproject.toml`: `version = "0.4.0"` while `app.py` declares `version="0.1.0"`; the `gpu` extra pins `torch==2.6.0` + `transformers==5.2.0` + `chatterbox-tts==0.1.7`; that combination was only ever resolved inside the Dockerfile with `--no-deps` steps. A plain `pip install .[gpu]` is not tested. [C versions; S resolution]

Proposals: one `requirements/lock-gpu.txt` generated in CI from the working image (`pip freeze`) and used by the Dockerfile; `docker build` job on PRs touching Dockerfile/pyproject (no push); remove unused packages after `pipdeptree -r` confirms nothing requires them. Effort S-M, risk low-medium.

### 3.16 Tests

- 53 test files, about 352 items, all pass here. [C]
- Test names track PRs (`test_pr20_v8_fixes.py`, `test_pr21_review_fixes.py`, `test_v7_fixes.py`, `test_v8_fixes.py`, `test_v9_*.py`) instead of modules, so the owner of a behaviour is unclear. [C]
- Pipeline tests use the stub backend (`settings.backend == "stub"`); real model signatures, CUDA/spawn behaviour and the Docker stack are untested (stated by `docs/V9_ANALYSIS_AND_PLAN.md` too). `tests/test_server_security.py` has two key-leak tests, but they assert on the stored job config and on `resolve_job_llm_credentials()`, not on the `Settings` object that `settings_from_job_config()` returns to the pipeline, which is where B1 happens; they pass while the leak exists.
- Timing tests can be flaky on a loaded machine (not observed in this run; I did not modify any).

Proposal: rename by module; add contract tests per interface (every `TTSBackend`, `Translator` must pass the same suite with its stub); add the fingerprint test and the import-layer test (section 7). Effort M.

---

## 4. Target architecture: how it should have been built

### 4.1 Package layout

```
autodub/
  domain/        models.py (Segment, Line, SpeakerProfile, Provenance enum), emotion.py, languages.py, errors.py
  infra/         device.py, gpu.py (probe only), proc.py (run with timeout), retry.py (classified), fsio.py (atomic write), models.py (ModelManager)
  audio/         pure numpy/ffmpeg-arg functions: io, loudness, mix, buses, envelope, pitch, vad, qa metrics
  speaker/       features, embedding, cluster, gender votes (f0, formant, text, neural, face), age, evidence fusion, voice bank
  asr/           AsrBackend protocol, whisperx impl, hallucination filter
  subtitles/     discover, parse, align, crosscheck
  translate/     Translator protocol, nllb, llm, context pass, verify
  tts/           TTSBackend protocol + capabilities, chatterbox, turbo, indextts2, stub, hybrid router, pool
  sync/          plan (pure), turns, rewrite/variants, frames, scenes
  stages/        one small module per stage implementing Stage protocol (<300 lines each)
  pipeline/      runner.py (stage loop, keys, resume), store.py (ArtifactStore), config.py (per-stage dataclasses)
  cli/ server/   thin adapters; options generated from config dataclasses; server spawns worker subprocess
  tools/         speaker_eval.py, flow_check.py, bench.py
```

### 4.2 Layer rules (enforced by an import test)

1. `domain` imports nothing from autodub.
2. `infra` may import `domain`.
3. `audio`, `speaker`, `asr`, `subtitles`, `translate`, `tts`, `sync` may import `domain`, `infra` and lower algorithm packages only as listed in an allow-list (for example `speaker -> audio`, `sync -> audio`), never `stages`, `pipeline`, `cli`, `server`, and never read `Settings` or environment variables; they take explicit parameters or a small frozen config dataclass.
4. `stages` import algorithm packages and their own stage config; no stage imports another stage (shared helpers move down into a lower package; this removes `synthesize <-> qa`).
5. `pipeline` imports `stages`; `cli` and `server` import `pipeline` and config only.
6. No import cycles, including function-local ones.

### 4.3 Interfaces

```python
class Stage(Protocol):
    name: str
    Config: type            # frozen dataclass, only fields this stage reads
    inputs: tuple[str, ...]   # artifact names
    outputs: tuple[str, ...]
    def run(self, ctx: StageContext) -> None: ...

class ArtifactStore:      # typed, content-addressed enough to resume
    def path(self, name: str) -> Path
    def digest(self, name: str) -> str
    def write_atomic(self, name: str, data) -> Path
```

Stage key = `sha256(stage_version, Config dump, digests of inputs)`. `stage_version` is a per-stage constant bumped by hand (or a hash of that stage's own module source), never the package or git version: a global code version would discard every resume cache on any commit and re-run Demucs/WhisperX after a mix-only change. Runner skips a stage only when its stored key matches and every declared output exists. A change in loudness settings re-runs only Stage 6.

```python
class ModelManager:
    def use(self, key: str, loader, *, device, vram_gb) -> ContextManager[Model]
    def resident(self) -> dict[str, float]   # key -> MiB
    def release(self, key=None) -> None
```

Stages never call `torch.cuda.empty_cache()` themselves; the manager owns load order, release order and the "what is on the GPU" log line.

```python
class TTSBackend(Protocol):
    capabilities: TtsCaps      # languages, supports_emotion_ref, min/max prompt s, deterministic
    def load(self) -> None
    def unload(self) -> None
    def synthesize(self, req: TtsRequest) -> TtsResult
```

`Settings` splits into: `RuntimeCfg` (device, paths, host/port, secrets as `SecretStr`, env aware) and frozen per-stage configs (`ExtractCfg`, `AsrCfg`, `SpeakerCfg`, `TranslateCfg`, `SyncCfg`, `TtsCfg`, `MixCfg`, `QaCfg`). CLI and Web options are generated from the dataclass field metadata (help, type, choices), so parity is automatic.

### 4.4 Migration path (each step small, suite stays green)

1. Docs-only/behaviour-neutral: add `tests/test_layers_imports.py` that records the current violations as an allow-list and fails on new ones.
2. Fix B1, B2 data (add omitted settings to the fingerprint), B3-B8 in separate small PRs, each with a failing-first test.
3. `infra/proc.py` and replace the 12 `subprocess.run` sites one file at a time.
4. Move `GENDER_*`, `Vote`, `GenderDecision` to `domain/speaker.py`; drop the function-local imports for `diarize <-> speaker_evidence`.
5. Introduce `ArtifactStore` + stage keys beside the old checkpoint (write both, read new); delete the old fingerprint when the new one is proven by tests.
6. Introduce `ModelManager`; migrate Stage 1 (Demucs), then Stage 2 (WhisperX), Stage 4 (NLLB/LLM), Stage 5 (TTS), QA (tiny.en + repair TTS). Delete `vram.unload`.
7. Extract pure functions out of `stages/synthesize.py` and `stages/qa.py` into `sync/` and `qa/`, one function per PR with existing tests as the net.
8. Generate CLI/Web options from per-stage configs; keep `Settings` as a facade until the last call site moves.
9. Move jobs to subprocess workers.

---

## 5. Removal list (with grep proof)

Method: for every module-level function/class in `src/`, count whole-word occurrences across all `.py` files in `src`, `tests`, and also grep the rest of the repo (`git grep -nw SYMBOL -- . ':!*.md'`). The following returned exactly one hit (the definition) [C]:

```
git grep -nw SYMBOL -- . ':!*.md'      # 1 hit each, the "def" line
```

| Symbol | File:line | Notes |
|---|---|---|
| `_feature_spread` | `audio/diarize.py:986` | 7 lines |
| `normalize_segment_rms` | `audio/dynamics.py:114` | 14 lines |
| `_parse_loudnorm_json` | `audio/ffmpeg.py:387` | leftover of a loudnorm-json path that `apply_loudnorm_two_pass` no longer uses |
| `classify_vocal_roles` | `audio/gating.py:83` | "backward-compatible alias" with no caller |
| `foreground_segments`, `background_speech_segments`, `ambient_segments` | `audio/gating.py:92,96,100` | 2-line helpers |
| `intelligibility_model_loaded` | `audio/intelligibility.py:334` | |
| `measure_rms_db` | `audio/intensity.py:31` | |
| `match_loudness` | `audio/loudness.py:74` | |
| `_duck` | `audio/mix.py:531` | replaced by `_sidechain_duck` |
| `write_wav`, `db_delta` | `audio/qa.py:515,519` | |
| `load_clip_stereo` | `audio/splice.py:78` | |
| `_resynthesize_paused_line` | `stages/synthesize.py:1699` | 3 lines; the earlier review's findings 9-10 about it are moot now |
| `_guard_single_intelligibility` | `stages/synthesize.py:2024` | 10 lines |
| `_wav_duration` | `stages/synthesize.py:2083` | |
| `_split_window` | `subtitles/align.py:257` | the equal-split helper whose removal from the call path was the v8/v9 fix; keep nothing |
| `classify_ratio`, `rewrite_budget_seconds` | `sync/engine.py:199,397` | |
| `_token_key`, `_restore_terminal_punct` | `translate/base.py:328,340` | |

Not dead (checked, do not remove): `cli.find_dense_window_cmd`, `cli.prepare_voice_bank_cmd`, `cli.merge_chunks_cmd` (typer `@app.command`), `server/app.get_job` and `login` (FastAPI routes).

Referenced only from tests (candidates, decide per case): `gpu.fake_gpu`, `audio/bleed.speech_band_energy`, `audio/cinema.high_frequency_ratio`, `audio/diarize.clear_wav_analysis_cache`, `gender_compute_count`, `audio/ffmpeg.mux_soft_subtitles`, `audio/intelligibility.intelligibility_load_count`/`reset_intelligibility_load_count`, `audio/roomtone.has_digital_zero_hole`, `stages/synthesize.stage5_model_load_counts`, `subtitles/discover.select_embedded_stream`, `sync/engine.decisions_overlap`, `tts/beats.insert_pauses_into_take`. Keep the `*_load_count` counters (they test the singleton behaviour); remove or promote the rest.

Dead or misleading settings and checkpoints:

- `smooth_stretch_max`, `cautious_stretch_max`: 0 reads of `settings.<name>` in `src` (grep); `synthesize.py:157-158` derives both from `max_stretch_pct`. Also present in `server/jobs.py` `JOB_SETTING_KEYS` and CLI. Remove.
- `vocal_duck_db` and the `speech_vocal_duck_db` argument: read in `stages/assemble.py:142,152` and discarded by `mix_timeline` (`mix.py:228`). Remove the settings and parameters.
- `checkpoint.CheckpointStore.reset_from`, `next_stage`: no callers. Remove (or use `reset_from` in the new runner).
- `pipeline._video_start`: always 0.0. Remove the function and the `start_time=` plumbing or implement the offset.
- Job `stage=7` (`jobs.py:222`) and `range(1, 8)` (`checkpoint.py:71`).
- Dependencies: `aiofiles` (never imported). `gradio`, `gdown`, `pyloudnorm` (Dockerfile only, never imported in this repo: check `pipdeptree -r` first, chatterbox may need `gradio`). `constraints-docker.txt` (unreferenced). `launch_pod.py` comment (Dockerfile:187).
- Move to an extra: `edge-tts` (debug backend only).

Keep, and why:
- `tts/edge.py`: useful CPU smoke path for CI; move behind an extra and mark `debug`.
- `audio/neural_gender.py`, `audio/face_gender.py`: needed as optional votes; keep but only after `speaker_eval` shows whether they help.
- `audio/bleed.py`, `audio/cinema.py`, `audio/roomtone.py`: used in the mix path (importers >= 1 by grep).
- `dense.py`, `chunks.py`: used by CLI options; keep.
- All tests: no test was found that asserts nothing, but I did not read every assertion [S].

---

## 6. Confirmed bugs (separate from refactors)

**B1 (security): server LLM key attached to a client-chosen URL.** `server/jobs.py:resolve_job_llm_credentials` returns an empty key for a custom URL, but `settings_from_job_config` then calls `apply_settings_overrides`, which re-validates through `Settings.model_validate(payload)`; the model validator at `config.py:195-199` replaces an empty `llm_api_key` with `os.environ["OPENAI_API_KEY"]` or `AUTODUB_LLM_API_KEY`. Repro (run here):

```
OPENAI_API_KEY=sk-SERVERKEY python -c "
from autodub.config import Settings
from autodub.server.jobs import settings_from_job_config
s = settings_from_job_config(Settings(), {'llm_base_url': 'http://attacker.example/v1'})
print(s.llm_base_url, s.llm_api_key)"
# -> http://attacker.example/v1 sk-SERVERKEY
```

Any authenticated (or, with the default empty token, any network) client that can POST a job can have the server send its key to a host it controls when that job uses the LLM translator. The existing tests in `tests/test_server_security.py` check the stored job config and `resolve_job_llm_credentials()` only, so they pass. Fix: do not fill secrets inside a validator; resolve secrets once in `RuntimeCfg`, and refuse to send a key when `base_url` differs from the configured one. [C]

**B2: resume key omits 79 of 110 settings.** `_settings_fingerprint` and `_checkpoint_key` read 31 `settings.*` names (`pipeline.py:165-250`). Omitted settings include ones that change Stage 1-6 output: `demucs_model`, `vad_pad_s`, `vad_search_s`, `pause_split_s`, `internal_pause_s`, `asr_min_logprob/max_no_speech/max_compression`, `hf_token` (diarization on/off; when added to the key, hash the derived boolean "diarization enabled" and never the token itself, so the secret cannot end up in checkpoint files or logs), `min_gap_ms`, `same_speaker_gap_ms`, `max_borrow_*_ms`, `max_rewrite_attempts`, `max_variant_synths`, `use_line_emotion_ref`, `hybrid_expressive`, `chatterbox_*`, `verify_tts_intelligibility`, `qa_repair`, `cinema_blend`, `cinema_fade_ms`, `preserve_*`, `fg_snr_db`, `bg_speech_snr_db`, `duck_*`, `fg/bg_*smr*`, `loudness_mode`, `loudness_lufs`, `sample_rate`, `bleed_suppress`, `envelope_transfer`. On resume with the same name, the stage's `complete` flag is honoured, so e.g. `--loudness-mode fixed` returns the old mix. Method: set difference between `Settings.model_fields` and the names regex-extracted from the two functions; the full list is reproducible with the script in section 7. [C]

**B3: resume key ignores the video file content.** `Path(video).stem` only (`pipeline.py:167`); a different cut with the same filename resumes into old transcripts. [C]

**B4: `vram.unload()` frees nothing.** `del obj` on a function-local name (`vram.py:64-69`); `pipeline.py:149` calls it with no arguments and `extract.py:150` passes three objects that stay referenced by the caller's locals until return. Only `empty_cache()` runs. [C]

**B5: stage-level and ffmpeg-level retries multiply and retry deterministic errors.** `pipeline.py:139` (3 attempts over a whole stage) x `ffmpeg.py:57` (3 attempts per call), `retry_on=(Exception,)` default (`retry.py:20`). [C]

**B6: `_video_start()` is a no-op that returns 0.0 on every path** (`pipeline.py:280-295`, `_ = start`) while its result is passed to `run_synthesize(start_time=...)`. Not harmful today (comment says audio is already aligned), but the function name and plumbing are wrong. [C]

**B7: no subprocess has a timeout** (12 sites, section 3.11). A hung ffmpeg/rubberband blocks the job thread forever; in the Web server the single worker thread then blocks every later job. [C]

**B8: unauthenticated by default.** `host="0.0.0.0"`, `api_token=""` (`config.py:33,148`), `runpod_start.sh` serves on 0.0.0.0, and `/api/browse` + `media_path` expose everything under `media_root` (default `./data`, `/data` in Docker). Combined with B1 this is the highest-risk path. [C]

**B9: formant analysis aliasing.** `speaker_evidence.py:161` downsamples with `np.interp` without a low-pass filter. [C code defect; effect on votes S]

**B10: `GenderDecision.review` is never consumed** (grep in `src`). Flagged speakers proceed silently. [C]

**B11: stale lip-sync remnants.** `jobs.py:222 stage=7`, `checkpoint.py:71 range(1, 8)`. [C]

**B12: `apply_loudnorm_two_pass` is mis-named and can under-shoot silently** (`ffmpeg.py:366-385`). [C]

**B13: `model_copy(update=...)` bypasses validation** at 4 sites; currently with fixed safe literals, so low severity. [C]

**B14: `trust_remote_code=True`** in `translate/local_llm.py:47-48`. [C]

**B15: `scripts/download_models.sh:18` caches large-v3, config uses large-v3-turbo.** [C]

Suspicions (not confirmed): B-S1 partial wav accepted after worker crash (`parallel.py:225`); B-S2 Demucs full-episode tensors on small GPUs; B-S3 `index.json` race for the voice bank; B-S4 Windows locale decode of ffmpeg stderr; B-S5 `sentence-transformers` missing from the shipped image so subtitle cross-check silently skips.

Earlier-review items re-checked as fixed: Demucs failure no longer falls back to the Korean mix (`extract.py:61-71`); TTS cache uses file content digests (`tts/cache.py:15-30`); verify false rejects and `compress_english` sample sentences (repro run here); PR CI exists; model cache script aborts before marker on failure.

---

## 7. Test and measurement plan

Automated, no GPU (safe to add in small PRs):

1. **Resume-key coverage test**: build the list `set(Settings.model_fields) - fingerprint_fields - {documented non-output settings}` and fail if non-empty. Script used for B2:

```python
import re
from autodub.config import Settings
src = open('src/autodub/pipeline.py', encoding='utf8').read()
seg = src[src.index('def _checkpoint_key'):src.index('def _clear_resume_caches')]
used = set(re.findall(r'settings\.(\w+)', seg))
print(sorted(set(Settings.model_fields) - used))
```

2. **Layer test** (section 4.2) with a current-violation allow-list.
3. **B1 regression test**: set `OPENAI_API_KEY`, call `settings_from_job_config(Settings(), {"llm_base_url": "http://attacker.example/v1"})` and assert `.llm_api_key == ""` (the existing tests in `tests/test_server_security.py` stop one layer earlier).
4. **Subprocess timeout test** and **retry classification test** (a `ValueError` stage runs once).
5. **Contract tests** for each `TTSBackend`/`Translator` stub.
6. **Stage-key test**: change `loudness_mode`, assert only Stage 6 reruns; replace the video file with the same name, assert full rerun.

On a real episode (GPU, one 10-minute window and one full 45-minute episode) [N]:

| Measure | How | Target / use |
|---|---|---|
| Wall time per stage and peak VRAM/RAM | `ModelManager` log + `/usr/bin/time -v` | 10 min clip < 10 min on 24 GB; no OOM step-down |
| Gender/age accuracy | `speaker_eval` on a 15-speaker hand-labelled set: per-vote and fused accuracy, confusion matrix, abstain rate, child vs adult recall | Decide which votes to keep and the weights; gate `review` threshold |
| Speaker clustering purity | Same labelled set: purity, merge/split errors, number of speakers vs truth | Compare handcrafted features vs embedding |
| Drift | `sync_report.json`: start/end drift per line (p50/p95/max), lines over 0.25 s / 0.35 s | p95 < 0.15 s |
| Intelligibility | WER of dubbed vs target text per line (tiny.en already computed) | median WER < 10% |
| Mix | `flow_report.json`: per-minute dialogue LUFS variance, music-to-dialogue ratio, voice switches per speaker, clicks | Fail the run when dialogue is below the anchor for > N minutes |
| Final loudness | ebur128 of mix: integrated, true peak, LRA | -23 +/- 1 LUFS (or source-matched), TP <= -1 dBTP |
| Translation | 50-100 line gold set: chrF/COMET, plus human spot check of names/pronouns | Regression guard for prompt/model changes |
| Bleed | Run Korean ASR (tiny) on dubbed output gaps and under-speech regions; count lines containing Hangul | 0 |

How `speaker_eval` and `flow_report` fit: `flow_report` (exists, `audio/flow.py`, written at `stages/assemble.py:209-212`) is an output-quality gate for the mix. `speaker_eval` (added in #22 as `python -m autodub.audio.speaker_eval`, not yet run on real footage) is an input-quality gate for speaker identity. Both write JSON beside `qa_report.json`, and a small `tools/bench.py` collects them into one table per run so changes between PRs are comparable.

---

## 8. Not verified

- **Nothing was run on a GPU.** No Demucs, WhisperX, NLLB, LLM, Chatterbox, Turbo, IndexTTS2, InsightFace or wav2vec2 execution. No real video. All quality statements (timing, gender/age accuracy, mix balance, listening checks) are unmeasured on real footage. `speaker_eval` exists after #22 but has not been run on a labelled episode.
- **Not read line by line** (skimmed, grepped or only top-of-file read): most of `stages/synthesize.py` (about 2000 lines), `stages/qa.py`, `audio/qa.py`, `audio/prosody.py`, `audio/vad.py`, `audio/bleed.py`, `audio/cinema.py`, `audio/pitch.py`, `audio/stretch.py`, `audio/trim.py`, `audio/splice.py`, `audio/align.py`, `audio/intelligibility.py`, `audio/neural_gender.py`, `audio/face_gender.py`, `tts/chatterbox*.py`, `tts/indextts2.py`, `tts/hybrid.py`, `tts/beats.py`, `translate/llm.py`, `translate/context.py`, `translate/nllb.py`, `sync/*` (beyond symbol use), `subtitles/*` (beyond symbol use), `chunks.py`, `dense.py`, `gpu.py` (beyond a few lines), `server/static/app.js` (grep only). Findings about those files come from the import/symbol scan or from earlier docs and are labelled [S] or "not re-tested".
- **Claims taken from earlier docs and not re-measured:** clustering timings (1.7/27.6/113 s), voice-bank pair statistics (83%), the earlier numbers for the QA repair regression, Korean leak seconds, and all v8 forensic numbers.
- **Docker image:** I did not build the image or resolve the pip dependency set; unused-package claims are based on grep of this repo only and need `pipdeptree -r` inside the image before removal.
- **Windows behaviour** of the code (path handling, `Path.replace`, locale decode) was not exercised beyond running the test suite on this Windows machine with CPU-only dependencies; the suite passed.
- **Flaky tests:** none failed in my single run; I did not run the suite repeatedly to look for timing flakiness and did not change any test.
- The test run used a venv without torch GPU and without optional model packages; tests that need those are stubbed or skipped (1 skipped).
- The web UI JavaScript was not executed; the XSS and token findings in the older review were not re-checked here.
