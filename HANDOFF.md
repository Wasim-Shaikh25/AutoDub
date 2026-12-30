# AutoDub handoff

**Written:** 2026-12-30, 22:30 IST (Asia/Calcutta), at `206967d` (`exp-v3.5.3.5`). **For:** Claude, taking over from Grok Bot. **Owner:** Wasim Shaikh.

| Item | Value |
|---|---|
| Repository | https://github.com/Wasim-Shaikh25/AutoDub (public) |
| Active branch | `main` (versions tagged `v3.0` … `v3.6-rca`). `experiments/layer-pipeline` and the `release/*` branches were deleted on 2026-12-30 after merging; WIP lives on `wip/char-stems` and `wip/emotion-fusion`, each with `HANDOFF_WIP.md`. |
| Local clone on the box | `/workspace/gitver/AutoDub` |
| Product code | `main`, `src/autodub/` (CLI + web UI). The experimental layer pipeline has **not** been ported into it. |

## State at handoff (2026-12-30)

This document was written at the start of a planned 30-hour push, while other jobs were still committing in parallel. Merges and fixes may be partially complete. Before starting, pull the branch and check `git tag`, `git log --oneline --decorate`, `experiments/layer_pipeline/v3.x/VERSIONS.md`, and the [PR list](https://github.com/Wasim-Shaikh25/AutoDub/pulls?q=is%3Apr) for the latest state. Do **not** merge PR #32: it tested worse.

### Update log

| Date (IST) | Author | Change |
|---|---|---|
| 2026-12-30 22:30 | Grok Bot | Initial handoff. |
| 2026-12-30 23:00 | Grok Bot | Push ended early: Grok Bot usage ran out. Added v3.6 dash root cause (`b3abb45`, `LP/v3.x/v3.6/NOTES.md`). Every version from v3.0 to v3.5.3.5 plus v3.6-rca merged into `main` one PR at a time, each tagged `vX.Y.Z` on main (see section 4.4 and the PR list). Remaining work handed to Claude: section 10. |
| 2026-12-31 | Claude | Item 49: added `LP/v3.x/v3.6/tts_backends.py` (TTS backend abstraction, IndexTTS-2.5 dual-prompt call shape, best-of-N ranking, energy-envelope transfer) and wired `--tts-backend {chatterbox,indextts25}` into `layer_dub_v35.py`, default unchanged. 22 passing CPU unit tests. Real IndexTTS-2.5 inference not run (CPU-only box, no GPU, package not on PyPI) -- see `LP/v3.x/v3.6/NOTES.md` section 3. Opened as its own PR against `main`, on `feature/indextts-2.5-backend-item49`. |
| 2026-12-31 | Claude | Ported items 41 (voice order) and 42 (fingerprint gate with retries) from `D/code/` into `M/` (`v353_voice_fingerprint.py` verbatim; `v353_voice_fallback.py` verbatim; `v353_voice_refs.py` trimmed of its `build_character_dub_stems` helper, which needs `v353_char_stems`/item 24). Wired into `layer_dub_v35.py` behind `--voice-source dataset_or_clone` (new default outside `--baseline v3.2`). Deliberately did **not** build real per-character source stems (item 24 is still blocked, section 7 issue 5): added `v353_voice_refs.build_line_level_res()` as a line-level adapter that reuses each character's own non-overlapping lines on the shared (not separated) vocals track as clone material, and excludes overlapping lines from everyone's reference material. Found and fixed a real conflict while wiring this in: `layer_dub_v35.py` always freed the WavLM speaker embedder for VRAM right after clustering, before any line was synthesized — this would have made the new post-TTS fingerprint-retry gate (item 42) silently unable to check anything; it is now kept loaded whenever `clone_voices` is active. Also found (not fixed, out of scope for this PR): `preflight_v353.py`'s `cpu_dry_run()` already imports `v353_char_stems`, which does not exist in `M/` — that preflight path is pre-existing broken, unrelated to this change. CPU-only, no GPU session used. Added `test_v353_voice_order.py` (pure decision-logic + adapter tests, all passing on CPU without model weights); an end-to-end CPU-scorecard run with real ChatterboxTTS and a GPU listen are still outstanding — see section 6/10. |

When updating, append rows to the tables, add a dated subsection for new results, and cite a source file for every metric.

**Path conventions used below**

| Alias | Path |
|---|---|
| `LP/` | `experiments/layer_pipeline/` in the repo |
| `M/` | `LP/v3.x/v3.5.3/` — current incremental, tagged code |
| `D/` | `LP/v3.x/v3.5.3-dev/` — monolithic development version with all v3.5.3 features |
| `B/` | `/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35/` — box only, not fully in git |

## Contents

1. Project goal
2. Standing rules
3. Architecture
4. Version history
5. Results so far
6. Full item list (1–47)
7. Known bugs and open issues
8. How to run
9. Infrastructure, accounts and communication
10. Recommended next steps

---

## 1. Project goal

Build an autonomous AI video dubbing pipeline. The current test language pair is **Korean → English**, but the pipeline must be language-agnostic, with selectable source and target languages.

1. Detect the exact start and end of every speech segment.
2. Translate concisely without losing meaning.
3. Synthesize each line and fit it into its window.
4. Keep background music, emotional pauses and gaps.
5. Produce zero overlaps between dubbed lines.
6. Prefer natural-sounding speech over exact timing.
7. Offer both a **web UI** and a **CLI**.
8. Dub a full **60-minute episode in under 30 minutes** on **one RunPod GPU**, at low cost. An earlier cost target was 12 episodes of 60 minutes for under $2 (`RUNPOD_GUIDE.md`).

Test material is mostly The K2, Season 1, Episode 1. The user wants the scorecard to reach **100%**. Latest user feedback (2026-12-30): emotions are still not good; the speech should be filled with expression.

## 2. Standing rules

| # | Area | Rule |
|---|---|---|
| 1 | Speed | Never speed up or slow down audio. Change the dialogue instead. |
| 2 | Timing | A line may end early; mark the remaining gap in red. It must **never** end late or overlap the next line or the next scene. No early starts before the source speech. Later lines must not shift. |
| 3 | Lip sync | No lip sync. The user said "i removed lip sync". Never re-add it. |
| 4 | Subtitles | Subtitles are not needed. Transcribe the source, then translate. Subtitle cues with no audio underneath get no dub. |
| 5 | Background | Crowd and background speech is dubbed at its original level. Unsubtitled background speech must also be covered. |
| 6 | Three gates | Correct source understanding → correct English → correct speech. |
| 7 | English | Crisp, clear English pronunciation. |
| 8 | Gender and age | Tight gender and age recognition. Never give a female speaker a child voice. |
| 9 | Voice lock | One locked voice per character, across all sections, threads and episodes, stored in one per-show dataset: a voice-lock registry with auto-registration, translation references, metadata and fingerprints. |
| 10 | Voice order | (1) Use the dataset fingerprint voice; else (2) if the segment is wordless, keep the original audio; else (3) clone from the character's own clean lines. **No ready-made synthetic voices.** Synthetic voices exist only behind a flag, to reproduce v3.2. |
| 11 | Non-verbal | Wordless vocalizations (laughs, screams, sighs, crying) keep the original audio. Never turn them into words. |
| 12 | Per-character stems | The user's design: extract each character's speech, analyse each character individually, dub each individually, then stack all of them like background layers. |
| 13 | Facts and rewrites | Hard facts (names, numbers, negations, etc.) stay exact. Timing rewrites must keep the meaning and carry change notes. |
| 14 | Names | One fixed pronunciation per name. |
| 15 | Comparison | Mandatory per-line comparison before stacking: timestamp, length, gender, age, intensity, expression. The scorecard should head toward 100%. |
| 16 | Chunking / speed | Split the video at silences into timestamped sections; process them multi-threaded and with multiple instances on one GPU, sharing the datasets; stack at exact timestamps; do one final cross-check. |
| 17 | Debugging | Do deep root-cause debugging and controlled one-change ablations from the best baseline. Do not layer patches on patches. |
| 18 | Reproducibility | Every new version must be able to reproduce earlier ones. v3.2 was "good" to the user's ear; the v3.2 golden test must keep passing. |
| 19 | Versioning | Maintain versioning on git. One feature per version, each tagged. |
| 20 | GPU use | Use a GPU **only when the user says so**. Strictly a single GPU. Preference: RTX 4000 Ada or RTX 3090 on Community, then Secure A40. Keep costs low, about $1–1.50 per session. Run the multiple approved tests in parallel where memory allows, without causing OOM. |
| 21 | GPU procedure | CPU preflight before every launch (compile/import, dry run, disk space, one cache copy per model, outputs on the container disk, staggered instance startup). Check the first 10 minutes before continuing with a full episode (use a dialogue-heavy section). Download outputs and **always terminate** the pod afterwards. |
| 22 | POCs | Run POCs on the GPU before adding the feature to the repo. |
| 23 | User methods | When the user gives a concrete method, apply it right away. |

Note: some older README/docs and the v3.5 code still mention synthetic anchors, subtitle layers or timing fits. On 2026-12-30 the user replaced the earlier choice of synthetic reference voices with rule 10. The current rules above win.

## 3. Architecture

### 3.1 Two code lines

- **`main`**: the product package `src/autodub/`, with `cli.py`, `pipeline.py`, `stages/`, `chunks.py` and the web server `server/app.py`. See `README.md`, `RUNPOD_GUIDE.md` and `ISSUES_AND_SOLUTIONS.md` (v1–v9 history).
- **`experiments/layer-pipeline`**: standalone experimental scripts under `LP/`. Start with `LP/README.md` and `LP/CHANGELOG.md`.
  - `M/` starts from v3.5.2 and adds features one at a time. This is the line to build on.
  - `D/code/` is the complete v3.5.3-dev implementation (`57126d3`) and the source for the remaining features. Its box mirror is `B/out/v353_offline/code/`.

### 3.2 Data flow

```text
input audio/video
  -> Demucs (htdemucs): vocals + background (music/effects)
  -> split at silences into timestamped sections (--section-target-s, default 45 s; --threads)
  -> detect speech start/end; transcribe the source (--source-lang auto)
       + discover unsubtitled background speech; filter junk background lines
  -> assign characters / per-character stems (D only): WavLM speaker fingerprints, SepFormer for overlaps
  -> voice lock from the per-show dataset -> emotion target -> translate -> meaning/fact gate
  -> TTS (Chatterbox) -> back-ASR, timing and metadata checks; rewrite text and retry if needed
  -> match loudness -> stack character dubs + original non-verbal sounds onto the background
  -> one global cross-check -> scorecard + ledger + sync report
```

### 3.3 Modules

| File | Role |
|---|---|
| `M/layer_dub_v35.py` | Main v3.5.x entry point: `run_pipeline`, CLI, orchestration. Imports `layer_dub_v34.py`. |
| `M/layer_dub_v34.py` | Shared helpers: transcription, name pronunciation map, TTS synthesis, rewriting. |
| `M/v35_emotion_and_chunking.py` | Emotion targets, calibration, syllable calibration, meaning verification (`verify_meaning_batch_v35`), silence chunking. |
| `M/v35_ledger.py` | Frozen per-line decision ledger. |
| `M/v35_baseline_compat.py` | `--baseline v3.2` compatibility and independent feature toggles. |
| `M/v352_detectors.py`, `M/v352_emotion_fusion.py` | Configurable emotion and speaker detectors. Default fusion: SenseVoice for emotion category, WavLM-Large MSP-Dim for intensity/valence, emotion2vec as tiebreaker; each detector has one job and one fused decision is made per line. |
| `M/v353_fixes.py` | v3.5.3 helpers: level matching, fact gate, background filtering, and other dev helpers. |
| `M/v353_nonverbal_gate.py` | Keeps wordless vocalizations as original audio. |
| `M/compare_metadata_v35.py` | Per-line scorecard (CSV, TXT, HTML, JSON). Older scorer: `LP/scorers/compare_layers_v4.py`. |
| `M/poc_multi_instance_v352.py` | Multi-instance runner. Design: `LP/v3.5.1/docs/MULTI_INSTANCE_DESIGN.md`. |
| `M/preflight_v353.py`, `M/runtime_v353.json` | CPU preflight and runtime settings. |
| `LP/v3.x/tools/cpu_scorecard.sh`, `run_cpu_scorecard.py` | CPU full-scorecard runner with real Chatterbox synthesis. |
| `D/code/v353_char_stems.py`, `v353_line_assign.py` | Per-character stem extraction and line-to-character assignment. Design: `D/MULTI_CHAR_STEMS_DESIGN.md`. |
| `D/code/v353_voice_fingerprint.py`, `v353_voice_refs.py`, `v353_voice_fallback.py` | Voice order, fingerprint lookup, clone references and identity retries. |
| `D/code/v353_emotion.py` | Emotion analysis on each character's own stem; prevents negative/death lines from becoming happy. |
| `B/out/emotion_research/expression_metric.py` | Continuous expression-match score (0–100). Not yet part of the tagged pipeline. |

### 3.4 Ledger and show dataset

- **Ledger** (`M/v35_ledger.py`): each step freezes its per-`line_id` decisions. A later step cannot silently overwrite a frozen field; disagreements go to a conflict log. Steps: `step_1_speech_detect`, `step_2_source_asr`, `step_3_voice_lock`, `step_4_emotion_target`, `step_5_translate_meaning`, `step_6_timing_fit`, `step_7_tts_select`, `step_8_metadata_check`, `step_9_stack`, `step_10_global_crosscheck`. Outputs: `ledger_<prefix>.json`, `conflicts_<prefix>.json`.
- **Show dataset** (`--show-dataset`): persistent per-show character voice-lock registry with auto-registration, translation references and per-line metadata. Example: `D/show_dataset_v353/character_registry.json`; audio references live on the box in `B/out/v353_offline/show_dataset_v353/`. In v3.5.3-dev, a character matches a stored voice at WavLM-SV cosine ≥ 0.82 (`D/MULTI_CHAR_STEMS_DESIGN.md`). v3.5.x earlier used reusable synthetic anchors (`B/anchors_v35_cache/`), now only for v3.2 reproduction.

### 3.5 Scorecard columns

From `B/out/v353_gpu/j1/scorecard_v353_*.txt`: `MEANING`, `BACK_ASR` (dub transcribed back to text), `GENDER`, `TRUNC`, `OVERLAP`, `TIMING_LATE`, `PM150_WASIM`, `PM150_STRICT`, `EMOTION`, `ROBOTIC` (UTMOS), `AGE`, `EARLY_ONSET`, `INTERNAL_SILENCE`, `PITCH_DISTANCE` (≤ 4 semitones). It also reports source leaks, loudness difference and preserved non-verbal lines (counted as pass). Summaries distinguish **Core** and **All-Column** passes. The current timing rule fails a line more than 150 ms late (`M/compare_metadata_v35.py`). Different scorers give different counts; compare versions only with the same scorer (`LP/v3.5/out/same_ruler/`).

### 3.6 Multi-instance runner

`poc_multi_instance_v352.py` / `--instances`: separate model processes on **one** GPU. Character IDs, locked voices and final English text are frozen into one read-only (0444) snapshot shared by all instances; sections are balanced by speech workload; one coordinator writes results. Uses NVIDIA MPS and a shared vLLM AWQ model. `M/runtime_v353.json` sets 3 instances, 20 s stagger, wait for the previous instance to be ready, 480 s ready timeout, abort on timeout, shared `HF_HOME`, outputs in `/tmp/autodub_v353`.

### 3.7 Flags (`layer_dub_v35.py`)

| Flag | Values / default | Available in |
|---|---|---|
| `--baseline` | `v3.5` (default), `v3.2` (golden reproduction) | M, D |
| `--source-lang`, `--target-lang` | `auto`, `en` | M, D |
| `--emotion-model` | `auto`, `wavlm-large-dim`, `sensevoice`, `emotion2vec`, `audeering` | M, D |
| `--speaker-model` | `auto`, `wavlm-base-plus-sv`, `wavlm-large` | M, D |
| `--emotion-fusion` | `auto`, `single` | M, D |
| `--voice-source` | `dataset_or_clone` (default), `synthetic` (v3.2 reproduction only) | D only |
| `--nonverbal-policy` | M: `keep_original` (default), `off`; D: `keep_original` (default), `mimic` | M, D |
| `--char-stems` | store-true, default false; also `--episode-vocals`, `--episode-background` | D only |
| `--tts-backend` | `chatterbox` (default, unchanged) or `indextts25` (falls back to Chatterbox here; real inference needs a GPU box with `scripts/install_indextts2.sh` run). Added 2026-12-31 in `v3.6/tts_backends.py`, wired into `v3.5.3/layer_dub_v35.py`. Also `--indextts-emo-alpha`, `--rerank-n`, `--energy-transfer`, `--energy-transfer-strength`. Existing selector: `--tts-model` (`ChatterboxTTS`, `ChatterboxTurboTTS`, `ChatterboxMultilingualTTS`) is unaffected. | M |
| Other | `--threads`, `--instances`, `--section-target-s`, `--show-dataset`, `--anchor-dir`, `--reuse-demucs-dir`, `--discover-bg-speech`/`--no-bg-speech`, `--preserve-nonverbals`/`--no-nonverbals`, `--timing-rule`, `--retry-on-late`, `--syllable-calibration`, `--max-tts-calls`, `--voice-lock`, `--emotion-controls`, `--natural-pause`, `--debias-valence`, `--snap-mode`, `--scoring-mode`, `--strict-name-probe`, `--hybrid-tts` | M, D |

New features must be disabled under `--baseline v3.2`.

## 4. Version history

Sources: `LP/CHANGELOG.md`, `LP/v3.x/CHANGELOG.md`, `LP/v3.x/VERSIONS.md`, git commit messages. Scores below are from `LP/CHANGELOG.md` unless another source is named.

### 4.1 Tagged releases up to v3.5.2

| Tag | Commit | Change | Scorecard |
|---|---|---|---|
| `exp-v3.0` | `bab39d5` | Layering baseline: 4-layer audio + subtitles, internal-pause alignment, gender/age anchors. | v3 comparator: strict 8/24, core 17/24, back-ASR 23/24, 0 leaks. |
| `exp-v3.1` | `f54610e` | Metadata comparator and v4 comparator. | strict 16/24, core 20/24, back-ASR 24/24. |
| `exp-v3.2` | `243b51a` | **User's reference version.** 3-layer meaning gate and gender voting. | core 24/24, strict 16/24, back-ASR 24/24. |
| `exp-v3.3` | `c116c3e` | Speed profiling, TTS benchmark, chunking check, first no-subtitle clip3 run. | **Rejected**: a female voice became a child voice. 2m09s about 1075 s. |
| `exp-v3.4` | `6f6be0c` | Child-voice ban; audeering age/gender model. | core 22/24; 616 s on 2m09s. |
| `exp-v3.5` | `ac43ad5` | Emotion matching, frozen ledger, silence chunking with threads, WavLM voice lock, per-show dataset, `--baseline v3.2`. | 2m09s core 24/24, emotion 16/24, strict 10/24. 751 s with 1 thread, 430 s with 4. |
| `exp-v3.5.1` | `a033226` | Timing rule with red marks, directional valence debias, late-retry fix, syllable calibration, clip3 voice consolidation, emotion detector POC, multi-instance design. | 2m09s core 23/24, all-col 16/24, emotion 19/24; clip3 core 16/18, timing 18/18. |
| `exp-v3.5.2` | `af3c990` | Removed injected internal silences, model-based gender, split mixed-speaker cues, onset anchored to source speech, detector flags, multi-character scenes. | Best complete GPU baseline: see section 5.1. |

### 4.2 v3.5.3-dev (monolithic, untagged)

| Commit | Change |
|---|---|
| `a1a1e60` | Initial per-character stems, background/non-verbal filter, level, emotion, `dataset_or_clone`. |
| `8de6167` | Character-stems design, before/after report, CPU preflight results. |
| `52feb53` | CPU preflight pass, per-line stem assignment, reference pitch check, emotion fallback. |
| `1858dca` | Shared fingerprint lookup, identity retry gate, non-verbal gate, emotion override, dash char_02 reference. |
| `46b3f35` | Aligned pipeline voice branches with analysis (12/12 CPU branch checks). |
| `f7b9b71` | CPU branch verification harness and ledgers. |
| `24b71b3` | Character-stem emotion rules in the pipeline. |
| `57126d3` | Final CPU preflight pass and before/after reports (`D/before_after_v353.md`). This is the version used for the 2026-12-30 GPU run. |

### 4.3 Incremental tagged versions (CPU, real Chatterbox)

Source: `LP/v3.x/VERSIONS.md`. From `.2` onward: seed 42, `--recorded-bg`, `--max-tts-calls 6`. Line counts differ between runs, so compare absolute counts with care.

| Tag | Commit | Change | Party | Dash |
|---|---|---|---|---|
| `exp-v3.5.2` deterministic baseline | `af3c990` | — | core 3/7, timing 5/7, emotion 4/7, level diff 3.19 dB | core 1/5, timing 4/5, emotion 2/5, level diff 5.53 dB |
| `exp-v3.5.3.1` | `483dda1` | v3.5.2 + full-column scorecard, preflight, CPU scorecard runner; `v353_fixes.py` as a library. | core 2/3, timing 3/3, emotion 2/3 (earlier unseeded settings) | core 1/4, timing 4/4, emotion 0/4 |
| `exp-v3.5.3.2` | `07b9d15` | Per-line level matching to the original, removing the −19.5 dB floor; pitch-distance telemetry. | core 3/7, timing 5/7, emotion 4/7, level diff 0.17 dB | core 1/5, timing 4/5, emotion 3/5, level diff 2.11 dB |
| `exp-v3.5.3.3` | `431ac93` | Meaning/fact gate wired into `verify_meaning_batch_v35`. | core 1/5, timing 3/5, emotion 4/5, level diff 0.23 dB | core 1/5, timing 4/5, emotion 2/5, level diff 2.05 dB |
| `exp-v3.5.3.4` | `f557ff0` | Drop duplicate, garbage and scream background candidates, with `[BG-FILTER]` logging. | core 2/4, timing 4/4, emotion 2/4, level diff 0.04 dB | core 1/4, timing 4/4, emotion 1/4, level diff 1.55 dB |
| `exp-v3.5.3.5` | `206967d` | Non-verbal gate; `--nonverbal-policy keep_original`. | core 2/4, timing 4/4, emotion 2/4, pitch fail 2 | core 1/4, timing 4/4, emotion 1/4, pitch fail 3 |

**Caution:** `.3` and `.4` were recorded as merged with zero regressions, but the recorded numbers changed: at `.3`, party lost two quiet background lines below the Silero VAD threshold and dash emotion went from 3/5 to 2/5; at `.4`, emotion fell to 2/4 on party and 1/4 on dash, and dash preserved non-verbals went from 4 to 3. Re-check these against the deterministic baseline with frozen translations.

Not merged at the time of writing: emotion fixes, per-character stems, voice order, fingerprint retry gate, overlapping-speaker split. WIP copies: `/workspace/v353_merge_backup/`, `/workspace/v353_merge_work/`, `/workspace/v353_merge_diff.txt`.

### 4.4 Pull requests (2026-12-30)

| PR | State | Title |
|---|---|---|
| #1 | merged | AutoDub v4: faster lip-sync, chunk parallelism, cinema audio, audible dialogue |
| #2 | merged | VRAM-aware parallelism, Stage 5 resume, one-shot local LLM, optional lip-sync |
| #3 | merged | Zero Korean bleed, actor prosody transfer, 1-word TTS fix |
| #4 | merged | `--audio-only` to skip video mux and lip-sync |
| #5 | merged | Fill single-GPU VRAM with calibrated TTS and lip-sync workers |
| #6 | merged | Keep male, female, and child speakers distinct without HF_TOKEN |
| #7 | merged | TTS runaway guards, mix balance, and QA auto-repair |
| #8 | merged | Chatterbox-Turbo TTS and tighter Stage 4 length budgets |
| #9 | merged | Security, Docker/CI, config validation, and docs |
| #10 | merged | Voices, sync, mix, resume, and QA blockers |
| #11 | merged | ASR/TTS intelligibility guards and VRAM-aware optional LLM flags |
| #12 | merged | Make target subtitles or LLM verify mandatory by default |
| #13 | merged | cuDNN 9 / CTranslate2 mismatch and PyTorch 2.6 WhisperX loads |
| #14 | merged | Stage 5 CPU prep stall and GPU/thread limits |
| #15 | closed, unmerged | Finish Stage 5 prep speedup for 44.1 kHz refs |
| #16 | merged | v6 dub flow, speaker lock, Stage 5 VRAM, layer-by-layer QA |
| #17 | merged | v7 cuDNN crash, Stage 5 reloads, Stage 6 QA stalls |
| #18 | merged | Dockerfile heredoc parse error and PR syntax check |
| #19 | merged | v8 frame sync, emotion routing, Stage 6 QA, speed |
| #20 | merged | v8 audio flow, DAW mix, frame sync, dialogue fitting, pitch |
| #21 | merged | v9: context translation, gender evidence, mix anchor, frame/length fit; **remove lip-sync** |
| #22 | merged | Speaker age groups and gender/age evaluation script |
| #23, #24 | closed, unmerged | Architecture review; face-age minimum. Combined into #25. |
| #25 | merged | Combine #23 and #24 |
| #26 | merged | Retry policy, chunk prepare-pass reuse, review fixes |
| #27 | merged | Refresh README and docs after #21–#26 |
| #28 | merged | Chunk mode: shared translation and loudness, keyframe cuts, join report, CPU Demucs input |
| #29 | merged | Slim the Docker image and add size guardrails (`main` at `d1770b3`) |
| #30, #31 | closed, unmerged | RunPod RAM/chunk reuse and 2m09s quality; uncovered-speech fill and multilingual routing. Closed by the user in favour of a clean consolidation from `main`. |
| **#32** | **open** | Make the v3.2 layering pipeline the default dub path (`cursor/layering-pipeline-b017`). **Do not merge: tested worse.** Test folders: `/workspace/autodub-k2/user_5min/layer_test/pr32_test*`. |

The user asked on 2026-12-30 to merge PRs one by one, each creating its own version for traceability.

## 5. Results so far

### 5.1 v3.5.2 GPU scorecard

Source: `LP/v3.5.2/reports/metadata_comparison_v352_2m09s.txt`, `..._clip3.txt`, and `LP/CHANGELOG.md`.

| Clip | All-column | Core | Emotion | Late | Overlaps | Leaks | Early onset |
|---|---|---|---|---|---|---|---|
| 2m09s | 17/25 | 22/25 | 20/25 | 0 | 0 | 0 | 0 |
| clip3 | 11/20 | 18/20 | 15/20 | 0 | 0 | 0 | 0 |

The same files' summary row shows "Timing PASS" 24/25 and 19/20, while `TIMING_LATE` and `OVERLAP` are both zero. Both clips have one truncation (`sent_0018`, `sent_0020`). ROBOTIC: 1 line on 2m09s, 2 on clip3. Exact emotion-category matches were lower than emotion passes: 9/25 and 13/20.

### 5.2 Multi-instance on one GPU

Source: multi-instance results reported to the user before this handoff (v3.5.2 period); runner `LP/v3.5.2/poc_multi_instance_v352.py`, `LP/v3.5.2/run_v352_all.py`, log `B/out/v352/v352_all_remote.log`. A separate raw summary file for these numbers was not located while writing this handoff.

| Clip | K=1 | K=2 | K=3 | K=4 |
|---|---|---|---|---|
| 2m09s | 62.6 s | 1.87x | 2.53x | 2.71x |
| ep10m (10-minute episode slice) | — | 1.71x | 1.85x | not ready within 240 s |

Outputs were equivalent across instance counts. K=3 is the practical setting until the K=4 startup problem is solved. The earlier v3.5.1 attempt ran out of memory or timed out (`B/out/v351/multi_instance_poc/multi_instance_summary.json`).

### 5.3 v3.5.3-dev GPU run (2026-12-30)

Sources: `B/out/v353_gpu/j1/scorecard_v353_party.txt`, `scorecard_v353_dash.txt`, `j1_summary_party_dash.json`, `j1_summary_2m09s_clip3.json`.

| Clip | Result |
|---|---|
| party | Core 4/4, timing 4/4, emotion 4/4, all-column **0/4**. **ROBOTIC 4/4**. 0 late, 0 overlaps, 0 leaks. 12 non-verbal sounds preserved. Exact emotion-category match only 1/4. |
| dash | Core 0/3, all-column 0/3, timing 1/3. **2 late lines**: `dash_0001_s2` +330 ms, `dash_0002_s1` +321 ms. **BACK_ASR 2**, **ROBOTIC 3/3**, EARLY_ONSET 1 (`dash_0001_s1`). |
| 2m09s | CUDA out of memory during ASR in `build_name_pronunciation_map`. |
| clip3 | Failed in Demucs separation after the 2m09s failure. |

The two long clips ran concurrently with the emotion comparison, which exhausted GPU memory. Later retries are logged in `B/out/v353_gpu/logs/`. Videos: `B/out/v353_gpu/j1/party_84_116s.dub_v353.mp4`, `dash_128_150s.dub_v353.mp4`.

### 5.4 Emotion research

**Root cause** (`B/out/emotion_research/REPORT.md`): Chatterbox takes a single `audio_prompt_path` that controls both timbre and emotion. The locked character voice is a clean, calm reference, so every line is pulled toward neutral. `exaggeration` is only a scalar and high values produce babble. The six v3.5.2 foreground lines on party and dash averaged **35.0/100** expression match; energy dynamic range fell from 15.9 dB (Korean) to 7.4 dB (dub).

CPU POCs (same report): energy-envelope transfer without changing duration raised a four-line average from 32.9 to 37.4. A hybrid prompt containing the actor's angry Korean line raised "Step aside!" from 22.6 to 51.9, but degraded English on other lines. Always filter candidates by timing, ASR and fingerprint before ranking by expression.

**GPU comparison, 10 lines.** Source: `B/out/emotion_research/gpu_poc/emotion_poc/j2_emotion_report.json`.

| Backend | Mean expression /100 | All gates | Timing | ASR | Fingerprint |
|---|---|---|---|---|---|
| IndexTTS-2.5, `emo_alpha` 0.65 | **54.19** | **4/10** | 8/10 | 6/10 | 7/10 |
| IndexTTS-2.5, `emo_alpha` 0.85 | 50.14 | 4/10 | 9/10 | 5/10 | 8/10 |
| Chatterbox v3.5.3 | 37.77 | 2/10 | 6/10 | 9/10 | 3/10 |
| Fun-CosyVoice3 | failed | — | — | — | — |

IndexTTS-2.5 separates the speaker prompt (character voice) from the emotion prompt (the actor's own Korean line). It is the best result so far but below the **65/100** target in the report, and its ASR pass rate is worse than Chatterbox's. Check its Bilibili model licence before commercial use.

### 5.5 CPU scorecard baselines

Source: `LP/v3.x/VERSIONS.md`; raw runs in `B/out/v353_offline/cpu_scorecard_runs/`. Real ChatterboxTTS on CPU; **Qwen2.5-0.5B-Instruct** replaces the 7B translation model, which does not fit in 15 GiB RAM. Voice, timing, gender, level and emotion carry over better than wording and meaning.

| Run | Scene | All-column | Core | Timing | Emotion | Pitch failures |
|---|---|---|---|---|---|---|
| v3.5.2, initial | party | 0/3 | 2/3 | 3/3 | 2/3 | 1 |
| v3.5.2, initial | dash | 0/4 | 1/4 | 4/4 | 0/4 | 4 |
| v3.5.2, seeded | party | 2/7 | 3/7 | 5/7 | 4/7 | 4 |
| v3.5.2, seeded | dash | 0/5 | 1/5 | 4/5 | 2/5 | 5 |
| v3.5.3-dev | party | 0/1 | 0/1 | 0/1 | 1/1 | 0 |
| v3.5.3-dev | dash | 0/4 | 1/4 | 3/4 | 1/4 | 3 |

v3.2 golden reproduction on party (CPU): core 2/2, timing 2/2, UTMOS 4.49 / 4.43. The dev CPU run dropped `party_0002` and produced robotic dash audio (UTMOS 1.35–2.03) when cloning from short or noisy Korean clips.

## 6. Full item list (1–47)

Status as of 2026-12-30 22:30 IST. "Dev only" means implemented in `D/code/` but not yet in the incremental tagged line `M/`.

| # | Item | Status | Notes |
|---|---|---|---|
| 1 | v3.2 mode test | done | `--baseline v3.2`; golden parity test `LP/v3.5.1/test_v32_baseline_parity.py`, also `B/test_v32_baseline_parity.py`. |
| 2 | Meaning-drop fix | done | |
| 3 | 4 threads = 1 thread | done | v3.5. |
| 4 | Voice lock across sections | done | |
| 5 | Fingerprints | done | WavLM speaker fingerprints. |
| 6 | Show dataset | done | |
| 7 | Speed research | done | `LP/v3.5/SPEED_RESEARCH.md`. |
| 8 | Timing rule + red mark | done | v3.5.1. |
| 9 | Late-line retry fix | done | v3.5.1; dash still regressed on the v3.5.3-dev GPU run. |
| 10 | Emotion checker fix | done | |
| 11 | Child voices blocked | done | v3.4 onward. |
| 12 | Fewer extra characters on clip3 | done | v3.5.1. |
| 13 | Emotion detector research | done | `LP/v3.5.1/docs/EMOTION_RESEARCH.md`. |
| 14 | Multi-instance on one GPU | done | K=4 startup on ep10m remains item 34. |
| 15 | Git tags v3.0–v3.5.2 | done | |
| 16 | Scorecard early-end pass | done | |
| 17 | Internal silences removed | done | v3.5.2. |
| 18 | No early starts | done | v3.5.2; one early onset on dash in the v3.5.3-dev GPU run. |
| 19 | "I regret taking meth the most" female | done | v3.5.2: `sent_0015` assigned to `char_04_F`; the pitch-only check still flags its 168.6 Hz dub. |
| 20 | 2m09s cut-off line fixed | done | v3.5.2, `sent_0016`. |
| 21 | Model selection flags | done | v3.5.2. |
| 22 | Model comparison | done | v3.5.2 detector benchmark. |
| 23 | Preflight rule | done | `M/preflight_v353.py`. |
| 24 | Per-character tracks | fix applied (CPU, structural), needs a GPU/CPU-scorecard listen | Claude (2026-12-31): exhaustive static audit of `v3.5.3/v353_char_stems.py` and every function it calls into (`extract_speaker_embedding`, `predict_age_gender`, `resample_audio`) found NO actual memory-aliasing or shared-model-state bug in the inspected call chains (see `v3.6/NOTES.md` section 6 for the specific dead ends ruled out, including why `resample_audio`'s `copy=False` branch is never reached by vocals_mono at its native, non-16kHz sample rate). Applied a structural fix regardless of mechanism: moved the whole per-character-stems step in `M/layer_dub_v35.py` from running BEFORE dialogue discovery / bg-speech discovery / non-verbal detection ("GLOBAL PHASE 3") to running strictly AFTER "GLOBAL PHASE 6: Batched Scene-Context Emotion + WavLM Voice Lock + Show Dataset" (i.e. after voice-lock, not merely after dialogue discovery), on a `.copy()` of `vocals_mono`, under an RNG snapshot/restore. The first draft of this fix (reviewed 2026-12-31) only moved the step past Phase 3 and claimed that alone made "building stems only adds files, never changes existing speech detection **or voice assignment**" true by construction -- that claim was false: `step_3_voice_lock` (Phase 6) ran strictly after the char-stems step either way, so nothing about the Phase-3 reordering constrained voice assignment. Moving the step past Phase 6 instead (it has no dependency on anything computed in Phases 4-6) closes that gap for real, so the additive-only guarantee now covers both speech detection and voice assignment by construction. This holds regardless of which specific mechanism (if any beyond ordinary CPU-run-to-run scorecard noise, which `HANDOFF.md` section 4.3 already documents as a real confound for this exact pipeline) produced the originally observed `bg_0001`/`party_0002` regression. `v3.6/test_char_stems_additive_v36.py` (3/3 pass, pure Python/numpy, no GPU) enforces: the stems module never mutates its input buffer; the step's position in the source is textually after Phase 6 and before Phase 7, using the already-finalized `dialogues` list instead of re-deriving overlap hints from raw JSON; and the RNG save/restore mechanism genuinely restores python/numpy/torch global RNG state. **Not done**: a real re-run of the party/dash CPU scorecard with `--char-stems 0` vs `1` to confirm `bg_0001` is no longer dropped and `party_0002`'s voice no longer switches -- this machine has no `chatterbox-tts`/`demucs`/`whisperx` installed and the party/dash clips are box-only per section 8.5, so the fix is CPU-structural-only, not re-scored end to end. `D/code/layer_dub_v35.py` has the same before-Phase-3 ordering for its (more complete) char-stems integration and was left untouched in this change (out of scope; `wip/char-stems` only ever touched `M/`), so the same reordering should be considered there too before item 24 is marked fully done. |
| 25 | Machine-like sound | fix on CPU, GPU listen still needed | All 7 GPU v3.5.3-dev lines on party and dash were ROBOTIC (root cause: `v3.x/v3.6/NOTES.md` 1.3). Two CPU fixes in PR `fix/robotic-voice-item25`: (1) capped Chatterbox `exaggeration`<=0.75 / floored `cfg_weight`>=0.30 in `emotion_to_tts_controls_v35` (M and D), and fixed a bug where the pre-stacking gate raised exaggeration even further when a take had *already* failed the UTMOS naturalness gate -- it now pulls back instead; (2) added `estimate_snr_db` to `v353_voice_refs.py` (D only) so a clone reference's noise floor is checked even when its duration already clears `REF_MIN_S` (7.1-7.4 s refs still scored 0/4 and 0/3 ROBOTIC on GPU), with a second stronger denoise pass and a `noisy_reference` registry flag when SNR stays low. No GPU run was done (no GPU access for this task); UTMOS improvement is not measured, only reasoned from the root-cause doc and unit-tested with synthetic audio (`test_v353_robotic_fix.py` in both `M/` and `D/code/`). |
| 26 | Flat emotion | open | IndexTTS-2.5 is the best so far; not integrated. |
| 27 | Loudness per own track | done on CPU, needs a listen | Merged as `exp-v3.5.3.2`. |
| 28 | Gender/pitch from own track | done on CPU, needs a listen | Dev only; depends on item 24. |
| 29 | Voices within 4 semitones | done on CPU, needs a listen | Scorecard gate merged in `exp-v3.5.3.1`; several CPU lines still fail pitch. |
| 30 | Name map + fact gate | fix wired in, real-run verified (not a byte-for-byte rescore) | Fact gate merged as `exp-v3.5.3.3`. GPU v3.5.3-dev still wrote "Ume Hye-rin" because `build_name_map_v353`'s `llm_fn` Korean-romanization fallback was coded but never wired to a caller, so a *consistently* mis-romanized name (no "Um Hye-rin" variant ever appearing to prefer) had nothing to correct it. Claude (2026-12-30) wired `llm_fn` in both `M/` and `D/`, made the curated `KNOWN_NAME_RESPELL` lookup fuzzy-matched, and loosened `check_proper_nouns_heard` to skip the phonetic back-ASR check entirely for a name already in the glossary (word_overlap still gates the line otherwise) -- see `test_name_fix_v36.py`, 7/7 pass against the exact `dash_0001_s2`/`dash_0002_s1` heard-text from the GPU run. Claude (2026-12-30) also ran it end-to-end on a RunPod L4 with real ChatterboxTTS/WhisperX/Qwen2.5-7B against freshly re-cut `dash`/`party` clips -- `name_pronunciation_map` built and applied with no crash -- but that clip's dialogue didn't contain "Ume Hye-rin" (different source episode), so the exact documented case is still only covered by the unit test, not a live rescore. See `v3.6/NOTES.md` section 4. |
| 31 | Overlapping speakers split | audio-separation fix wired on CPU, needs a listen + GPU verification | v3.5.2/v3.5.3 already split dash cues into separate timed lines AND mixed them additively (not concatenated) -- that part was already correct, see `v3.x/v3.6/NOTES.md` section 6. What was missing: each overlapping line's gender/age/emotion/speaker-embedding analysis read the raw two-speaker-mixed audio. Claude (2026-12-31) added `v3.x/v3.6/overlap_speaker_split.py` (SepFormer separation, reusing `v3.5.3-dev/code/v353_char_stems.py`'s accept/reject logic but standalone, not the full char-stems clustering that has the open VAD bug) and wired it into `v3.5.3/layer_dub_v35.py` GLOBAL PHASE 5, `--overlap-speaker-split` flag (default on except `--baseline v3.2`). Falls back cleanly to the pre-v3.6 raw-mixture behaviour when SpeechBrain isn't installed or separation is rejected as not acoustically distinct -- zero regression risk, **except** that a 3+-speaker overlap group can get a confidently-accepted but wrong 2-way split silently assigned (SepFormer-libri2mix only ever returns 2 streams); this is now explicitly detected and flagged `accepted=False, reason="3plus_speakers_unsupported"` rather than silently accepted, see `v3.x/v3.6/NOTES.md` section 6. `test_overlap_speaker_split.py` 9/9 pass (CPU; the mocked-backend test for `speechbrain` missing is now an explicit `pytest.skip`, not a silent no-op; a new test asserts the 3+-speaker guard). The full per-character-stems branch (item 24) remains separately blocked by its own VAD regression and is unaffected by this change. |
| 32 | Scorecard gender uses the model | done on CPU, needs a listen | v3.5.2 wired `w2v_gender_conf` into gender decisions. |
| 33 | Rerender 4 clips (party, dash, 2m09s, clip3) | next GPU | 2m09s and clip3 have no successful v3.5.3 GPU render. |
| 34 | K=4 startup trace | next GPU | |
| 35 | One-change ladder | next GPU | R0 and R1 crashed with an s3tokenizer dtype error; R2–R5 completed. |
| 36 | Batched TTS | next GPU | |
| 37 | Full episode vs 30 minutes | next GPU | Not yet demonstrated. |
| 38 | Port proven code into `main` | later | Clean consolidation; do not use PR #32 as is. |
| 39 | Full K2 Episode 1 run | later | |
| 40 | Non-verbal keep original | done on CPU, needs a listen | Merged as `exp-v3.5.3.5`. |
| 41 | Voice order | ported to `M/`, CPU logic-tested, needs a listen | Wired into `layer_dub_v35.py` via `--voice-source dataset_or_clone` (default outside v3.2) using a new line-level adapter (`v353_voice_refs.build_line_level_res`), not the full `D/code/v353_char_stems` per-character stems (item 24, still blocked). Per-line decision frozen as `step_3b_voice_branch` in the ledger, and now actually enforced (not just logged): a "keep original" branch flips `has_speech` and is spliced via the same `nonverbal_bursts` mechanism `--preserve-nonverbals` uses, fixing a critical gap found by review where a wordless/nonverbal line was still sent through full TTS. No CPU scorecard or GPU run yet. |
| 42 | Fingerprint gate with retries | ported to `M/`, CPU logic-tested, needs a listen | `v353_voice_fingerprint.tts_identity_gate`/`line_identity_check` ported verbatim; wired as a post-TTS gate in `layer_dub_v35.py` (`step_8b_voice_identity_gate`), bounded to 2 re-renders, each checked against the line's `hard_max_end`/150 ms-late/no-crossing window (now via `late_line_fix.identity_rerender_fits_window()` instead of a second, separately-drifting inline check) before it can replace the winning candidate. Fixed a bug found while wiring it in: the speaker embedder used to be freed for VRAM right after clustering, before this gate could ever run; now kept loaded when voice-order cloning is active. Also fixed a review-found gap where the gate wrote zero ledger trace when a character's own fingerprint couldn't be computed -- it now always logs a `step_8b_voice_identity_gate` entry, with `status: "not_measured"` when the gate can't run. No CPU scorecard or GPU run yet. |
| 43 | Negative/death text never happy | fix wired in AND real-run verified on RunPod GPU (A/B, not a byte-for-byte rescore) | `wip/emotion-fusion` was more complete than it looked: it had `v352_detectors.py`/`v352_emotion_fusion.py` patches plus a self-contained `v353_emotion.py` text-polarity/death-topic override, but `D/` only ran it inside the char-stems-gated step (item 24, still blocked), so it wasn't actually active on a normal run; `M/` had none of it. Claude (2026-12-31) copied the module/patches into `M/` and added a new unconditional override pass in both `M/` and `D/` `layer_dub_v35.py` (GLOBAL PHASE 6, independent of char-stems) so a sad/death-topic line can never resolve to "happy" regardless of what the acoustic classifiers say. `test_emotion_fix_v36.py` passes (8/8, pure Python). Claude then ran a real A/B on a RunPod A40 (real ChatterboxTTS/Demucs/SenseVoice/wavlm-dim/Qwen2.5-7B-4bit): same synthetic death-themed test line (`"My brother died in the accident. I can't believe he's gone."`) through `repo_pre` (a8ceed7, no fix) and `repo_post` (dba8e12, with fix). Finding, stated honestly: the pipeline was NOT naively outputting "happy" on this line even before the fix -- a separate, pre-existing `dims_polarity_override` mechanism (arousal/dominance/valence voting) already flipped it to `fearful`. What the new fix adds and what the live run proves: `[EMO-v353]` fired exactly twice in the post log and zero times in the pre log (`grep -c`); it explicitly detected the death/violence topic + negative text polarity and forced the category from `happy` to the semantically correct `sad` (vs. the pre-fix run's generic, topic-blind `fearful`); on the one ordinary non-death line it touched (`bg_0004`, "Clean it up!"), `topic_death_violence_accusation` correctly read `False` and it did not force a death-adjacent category -- no observed false positive. `global_overlap_count`/`global_late_count`/`ledger_conflict_count` stayed `0` in both pre and post. Raw evidence (both `layered_sync_report_v35.json` and `ledger_v35.json`, pre and post) saved to `v3.6/gpu_run_outputs/`; the output `.wav`/`.srt` audio could not be retrieved this round (no file-transfer tool available in-session; each file is ~5.6MB, too large for the exec/base64 channel used). See `v3.6/NOTES.md` section 5. |
| 44 | Junk background lines dropped and logged | done on CPU, needs a listen | Merged as `exp-v3.5.3.4`. |
| 45 | Expressive emotion research | open | Research and GPU POC done; integration remains. |
| 46 | Full CPU scorecard | done on CPU, needs a listen | Runner supports all four clips; recorded CPU baselines cover party and dash. |
| 47 | Feature-by-feature versioned merges | partly done | v3.5.3.1–.5 tagged; every version merged into `main` as its own PR and tag. Remaining features (voice order, fingerprint retries, emotion fusion, overlap split, per-character stems) are for Claude. |
| 48 | Dash late lines root cause | fix wired in, real-run verified, INCLUDING the overlapping-speaker branch live | `LP/v3.x/v3.6/NOTES.md`: overlapping lines got +450 ms `hard_max_end` instead of +150 ms (`layer_dub_v35.py:1560`); two more holes in the hybrid promotion and identity re-render. Claude wired the fix directly into `M/layer_dub_v35.py` and `D/code/layer_dub_v35.py` (section 3 of `NOTES.md`); `test_late_line_fix.py` passes (4/4, pure Python). Claude (2026-12-30) first ran it end-to-end on a RunPod L4 against freshly re-cut `dash`/`party` clips: both reported `global_overlap_count=0`, `global_late_count=0`, `ledger_conflict_count=0`, but neither clip's natural dialogue actually overlapped in time, so that run didn't exercise the `is_overlapping` branch directly. Claude (2026-12-31) then engineered a synthetic `--dialogues` JSON with a dash-prefixed two-speaker cue over real speech, forcing `is_overlapping=True` for real lines (`d0001`, `d0002_s1`) in the item-43 A/B run on a RunPod A40 -- `global_overlap_count`/`global_late_count` stayed `0` in both the pre-fix and post-fix run with these overlapping lines present, so the overlap branch is now exercised by a real GPU run, not only by the unit test. See `v3.6/NOTES.md` sections 4 and 5 for full run detail, including an unrelated RunPod host GPU-passthrough failure, a Blackwell/PyTorch architecture incompatibility, a slow-network host, and a Whisper OOM, all triaged and worked around. |
| 49 | IndexTTS-2.5 backend (v3.6) | backend abstraction + CLI flags done on CPU; real IndexTTS-2.5 inference not run, needs GPU | Plan in `LP/v3.x/v3.6/NOTES.md` section 2. Implementation in `LP/v3.x/v3.6/tts_backends.py` (`TTSBackend` interface, `ChatterboxBackend` with no behaviour change, `IndexTTS25Backend` dual-prompt call shape, `select_best_of_n` 4-gate ranking, `energy_envelope_transfer`), wired into `layer_dub_v35.py` behind `--tts-backend {chatterbox,indextts25}` (default `chatterbox`, unchanged). 22 CPU unit tests in `test_tts_backends.py`, all mocking or exercising pure logic -- no real IndexTTS-2.5 audio was generated or heard (the package isn't on PyPI and needs a GPU + multi-GB weights download; this box is CPU-only). See `LP/v3.x/v3.6/NOTES.md` section 3 for exactly what's left: a real GPU run, and wiring real `spk_cos_to_ref`/`expr_score` into the per-candidate ranking. Rebased (2026-12-31) onto `main` after item 48's late-line fix, item 30's name-pronunciation fix, item 43's emotion-fusion fix, and the 4-bit Qwen option landed via PR #49 -- `layer_dub_v35.py` merged without conflict, so this backend's call path runs on top of the already-fixed retry/timing logic, not a stale duplicate. |

## 7. Known bugs and open issues

**Unmerged work-in-progress branches:** `wip/char-stems` (per-character tracks attempt) and `wip/emotion-fusion` (`experiments/wip_backup/`: `emotion_wip.diff`, `stems_wip.diff` and backup sources from `/workspace/v353_merge_backup/`). Both regressed in CPU tests and are not in `main`. PR #32 was closed unmerged on 2026-12-30.

| # | Issue | Leads |
|---|---|---|
| 1 | **Dash late lines** | `dash_0001_s2` +330 ms and `dash_0002_s1` +321 ms on GPU; 5 TTS calls each. Also `dash_0001_s1` starts early. Only 3 dash lines were scored on GPU, versus 4 foreground lines in v3.5.2; check where "Step aside!" went. Inspect `B/out/v353_gpu/j1/ledger_v353_dash.json` and `layered_sync_report_v353_dash.json`. Fix by rewriting text, never by changing speed. |
| 2 | **ROBOTIC / UTMOS** | Party UTMOS 1.453–2.311, dash 1.449–2.696 (`B/out/v353_gpu/j1/scorecard_v353_*.txt`). v3.5.2 had far fewer robotic lines. CPU v3.2 golden scored UTMOS 4.49/4.43. Compare v3.5.2 and v3.5.3 references one change at a time; short or noisy clone references and Demucs/SepFormer artifacts are suspects. Check the threshold in `compare_metadata_v35.py`. |
| 3 | **BACK_ASR on short clone refs** | Same two late dash lines fail back-ASR. Some references are only 1.3 s (party second woman) and 1.6 s (dash second woman). Search the full episode for longer clean lines (`D/search_dash_char02.py`); IndexTTS or Seed-VC are candidates. See `B/out/v353_gpu/j1/voice_refs_v353_*.json`. |
| 4 | **GPU translation and naming regressions** | In `B/out/v353_gpu/j1/j1_summary_party_dash.json`, party `bg_0004` was dubbed as "I'm so crispy, it's like I've been grilled until I crackle.", although the CPU check kept the party laugh as original audio (IDs may differ between runs; verify). Dash uses "Ume Hye-rin" instead of "Um Hye-rin", and "Did Um Hye-rin kill herself?" became "Did Ume Hye-rin pass away?". Meaning still passed on these lines, so the meaning gate needs review. All rendered voices are labelled `clone::`; fingerprint and retry fields are null. |
| 5 | **Per-character stems VAD regression** | Building character tracks made one party background line get marked "no speech" and dropped, and switched another line to a different voice. Building tracks should only add files. WIP diffs in `/workspace/v353_merge_backup/stems_wip.diff`; probes in `/workspace/v353_merge_work/probe_vad*.py`; run `B/out/v353_offline/cpu_scorecard_runs/v353_6_stems_det/`. |
| 6 | **Emotion fusion test confounded** | The CPU 0.5B LLM rewrote lines differently between runs (e.g. "sister" → "great-niece"), so the emotion change could not be judged. Rerun with `--frozen-text-cache`. WIP: `/workspace/v353_merge_backup/emotion_wip.diff`. |
| 7 | **CosyVoice3 environment** | pyarrow requires NumPy 2; the image had NumPy 1.26. Logs: `B/out/v353_gpu/logs/cv_v3.log`, `cv_direct.log`. Use a separate virtual environment and verify imports during CPU preflight. |
| 8 | **Crashes returning success** | `B/out/v353_gpu/logs/finish_all.log` and `finish_v3.log` show segmentation faults; `finish_all.log` still recorded rc=0. Make the runner check exit codes with `pipefail` and verify output files. |
| 9 | **GPU OOM** | Concurrent full-pipeline and emotion jobs exhausted memory. Measure peak VRAM, run long clips sequentially or lower concurrency, and set memory budgets before scheduling jobs together. |
| 10 | **K=4 startup** | ep10m K=4 was not ready in 240 s. Current runtime config staggers starts and waits up to 480 s. Use K=3 meanwhile. |
| 11 | **s3tokenizer dtype crash** | Ladder R0/R1: ChatterboxTurboTTS `s3tokenizer.py` → `expected scalar type Double but found Float`. `LP/v3.5.2/reports/ladder/ladder_v352_summary.json` also shows R2–R5 report-reading errors from a missing UTF-8 encoding, although scorecards exist; set `PYTHONUTF8=1`. |
| 12 | **PR #32** | Tested worse. **Do not merge.** Port proven features into a clean branch from `main`. |
| 13 | **RunPod pod swap** | On 2026-12-30 the first Community RTX 3090 ($0.22/h) was replaced by a Secure A40 ($0.59/h), and the user was still told the 3090 was running. The reason for the swap was not established. `B/out/v353_gpu/launch_v353_gpu.py` silently falls back through RTX 4090 and A40, and it does not itself enforce a running budget. Record and report the actual GPU, and count total spend across all pods in a session. |
| 14 | **EXITED is not terminated** | The A40 was left stopped (EXITED) and was deleted later in the evening. A stopped pod can still incur storage charges. Always **terminate**, then verify `pods: []` and $0/h. The watchdog at `B/out/v353_gpu/watchdog_v353.sh` only sleeps a fixed 5400 s and runs on the box. |
| 15 | **Disk quota / duplicate HF cache** | Duplicate Hugging Face model caches filled the disk quota and wasted GPU time. Keep one copy per model in one shared `HF_HOME`, write outputs to the container disk (`/tmp`), and check free space in preflight. |
| 16 | **Earlier debug reports** | `B/out/debug_dropouts/REPORT.md`, `B/out/debug_mc_v352/REPORT.md`, `B/out/debug_sync_gender/REPORT.md`; historical product issues in `ISSUES_AND_SOLUTIONS.md`. |
| 17 | **Separation limits** | SepFormer splits two speakers at a time; crowded scenes can leak or merge characters. See `D/MULTI_CHAR_STEMS_DESIGN.md`. |

## 8. How to run

### 8.1 CPU scorecard

Run from the repo root. The wrapper hides CUDA, uses the offline cache `/workspace/hf_cache_v353` and the venv `/workspace/autodub-test/.venv`, with 8 threads.

```bash
cd /workspace/gitver/AutoDub
bash experiments/layer_pipeline/v3.x/tools/cpu_scorecard.sh \
  --code-dir /workspace/gitver/AutoDub/experiments/layer_pipeline/v3.x/v3.5.3 \
  --out-dir /tmp/autodub_cpu_run --label my_run \
  --scenes party,dash --recorded-bg --max-tts-calls 6 \
  --frozen-text-cache /tmp/autodub_frozen_text.json

# v3.2 golden reproduction
bash experiments/layer_pipeline/v3.x/tools/cpu_scorecard.sh \
  --code-dir /workspace/gitver/AutoDub/experiments/layer_pipeline/v3.x/v3.5.3 \
  --out-dir /tmp/autodub_v32 --label golden --scenes party --baseline v3.2
```

All flags: `--code-dir`, `--out-dir` (required); `--scenes` (default `party,dash`; also `2m09s,clip3`); `--label`; `--baseline v3.2|v3.5`; `--scorer-path` (default is the **dev** scorer; pin one scorer for comparisons); `--show-dataset-src`; `--fresh-dataset`; `--cpu-threads`; `--max-tts-calls` (default 4); `--voice-source`; `--nonverbal-policy`; `--char-stems 0|1` (default 1; applies to dev code); `--recorded-bg`; `--frozen-text-cache`. A party or dash scene took a few minutes on CPU. Avoid running several heavy CPU jobs at once on this 15 GB box.

### 8.2 Preflight

```bash
cd /workspace/gitver/AutoDub
CUDA_VISIBLE_DEVICES="" HF_HOME=/workspace/hf_cache_v353 \
  /workspace/autodub-test/.venv/bin/python experiments/layer_pipeline/v3.x/v3.5.3/preflight_v353.py \
  --out-dir /tmp/autodub_preflight --report /tmp/autodub_preflight/report.json \
  --log /tmp/autodub_preflight/preflight.log
```

Exit 0 = pass, 1 = fail. Other options: `--hf-home`, `--other-cache`, `--container-root`, `--min-free-gb` (default 10), `--instances`, `--voice-source`, `--party-vocals`, `--party-bg`. It checks the code in its own directory, so run the copy belonging to the code you will deploy. Add any new backend's imports to the preflight.

### 8.3 RunPod (only with the user's go-ahead)

Image: `ghcr.io/wasim-shaikh25/autodub:latest`, published by `.github/workflows/docker-publish.yml`. The 2026-12-30 launcher requested 1 GPU, 50 GB container disk and a 60 GB volume at `/workspace`.

| Step | Script (box only) |
|---|---|
| Launch one pod; refuses if any pod exists | `python3 B/out/v353_gpu/launch_v353_gpu.py` → writes `pod_v353.json`. Cap $1.50. |
| Watchdog, start immediately after launch | `B/out/v353_gpu/watchdog_v353.sh` |
| Deploy code | `B/out/v353_gpu/deploy_v353_gpu.py`, `remote_master_v353_gpu.sh` |
| Render four clips | `B/out/v353_gpu/run_j1_v353_gpu.py` |
| Emotion comparison | `B/out/v353_gpu/run_j2_emotion_gpu.py`, `prep_j2_inputs.py` |
| Terminate and verify | `python3 B/out/v353_gpu/terminate_v353_gpu.py` → `terminate_verified_v353.json` |

These scripts use absolute paths and reuse the same output directory; copy them to a new session directory before reusing, so previous results are kept. Download all outputs before terminating. Older launch/terminate scripts are in `B/` and `LP/v3.0/` … `v3.5/`. Product deployment: `RUNPOD_GUIDE.md`, `RUNPOD.md`, `scripts/runpod_start.sh`. The user's container-disk rule for outputs takes priority over older guide text that puts outputs on the volume.

### 8.4 Environment

- Box CPU venv: `/workspace/autodub-test/.venv`; model cache `/workspace/hf_cache_v353`; small LLM `/workspace/pbr-poc-qwen/outputs/models/Qwen__Qwen2.5-0.5B-Instruct`.
- Product: `Dockerfile`, `constraints-gpu.txt`, `pyproject.toml`, `scripts/download_models.sh`, `scripts/install_indextts2.sh`. GPU pods use models under `/workspace/models`.
- Set `PYTHONUTF8=1` for runs that write Korean text.

### 8.5 Test clips

**Test clips are on the box only, not in git.** Audio and video are excluded from the repo.

| Clip | Description | Path |
|---|---|---|
| 2m09s | About 2 min 9 s, with burned-in subtitles | `/workspace/autodub-k2/user_5min/layer_test/new_clip_2m09s.wav`; dialogues `LP/v3.0/dialogues_merged.json` |
| clip3 | About 1 min 58 s, no subtitles | `/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v4/clip3_44k.wav` |
| party | Episode 84–116 s, background chatter | `B/bg_search/bg_party_32s.wav`, `B/bg_search/dialogues_bg_party_32s.json` |
| dash | Episode 128–150 s, overlapping speakers | `B/bg_search/dash_22s.wav`, `B/bg_search/dialogues_dash_22s.json` |
| ep10m | 10-minute episode slice | `B/ep10m/`, `LP/v3.5/ep10m/` |

Video slices: `B/out/v353_gpu/video_slices/`. Earlier renders: `B/out/v351/`, `B/out/v352/`. The CPU runner's `SCENE_CFG` lists the Demucs cache for each clip.

## 9. Infrastructure, accounts and communication

| Area | Details |
|---|---|
| RunPod | On 2026-12-30 22:28 IST: balance **$9.999**, no pods, spend $0/h. The 2026-12-30 session cost about $0.86 according to the session report. Credentials: environment variable `RUNPOD_API_KEY`; SSH from the box uses `/home/box/.ssh/id_ed25519`. |
| GitHub | `Wasim-Shaikh25/AutoDub`, public repo. Token in `GH_TOKEN`; never commit secrets. Images on ghcr.io. |
| Box | Shared persistent Linux machine, no GPU, 8 vCPU, 15 GB RAM. Other agents may work in the same clone; commit only your own files and pull with rebase before pushing. |
| Box paths | Repo: `/workspace/gitver/AutoDub`. Experiment data: `/workspace/autodub-k2/`, mainly `B/`. Older layer versions: sibling folders `/workspace/autodub-k2/user_5min/layer_test/runpod_layer*`. |

The user works on **Windows with PowerShell**, codes in **Cursor and VS Code**, and often sends short messages from his **phone**. Time zone: **Asia/Calcutta (IST, UTC+5:30)**; report times in that zone. His PC has no GPU. Keep videos small enough to watch on a phone. Give him plain, accurate status updates with numbered items, and correct any earlier mistake promptly.

## 10. Recommended next steps for Claude

| Priority | Action |
|---|---|
| 1 | Pull the latest branch; review new tags, `VERSIONS.md` and PRs. Reconcile this document. |
| 2 | On CPU, re-score the latest tagged version against v3.5.2 with one scorer, fixed seed and frozen translations. Explain the line-count and emotion changes noted in section 4.3. |
| 3 | Wire the v3.6 late-line fix (`LP/v3.x/v3.6/late_line_fix.py`, root cause in `NOTES.md`) into the pipeline and re-score dash; then finish the remaining dash failures: late lines, back-ASR, early onset, missing fourth line, robotic audio, name mismatch and the suspicious party background line. Diff against v3.5.2 and change one thing at a time. |
| 4 | Find why building per-character stems affects VAD and voice selection; then merge the remaining features one per tagged version: per-character stems, voice order, fingerprint retries, emotion fixes, overlapping-speaker split. Keep the v3.2 golden test passing. |
| 5 | Prepare IndexTTS-2.5 as a separate `--tts-backend`, with gated best-of-N selection and energy-envelope transfer; prepare an isolated CosyVoice3 environment. Follow the v3.6 plan in `B/out/emotion_research/REPORT.md`. Add IndexTTS to the repo only after the GPU POC confirms it. |
| 6 | When the user approves a GPU session: run preflight, launch one cheap Community GPU, start the watchdog, and render the four clips within memory limits. Include the expressive-TTS comparison and listening samples for the user. Target about $1–1.50 maximum. Terminate the pod and verify. |
| 7 | Fix the s3tokenizer dtype issue and finish the R0–R5 ladder; trace K=4 startup; test batched TTS. |
| 8 | Port proven features into `main` (CLI + web UI) as clean, separately versioned changes. Do not merge PR #32. |
| 9 | Run a dialogue-heavy 10-minute check, then full K2 Episode 1, measuring against the 30-minute goal. |

## 11. How audio is judged (no human listening)

Grok Bot could not literally hear audio. Every "I checked the audio" meant measuring each dubbed line with scripts and comparing it with the source line and fixed thresholds. Claude should do the same, then ask the user to listen for anything the numbers can't show ("needs a listen" in section 6).

| Check | Method | Where |
|---|---|---|
| Words / names (BACK_ASR) | Whisper transcribes the dub; word overlap ≥ 0.85 plus proper-noun check | `M/compare_metadata_v35.py`, `M/layer_dub_v34.py` (`check_proper_nouns_heard`) |
| Robotic sound (ROBOTIC) | UTMOS naturalness MOS predictor (1–5) | `M/compare_metadata_v35.py` |
| Same voice / identity | WavLM speaker embeddings, cosine vs the character fingerprint | `M/layer_dub_v35.py` (identity gate), show dataset |
| Gender / age / pitch | F0 tracking (Hz, semitone distance to the original actor, gate ≤ 4 st) plus gender model (`w2v_gender_conf`) | `M/compare_metadata_v35.py`, `M/poc_detectors_v352.py` |
| Timing | VAD on the source gives the active start/end; dub placed start/end must not be late (> +150 ms), overlap or start early | ledger + `layered_sync_report_*.json` |
| Loudness | Per-stem level vs the original speaker | `M/layer_dub_v35.py` (v3.5.3.2) |
| Emotion | SenseVoice / emotion2vec on source and dub, plus expression score (pitch range, energy dynamics) | `M/v35_emotion_and_chunking.py`, `LP/v3.x/tools/expression_metric.py` |
| Non-verbal | Laughs/screams detected and verified to keep the original audio | `M/layer_dub_v35.py` (v3.5.3.5) |

Run all of it per scene with `LP/v3.x/tools/cpu_scorecard.sh`; outputs are the per-line scorecard and ledger. When the user reports a problem, rerun the scorecard on that scene and read that line's row before changing anything.
