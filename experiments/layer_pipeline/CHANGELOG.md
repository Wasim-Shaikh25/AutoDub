# Changelog: experimental layer pipeline (v3.0 to v3.5)

These are the experimental "layer" dubbing pipeline versions that ran on RunPod GPUs.
They live only on the `experiments/layer-pipeline` branch, in `experiments/layer_pipeline/`.
Each version has its own folder (`v3.0/` ... `v3.5/`) and its own commit and tag (`exp-v3.0` ... `exp-v3.5`).
Scores are for the 2m09s test clip (24 subtitle lines) unless stated otherwise.
"Core" is the core-quality pass. "Strict" is the all-columns pass.

## v3.5.2 (tag: `exp-v3.5.2`, 2026-12-30)
- **Root-cause fixes:** Disabled artificial silence-hole splitting (`natural_pause=False`, 0 injected silence holes on both clips; clip3 max internal silence 15.4 ms, 2m09s 24/25 <= 0.1 ms, 1 natural 85.2 ms pause on `sent_0003`); wired `w2v_gender_conf` into gender decisions (`sent_0015` now assigned female character `char_04_F`, though post-hoc pitch-only check still flags its 168.6 Hz dub F0); split mixed-speaker cues (`sent_0014` split into `sent_0014_c1` and `sent_0014_c2`); anchored placement at `ko_active_start` (0 early EN-KO onsets on both 2m09s and clip3, fixing clip3's 6/8 early starts); added pre-stack gates and `en_minus_ko_onset_ms` / `en_minus_sub_onset_ms` scorecard columns.
- **Configurable detectors & multi-model fusion:** Added `--emotion-model`, `--speaker-model`, and `--emotion-fusion` (`v352_emotion_fusion.py`, `v352_detectors.py`) with `auto` default (SenseVoice category for native languages + WavLM-Large MSP-Dim intensity/valence + emotion2vec tiebreaker).
- **Multi-character / overlap scenes (WavLM-base-plus-sv primary):**
  - Party (84–116 s): 4 lines (2 foreground + 2 unsubtitled background), 2 female characters (`female_sonia`, `female_libby`), 12 preserved nonverbal bursts.
  - Dash (128–150 s): 5 overlapping lines (4 foreground + 1 background), 3 characters (2F + 1M: `female_sonia`, `male_steffan`, `female_libby`), 5 preserved nonverbal bursts.
- **Scorecards (Wasim timing rule: early end = PASS, 0 late lines, 0 overlaps, 0 leaks):**
  - `2m09s` (n=25): Core 22/25, All-Column 17/25, Wasim ±150 ms 25/25, Emotion 20/25, Age 25/25, Early Onset 0/25. `sent_0016` now PASSES all columns.
  - `clip3` (n=20): Core 18/20, All-Column 11/20, Wasim ±150 ms 19/20, Emotion 15/20, Gender 20/20, Early Onset 0/20, Internal Silence 0/20.
- **Ablation ladder (R2–R5 completed; R0–R1 blocked by ChatterboxTurboTTS Double/Float s3tokenizer bug):** R2–R4 had 0 `sent_0016` truncation; R5 (v3.5 + syllable calibration) hit `emo_pass=27/29` and isolated `sent_0016` truncation to R5.
- **Detector benchmark:** `wavlm-base-plus-sv` beat raw `wavlm-large` L1–L6 by ~4.5x on speaker separation (0.156 vs 0.034 on 2m09s; 0.216 vs 0.048 on clip3); SenseVoice led emotion category (21/24 exact, 24/24 polarity on 2m09s; 13/18 exact, 17/18 polarity on clip3) and WavLM-Large-Dim achieved 19/24 & 14/18 intensity pass language-agnostically.

## v3.0 (`exp-v3.0`), 28 Dec 2026
- Layering baseline: 4-layer audio + subtitles dub.
- Clause-level internal-pause alignment, 5 gender/age English voice anchors, gentle vocal compression.
- v3 comparator: strict 8/24, core 17/24, back-ASR 23/24, 0 Korean leaks.

## v3.1 (`exp-v3.1`), 29 Dec 2026
- Strict 16/24, core 20/24, back-ASR 24/24, 0 leaks (v4 comparator).
- Adds the metadata comparator `compare_metadata.py`.
- The v4 comparator `scorers/compare_layers_v4.py` (from `runpod_layer_v4/`) is added in this commit. It scored v3.1 and every later version.

## v3.2 (`exp-v3.2`), 29 Dec 2026. Wasim's reference
- Core 24/24, strict 16/24, end within +/-150 ms 12/24, back-ASR 24/24, 0 leaks.
- 3-layer meaning gate and gender voting.
- Every later version must be able to reproduce v3.2.

## v3.3 (`exp-v3.3`), 29 Dec 2026
- Speed profiling, a TTS naturalness benchmark, a chunking feasibility check, and the first clip3 (no subtitles) run.
- Regression: a female voice became a child voice. Rejected.
- 2m09s wall time about 1075 s.
- v3.3 and v3.4 shared one working folder (`runpod_layer_v33/`). They are split here by filename.

## v3.4 (`exp-v3.4`), 29 Dec 2026
- Child-voice ban and the audeering age/gender model.
- Core 22/24, end within +/-150 ms 16/24, 616 s on the 2m09s clip.

## v3.5 (`exp-v3.5`), 29 Dec 2026
- Emotion matching (15-emotion taxonomy, emotional reference anchors).
- Frozen per-line step ledger (`v35_ledger.py`).
- Wasim's silence-based chunking with N threads on one GPU.
- WavLM voice lock and a per-show persistent character dataset.
- `--baseline v3.2` compatibility mode (`v35_baseline_compat.py`) plus the golden parity test `test_v32_baseline_parity.py`.
- Same-ruler comparison of v3.2 and v3.5 (`same_ruler_v32_v35.py`).
- 8 root causes of the v3.5 regression fixed.
- Proof runs: N=1 equals N=4 identically (wording, voice, pitch, loudness, timing; clean section joins). Core 24/24 on the 2m09s clip, 0 Korean leaks.
- 2m09s wall time: 751 s with 1 thread, 430 s with 4 threads (the earlier fixed run: 742 s and 450 s).
- Open: emotion 16/24, strict (all columns) 10/24. Background speech not yet proven. clip3 character clustering too fragmented.
- Includes `layer_dub_v34.py` as modified for v3.5 (v3.5 imports it), the speed PoC scripts, `SPEED_RESEARCH.md`, and small reports from `out/` and `out/poc/`.
- This tag is a snapshot. v3.5 was still being worked on, and later changes will be added as new commits and tags (for example `exp-v3.5.1`).

## v3.5.1 (`exp-v3.5.1`) — 2026-12-29
- **Wasim Timing Rule:** Late (>150ms) and overlapping/spillover lines are hard FAILs; early endings pass (background-only fill, zero downstream shift) and are red-marked (`UNFILLED -Xms`) in TXT & HTML reports. Keeps reference `within_150ms` column and adds global non-overlap check.
- **Directional Valence Debias:** Applied only when `ko_val > dub_val`, restoring 2m09s emotion pass from 16/24 to 19/24 without regressing lines where `ko_val <= dub_val`.
- **Late-Line Retry Fix:** Eliminated `calls=1` silent exits when meaning gate rejects rewrites (`sent_0017` +890ms -> -100ms PASS; 0 late lines and 0 overlaps on both 2m09s and clip3).
- **Pre-TTS Per-Speaker Syllable Calibration:** Reduced 2m09s average takes from 3.00 to 1.83/line and L3 wall time from 450s to 154.4s (2.9x faster).
- **clip3 Voice-Lock Consolidation & Child-Anchor Ban:** WavLM >=0.80 soft-F0 tiebreaker (120Hz cap), lowered short-utterance (<1.2s) cosine floor, and unconditional exclusion of child anchors (0 child anchors used).
- **Cross-Lingual Emotion Research & GPU POC (`EMOTION_RESEARCH.md`):** Benchmarked `FunAudioLLM/SenseVoiceSmall` (20/24 exact, 24/24 polarity on 2m09s; 13/18 exact, 17/18 polarity on clip3), `emotion2vec_plus_large`, and z-score calibrated MSP-Dim (combined 20/24 on 2m09s, 16/18 on clip3).
- **Multi-Instance Single-GPU Architecture (`MULTI_INSTANCE_DESIGN.md`):** Designed and built `poc_multi_instance_v351.py` with `--instances K|auto`, LPT speech-workload section balancing, frozen `0444` read-only snapshot + single-writer coordinator, and verified NVIDIA MPS + shared vLLM AWQ (35.7 GB free VRAM -> `auto K=4`).
- **Scorecards:**
  - 2m09s (N=4): Core 23/24, Timing 23/24 (0 late, 0 overlaps, 11 red-marked UNFILLED), All-Col 16/24 (17/24 w/o age-vote nit), Emotion 19/24, Leaks 0, L3 154.4s.
  - clip3 (N=4): Core 16/18, Timing 18/18 (0 late, 0 overlaps, 8 red-marked UNFILLED), Emotion 11/18 (16/18 under new SER metric), Child anchors 0, Leaks 0.
