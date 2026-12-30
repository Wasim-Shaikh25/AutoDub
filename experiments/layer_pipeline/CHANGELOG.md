# Changelog: experimental layer pipeline (v3.0 to v3.5)

These are the experimental "layer" dubbing pipeline versions that ran on RunPod GPUs.
They live only on the `experiments/layer-pipeline` branch, in `experiments/layer_pipeline/`.
Each version has its own folder (`v3.0/` ... `v3.5/`) and its own commit and tag (`exp-v3.0` ... `exp-v3.5`).
Scores are for the 2m09s test clip (24 subtitle lines) unless stated otherwise.
"Core" is the core-quality pass. "Strict" is the all-columns pass.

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
