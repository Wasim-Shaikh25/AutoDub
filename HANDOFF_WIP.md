# WIP handoff: per-character tracks (`wip/char-stems`)

**Status:** not merged. Regressed in CPU tests (2026-12-30). Base: `exp-v3.5.3.5` (in `main` as `v3.5.3.5`). Item 24 in `HANDOFF.md` on `main`.

## What it is
The user's design: extract each character's speech into its own track, analyse and dub each track on its own, then stack all tracks like background layers (`--char-stems 1`).
- `experiments/layer_pipeline/v3.x/v3.5.3/v353_char_stems.py` (new): builds per-character stems.
- `experiments/layer_pipeline/v3.x/v3.5.3/layer_dub_v35.py`: wiring behind `--char-stems`.
- `experiments/layer_pipeline/v3.x/tools/run_cpu_scorecard.py`: **frozen-text replay** (caches translations and rewrites per line so non-text features can be compared without the CPU stand-in LLM changing the wording). This part is useful on its own; consider merging it separately first.

## The regression
With `--char-stems 1` on the party scene (episode 84–116 s): background line `bg_0001` is skipped as `no_speech_in_vad`, and `party_0002` switches voice from `show_char_003_F` to `show_char_002_F`. Building stems should only add files, so something it does changes shared state.

## Where to start
1. Run the party scene with stems off and on, with frozen text and fixed seeds (`tools/cpu_scorecard.sh`), and diff the intermediate state per line: VAD input audio, thresholds, clustering inputs, RNG state.
2. Suspects: in-place mutation of a shared audio buffer, a global/model state change, RNG order, VAD reading the separated stem instead of the original.
3. Fix the root cause (no patches), confirm 0 regressions against `v3.5.3.5`, then tag `exp-v3.5.3.6` and merge to `main` as its own PR and tag.
