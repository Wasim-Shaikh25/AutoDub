# WIP handoff: per-character tracks (`wip/char-stems`)

**Status (2026-12-31 update):** structural fix applied on `fix/char-stems-voice-bug` (PR against `main`), not yet GPU/CPU-scorecard verified. See `v3.6/NOTES.md` section 3 and `HANDOFF.md` item 24 on `main` for the full writeup. Short version: an exhaustive static audit of `v353_char_stems.py` and everything it calls into found no actual mutation/model-state/RNG bug in the code this environment could inspect; the fix applied instead moves the whole per-character-stems step to run strictly AFTER dialogue discovery / bg-speech discovery / non-verbal detection (instead of before), on a defensive `.copy()` of `vocals_mono`, under an RNG snapshot/restore -- making "stems only add files, never change existing decisions" true by construction. Still needs a real CPU/GPU scorecard rerun on party/dash to confirm `bg_0001`/`party_0002` are no longer affected (no GPU or `chatterbox-tts`/`demucs`/`whisperx` available in this environment).

**Original status (2026-12-30):** not merged. Regressed in CPU tests. Base: `exp-v3.5.3.5` (in `main` as `v3.5.3.5`). Item 24 in `HANDOFF.md` on `main`.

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
