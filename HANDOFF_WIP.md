# WIP handoff: emotion fusion (`wip/emotion-fusion`)

**Status:** not merged. Test was inconclusive (2026-12-30). Base: `main`. Item 43 in `HANDOFF.md` on `main`. Files in `experiments/wip_backup/`.

## What it is
Combine emotion detectors so each has its own purpose: SenseVoice (category, with unknown-emotion results banned), a dimensional model for intensity, and a text/scene override so negative or death-related lines are never tagged happy.
- `emotion_wip.diff`, `v353_emotion.py`: the emotion-fusion change against `v3.5.3.5`.
- `layer_dub_v35.v353_5.py`: the `v3.5.3.5` pipeline file it was diffed against.
- `stems_wip.diff`, `patch_stems.py`, `v353_char_stems.py`, `v353_6_stems_det.log`: an earlier copy of the per-character tracks attempt; the current version lives on `wip/char-stems`.

## Why it wasn't merged
On CPU the 7B translation LLM doesn't fit, so a 0.5B stand-in was used. It rewrote lines differently between runs ("sister" became "great-niece"), so the emotion change couldn't be judged fairly. This is a test confound, not a proven failure.

## Where to start
1. Use the frozen-text replay runner from `wip/char-stems` (`tools/run_cpu_scorecard.py`) so text stays identical.
2. Apply `emotion_wip.diff` on top of `v3.5.3.5`, run party and dash with frozen text, and compare the emotion column only.
3. If nothing regresses, tag it as the next `exp-v3.5.3.N` and merge to `main` as its own PR and tag.
