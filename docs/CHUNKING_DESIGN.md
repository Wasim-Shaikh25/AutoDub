# Chunk mode: what is shared, what is not, and how to measure it

Status: implemented in the "stage-level chunking" PR. Tested with stubs and synthetic media only.
Nothing here has been timed or listened to on a real episode; `scripts/measure_chunking.py` is how to do that.

## Problem

`--chunks` used to run all six stages on each slice. Even after PR 26 reused stages 1-3, every chunk still
made its own decisions that should belong to the episode:

| Decision | Before | Effect |
| --- | --- | --- |
| Translation context, glossary, names, emotion | per chunk (5 minutes of context) | A name or tone can differ between chunks; the LLM pass runs once per chunk |
| Loudness target (`--loudness-mode match`) | measured on each chunk's own audio | Level can step at a join |
| Cut points | silence gap, then `ffmpeg -ss -c copy` starts at the keyframe *before* the cut | Neighbouring slices repeated footage; audio was placed at the planned cut, so it drifted from the concatenated video by the repeated footage |
| Demucs input | whole-episode tensor moved to the GPU | GPU memory grew with episode length |

## What changed

1. **One translation.** The prepare pass runs Stage 4 once on the whole episode. Each chunk copies its
   lines (shifted onto its own timeline) and marks Stage 4 complete. If a line is missing from the shared
   file, or the whole-episode translation failed, the chunk runs its own Stage 4 as before.
2. **One loudness target.** The prepare pass measures the target once (`resolve_target_lufs` on the
   whole-episode audio) and stores it in `voice_bank.json`. A chunk in `match` mode runs with that target
   as a fixed value. A user-chosen `fixed` target is left alone.
3. **Cuts on keyframes.** After planning, each internal cut moves to the keyframe at or before it
   (`snap_cuts_to_keyframes`), so a slice starts exactly where the previous one ends and no footage repeats.
   A cut is left alone when no keyframe is found or moving it would leave a chunk under 1 s.
4. **Audio goes where the video is.** `merge_chunks` places each chunk's audio after the footage the
   concatenated video already holds (summed chunk lengths), not at the planned cut time. This also covers
   chunks cut by older versions. If a length cannot be read it falls back to the planned start.
5. **Join report.** `merge_chunks` writes `joins_report.json`: the level step (median speech level 3 s
   before and after each join), each chunk's audio-minus-video length, and the merged audio-minus-video
   length. It warns above 4 dB or 0.12 s. It never fails a finished merge.
6. **Demucs input stays on the CPU.** `apply_model` moves one segment at a time to the device and sums on
   the input's device, so the full mix no longer has to fit on the GPU.

## What is still per chunk

- **Dialogue anchor.** The shared lift toward -20 dB is computed from each chunk's own median level, so two
  chunks can get different lifts. The join report shows the resulting step; fixing it needs a second pass
  after every chunk has synthesized (or a measured episode median), which is not built.
- **Speaker reference and voice choice per line** use the shared prepare pass (PR 26), but TTS output for the
  same voice can still differ a little between workers.
- **Synthesis is still sequential on one GPU** for real backends. Chunks do not run in parallel there, so
  this PR is about consistency and removing repeated work, not a speed-up from parallelism.

## What the RunPod session must answer

Run `python scripts/measure_chunking.py episode.mp4 --out ./measure --chunk-seconds 300 --cast cast.json`.
It records, from real runs:

- wall time and peak GPU memory for the single run, `--chunks`, and `--chunks --no-reuse-prepare`
  (this is the only way to know what reusing the prepare pass and the shared translation save);
- loudness of each output against the source;
- every join's level step and audio/video gap (if `joins_report.json` shows none, the drift worry is closed);
- how many lines changed gender between the single run and the chunked run;
- gender and age accuracy against your cast list.

A change that shows no gain there should be reverted rather than kept on the strength of this document.
