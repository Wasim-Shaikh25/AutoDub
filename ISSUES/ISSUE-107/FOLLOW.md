# Handoff for Claude and Devine

Read this before changing session-2 dubbing behavior. The owner will delete `SCOREBOARD_SESSION2.txt` later. Until then it is the reference comparison of the uploaded original slice against the uploaded session-2 dub.

Branch: `cursor/session2-stack-timestamps-b017`
PR: https://github.com/Wasim-Shaikh25/AutoDub/pull/95
Base: `fix/audit-followups`

This scoreboard measures the old session-2 dub. It is not a listen of the code now on this branch. A new GPU dub still has to be scored and heard.

## Read in this order

1. This file.
2. `SCOREBOARD_SESSION2.txt` — per-cue original-vs-dub baseline.
3. `SESSION.md` — full session record.
4. `FEATURES.md` — current status. Do not delete or renumber rows.
5. `AGENTS.md` — issue-registry workflow and living docs.
6. `ISSUES/ISSUE-104/README.md` before touching language checks.

## Architecture rules that still bind

- Product code lives in `src/autodub/`. `ISSUES/` is a staging ground. Do not import `ISSUES/` modules into the pipeline.
- Language behavior uses the original language and the target language only.
- Do not add Korean or English word lists, script tables, or punctuation rules that decide whether a line is finished.
- Where a normal tool cannot decide, abstain. Do not invent a heuristic substitute.
- Do not re-add lip-sync, RAM-aware chunking, or a murmur bed built from original vocals.
- Do not silence a spoken line.
- Do not start a GPU job that can exceed the $1 autonomous budget. The owner runs the listen.

## Scoreboard baseline

File: `ISSUES/ISSUE-107/SCOREBOARD_SESSION2.txt`

How it was measured:
- Original audio was extracted from the 132.048 s picture slice and padded by 0.065 s, because audio starts 0.065 s after video.
- Dub mix and foreground stem are the uploaded 132.048 s session-2 outputs.
- Cue windows come from the uploaded original and dubbed subtitle files. 50 cues.
- Gender comes from the pipeline F0 estimator. Unknown gender is not counted as a mismatch.
- Meaning drift and source-language leak were not scored. This environment had no back-ASR and no residual stems.

| Check | Session-2 dub | What a new run must beat |
|---|---|---|
| Core PASS | 5/50 | Higher, with no silent short reply |
| Strict PASS | 3/50 | Higher |
| Timing within ±150 ms at the end | 14/50 | Higher |
| Gender mismatches | 4 | 0 |
| Dropped lines | 5 | 0 |
| Overlap count on the scoreboard | 5 | 0 |
| Pipeline QA gender mismatches | 4 | 0 |
| Pipeline QA intensity correlation | 0.484 | Higher, and listen for flat emotion |
| Pipeline QA max start drift | 0.859 s | No early starts |
| Pipeline QA timing fails | 13 | Lower |
| Pipeline QA intelligibility fails | 26 | Lower |

The scoreboard header intensity correlation, 0.064, compares original mix with dubbed mix. Devine's earlier 0.48 note matches the pipeline QA `intensity_correlation`, 0.484. Use the QA number when comparing with that note.

Only three cues passed every scoreboard column: `cue_0016`, `cue_0022`, `cue_0032`.

### Lines to check first on a new dub

Dropped, foreground silent:
- `cue_0003` 6.90–7.05 s, Sorry
- `cue_0004` 7.09–7.37 s, Officer
- `cue_0018` 48.64–48.76 s, PMC huh
- `cue_0019` 49.07–49.18 s, Uh-huh
- `cue_0038` 104.77–105.20 s, Ms. Kim

Gender mismatch:
- `cue_0009` 23.84–25.83 s, F to M
- `cue_0024` 64.68–66.36 s, F to M
- `cue_0026` 68.04–70.40 s, M to F
- `cue_0048` 123.28–123.80 s, F to M

Overlap on the scoreboard:
- `cue_0008`, `cue_0013`, `cue_0023`, `cue_0030`, `cue_0034`

Other failures that showed up in the listen:
- `cue_0002` Yeah ends 757 ms early
- `cue_0028` ends 2940 ms early, and `cue_0029` repeats that same long sentence
- `cue_0040` starts 480 ms late
- 114.0–115.0 s is a silence gap: original mix −29.8 dB, dubbed foreground −91.6 dB

Meaning problems visible in the uploaded dubbed subtitles, still unscored by back-ASR:
- `cue_0005` source asks to speak; dub says the line is overbearing
- `cue_0017` became “KIM Jeong's combat unit”
- `cue_0028` and `cue_0029` are the same source sentence twice
- `cue_0044` became “Mrs. X”
- `cue_0046` reverses “too valuable to throw away”

## Conflicts, and the solution to keep

| Conflict | Keep this | Why it won |
|---|---|---|
| Never stretch vs ±8% polish | Stretch default 0. Rewrite the line. | v3.2 scored 24/24 with stretch 1.0. The opening brief said never stretch. Session-2 rushed speech came from crushed windows. |
| Never pitch-shift vs +0.8 st and F0 matching | Pitch default 0. Use F0 for gender and anchors only. | Standing owner rule. v3.2 used zero pitch shift. |
| Place at original start vs borrow up to 250 ms early | `max_borrow_before_ms = 0` | Session-2 start drift reached 0.86 s. |
| Merge a turn vs stack each cue | Each dubbed cue keeps its own timestamp. Do not merge from punctuation or letter case. | Merging replies left the short lines silent. Punctuation rules are not language-agnostic. |
| Zero overlap vs keep a long take audible | Rewrite first. Later lines stay on their onset. The mixer and the foreground stem stop at the next timestamp. Never silence the line. | Planned windows reported no overlap while the stacked wav still ran long. |
| Reject a mistagged subtitle vs keep it as source | Keep a non-target track as source and translate it. An explicit `--subtitle` file stays the chosen track. | Rejecting the mistagged track forced ASR and meaning failures on this clip. |
| Keep a wrong-gender take vs silence it | Rerender, then rerender from a same-gender line reference. If it still conflicts, flag it for QA repair. Do not mark it PASS. Do not silence the line. | Gender must not mismatch, and a spoken line is never dropped. |
| Thin bed vs murmur bed from original vocals | Restore the cleaned bed in quiet gaps. Do not put original vocals back under the dub. | A murmur bed leaked the source language. |
| Pad the mix by `video_start` vs leave the aligned mix alone | Do not pad a mix that is already on the picture timeline. Mux to the video duration. | Extra padding delayed every line. `-shortest` cut the video. |
| Wire ISSUE-102 stems now vs wait for a GPU A/B | Leave per-character stems unwired until that A/B. | The session kept them unwired on purpose. |
| Port ISSUE-104 drafts now vs wait for a live model run | Keep the drafts in `ISSUES/ISSUE-104/`. Do not wire them without that run. | The registry workflow ports only after the draft is proven. |

## What the code does now

- `Settings`, CLI, and the web UI default to `max_stretch_pct=0`, `dialogue_pitch_semitones=0`, and `max_rewrite_attempts=3`.
- `max_borrow_before_ms` is 0. Lines start on their original onset.
- `sync/turns.py` no longer reads terminal punctuation or letter case. Cue merging was removed entirely (dead `is_continuation_cue` + merge machinery deleted): each cue is its own turn.
- `sync/length.py` measures pace from spoken characters and the original acoustic window. Script syllable tables are gone.
- The mixer and `render_dialogue_stem` stop a clip at the next line start.
- Quiet gaps can take the cleaned bed back when ducking left them more than 6 dB down.
- Gender is checked after the first take and again after rewrites. A remaining conflict is written as `tts_gender_gate=FLAG`. QA treats that flag as a gender mismatch and asks for a resynth.
- A mistagged non-target subtitle stays source text. An untagged explicit `--subtitle` file stays the chosen track.
- Mux follows the video duration and does not pad an already aligned mix.

## What not to redo

- Do not put the ±8% polish stretch back as the default.
- Do not put the +0.8 semitone lift or F0 pitch matching back.
- Do not merge cues because a line lacks a period or starts with a lowercase letter.
- Do not restore Hangul, kana, Han, or vowel-table syllable counters.
- Do not wire `char_stems` or the ISSUE-104 drafts without the validation those issues already require.
- Do not treat this scoreboard as proof that the new code passed. It is the old dub.

## Next GPU listen

Use the same slice, about 546–666 s of the source episode, and keep the downloadable video.

On that new dub, check in this order:
1. The five dropped short replies are audible on their own timestamps.
2. The four gender mismatches are gone.
3. No line starts before its original onset.
4. No stacked wav runs into the next line.
5. Quiet gaps keep the cleaned bed, with no source-language murmur.
6. Meaning of the lines listed above, by ear and by back-ASR if available.
7. Emotion and intensity against the original line. Session-2 QA intensity correlation is 0.484.

Then score the new original-vs-dub pair the same way as `SCOREBOARD_SESSION2.txt` and compare Core, Strict, gender, dropped lines, overlaps, and start drift with this baseline.

## Still open

- GPU listen of a new dub.
- Bed level on that new mix.
- Emotion and intensity tracking.
- ISSUE-102 wiring, after a GPU A/B.
- ISSUE-104 wiring, after a live model run.
