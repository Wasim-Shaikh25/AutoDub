# Follow this — Claude and Devine

This is the session-2 baseline and the rules that won when the session held two answers.

The scoreboard is `SCOREBOARD_SESSION2.txt`. It compares the uploaded original slice with the uploaded session-2 dub, in the same column layout as the v3.2 `compare_metadata` report. It is a measurement of that dub. It is not a listen of the code on this branch.

Regenerate it with:

```bash
PYTHONPATH=src python3 ISSUES/ISSUE-107/compare_orig_vs_dub.py \
  --orig orig.wav --dub dubbed.wav --fg dubbed_fg_vocals.wav \
  --orig-srt original.srt --dub-srt dubbed.srt \
  --qa-report qa_report.json --orig-pad-s 0.065 \
  --out SCOREBOARD_SESSION2.txt
```

Pad the original extract by `audio_start - video_start` so cue times sit on the picture timeline. On this slice that offset is 0.065 s. The original extract is 130.37 s. The dubbed picture is 132.048 s.

## Scoreboard baseline

| Check | Session-2 dub | v3.2 reference clip |
|---|---|---|
| Core PASS | 5/50 | 24/24 |
| Strict PASS | 3/50 | 16/24 on the owner scorecard; the old all-column TXT was stricter |
| Gender mismatches | 4 | 0 |
| Dropped short replies | Sorry, Officer, PMC huh, Uh-huh, Ms. Kim | 0 |
| Pipeline QA intensity correlation | 0.484 | intensity fails 0 |
| Pipeline QA max start drift | 0.859 s | no early starts |
| Pipeline QA gender mismatches | 4 | 0 |

The mix-window intensity correlation in the scoreboard header is a different measurement from the pipeline QA `intensity_correlation`. Use the QA number when comparing with Devine's earlier note.

Meaning drift and source-language leak are marked unscored here because this machine has no back-ASR and no separated residual stems.

## Conflicts, and the solution to keep

| Conflict | Keep this | Why it won |
|---|---|---|
| Never stretch vs ±8% polish | Stretch default 0. Rewrite the line. | v3.2 scored 24/24 with stretch 1.0. The opening brief said never stretch. Session-2 rushed speech came from crushed windows. |
| Never pitch-shift vs +0.8 st and F0 matching | Pitch default 0. F0 is for gender and anchors only. | Standing owner rule. v3.2 used zero pitch shift. |
| Place at original start vs borrow up to 250 ms early | `max_borrow_before_ms = 0` | Session-2 start drift reached 0.86 s, and short replies started early. |
| Merge a turn vs stack each finished line | Merge only an unfinished sentence. Stack every finished line on its own timestamp. | Merging finished replies left `Sorry.`, `Officer.`, and `Uh-huh.` silent. |
| Zero overlap vs keep a long take audible | Rewrite first. Later lines stay on their onset. The mixer and the foreground stem stop at the next timestamp. Never silence the line. | Planned windows reported no overlap while the stacked wav still ran long. |
| Reject a mistagged subtitle vs keep it as source | Keep a non-target track as source and translate it. An explicit `--subtitle` file stays the chosen track. | Rejecting the mistagged track forced ASR and meaning failures on this clip. |
| Keep a wrong-gender take vs silence it | Rerender, then rerender from a same-gender line reference. If it still conflicts, flag it for QA repair. Do not mark it PASS. Do not silence the line. | Gender must not mismatch, and a spoken line is never dropped. |
| Thin bed vs murmur bed from original vocals | Restore the cleaned bed in quiet gaps. Do not put original vocals back under the dub. | A murmur bed leaked the source language. |
| Pad the mix by `video_start` vs leave the aligned mix alone | Do not pad a mix that is already on the picture timeline. Mux to the video duration. | Extra padding delayed every line. `-shortest` cut the video. |
| Wire ISSUE-102 stems now vs wait for a GPU A/B | Leave per-character stems unwired until that A/B. | The session kept them unwired on purpose. |
| Port ISSUE-104 drafts now vs wait for a live model run | Keep the drafts in `ISSUES/ISSUE-104/`. Do not wire them without that run. | The registry workflow ports only after the draft is proven. |

## What the code now does

- CLI, web UI, and settings default to stretch 0, pitch 0, and 3 rewrite attempts.
- A finished line is stacked on its own timestamp.
- The foreground stem stops at the next line start, same as the mix.
- Quiet gaps can take the cleaned bed back when ducking left them more than 6 dB down.
- A gender conflict is checked again after rewrites. QA treats a remaining FLAG as a gender mismatch and asks for a resynth.

## Still open after this pass

- A GPU listen of a new dub. This environment cannot close an ear check.
- Bed level on that new mix.
- Emotion and intensity tracking. Session-2 QA intensity correlation is 0.484.
- ISSUE-102 wiring, after a GPU A/B.
- ISSUE-104 wiring, after a live model run.

Do not treat the session-2 scoreboard as a pass. The next GPU run should regenerate `SCOREBOARD_SESSION2.txt` from the new dub and beat this baseline on dropped short replies, gender mismatches, start drift, and overlaps.
