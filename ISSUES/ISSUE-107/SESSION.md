# AutoDub session understanding

Source: `/tmp/cursor/cloud-agent-transcripts/2027-01-01T13-44-20Z-1640/bc-332e615f-fb73-5ffd-8e67-ed8e68c3b017/transcript.json`

Transcript shape: 2549 messages (`user` 25, `assistant` 1423, `tool` 1101). All 25 user-role messages were extracted in order. None of those 25 texts is truncated in the JSON: each ends on a complete sentence or a complete system-notification block. Attachments named with `@filename` in user #23 are referenced in the text; the binary files themselves are not inside the user `text` field.

This report separates:
- **Owner / session user messages** (what was typed into the chat)
- **System notifications** that arrived as user-role messages
- **Repo-recorded owner notes** the agent read during the session (ISSUE-106, HANDOFF.md, FEATURES.md, ISSUE-104/105). Those are not chat messages in this transcript. They are labeled as such.

Times below are UTC from `timestamp_ms`.

---

## 1. Session start

**Project.** AutoDub: an AI video-dubbing pipeline. The opening brief treats the proven behavior as a **layering pipeline** judged by ear in standalone scripts that had not been formalized into the product repo.

**When.** First user message: 2026-12-29 09:55:48 UTC.

**Branch at start of the brief.** The opening instruction was: “Formalise the AutoDub repo (**branch from `main`**, open one PR) around the owner's layering pipeline.” The work that followed in this transcript used `cursor/layering-pipeline-b017` and opened PR #32. Later in the same transcript the owner asked for a review of `fix/audit-followups`, then said to work on that branch.

**What was originally asked (user #1, full request in substance):**
- Formalize the repo around the owner's layering pipeline.
- Previous PRs #30 (RAM-aware workers/chunk reuse) and #31 (gap-fill/smart chunking) were closed unmerged. “RAM-aware chunking caused many bugs, so do NOT bring it back.”
- Keep only PR #31’s language selection: `src/autodub/languages.py` on `cursor/gapfill-chunking-multilingual-58f5`.
- Use attached references: `layer_dub_v3.py` (“the baseline the owner judged best by ear. No Korean leak, natural voices.”), `layer_dub_v31.py`, `compare_metadata.py`, `compare_layers_v4.py`, and example reports.
- Implement the flow: Demucs separate vocals/background; extract every spoken line with exact word timestamps; per-line gates (source understanding, translation, back-ASR, then timestamp/length/words/syllables/pauses/gender/age/RMS/emotion/F0); place each line on the background at its original start; run per-ID original-vs-dub metadata comparison.
- Additional owner rules in that brief: timing rewrites with change notes; hard facts stay exact; never stretch or pitch-shift; natural internal pauses; zero overlaps; skip subtitle cues with no speech; dub uncovered intelligible speech; separate overlapping speakers only where they overlap; gender/age voting; no source-language leak; character voice lock + `voice_bank.json` + Web UI; language-agnostic; originally also single-GPU parallelism, 64-min episode under 30 min, 12×60-min episodes under $2; keep `--audio-only`, `--one-shot-llm`, `--llm-verify`; LLM verification on by default; “**Never** re-add lip-sync.”
- Known gaps: `max_stretch_pct=8.0` and `dialogue_pitch_semitones=0.8` on `main` should both be 0; CLI/Web UI flag parity; Dockerfile IndexTTS default; make layering the single canonical pipeline.
- Deliverables: modular `src/autodub/`, comparator as a first-class stage, tests, docs, “Do NOT run anything on RunPod”, open a PR.
- “The attached scripts are the reference behaviour, not code to paste verbatim.”

The opening message is written in third person about “the owner.” Later messages (from 2026-12-31 onward) are in the owner’s own informal voice.

---

## 2. Every owner / user instruction, in order

User-role messages: 25. Of those, 7 are GitHub system notifications, 18 are human/session instructions.

### User #1 — 2026-12-29 09:55:48 UTC — opening brief
Quoted above. Full text is 6311 characters and is complete in the transcript. Key exact lines:
- “Formalise the AutoDub repo (branch from `main`, open one PR) around the owner's layering pipeline.”
- “RAM-aware chunking caused many bugs, so do NOT bring it back.”
- “`layer_dub_v3.py`: the baseline the owner judged best by ear. No Korean leak, natural voices.”
- “Never speed up or slow down audio to force a fit; rewrite the line instead.”
- “Never pitch-shift.”
- “No Korean or source-language leak in the final mix; verify by residual (mix − dubbed_fg − no_vocals).”
- “**Never** re-add lip-sync.”
- “Do NOT run anything on RunPod; the owner runs GPU tests separately.”

### User #2 — 2026-12-29 10:04:31 UTC — scope change / correction
Exact:
> Scope change from the owner: do NOT do any chunking or GPU/speed optimisation in this PR (no per-line parallelism work, no batching changes, no worker planning, no 30-minute runtime targeting). The owner will specify how to do chunking and GPU optimisation later. Keep the pipeline straightforward and sequential on a single GPU, as in the reference scripts; just keep the code structured so it can be parallelised later. Everything else in the brief stays.

This corrects the opening brief’s runtime/parallelism requirements.

### User #3 — 2026-12-29 10:14:08 UTC — v3.2 becomes primary reference
Exact:
> The newest reference, v3.2, is attached (`layer_dub_v32.py`, its `compare_metadata.py`, and its report). On the test clip it scores 24/24 core, 0 meaning drift, 0 gender mismatches, 0 intensity fails and 0 leaks. Use it as the primary reference behaviour over v3.1.

Adds: 3-layer meaning gate; multi-seed TTS plus faithful-rewrite end-timing loop; multi-signal gender voting (pyin + autocorrelation + spectral centroid in 160–185 Hz, no flip when ambiguous); proper-noun phonetic respelling; uncovered-speech detection with ringtone and ASR-hallucination filtering; per-cue no-speech skip; 2-pass loudness calibration.

Also: “the comparator contains a hardcoded 'burning sun' proper-noun check. Make that generic (derive names from the reference text) in the repo version. Still no chunking or GPU optimisation in this PR.”

### User #4 — 2026-12-29 10:23:51 UTC — per-show dataset for PR #32
Exact start:
> Follow-up from the owner for PR #32: add one persistent per-show reference dataset that every episode reads from and writes to.

Requires:
1. Character registry / voice lock (id, embedding, gender/age with evidence, locked anchor, samples, first-seen episode/lines). Match registry first; auto-register new characters; matching/merge/split logged; Web UI view/swap/lock.
2. Translation reference dataset: glossary, source subs/transcripts, final translations, rewrite notes, human notes.
3. Per-line metadata archive; compare cross-checks new episodes against the dataset.
“Include tests … then push to the same PR. Still no chunking or GPU optimisation.”

### User #5 — 2026-12-29 10:48:08 UTC — system notification
CI success on `cursor/layering-pipeline-b017` commit `1c96dcf8`. Not an owner instruction.

**Assistant conclusion the owner then corrected:** after this CI, the agent said “PR #32 is ready to merge.” The next owner message rejected that.

### User #6 — 2026-12-29 10:55:47 UTC — GPU test of PR #32 is worse than v3.2
Exact:
> A real GPU test of PR #32 (commit 1c96dcf8) on the 2m09s test clip (Secure A40, `--subtitle` burned-in English OCR SRT, two runs with the same show-id) came out clearly WORSE than the standalone v3.2 reference. Do not merge-ready this until it matches or beats v3.2.

Scorecard quoted: Core 24/24 → 14/24; Strict 16/24 → 5/24; Back-ASR 24/24 → 22/24; Meaning drift 0 → 4; Gender mismatches 0 → 2 (female→male); Hard cuts 0 → 7; Lines within ±150 ms 12 → 4.

Bugs listed (owner: “these are observations, not prescriptions”):
1. Output MP4 truncated at 109.07 s vs source 128.8 s.
2. Subtitle language filter dropped real English cues (“Dropped 6 non-en cues”).
3. On-screen text cards overlapping speech got dubbed.
4. Subtitle fragments not merged into sentences (39 cues → 44 lines).
5. Run 2 matched characters but gave every one a NEW voice; CHAR_03 older female got a male voice.
6. Glossary collected ordinary words; “Park Wang-yeol” heard as “Parkway Mille”.
7. Source-language text attached to lines is wrong for many cues.
8. “Ultimately, this time.” truncation and early ends.

> Please add this clip's behaviour as regression tests … fix everything, and push to the same PR. … I'll rerun the GPU test afterwards. Still no chunking or GPU optimisation.

### User #7 — 2026-12-29 11:04:35 UTC — correction of title-card / merge approach
Exact:
> Thanks. One concern: title-card detection based on all-caps alone is language-specific (Korean, Chinese, Japanese, Arabic and similar scripts have no case). The owner requires everything to be language-agnostic. Keep all-caps as one weak signal, but make the primary test a generic speech-alignment check

Also: sentence merging must not rely only on English punctuation or lowercase; add non-Latin subtitle fixture; push to the same PR; GPU rerun of `04921d0` happening in parallel.

This is an explicit correction of the agent’s all-caps title-card fix.

### User #8 — 2026-12-29 11:22:15 UTC — system notification
CI success on commit `9670388`. Not an owner instruction.

### User #9 — 2026-12-29 11:24:57 UTC — GPU retest of `04921d0` still misses v3.2
Exact:
> GPU retest of 04921d0 on the same clip (attached: the r2 metadata report, and v3.2's `layered_sync_report_v32.json` as the golden reference).

Scorecard vs v3.2: Core 23/24 vs 24/24; Strict 10/24 vs 16/24; Median end −431 ms vs −100 ms; within ±150 ms 6/24 vs 12/24; Silence windows 15 vs 9; Meaning drift 2 vs 0; Robotic 11, age 16.

> Fixed: mux length, the language filter, title cards (all 5 skipped), sentence merge (24 lines).

Still broken:
1. Rewrite loop pads with filler “now”; “Padding with fillers or repeated words must be rejected. Lengthening must come from natural faithful paraphrase, as in v3.2”
2. Shortening truncates sentences; “Incomplete sentences must be rejected by the gate.”
3. Lines still end early; back-ASR wrongly passed a 0.6 s playback of a 5–8 s line. “The back-ASR must check the full placed audio.”
4. Source ASR alignment still wrong.
5. Voice-lock unstable; “Gender must be a hard constraint on matching and assignment”
6. Glossary junk remains.

> The standalone v3.2 script does this correctly on the same clip. Rather than re-deriving behaviour, port v3.2's rewrite loop, ASR-to-window alignment, end-timing logic and placement faithfully. Add a golden parity test … A newer v3.4 reference (better voices, no child voice for adults) will follow shortly. Push to the same PR.

**v3.4 never arrived as a later user message in this transcript.**

### User #10 — 2026-12-29 11:41:49 UTC — system notification
CI success on commit `b0c88ae`. Not an owner instruction.

**Assistant conclusion after that CI:** still not merge-ready until GPU rerun matches or beats v3.2. No owner reply in this transcript confirming or rejecting commit `b0c88ae` by ear.

### User #11 — 2026-12-30 17:11:29 UTC — owner closed PR #32 (GitHub comment notification)
Exact owner comment:
> Closing: this tested worse than the versioned layer pipeline. Proven features are merged into main as v3.0 to v3.6-rca (PRs #33 to #46). See HANDOFF.md.

This is the owner’s decision: PR #32 / `cursor/layering-pipeline-b017` is not the path. Proven work lives on `main` as v3.0–v3.6-rca.

### User #12 — 2026-12-30 17:11:29 UTC — system notification
PR #32 closed without merging. Instructions to the agent about unsubscribing. Not an owner product instruction.

### User #13 — 2026-12-31 19:47:21 UTC
Exact: `can you work?`

### User #14 — 2027-01-01 09:42:02 UTC
Exact:
> we just did big code structuring only you know how we started this project and evverything i want you do review this fix/audit-followups feature branch and tell me your finings here

### User #15 — 2027-01-01 09:44:01 UTC — correction of review depth
Exact:
> it is big code review you have to go through line by line and whatever we did every work

### User #16 — 2027-01-01 09:45:09 UTC
Exact: `check agaist main branch`

### User #17 — 2027-01-01 09:47:05 UTC — questioning whether the review was real
Exact: `did you complete in minutes?`

The agent then admitted it had not done a full line-by-line pass of the whole branch.

### User #18 — 2027-01-01 09:49:45 UTC — correction of the “deleted pipeline is a regression” framing
Exact:
> whatever we deleted it suppose to be build in agonist way now and most of things got fix so now do your review whatever we discuss it must be in this latest branch and those issue are what suppose to fill the remaining gaps

This corrects the agent’s earlier conclusion that `fix/audit-followups` should not replace `main` because it deleted `experiments/layer_pipeline/`. The owner says the deletion was intended; the rebuild must be language-agnostic (“agonist”); most things were already fixed; remaining gaps belong in the issue folders.

### User #19 — 2027-01-01 09:53:08 UTC
Exact:
> work on issue 104 and 106 whatever is fixable and  make sure we are now doing language agonist way not even using ko eng words its origninal and target language no regs no hard coded words follow current appraoch and complete these

### User #20 — 2027-01-01 10:20:53 UTC — system notification
CI success on `cursor/issue-104-106-agnostic-b017` commit `472b9c47`. Not an owner instruction.

### User #21 — 2027-01-01 10:34:20 UTC — system notification
CI success on the same PR branch commit `f15c3f12`. Not an owner instruction.

**Assistant conclusion after that CI:** “PR #94 is ready to merge.” The owner did not confirm a merge in this transcript. The next owner message is a GPU session 2 listen.

### User #22 — 2027-01-01 12:53:59 UTC — GPU session 2 listen
Exact:
> C:\python_project\AutoDub\.qa-temp\gpu_session2
> just ran one test on pod seems like lots of issue gender overlapping no emotions faster speaking no fram words consistency can you  analyse

Owner-named session-2 symptoms: gender, overlapping, no emotions, faster speaking, “no fram” (frame), words consistency.

The agent replied that the Windows folder was not in the workspace and asked for uploads.

### User #23 — 2027-01-01 13:32:41 UTC — uploaded files; compare like v3.2; check independently
Exact:
> @dub_audio.wav @orig_audio.wav @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.dubbed.srt @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.dubbed.wav @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.dubbed_fg_vocals.wav @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.mkv.slice.json @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.original.srt @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.qa_report.json @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense.sync_report.json @The.K2.S01E02.(2016).1080p.WEBRIP.HEVC.OPUS2.0.dense_window.json THERE ARE LOTS OF ISSUES IN GENRATED VIDEO CAN YOU ANALYSE AND COMPARE AGAIST ORIGINAL ONE LIKE WE WERE DOING FROM START FROM VERISION 3.2
> DEVINE HAVE ITS OWN FINDINGS THOUGH BUT FIRST CHECK FROM YOUR SIDE

The owner wants an original-vs-dub comparison in the v3.2 style, and an independent check before accepting Devine’s notes.

### User #24 — 2027-01-01 13:37:49 UTC — owner pasted Devine’s findings
The message is 4249 characters and ends with `THIS IS FINDINGS FROM DEVINE`. It is complete in the transcript. The owner is forwarding another agent’s findings, not writing them as a first-person listen note. Full pasted content is in section 5.

### User #25 — 2027-01-01 13:44:06 UTC — last owner instruction
Exact:
> YOU KNOW HOW TO FIX THESE RIGHT WE HAVE ALREADY FIX THESE ANND WE ALREADY HAVE BEST STRATEGY IF YOU REMEMBER STACKING DIALOGUES WITH TIMESTAMP AND ALL
> fix/audit-followups WORK ON THIS

This is the current instruction: fix the session-2 issues using the already-proven stacking/timestamp strategy, on branch `fix/audit-followups`. It rejects the agent’s “which do you want built first?” question by saying the strategy already exists.

The transcript ends while the agent is starting that work. There is no later owner message accepting or rejecting a completed fix.

---

## 3. The proven strategy the owner keeps referring to

### Owner’s own words in this transcript

**Layering / v3 / v3.1 / v3.2 / compare_metadata**
- User #1: “around the owner's layering pipeline. That pipeline is proven by ear in standalone scripts”
- User #1: “`layer_dub_v3.py`: the baseline the owner judged best by ear. No Korean leak, natural voices.”
- User #1: “mix = `no_vocals` + dubbed foreground only, with NO murmur bed built from original vocals (that leaked Korean in a rejected v4)”
- User #1: “`compare_metadata.py` and `compare_layers_v4.py`: the side-by-side Korean-vs-English per-line metadata comparator and the scorecard.”
- User #3: “Use it as the primary reference behaviour over v3.1.” (v3.2: 24/24 core, 0 meaning drift, 0 gender mismatches, 0 intensity fails, 0 leaks)
- User #6: “came out clearly WORSE than the standalone v3.2 reference. Do not merge-ready this until it matches or beats v3.2.”
- User #9: “The standalone v3.2 script does this correctly on the same clip. Rather than re-deriving behaviour, port v3.2's rewrite loop, ASR-to-window alignment, end-timing logic and placement faithfully.”
- User #11: “this tested worse than the versioned layer pipeline. Proven features are merged into main as v3.0 to v3.6-rca”
- User #23: “COMPARE AGAIST ORIGINAL ONE LIKE WE WERE DOING FROM START FROM VERISION 3.2”

**Timestamps / placement / natural timing / no stretch**
- User #1: “Extract every spoken line with exact word timestamps (subtitles own their windows; ASR covers lines with no subtitle).”
- User #1: “Place each line back on the background at its original start.”
- User #1: “compare timestamp, length, words/syllables, internal pauses, gender, age, intensity (RMS), emotion and F0 against the original line”
- User #1: “Never speed up or slow down audio to force a fit; rewrite the line instead.”
- User #1: “Never pitch-shift.”
- User #1: “Keep natural internal pauses; zero overlaps.”
- User #1: v3.1 “zero time-stretch and zero pitch-shift” and “an end-timing rewrite loop (±150 ms, up to 3 tries, closest wins)” and “never drop or silence a line”
- User #6: “Lines within ±150 ms 12 → 4” and early ends of 0.8–1.5 s
- User #9: “Lines still end early (median −431 ms …)”
- User #25: “STACKING DIALOGUES WITH TIMESTAMP AND ALL”

The owner did **not** use the phrase “hard stretch” or “natural timing” as those exact words in this transcript. The owner’s wording is: never speed up or slow down; rewrite instead; zero time-stretch; natural internal pauses; ±150 ms end timing.

**Gender**
- User #1: “Gender and age decisions vote across F0, a classifier/embedding and same-speaker consistency; when the evidence is ambiguous, don't flip.”
- User #3: “multi-signal gender voting: pyin + autocorrelation + spectral centroid in the ambiguous 160–185 Hz band, with no flip when evidence is ambiguous”
- User #6: “Gender mismatches 0 → 2 (female→male)” and “CHAR_03, an older female, got a male voice” and “gender must never mismatch.”
- User #9: “Gender must be a hard constraint on matching and assignment”
- User #22: “lots of issue gender overlapping no emotions faster speaking”

**Emotion**
- User #1: compare “emotion” against the original line
- User #22: “no emotions”
- Repo-recorded session-1 note (not a chat message): “Emotion test wavs (`kt_*`, IndexTTS-2.5 `emo_text`) — **confirmed good**”

**Bleed / leak**
- User #1: “No Korean or source-language leak in the final mix; verify by residual (mix − dubbed_fg − no_vocals).”
- User #1: no murmur bed from original vocals
- User #24 (Devine, forwarded by owner): “Ghost suppression is partial”; “The −12dB floor in suppress_vocal_bleed”; session-1 “Korean under the dub”
- User #25: “WE HAVE ALREADY FIX THESE” — the owner treats bleed/leak/stacking as already solved in the proven strategy

**Stacking**
- The only owner chat wording in this transcript is user #25: “WE ALREADY HAVE BEST STRATEGY IF YOU REMEMBER STACKING DIALOGUES WITH TIMESTAMP AND ALL”

### What stacking means in the project record the session used

These are repo/handoff statements the agent read, not new owner chat quotes:

- HANDOFF.md rule 12: “The user's design: extract each character's speech, analyse each character individually, dub each individually, then stack all of them like background layers.”
- HANDOFF.md rule 15: “Mandatory per-line comparison before stacking: timestamp, length, gender, age, intensity, expression.”
- HANDOFF.md rule 16: “stack at exact timestamps; do one final cross-check.”
- HANDOFF.md flow: “match loudness -> stack character dubs + original non-verbal sounds onto the background”
- `docs/UNIFICATION_PLAN.md` §1.7 describes the old layer pipeline mix as “exact-timestamp additive stacking into a single foreground buffer plus a soft limiter.”
- FEATURES.md row 62: “Per-character stems: extract→analyze→dub→stack … user-designed rule 12” — on the restructured branch this is “ported but unwired, ISSUE-102 pending GPU A/B”

The owner’s last message treats stacking dialogues at timestamps as the already-best strategy for the current defects.

### compare_metadata / scorecard
Owner required the per-line original-vs-dub comparator from the start (user #1, #3, #9 golden `layered_sync_report_v32.json`, #23 “LIKE WE WERE DOING FROM START FROM VERISION 3.2”). ISSUE-106 `verify_gender_pitch.md` records the owner’s session-1 wording for the check layer: “the check layer where we check target dub against original by timestamp so frames match correctly”.

---

## 4. What was already fixed in earlier versions, and what must be preserved

### From owner chat

**v3 / v3.1 / v3.2 (standalone, judged by ear)**
- v3: no Korean leak, natural voices.
- v3.1: zero stretch, zero pitch-shift, F0-matched synthetic anchors, ±150 ms rewrite loop, never drop a line, mix = `no_vocals` + dubbed fg only.
- v3.2: primary reference; 24/24 on the 2m09s clip; meaning gate; multi-seed TTS; gender voting; name respelling; uncovered speech; no-speech skip; 2-pass loudness.
- User #9 accepted as fixed on the `04921d0` retest: “mux length, the language filter, title cards (all 5 skipped), sentence merge (24 lines).”

**Versioned layer pipeline on main**
- User #11: “Proven features are merged into main as v3.0 to v3.6-rca (PRs #33 to #46).”
- User #9 promised a later v3.4 reference (“better voices, no child voice for adults”); it did not appear in this transcript.

**Restructure / language-agnostic rebuild**
- User #14: “we just did big code structuring”
- User #18: deleted tree “suppose to be build in agonist way now and most of things got fix”; remaining gaps belong in the issue folders
- User #19: language-agnostic; original and target language only; no Korean/English word lists; no regexes; no hardcoded words; follow current approach

**Must preserve (owner chat)**
- Layering flow and per-line metadata comparison
- No stretch / no pitch-shift / rewrite to fit
- No source-language leak; no murmur bed from original vocals
- Never drop or silence a spoken line
- Language-agnostic behavior
- Voice lock / same character same voice / gender never mismatch
- Sequential single GPU until the owner specifies chunking (user #2)
- Never re-add lip-sync
- Do not bring back RAM-aware chunking
- v3.2 golden behavior: rewrite loop, ASR-to-window alignment, end-timing, placement
- Compare original vs dub the v3.2 way
- Stacking dialogues with timestamps (user #25)

### From repo records the session treated as owner history

HANDOFF.md standing rules (Grok Bot write-up of owner rules; owner pointed to HANDOFF.md when closing PR #32):
1. Never speed up or slow down audio. Change the dialogue instead.
2. A line may end early; mark the gap in red. Never end late or overlap. No early starts. Later lines must not shift.
3. No lip sync. Quoted user: “i removed lip sync”.
4. Subtitles are not needed. Transcribe then translate. Cues with no audio get no dub.
5. Crowd/background speech dubbed at original level.
6. Three gates: source understanding → English → speech.
7. Crisp, clear English.
8. Tight gender and age. Never give a female speaker a child voice.
9. One locked voice per character across sections/episodes, per-show dataset.
10. Voice order: dataset fingerprint; else wordless keep original; else clone from the character’s own clean lines. No ready-made synthetic voices except behind a flag to reproduce v3.2. Note: “On 2026-12-30 the user replaced the earlier choice of synthetic reference voices with rule 10.”
11. Wordless vocalizations keep original audio.
12. Per-character stems then stack.
13. Hard facts stay exact; rewrites keep meaning and carry change notes.
14. One fixed pronunciation per name.
15. Mandatory per-line comparison before stacking.
16. Chunking/speed (later; user #2 deferred this for the first PR).
17. Root-cause debugging from the best baseline; do not layer patches on patches.
18. Every new version must reproduce earlier ones. “v3.2 was ‘good’ to the user's ear; the v3.2 golden test must keep passing.”

ISSUES.md items 1–49 record many of those as **done** on the experimental line (v3.2 mode, meaning-drop, voice lock, fingerprints, show dataset, timing rule + red mark, child voices blocked, no early starts, 2m09s cut-off line, emotion, etc.). Item 11: “Child voices blocked — v3.4 onward.”

ISSUE-105 owner directive (repo): “**we want the features, not the old code** — every item below gets a new-architecture replacement (LLM/model-driven), never a port of the old module.” Binding: “no hardcode, no glossary, no fixed lists — everything comes from the AI model.”

ISSUE-104 owner directive (repo): “**No hardcode, no glossary, no fixed lists — everything comes from the AI model.**”

AGENTS.md GPU rules (owner directive 2026-12-31): $1 max per autonomous GPU spend; batch GPU work; video artifact required; owner validates by watching and hearing.

FEATURES.md: living register; owner directive 2026-12-31: never delete a row, never renumber.

---

## 5. Current open defects: GPU session 1 and session 2

### GPU session 1 — owner listen notes are in the repo, not in this chat

This transcript has **no user message** in which the owner typed the session-1 listen notes. The agent read them from `ISSUES/ISSUE-106/README.md` and `ISSUES.md` item 106 during the 2027-01-01 review.

Recorded owner listen notes (`dense.dubbed.mkv`, 10-min K2 window, 2026-12-31 pod run):
- Echo / dialogue plays twice
- Korean/original audio leaking through
- Timestamp layer-check suspicion (target-vs-original frame matching)
- Gender recognition wrong on some lines
- Grinding background artifact (“gggrgrgrrg”)
- Character pitch off
- Emotion test wavs (`kt_*`, IndexTTS-2.5 `emo_text`) — **confirmed good**

ISSUE-106 audit headlines the agent read (audit conclusions, not owner quotes):
- `bleed_suppress` was a dead path: `bgm_clean.wav` produced then never mixed; bed built from raw split stems; `other.wav` carries the vocal ghost. Explains echo and Korean leak.
- `cinema_blend` adds slapback.
- Grinding = tiled 0.35 s grain from splice/room-tone fill.
- Layer check measured decision timestamps, not rendered audio; bounds too loose; no onset/internal-silence gates.
- Gender voters mostly abstain; main’s per-take dubbed-gender gate lost.
- Pitch: ≤4 st PITCH_DISTANCE gate lost.

What the owner later said about session 1 in this chat: only indirectly, by forwarding Devine: “The ‘Korean under the dub’ symptom from session 1 is gone.”

What this session’s agent claimed to have fixed for session 1 (PR #94 / `cursor/issue-104-106-agnostic-b017`, after user #19): mix uses `bgm_clean.wav`; cinema early reflections off unless requested; room-tone crossfades; mux length follows video; short real words no longer dropped. Agent also said pitch-distance scoring and a GPU listen were still open. The owner did not confirm those session-1 fixes by ear in this transcript. Session 2 then found remaining problems, including partial ghost suppression.

User #19: “work on issue 104 and 106 whatever is fixable”.

### GPU session 2 — owner chat

**User #22 (owner listen):** gender, overlapping, no emotions, faster speaking, frame, words consistency.

**User #23 (owner):** lots of issues in the generated video; compare against original like v3.2; Devine has findings but check independently first.

**Agent independent findings (user did not explicitly accept or reject these before pasting Devine):**
- QA layer fails 38 of 48; intelligibility 26; intensity 24; start drift 13, worst 0.86 s early; 4 gender mismatches; emotion mostly whisper/excited; some lines >8 words/s, two above 30 words/s; 39 foreground gaps ≥0.45 s.
- Meaning breaks vs Korean subtitles (`조금만`→`Wait a moment.`, `사원님`→`Officer.`, invented `KIM Jeong`, `사모님`→`Mrs. X`, reversed “too valuable to throw away”, etc.).
- `subtitle_mode: none`; source text often already English.
- Gender: seg_0009 f→m, seg_0032 f→child, seg_0043 m→f, seg_0047 f→m.
- Picture frames checked were aligned.

**User #24 forwarded Devine findings.** Owner did not rewrite them as personal listen notes. Devine claimed:

Confirmed good (Devine):
- No original-voice leak; session-1 Korean-under-dub gone
- No slapback echo
- No periodic buzz
- Dialogue lands in the right places; duration matches

Devine issues, first list:
1. Ghost suppression partial (21.8% of in-window speech-band energy removed; −12 dB floor)
2. `intensity_corr` 0.70→0.48
3. 4 gender mismatches; per-take dubbed-gender gate from main still lost
4. 13 start_drift flags, max 0.86 s
5. speaker_age temperature=0.0 crash — already fixed
6. TTS oversubscription — already fixed
7. Pre-existing hang `test_vram_parallel.py::test_stage5_resume_skips_cached_line`
8. Dead env vars `AUTODUB_LLM_MODEL` and `AUTODUB_LLM_4BIT`
9. Abandoned work dirs / resume naming

Devine second list:
1. Video audio is not the stage-6 mix; exported wav truncated (~8 s missing)
2. ~200–530 ms mux-time offset
3. 7 dead-air micro-lines (short interjections)
4. Thin bed vs original
5. Ghost suppression partial

Devine priority: mux offset, truncation, interjection audibility, bed level, stronger ghost gate.

**Agent verification of Devine (owner did not reply to this analysis except with user #25):**
- Holds: mux offset real but ~0.09–0.13 s on these files, not 200–530 ms; several short replies silent; 4 gender mismatches real; start drift real; −12 dB bleed floor real; `intensity_corr` 0.48 is loudness correlation, not emotion-tag score; dead LLM env vars as described.
- Does not hold on these uploads: exported mix truncated (uploaded `dense.dubbed.wav` is 132.048 s with speech at 124–129 s); “no leak” not proven by correlation ≈ 0; bed not uniformly thin.
- Earlier watch problems still present: `Mrs. X`, `KIM Jeong`, meaning reversal, `subtitle_mode none`, 38/48 layer fails.

**User #25 — what the owner said to fix:**
> YOU KNOW HOW TO FIX THESE RIGHT WE HAVE ALREADY FIX THESE ANND WE ALREADY HAVE BEST STRATEGY IF YOU REMEMBER STACKING DIALOGUES WITH TIMESTAMP AND ALL
> fix/audit-followups WORK ON THIS

The owner did **not** pick Devine’s numbered priority list. The owner said these were already fixed, the best strategy is stacking dialogues with timestamps, and the work belongs on `fix/audit-followups`.

Open items the owner named or forwarded and that remain unresolved at transcript end:
- Session 2: gender, overlap, emotion, fast speech, frames, wording consistency
- Session 2 comparison: meaning/source-text errors, crushed windows, silent short replies, start drift, gender mismatches, partial ghost, mux offset
- Session 1 leftovers still listed in ISSUE-106 at review time: gender, pitch-distance, timestamp/rendered-audio check; emotion tests had been confirmed good
- ISSUE-104 GPU listen for language-check quality was still open after the agent’s wiring
- ISSUE-102 char-stems/overlap stacking still unwired pending GPU A/B

---

## 6. Branch instructions

| When | Instruction |
|---|---|
| User #1 | Branch from `main`, open one PR. |
| Users #4, #6, #7, #9 | Push to the same PR (#32 / `cursor/layering-pipeline-b017`). |
| User #11 | Owner closed PR #32. Proven features are on `main` as v3.0–v3.6-rca. |
| User #14 | Review `fix/audit-followups`. |
| User #16 | Check against `main`. |
| User #18 | Review must be on “this latest branch”. |
| User #19 | Work issues 104 and 106. The agent then created `cursor/issue-104-106-agnostic-b017` based on `fix/audit-followups` and opened PR #94. The owner did not name that feature branch. |
| User #25 | **`fix/audit-followups WORK ON THIS`** |

Current owner branch instruction: work on `fix/audit-followups`.

The cloud-task default at the start of *this* later agent run (`cursor/layering-pipeline-b017`) is the old PR #32 branch the owner closed. The owner’s last instruction in the transcript overrides that.

---

## 7. What the owner said NOT to do

From owner/session messages:

1. Do **not** bring RAM-aware chunking back (user #1).
2. Do **not** do chunking or GPU/speed optimisation in the first PR: no per-line parallelism, no batching changes, no worker planning, no 30-minute runtime targeting (user #2). Owner will specify that later.
3. Do **not** paste the attached scripts verbatim (user #1).
4. Do **not** run anything on RunPod; the owner runs GPU tests (user #1).
5. **Never** re-add lip-sync (user #1).
6. **Never** speed up or slow down audio to force a fit (user #1).
7. **Never** pitch-shift (user #1).
8. Do **not** build a murmur bed from original vocals (user #1).
9. Do **not** drop or silence a spoken line (user #1).
10. Do **not** skip quiet real speech (user #1).
11. Do **not** flip gender when evidence is ambiguous (user #1, #3).
12. Do **not** hardcode Korean, English, a specific clip, or a specific show (user #1).
13. Do **not** hardcode the comparator’s “burning sun” check (user #3).
14. Do **not** treat PR #32 as merge-ready until it matches or beats v3.2 (user #6).
15. Do **not** detect title cards by all-caps alone (user #7).
16. Do **not** pad rewrites with fillers or repeated words (user #9).
17. Do **not** accept incomplete/truncated sentences (user #9).
18. Do **not** re-derive v3.2 behavior; port it faithfully (user #9).
19. Do **not** reopen or continue PR #32 as the path: owner closed it because it tested worse (user #11).
20. Do **not** treat a fast review as a line-by-line review (users #15, #17).
21. Do **not** treat deletion of the old layer tree as the defect; rebuild language-agnostically (user #18).
22. Do **not** use Korean/English words, regexes, or hardcoded words; use original and target language (user #19).
23. Do **not** accept Devine’s findings without checking independently first (user #23).
24. Do **not** invent a new fix strategy or ask which item to build first when the stacking/timestamp strategy already exists (user #25).
25. Do **not** work the current fix on a different branch than `fix/audit-followups` (user #25).

From repo-recorded owner directives the session used (not chat quotes):
- No hardcode, no glossary, no fixed lists; features return via models, not old code (ISSUE-104/105).
- Do not merge PR #32 as-is (HANDOFF.md).
- GPU only when the user says so; $1 cap; video artifact required (HANDOFF / AGENTS.md).

---

## Assistant conclusions the owner accepted or corrected

| Assistant conclusion | Owner response |
|---|---|
| Started implementing parallelism / 30-min targeting from the opening brief | User #2: do not do that in this PR |
| Used v3.1 as the first reference | User #3: v3.2 is primary |
| “PR #32 is ready to merge” after CI on `1c96dcf8` | User #6: GPU test worse than v3.2; do not merge-ready |
| Title cards skipped via all-caps | User #7: all-caps is language-specific; use speech alignment |
| Patched GPU bugs after first retest | User #9: still broken; port v3.2 faithfully rather than re-deriving |
| Continued PR #32 after `b0c88ae` CI | User #11: closed; tested worse than versioned pipeline |
| Review of `fix/audit-followups` | Users #15–#17: must be line by line, against main, not finished in minutes |
| “Do not merge; proven layer pipeline deleted” | User #18: deletion was intended; rebuild agnostic; most things fixed; issues fill gaps |
| Second review: live gates abstain; 104/106 drafts unwired | User #19: work 104 and 106, language-agnostic |
| “PR #94 ready to merge” | No merge confirmation; user #22 reports GPU session 2 problems |
| Could not analyse Windows `gpu_session2` path | User #23 uploaded files |
| Independent v3.2-style comparison | User #24 pasted Devine; user #23 had said check independently first |
| Verified Devine and asked which fix to build first | User #25: already fixed; use stacking/timestamps; work on `fix/audit-followups` |

No user message in this transcript accepts a completed session-2 code fix. The last assistant text is the agent starting that work.

---

## 8. Later turns in the same conversation, after the transcript snapshot

These turns happened after the transcript file used above. They are part of the same session.

### Owner — session-2 findings from Devine
The owner pasted Devine's findings and asked for an independent check first. The independent check confirmed gender mismatches, start drift, missing short replies, and a mux offset of about 0.09–0.13 s on the uploaded files. It did not confirm the claimed truncated export wav.

### Owner — fix using the stacking strategy
> YOU KNOW HOW TO FIX THESE RIGHT WE HAVE ALREADY FIX THESE ANND WE ALREADY HAVE BEST STRATEGY IF YOU REMEMBER STACKING DIALOGUES WITH TIMESTAMP AND ALL
> fix/audit-followups WORK ON THIS

### Owner — check the full session
> CHECK FULL OUR SESSION FROM START TO UNDERSTAND

### Owner — did you fix all of those?
The answer was no. Stacking, mux, bleed, and a gender rerender were in PR #95. Meaning, rushed speech, emotion, overlap, bed holes, dead env vars, and the resume test were still open.

### Owner — finish the open items
Code changes then covered mistagged subtitle tracks, repeated short cues, short failed takes, crushed windows, rewrite/pitch defaults, speaker-relative whisper, and the LLM environment variables.

### Owner — the review was too quick
> IT WAS TOO QUICK GO THROUGH AGAIN FULL SESSION HISTORY AND COMPARE FEATURE END TO END AND UPDATE FEATURES FILE

The end-to-end check found that the feature was still not intact. The main remaining logic gap was that the stacked wav could be longer than the planned timestamp window.

### Owner — one issue, fix what can be fixed, write the session file
> SO WHATS NEXT STEP I SUPPOSE WE GOT EVERYTHING IN HAND NOW CORRECT? YOU UPDATED FEATURE FILE TOO CREATE ONE ISSUE FOR ALL OF THIS TO BE FIXED IN ONE GO AS PER OUR SESSION UNDERSTANDING BUT BY FOLLOWING CURRENT STANDARDS UF YOU CAN THAN FIX EVERYTHING AND GO BACK AGAIN IN SESSION CHECK AGAIN WHAT ARE WE MISSING EVERYTHING SHOULD REFLECT IN FEATURES AND SHOULD BE FIXED AND GIVE ME FULL SESSION IN MD FILE

That request opened ISSUE-107. The remaining code fixes in this issue are: no early starts, no F0 pitch shift, rendered foreground audio clipped at the next timestamp, QA flags a rendered wav that runs into the next line, and an untagged subtitle track is treated as source text when source and target differ.

## 9. What is still not closed

- GPU listen of a new dub.
- Bed level in quiet gaps on a new mix.
- ISSUE-102 per-character stems, still unwired pending GPU A/B.
- ISSUE-104 language-model replacements, still not on this branch.
- A wrong-gender take is flagged for QA repair if the rerenders still conflict. The line is not silenced, and the take is not marked PASS.
- Stretch default is 0. The opening brief and v3.2 said never stretch. The later ±8% polish band lost that conflict. The stacked wav still stops at the next timestamp.

### Owner — keep the best session solution and write a scoreboard
> CHECK SESSION AGAIN FOR CONFLICTING ISSUES AND KEEP THE BEST ONE BECAUSE SESSION NOT ONLY HAVE ISSUES BUT SOLUTION TOO AND HAVE ONE FILE GENRATED LIKE HOW YOU USE TO COMPARE 2 VIDEOS GENERATE SCOREBOARD AND TRY TO FIX ISSUES YOURSELF FOR CLAUDE AND DEVINE TO FOLLOW

The handoff is `FOLLOW.md`. The session-2 scoreboard is `SCOREBOARD_SESSION2.txt`, kept as a reference until the owner deletes it.


---

## Truncation

None of the 25 user-role `text` fields is truncated in the transcript JSON. User #1, #4, #6, #9, and #24 are long but complete. User #23 lists uploaded filenames; those media files are not embedded in the JSON text.

v3.4 was promised in user #9 and never delivered in a later user message.
