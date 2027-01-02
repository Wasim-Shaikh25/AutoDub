# ISSUE-109 POC report — fingerprint + frame forensics on K2_ep.dense

Run: `python fingerprint_poc.py` on `.qa-temp/gpu_session4` (50 lines, 2-min slice).
All detection used 20 ms RMS frames; activity threshold = max(0.01, 0.15·line-peak),
run-anchored within ±1.5 s. Numbers below are measured, not estimated.

## 1. Part A — fingerprint table (summary)

Full table: `fingerprint_table.md` / `fingerprints.json`.

- Per-line f0 median/p10/p90/std, RMS mean/peak/std, spectral centroid, gender
  vote, duration, syllables/sec were captured for all 50 lines.
- **Speaker-level consistency of the ORIGINAL voice is good**, which is what
  makes a fingerprint useful: SPEAKER_01 = male on 10/11 lines (f0 95.8–132 Hz),
  SPEAKER_07 = male on 9/11 (102–141 Hz), SPEAKER_03 = female on 9/14
  (176–310 Hz), SPEAKER_15 = female on 5/9 (195–236 Hz).
- Caveat the fingerprint method must handle: very short lines give unstable f0 —
  seg_0001 (0.70 s) measured f0=390 Hz median but p10=143, i.e. one extreme
  voiced region dragged the median; seg_0018 (0.08 s) measured f0=0. Per-line
  fingerprints need a per-speaker aggregate fallback for lines < ~0.5 s
  (matches repo law: one locked voice per character, from a per-show registry).

## 2. Part B — frame/timing forensics ("mouth still talking")

Full table: `frame_match_table.md` (sorted worst-first).

| stat | value |
|---|---|
| median \|start_delta\| | **0.031 s** — dub onsets are mostly on-frame |
| lines with \|start_delta\| > 150 ms | 9 / 50 (worst: seg_0034, dub starts **0.380 s before** the mouth moves) |
| median end_delta | +0.018 s overall |
| median end deficit (negative deltas only) | **0.351 s** |
| lines ending >150 ms before the voice stops | **18 / 50 (36%)** |
| median mouth_residual | 0.350 s; **25 / 50 lines > 0.30 s** of uncovered mouth motion |
| mean activity overlap | 0.671 |

Worst end deltas (dub_offset − orig_offset, seconds):

| seg | speaker | orig voice on–off | dub on–off | end_delta | mouth_resid | line |
|---|---|---|---|---|---|---|
| seg_0030 | SPK_15 | 84.42–89.70 | 84.46–88.16 | **−1.547** | 1.34 | "This means GS&S can't take care of it." |
| seg_0013 | SPK_07 | 40.80–43.70 | 40.81–42.49 | **−1.209** | 1.14 | "He was the best fighter…" |
| seg_0003 | SPK_07 | 10.54–13.06 | 10.57–12.03 | **−1.028** | 0.88 | "Can I say something, ma'am?" |
| seg_0009 | SPK_03 | 30.61–32.52 | 30.63–31.75 | −0.771 | 0.48 | "JSS is not incompetent." |
| seg_0007 | SPK_01 | 23.67–25.85 | 23.88–25.08 | −0.769 | 0.50 | "He's not someone 'GS' can catch." |
| seg_0015 | SPK_15 | 46.89–48.77 | 46.88–48.04 | −0.727 | 0.58 | "Best fighter in Blackstone?" |
| seg_0037 | SPK_19 | 102.98–104.78 | 103.00–104.12 | −0.662 | 0.84 | "I will find her!" |
| seg_0034 | SPK_03 | 98.28–101.26 | 97.90–100.62 | −0.640 | 0.60 | "Can you at least tell me…" |
| seg_0027 | SPK_01 | 73.70–76.40 | 73.76–75.76 | −0.640 | 0.74 | "Rumor has it he went to IS." |
| seg_0026 | SPK_01 | 71.48–72.66 | 71.51–72.17 | −0.492 | 0.50 | "Wanted by Interpol too." |
| seg_0012 | SPK_01 | 37.96–40.32 | 37.97–39.87 | −0.445 | 0.74 | "Falsely accused…" |
| seg_0005 | SPK_03 | 18.74–20.10 | 18.75–19.71 | −0.393 | 0.52 | "It's impossible to catch him." |
| seg_0020 | SPK_07 | 53.64–56.64 | 53.66–56.36 | −0.285 | 0.96 | "One of the best mercenaries…" |
| seg_0046 | SPK_07 | 120.78–123.42 | 120.81–123.27 | −0.153 | 0.84 | "We'd lose him. Catch him." |
| seg_0032 | SPK_05 | 93.04–97.32 | 92.86–97.36 | +0.043 | **1.48** | "No, there's no one who doesn't die…" |

seg_0032 is a different failure shape: end_delta is fine but 1.48 s of original
voice activity mid-line has no dub under it (intermittent coverage / internal
pauses the render skipped). end_delta alone misses this — mouth_residual catches it.

## 3. Part C — fingerprint vs render deltas

- **Pitch-ratio mismatch (ratio <0.85 or >1.18): 20 / 50 lines (40%).**
- Duration-ratio mismatch (<0.8 or >1.25): **21 / 50 lines.**
- Hard gender-label flips (both sides classified): **6 lines** —
  seg_0000 male→female, seg_0002 f→m, seg_0010 f→m, seg_0014 f→m,
  seg_0017 m→f, seg_0047 f→m.
- Plus intra-speaker register chaos beyond label flips: SPEAKER_15 renders
  female on seg_0008 (ratio 1.31) but male on seg_0029 (ratio 0.62, dub f0 158.6
  on a 257.8 Hz original); SPEAKER_07's seg_0047 renders male (116.7 Hz) on a
  221.6 Hz female line.

Worst pitch offenders:

| seg | orig f0 | dub f0 | ratio | orig→dub label |
|---|---|---|---|---|
| seg_0048 | 82.9 | 242.4 | **2.93** | unknown→unknown (a ~83 Hz male line rendered at ~242 Hz) |
| seg_0043 | 95.8 | 159.9 | 1.67 | male→male (deep male rendered ~10 st up) |
| seg_0047 | 221.6 | 116.7 | **0.53** | female→male |
| seg_0038 | 167.3 | 237.9 | 1.42 | unknown→female |
| seg_0008 | 195.0 | 254.7 | 1.31 | female→female |
| seg_0017 | 152.4 | 200.8 | 1.32 | male→female |
| seg_0000 | 139.7 | 179.5 | 1.29 | male→female |
| seg_0041 | 185.8 | 239.4 | 1.29 | female→female |
| seg_0001 | 390.2* | 114.8 | **0.29** | unknown→male (*unstable f0 on a 0.7 s clip) |
| seg_0033 | 310.2 | 173.0 | 0.56 | female→unknown |
| seg_0029 | 257.8 | 158.6 | 0.62 | unknown→male |
| seg_0014 | 216.2 | 149.5 | 0.69 | female→male |
| seg_0010 | 217.2 | 157.4 | 0.72 | female→male |

Duration mismatches (placed ÷ original) — these are the "small lines feel
repeated" suspects; tiny cues get rendered far longer than their window:
seg_0031 **11.4×** (0.14 s → 1.59 s), seg_0042 **8.3×** (0.08 → 0.66),
seg_0018 3.3×, seg_0035 2.7×, seg_0036 2.4×, seg_0048 2.2×, seg_0029 1.9×,
seg_0041/seg_0043/seg_0002 ~1.5×; and compressed: seg_0015 0.56×, seg_0026
0.57×, seg_0009 0.60×, seg_0007 0.61×, seg_0022 0.62×, seg_0037 0.64×,
seg_0030 0.69× — the compressed ones overlap heavily with the early-ending
lines in §2, i.e. the same root cause.

### Gap ambience (dead-bed check) — `gap_table.md`

36 gaps >0.5 s: median orig bed −35.2 dB, median dub bed −40.8 dB
(**dub ~4.7 dB quieter**, no fully-dead gaps < −60 dB). One gap
(16.10–18.74) is **+10.6 dB louder** in the dub — an inconsistent bed, not a
dead one. Background-bed handling exists but its level doesn't track the
original per gap.

## 4. Restore-identity demo

Pitch-shifted the 3 worst pitch-ratio lines by k = orig_f0/dub_f0 via
`scipy.signal.resample`, placed back at the placed window
(`restored_<seg>.wav`), then re-measured:

| seg | before ratio | shift k | after f0 | after ratio | verdict |
|---|---|---|---|---|---|
| seg_0001 | 0.294 | 3.40 | 381.0 | **0.976** | corrected (but relabelled "child" — high-f0 child-detector risk) |
| seg_0047 | 0.527 | 1.90 | 219.1 | **0.989** | corrected, now reads female vs male |
| seg_0048 | 2.925 | 0.34 | 146.8 | 1.771 | improved but under-corrected — a 3× toy resample wrecks the clip; a real render would regenerate at the right register, not shift |

The mechanism is measurable: fingerprint f0 → render correction factor →
re-measured ratio converges toward 1.0. A production version would regenerate
TTS at the target register (or use a proper pitch shifter), not resample — but
the fingerprint metadata is sufficient to drive and verify the correction.

## 5. Verdict vs the owner's three complaints

1. **"Mouth still talking after dub line ends" — CONFIRMED and explained.**
   36% of lines end >150 ms early; median uncovered-mouth time 0.35 s; worst
   case 1.55 s. Root cause is measurable: compressed duration ratios
   (render 0.56–0.77× the original window) leave the tail of the actor's line
   with no audio. The frame-forensics check (Part B) detects exactly this and
   is cheap enough to run as a per-line gate in the pipeline.

2. **"Small lines feel repeated" — CONFIRMED, different mechanism.**
   Sub-0.2 s cues are rendered 2–11× longer than their window (seg_0031: 0.14 s
   → 1.59 s). At minimum display time or padding, tiny lines get stretched —
   they read as recycled filler. Duration-ratio flagging catches all of them.
   (Whether they literally repeat the same TTS sample needs a listen or an
   embedding-similarity check — out of scope here.)

3. **"Frames don't match lines" — PARTIALLY confirmed.** Onsets are fine
   (median 31 ms); offsets are the problem (§2). One line starts 0.38 s early.
   So "mismatch" = early endings + a few early starts, not wholesale drift.
   The timelines themselves are aligned (dubbed.srt ≈ original.srt ±0.15 s).

4. **"Gender issues persist" — CONFIRMED.** 40% of lines have pitch ratio
   outside 0.85–1.18; 6 hard gender flips; per-speaker register inconsistent.
   Post-hoc gender checks can't fix this — the original fingerprint has to be
   an input to voice selection, exactly as the owner proposed.

**Method works.** Per-line fingerprint + original-vs-dub activity cross-check
explains all three audible complaints with per-line numbers and gives the
pipeline (a) render-driving targets (f0/intensity/duration per line, per
speaker) and (b) a verifiable QA gate (end_delta, mouth_residual,
pitch/duration ratios) — all computable on CPU from stems the pipeline already
produces. Recommended port targets: fingerprint capture in
discovery/diarization, fingerprint→TTS selection + timing, and a post-mix
frame-match pass feeding the scorecard.
