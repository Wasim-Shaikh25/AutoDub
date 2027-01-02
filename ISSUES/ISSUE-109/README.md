# ISSUE-109 — Fingerprint-driven line identity + original-vs-dub frame matching

**Status:** POC complete — method validated on the gpu_session4 K2 slice.
Findings and numbers in `poc_report.md`. Not yet ported to `src/`.

## Issue statement (owner's report + proposal)

Owner watched the K2_ep.dense dub and reported:

1. **Mouth still talking after the dub line ends** — the placed English line
   finishes while the actor on screen is visibly still speaking.
2. **Small lines feel repeated** — short lines sound recycled / same-ish.
3. **Frames don't match lines** — audio and picture feel unanchored.
4. **Gender issues persist** — lines still come out in the wrong register.

The pipeline today computes gender/age *after* rendering and never cross-checks
original voice activity against placed dub audio. Owner's proposal:

> Capture a forensic fingerprint per original line at extraction time (pitch
> curve, intensity, voice type) → drive the render from that fingerprint with
> emotion layered on top → verify every line by cross-checking original voice
> activity vs placed dub activity (before-frame / after-frame deltas,
> mouth-still-talking residual, gap ambience).

## Approach

One self-contained script, `fingerprint_poc.py`, three parts:

- **Part A — fingerprint table.** For each of the 50 lines:
  `autodub.audio.diarize.estimate_clip_acoustics` over the vocals stem on the
  original.srt window → f0 median/p10/p90/std, gender vote, spectral centroid;
  plus a 20 ms RMS envelope (mean/peak/std) and a syllables/sec proxy.
  → `fingerprint_table.md`, `fingerprints.json`
- **Part B — frame forensics.** Per line, measure the *actual* onset/offset of
  original voice activity (vocals stem) and of the dub (fg stem) with a
  20 ms RMS detector (`thresh = max(0.01, 0.15 * peak-in-window)`, ±1.5 s
  search, run-anchored so neighbours can't be stolen). Emits `start_delta`
  (dub before mouth = negative), `end_delta` (dub ends early = negative),
  `mouth_residual_s` (original voice active while dub silent, incl. 1 s tail),
  and `activity_overlap`. → `frame_match_table.md`
- **Part C — deltas + restore-identity demo.** Re-measure the rendered line's
  own acoustics on the fg stem and compare against the original fingerprint:
  pitch ratio (flag <0.85 or >1.18), rms ratio, duration ratio (flag <0.8 or
  >1.25), gender label flips. The 3 worst pitch offenders get pitch-shifted by
  `orig_f0/dub_f0` via `scipy.signal.resample` → `restored_<seg>.wav`, and the
  corrected ratio is re-measured. Also: inter-cue gap ambience (>0.5 s) of
  orig mix vs dub mix → `gap_table.md` (dead-bed check).

## How to run

```bash
cd ISSUES/ISSUE-109
python fingerprint_poc.py                      # uses ../../.qa-temp/gpu_session4
python fingerprint_poc.py <other_artifact_dir> # optional override
```

Needs: `vocals.wav`, `fg_vocals.wav`, `orig_audio.wav`,
`K2_ep.dense.dubbed.wav`, `K2_ep.dense.original.srt`,
`K2_ep.dense.sync_report.json` in the artifact dir. Runtime ~2–4 min on CPU
(dominated by per-clip YIN f0). Imports repo code via `sys.path.insert(0,'src')`
— no `src/` changes.

## Files

| file | what |
|---|---|
| `fingerprint_poc.py` | the POC script (~370 lines) |
| `fingerprint_table.md` / `fingerprints.json` | Part A per-line fingerprints |
| `frame_match_table.md` | Part B onset/offset deltas, worst first |
| `gap_table.md` | Part C inter-cue ambience |
| `restored_seg_0001.wav`, `restored_seg_0047.wav`, `restored_seg_0048.wav` | pitch-restored demo clips |
| `poc_report.md` | full results + honest verdict |
