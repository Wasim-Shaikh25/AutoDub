# ISSUE-45 — Expressive emotion research (affect-curve transfer)

**Status**: research complete, not implemented
**Source**: `ISSUES.md` item 45

## What this is

The current emotion handling assigns one categorical label per line (happy/sad/angry/
etc.) — it cannot represent a line whose emotional intensity changes within itself, and
"naturalness" is currently scored by UTMOS, a generic audio-quality metric that doesn't
measure emotional appropriateness or timing.

`affect_curve_research.md` (copied here verbatim from
`pipeline/layer_pipeline/v3.x/v3.6/EMOTION_AFFECT_CURVE_RESEARCH.md` on
`feature/clean-versioning`, PR #77) contains the full research: a grounded-novelty
search that killed one candidate (multi-scale categorical emotion — already published,
not novel) before landing on the surviving idea — extracting a continuous
arousal/valence curve from the source Korean audio and transferring it onto the English
take via the pipeline's existing duration-preserving alignment machinery, fed into the
TTS decoder as a second FiLM-style conditioning channel.

It also documents a real gap found in that idea (proportional time-warping doesn't
handle Korean SOV vs. English SVO word-order differences), followed by a second
feasibility pass on existing tools: word-level emotion extraction and cross-lingual
word alignment are both solvable today from existing pieces in this codebase or
off-the-shelf libraries (FastAlign, awesome-align, SimAlign); reconstructing the
scattered aligned points into one smooth curve is the one genuinely open piece of
engineering work.

## Why this lives here and not in the pipeline

This has never been coded or tested. It is research output only — a proposed
mechanism, a kill test, and a suggested implementation order — so it belongs in the
registry, not wired into any real phase module, until someone actually builds and
validates it.

## Next step

Follow the "suggested implementation order" and "proposed kill test" sections in
`affect_curve_research.md`. Build and validate entirely within this folder first; only
port into `pipeline/layer_pipeline/` once the kill test passes.
