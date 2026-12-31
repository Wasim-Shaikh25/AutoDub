# ISSUE-45 — expressive emotion / affect-curve-transfer research

Status: **research complete, not implemented.** This folder exists so the research document
ISSUES.md item 45 ("Expressive emotion research") refers to has somewhere to live now that
`pipeline/layer_pipeline/` has been deleted (Phase E of
`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, now itself gone — see `VERSIONS.md`'s 1.16.0
entry). `UNIFICATION_PLAN.md` section 4 named this document explicitly as the one confirmed
research-only item found in its whole capability review.

## What this is

`EMOTION_AFFECT_CURVE_RESEARCH.md` (moved here verbatim from
`pipeline/layer_pipeline/v3.x/v3.6/EMOTION_AFFECT_CURVE_RESEARCH.md`) proposes transferring a
continuous arousal/valence curve from the source Korean audio onto the English dub — not just
one categorical emotion label per line — reusing the duration-preserving time-warp machinery
already built for RMS energy-envelope transfer, fed into the TTS decoder as a second
FiLM-style conditioning channel. IndexTTS-2.5 (ISSUES.md item 49) is named as the natural
backend candidate since it already accepts dual-prompt conditioning.

The document's own header states plainly: **"research complete, not implemented... nothing in
this file has been coded or tested."** It covers the problem statement, a surviving candidate
mechanism, a rejected alternative, the Korean/English word-order gap, a feasibility breakdown
(word-level extraction vs. cross-lingual alignment vs. curve reconstruction), a proposed kill
test, and a suggested implementation order.

## Current state in `src/autodub`

Nothing in this document has been implemented. The one piece of machinery it assumes exists —
a duration-preserving RMS-energy time-warp — is real and already shipped as
`src/autodub/audio/envelope.py:transfer_intensity_envelope` (confirmed ahead of
`pipeline/layer_pipeline`'s own equivalent per `UNIFICATION_PLAN.md` section 1.6). IndexTTS-2.5
itself is live as `src/autodub/tts/indextts2.py` (`IndexTTS2Backend`), but its dual-prompt
conditioning and GPU-verified inference remain open per ISSUES.md item 49 — the specific
FiLM-style continuous-curve conditioning channel this document proposes has no code anywhere.
A future implementer should start from this document's feasibility breakdown rather than
re-deriving it.
