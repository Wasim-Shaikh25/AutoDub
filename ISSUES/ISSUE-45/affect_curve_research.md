# Affect-Curve Transfer: Research Findings for Future Implementation

Status: **research complete, not implemented.** This document captures a grounded-novelty
search plus a follow-up feasibility search, done 2026-12-31, so a future pass can build
this without re-deriving the research. Nothing in this file has been coded or tested.

## 1. The problem this targets

The pipeline's current emotion handling assigns **one categorical label per line**
(happy/sad/angry/fearful/neutral/etc.), chosen once, from either acoustic voting
(WavLM-large-dim arousal/dominance/valence) or a topic/text-polarity override (item 43,
"sad/death lines never sound happy"). This cannot represent a line whose emotional
intensity changes *within* itself — a line that starts calm and ends furious gets one
flat label for its whole duration. "Naturalness" is also currently scored by UTMOS, a
single scalar that measures generic audio quality, not emotional appropriateness or
whether an intensity shift lands at the right place.

## 2. The proposed mechanism: affect-curve transfer

Instead of transferring only a duration-preserving RMS **energy** envelope from the
source Korean line onto the English take (already built, already in production use),
also extract and transfer a **continuous arousal/valence curve**:

1. Run the existing continuous-dimensional emotion extractor (the same family as the
   current WavLM-dim classifier, kept continuous instead of voted into one category)
   over the source Korean line's audio, producing a time-series curve, not one value.
2. Time-warp that curve onto the English take's timeline using the **same
   duration-preserving alignment machinery already built** for RMS energy-envelope
   transfer — this is a signal-agnostic warp; the existing pipeline already proves the
   warp mechanism works for one signal (energy), so carrying a second curve (affect)
   through the same warp needs no new alignment infrastructure, only a new extractor and
   a new conditioning injection point.
3. Feed the warped curve into the TTS decoder as a **second FiLM-style conditioning
   channel**, alongside (not replacing) the existing emotion-reference-audio prompt.
   IndexTTS-2.5 (item 49, already scaffolded in this codebase, not yet default) is the
   natural candidate backend, since it already accepts a dual-prompt structure
   (speaker-identity prompt + emotion-reference prompt) that a second conditioning
   channel would extend naturally.

### Why this is reachable only by inference, not already published

- Continuous, sub-utterance emotion intensity control via FiLM-style decoder
  conditioning is established (Emo-FiLM, arXiv:2509.20378) — but only for
  **monolingual, text-predicted** intensity, not audio extracted from a different
  source language and time-warped across a translation.
- Cross-lingual prosody transfer in dubbing is established at **phrase granularity**
  (Swiatkowski et al., arXiv:2306.11662: phrase-level prosody transfer beats
  utterance-level by +6.2% MUSHRA) — but nobody combines this with frame-level,
  source-anchored continuous affect curves.
- These two literatures (TTS controllability vs. automatic dubbing) have not been cited
  together, as far as this search found.
- **Why the gap exists, with valid reasons** (not just "nobody tried"): (1) frame-level
  dense conditioning only became practical once diffusion/flow TTS decoders replaced
  autoregressive ones — a stale constraint, now resolved; (2) the field's standard
  metrics (UTMOS, MUSHRA) are single scalars per clip, so no benchmark rewards getting
  the *timing* of an intensity shift right — a wrong-proxy-metric problem, which is also
  why this codebase's own tooling can't currently evaluate this either.

### Rejected alternative (killed immediately, for the record)

Multi-scale categorical emotion control (global + utterance + syllable-level strength)
was considered first and killed at the prior-art step: MsEmoTTS (arXiv:2201.06460),
ED-TTS (arXiv:2401.08166), and a 2024 flow-matching paper (arXiv:2412.12498) already do
exactly this. Not novel, not worth building as "new."

## 3. The word-order problem (a real, load-bearing gap in the idea above)

A **proportional, whole-line time-warp** (the same style as the existing energy
transfer) preserves relative *position* within the line, not word alignment. Korean is
SOV, English is SVO — word order genuinely differs. If the Korean line's emotional peak
occurs on a specific word near the end of the sentence, but the English translation
reorders that word to the middle (ordinary grammar, not a translation bug), a
proportional stretch places the peak at the wrong relative time in the English line —
right line, right overall shape, wrong word.

This is a **gap**, not solved by step 2 above. It needs word-level anchoring, not
whole-line stretching, to actually land correctly.

## 4. Feasibility: what already exists for word-level anchoring (second research pass)

Three sub-problems, each researched separately:

### 4a. Word-level emotion/prosody extraction on the source side

No pre-packaged "per-word arousal/valence tagger" exists as a drop-in model. But this
codebase already has both pieces needed to assemble one:

- **WhisperX / faster-whisper** (already used in this pipeline) produces **word-level
  timestamps** for free.
- The existing **continuous WavLM-dim arousal/valence extractor** (already run per-line)
  can be run on each word's own time-span instead of the whole line.

Combining these two existing, already-integrated components gives a real per-word
emotion signal with **no new model** required. Prosodic-prominence research
(ScienceDirect, prominence-feature SER work, ~82% accuracy mapping prominence to
arousal/valence) supports that word-level prominence genuinely carries emotional
information, so this isn't a shot in the dark.

**Verdict: assemble-able today from existing pieces.** Not pre-packaged, but not R&D
either.

### 4b. Cross-lingual word alignment (the fix for the word-order problem in §3)

**Fully solved, off-the-shelf, mature.** This is NOT a research gap:

- **FastAlign** (https://github.com/clab/fast_align) — the standard statistical
  aligner. A 2026 paper, "Is Prosody Lost in Translation?" (arXiv:2608.27848), uses
  FastAlign for exactly this purpose — aligning words across languages to measure
  prosody correspondence — reporting 82.2% alignment precision.
- **awesome-align** (https://aclanthology.org/2022.emnlp-main.244.pdf) — neural,
  fine-tunable, beats FastAlign on at least one published benchmark.
- **SimAlign** — zero-shot, no training data needed, works off multilingual embeddings
  directly.

Any of these integrates as a library call against the existing Korean source text and
the LLM-produced English translation (Qwen2.5-7B, already in this pipeline) — no new
research needed, pick one and call it.

### 4c. Reconstructing the scattered cross-lingual anchor points into one smooth curve

This is the **one piece that is genuine engineering work, not research** — and the one
piece still open:

- No published pipeline does the exact chain "extract per-word → align cross-lingually →
  smooth into a continuous target curve." The closest real precedent is Amazon Science's
  "Cross-lingual Prosody Transfer for Expressive Machine Dubbing" (arXiv:2306.11658),
  which transfers prosody representations across languages/speakers for dubbing, but at
  a coarser granularity than per-word anchors.
- Industry dubbing tools (ElevenLabs Dubbing, Deepdub, etc.) describe "prosody transfer"
  in blog-level marketing language, structurally similar to "extract → translate → map →
  generate," but publish no technical detail on whether their mapping step is
  word-anchored-then-smoothed or something cruder.
- The actual math for this step is standard and well-understood — **monotonic cubic
  spline interpolation** or **Gaussian-process regression** over irregularly-spaced
  anchor points — it just hasn't been assembled for this specific use case anywhere
  published. This is implementation work with known tools, not an open research question.

## 5. Overall feasibility verdict

| Piece | Status |
|---|---|
| Whole-line affect-curve transfer (§2) | Novel combination, no exact prior art, grounded in established adjacent work |
| Word-order problem (§3) | Real, unaddressed gap in §2 as stated |
| Word-level source emotion extraction (§4a) | Assemble-able today from existing pipeline components (WhisperX word timestamps + existing continuous emotion extractor) |
| Cross-lingual word alignment (§4b) | **Solved, off-the-shelf** (FastAlign / awesome-align / SimAlign) |
| Scattered-points-to-curve reconstruction (§4c) | Genuine engineering work remaining; standard math (spline/GP interpolation), not pre-packaged for this use case |

**Net assessment**: this is mostly buildable from existing open components today. Two of
three word-level sub-problems are solved by tools already available or already in this
stack. The one real remaining design-and-build task is §4c — the curve reconstruction
step — plus the decoder-conditioning integration itself (extending IndexTTS-2.5's
dual-prompt call to accept a second FiLM-style channel), which is new wiring on top of
an existing, already-scaffolded backend (item 49), not new model research.

## 6. Proposed kill test (falsification criterion, before investing further)

Take ~30 Korean lines with a known in-line intensity arc (not flat). Synthesize each
three ways:
- **(A)** current pipeline (one emotion-reference prompt, no curve) — baseline.
- **(B)** affect-curve-conditioned IndexTTS-2.5, built per §2–§4 above.
- **(C)** phrase-level-only transfer (Swiatkowski-style) — ablation control, isolates
  whether word-level anchoring actually matters over simpler phrase-level transfer.

Have blind raters score, per line, whether the emotional intensity shift lands at the
same **timestamp and direction** as the Korean original — a binary, timestamp-anchored
judgment, not a global MOS/naturalness score (the field's usual proxy metrics would not
even detect this effect, per §2's PRIOR ART analysis).

**Falsified if**: condition B does not measurably beat both A and C on this
timestamp-anchored arc-matching score — e.g. no statistically significant improvement,
or raters can't reliably locate the intended shift point better than chance. That would
mean the frame-level curve either isn't audibly reproduced by the decoder, or doesn't
survive the TTS model's own prosody prior, and the mechanism should be abandoned rather
than tuned further.

## 7. Suggested implementation order, if/when this is picked up

1. §4a: wire per-word continuous emotion extraction using existing WhisperX timestamps +
   existing WavLM-dim extractor. Pure addition, no decoder changes, testable in
   isolation against real audio with no TTS integration yet.
2. §4b: integrate FastAlign (simplest, has direct precedent in the cited 2026 paper) to
   map source-word emotion values onto target words. Testable in isolation — inspect the
   alignment output on real translated lines before building anything downstream.
3. §4c: build the spline/GP smoothing step over the aligned (possibly out-of-order)
   anchor points, producing one continuous target-side curve. This is where to spend
   real design time — try the simplest option (monotonic cubic spline) first, only move
   to Gaussian-process regression if the spline result is visibly wrong on real data.
4. Decoder integration: extend IndexTTS-2.5's existing dual-prompt mechanism to accept
   the curve from step 3 as a second conditioning channel.
5. Run the kill test (§6) before claiming this improves anything. If it fails, stop —
   per the novelty-search's own rule, "nothing survived" is a valid and honest outcome.

## Sources

- MsEmoTTS — https://arxiv.org/pdf/2201.06460
- ED-TTS — https://arxiv.org/pdf/2401.08166
- Emo-FiLM — https://arxiv.org/html/2509.20378v1
- Phrase-level cross-lingual prosody transfer (Swiatkowski et al.) — https://arxiv.org/pdf/2306.11662
- Cross-lingual Prosody Transfer for Expressive Machine Dubbing (Amazon Science) — https://arxiv.org/pdf/2306.11658
- "Is Prosody Lost in Translation?" (FastAlign for cross-lingual prosody alignment) — https://arxiv.org/pdf/2608.27848
- awesome-align — https://aclanthology.org/2022.emnlp-main.244.pdf
- fast_align — https://github.com/clab/fast_align
- Prominence features for word-level SER — https://www.sciencedirect.com/science/article/abs/pii/S1051200417302439
- XEmoRAG — https://arxiv.org/pdf/2508.07302
- Zero-shot cross-lingual emotion transfer — https://arxiv.org/html/2310.03963v1
- Dub-S2ST — https://arxiv.org/html/2505.20899v1
- Joint multi-scale cross-lingual speaking style transfer — https://arxiv.org/pdf/2305.05203
