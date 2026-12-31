# ISSUE-13 — cross-lingual speech-emotion-recognition (SER) research

Status: **research complete, partially acted on, reference only.** This folder exists so the
research document ISSUES.md item 13 ("Emotion detector research") refers to has somewhere to
live now that `pipeline/layer_pipeline/` has been deleted (Phase E of
`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, now itself gone — see `VERSIONS.md`'s 1.16.0
entry).

## What this is

`EMOTION_RESEARCH.md` (moved here verbatim from
`pipeline/layer_pipeline/v3.5.1/docs/EMOTION_RESEARCH.md`) compares candidate cross-lingual
speech-emotion models (`emotion2vec+`, `SenseVoiceSmall`, WavLM-dim variants, Whisper-based SER,
Qwen2-Audio) against the English-only `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`
and `superb/hubert-large-superb-er` detectors `layer_pipeline` started with, because those two
carry a documented cross-lingual bias when comparing Korean source audio against English dub
audio. It proposes a "Shared-Space Calibrated Emotion Metric" using cosine similarity between
multilingual embedding spaces instead of raw per-language feature deltas.

## What was actually acted on

The audeering wav2vec2-dims model this document critiques is the same one ported into
`src/autodub/audio/emotion_dims.py` during Phase C of the unification plan (as
`emotion_dims.py`'s own module docstring notes) — the cross-lingual bias this document
documents was a known, accepted limitation at port time, not a blocker, since `fuse_emotion`'s
priority-chain architecture (`src/autodub/emotion_fusion.py`) already treats the dims model as
an intensity-only signal, confidence-gated against SenseVoice's category call, rather than
trusting its raw valence number outright. The specific
"Shared-Space Calibrated Emotion Metric" (cosine similarity between `emotion2vec+`/SenseVoice
multilingual embeddings) was **not** implemented anywhere — it remains a research proposal, not
live code, in either `pipeline/layer_pipeline` or `src/autodub`.
