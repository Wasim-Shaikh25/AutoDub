# ISSUE-108 — intensity_corr regression (dubbed arousal range compressed)

**Status:** open — suspect mechanism identified, not yet fixed or verified.

## Symptom
QA `intensity_corr` fell monotonically across three pod sessions on the same 2-min
window: 0.70 → 0.48 → 0.25, while median dubbed speech got hotter (−29.2 → −24.9 → −22.9 dB).

## Hypothesis (from code read, unverified)
Two floors compress the rendered intensity range upward:
- `blend_emotion_intensity` (`src/autodub/emotion.py`): when `audio_v >= 0.62` the result
  is floored at 0.55 — loud input can never render calm.
- `tts/hybrid.py` expressiveness clamp: `mapped_exag = max(0.65, min(0.95, ...))` — exaggeration
  cannot go below 0.65, so quiet lines still get high-energy rendering.

As the mix runs hotter, more lines cross `audio_v >= 0.62`; both floors push the whole
distribution toward high intensity → measured arousal range shrinks → correlation dies
even if per-line ordering is preserved.

## To check
- Whether `audio_v` is measured on original audio (stable across sessions — would weaken
  this hypothesis) or on releveled in-pipeline audio.
- The 19+ standard-Chatterbox resynth repairs per run may flatten prosody further.
- loudnorm −23 LUFS floor may lift quiet lines post-render.

## Fix direction
Scale floors by measured range, or let low-intensity tags bypass the shout floor; verify
by `intensity_corr` on the next pod run's scoreboard.
