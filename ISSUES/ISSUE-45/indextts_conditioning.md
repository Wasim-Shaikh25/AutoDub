# ISSUE-45 §7.4 — making the affect curve a second conditioning channel on IndexTTS-2.5

Status: **design only** — no code touched in `src/` (per the ISSUES/ staging
rules this lands only after GPU validation of the kill test in §6). This note
records where the curve produced by `curve_reconstruct.py` would wire in, what
upstream IndexTTS2 already does with emotion conditioning, and the two
injection levels with their honest difficulty.

## What the pipeline already produces (the input side — all real, all verified)

- Per-word source dims — `word_emotion_extract.py` wraps
  `src/autodub/audio/emotion_dims.py::predict_emo_dim` over each
  `DialogueSegment.words` span (`models.py:46`, written by
  `stages/transcribe.py::_faster_whisper_transcribe:570-593` /
  `_whisperx_transcribe:533-547`). Verified on real ko audio in
  `out/ko_region_dims.json` (arousal range 0.49–0.82 across VAD islands).
- Cross-lingual word links — `word_align_poc.py` on LaBSE embeddings
  (SimAlign `itermax`/`mwmf`, ~0.96 mean recall on the built-in pair set).
- Continuous target curve — `curve_reconstruct.py`: `{t, arousal, valence,
  dominance}` on a 25 ms grid over `[0, target_duration]`, from
  irregular/out-of-order anchors.

## Where it would wire into `src/autodub` (the touch-points)

1. **`src/autodub/tts/base.py:11-25`** — `TTSBackend.synthesize(...)` gets a new
   keyword `affect_curve: dict | None = None` (payload = the
   `curve_reconstruct.py` output shape). Backends that can't consume it simply
   ignore it — same contract style as `temperature`/`target_duration` today.
2. **`src/autodub/stages/synthesize.py::_tts_job` (1089-1103)** — adds
   `"affect_curve": item.get("affect_curve")` to the job dict, alongside the
   existing `"emotion_ref"`/`"emotion_intensity"`/`"target_duration"` keys.
3. **`src/autodub/stages/synthesize.py` prepare step (`_prepare_line` →
   ~line 1013-1046)** — where `seg`, `prosody`, `speaker_ref`, `emotion_ref`
   are resolved per line. This is where the curve gets built per line:
   `seg.words` + `word_emotion_extract` (source side, needs vocals mono — the
   same `vocals_mono`/`vocals_sr` already passed to `_apply_acoustic_prosody`
   at line 994-1001) → `word_align_poc` links to the translated text
   (`seg.translated`) → `curve_reconstruct` onto `decision.target_duration`.
   Cost: one dims-model forward per word + one LaBSE forward per line —
   negligible next to TTS itself; both models already fit in the GPU budget
   (audeering ~1.2 GB fp32, LaBSE ~0.5 GB — offloadable between stages).
4. **`src/autodub/tts/indextts2.py::synthesize` (65-106)** — accepts the new
   kwarg and forwards it into `build_indextts_infer_kwargs` (114-155), which
   already follows the "probe the upstream signature" pattern
   (`_accepts(params, name)`): `affect_curve` would be passed only when the
   patched upstream `infer` accepts it — identical mechanism to today's
   `target_dur`/`duration_factor`/`emo_vector` handling, so an unpatched
   upstream degrades cleanly to current behaviour.
5. **`src/autodub/config.py`** — `affect_curve_transfer: bool = False`
   alongside `envelope_transfer` (line 118) and `use_line_emotion_ref`
   (line 159), off by default until the kill test passes.

## How IndexTTS2's emotion conditioning actually works (upstream `infer_v2.py`, verified)

`IndexTTS2.infer(spk_audio_prompt, text, output_path, emo_audio_prompt=None,
emo_alpha=1.0, emo_vector=None, use_emo_text=False, emo_text=None, ...,
**generation_kwargs)` → `infer_generator` per text segment:

- `emo_audio_prompt` → `SeamlessM4TFeatureExtractor` + `Wav2Vec2BertModel`
  (`self.extract_features`/`self.get_emb`) → `emo_cond_emb`, a **sequence**
  `[1, T_emo, D]` of semantic hidden states — emotion conditioning is already
  temporally structured upstream, not a single vector.
- `emo_vector` (8-dim: happy/angry/sad/afraid/disgusted/melancholic/surprised/
  calm — the exact map `autodub.emotion._INDEX_VECTORS` writes) →
  `normalize_emo_vec` → weighted sum over the `emo_matrix` basis →
  `emovec_mat` (a static vector alternative to the audio path).
- `self.gpt.merge_emovec(spk_cond_emb, emo_cond_emb, ..., alpha=emo_alpha)` →
  `emovec`, then `self.gpt.inference_speech(..., emo_vec=emovec, ...)`
  autoregressively generates mel codes → `speech_conditioning_latent` →
  `s2mel` CFM → BigVGAN.
- The loop re-derives `emovec` **per text segment** — the one place upstream
  already varies conditioning *within* an utterance (at phrase granularity,
  exactly the granularity Swiatkowski et al. showed works).

## The two candidate injection levels

### Level 1 — per-segment `emo_vector` sweep (kill-test condition C, buildable today)

Call `infer` once per phrase-sized text segment with a different `emo_vector`
(computed from the target curve's mean inside that phrase's span), then
concatenate. **Zero upstream changes** — uses only the already-wrapped
`emo_vector`/`emo_alpha`/`emo_audio_prompt` kwargs
(`build_indextts_infer_kwargs` already emits them when `_accepts` says so).
This *is* the research doc's condition C (phrase-level ablation control) and
doubles as the smoke test that curve → per-segment-vector plumbing works
before any forking.

### Level 2 — frame-level FiLM channel (the actual new mechanism; needs an upstream patch)

`affect_curve` = `[T, ≥2]` grid (arousal, valence; dominance optional). A small
FiLM head `MLP([a_t, v_t, d_t]) -> (γ_t, β_t)` modulates the conditioning the
decoder sees at each timestep. Two sub-sites, in order of recommendation:

- **(a) s2mel/CFM stage (preferred).** Modulate `speech_conditioning_latent`
  per mel frame: `h_t = γ_t ⊙ h_t + β_t`. The s2mel flow-matching stage owns
  fine prosody/timing detail at frame rate — the natural place for an
  intensity contour, mirroring Emo-FiLM (arXiv:2509.20378) which FiLM-s an
  intensity signal into a diffusion/flow TTS decoder. Patch point:
  `UnifiedVoice`/`s2mel.models['cfm'].estimator` input where
  `speech_conditioning_latent` is consumed.
- **(b) GPT stage.** Index a time-varying `emovec_t` inside
  `inference_speech`'s AR loop — e.g. `emovec_t = base_emovec + FiLM(curve_t)`
  at generated-token position `t`, mapped token-position → line-time via the
  known mel-token rate (`max_mel_tokens`, `stop_mel_token` cadence). Captures
  coarser prosodic moves (where emphasis lands) but is the harder patch: the
  AR loop's conditioning is set once per call upstream.

The curve grid (25 ms) needs resampling to whichever frame rate the chosen
site runs at — a one-line `np.interp`/`F.interpolate`, same warp style as
`envelope.py`'s existing `np.interp` proportional warp.

## What the curve replaces vs. complements

- Keeps `emo_audio_prompt` (the line's own Korean vocal) — timbre/style anchor.
- Keeps `emo_vector`/`emo_alpha` — the *global* level the curve modulates
  around (curve could literally re-scale `emo_alpha` over time as Level-1.5:
  per-segment α = curve mean in that segment — another no-fork fallback).
- Replaces nothing in `envelope.py`: post-hoc RMS-envelope transfer is a
  loudness DSP step that stays complementary — the curve steers *generation*,
  the envelope steers *output loudness*. Kill test keeps both so any measured
  gain is attributable to generation-side conditioning, not louder output.

## Verification path before any `src/` change

`kill_test.py` §6: A (flat prompt) vs B (curve FiLM) vs C (Level-1 phrase
sweep). C is buildable now; B needs the Level-2 patch on a GPU pod
(`RUNPOD_GUIDE.md` flow: `INSTALL_INDEXTTS=true` image, weights at
`/workspace/models/indextts2`, `autodub dub --tts indextts2`). If B doesn't
beat A and C on the timestamp-anchored arc-match, the mechanism is falsified
and nothing ports — per the research doc's own stop rule.

## The instruction channel — `emo_text` (owner directive, complementary)

Upstream IndexTTS-2's `infer()` also accepts `use_emo_text`/`emo_text`: a
natural-language emotion description ("speak this in suppressed anger",
"laugh through it") produced per-line by the LLM from context — no label
lists, no cue tables, exactly the owner's "everything comes from AI" rule.
`src/autodub/tts/indextts2.py::_build_infer_kwargs` is signature-gated
(`_accepts`), so wiring it is adding the two kwargs — the cheapest possible
emotion channel and the **first GPU POC** in any batch run.

Three complementary channels, by granularity:

| Channel | Granularity | Cost | Status |
|---|---|---|---|
| `emo_text` instruction | per-line direction from LLM | ~2 lines to wire | **first POC — cheapest** |
| Paralinguistic tags (Turbo `[laugh]`/`[sigh]`) | inline word-point | built, flag off + web-unreachable (F-069) | flip flag + validate |
| **Affect curve** (this doc) | continuous, source-anchored | FiLM patch | the differentiator — kill test decides |

The instruction channel answers *what emotion*; only the curve answers
*where it rises and falls* — that's what the kill test is actually measuring
(condition D: `emo_text` alone would isolate this even better than A; worth
adding as a fourth condition since `emo_text` may land first anyway).
