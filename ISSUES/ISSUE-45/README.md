# ISSUE-45 — expressive emotion / affect-curve-transfer research

Status: **§7 implementation pass under way — §4a, §4b, §4c proven runnable on
real audio (CPU + local model); §7.4 conditioning is design-only; §6 kill test
is a runnable skeleton pending GPU.** All work is confined to this folder —
nothing in `src/` or `tests/` is touched, per the ISSUES/ staging rules.

## What this is

`EMOTION_AFFECT_CURVE_RESEARCH.md` proposes transferring a continuous
arousal/valence curve from the source Korean audio onto the English dub — not
just one categorical emotion label per line — ending in a FiLM-style
conditioning channel on IndexTTS-2.5. Its §7 gives the build order; the files
here execute that order. Per that doc's own rule: if the §6 kill test fails,
the mechanism is abandoned and nothing ports — "nothing survived" is a valid
outcome.

## Files (research doc §7 order)

| # | File | What it does | Status |
|---|------|--------------|--------|
| §4a | `word_emotion_extract.py` | Per-word (arousal, valence, dominance) from audio + word timestamps | **proven on real audio, CPU** |
| §4b | `word_align_poc.py` | Cross-lingual word alignment (SimAlign on LaBSE + a self-contained port) | **proven; quality measured below** |
| §4c | `curve_reconstruct.py` | Irregular/out-of-order anchors → smooth continuous target curve (PCHIP / GP / linear) | **proven (synthetic self-test + real anchors)** |
| §7.4 | `indextts_conditioning.md` | Design note: curve → second FiLM channel on IndexTTS-2.5, with concrete touch-points | **design only — needs upstream patch + GPU** |
| §6 | `kill_test.py` | 3-condition falsification harness (flat / curve / phrase-level), blind rating sheet, objective autoscore | **runnable skeleton; synthesis GPU-gated** |
| — | `make_words_fixture.py` | words.json builder (SRT→even-split or VAD islands) for local runs without WhisperX | helper |
| — | `out/` | Generated fixtures/results — gitignored scratch space | — |

## §4a — per-word continuous emotion extraction: PROVEN

`word_emotion_extract.py` runs `audio/emotion_dims.py`'s audeering
wav2vec2-dims model (arousal/dominance/valence, continuous — same family the
research doc names) over each word's time-span, padding short words to the
model's own 150 ms floor. CLI:

```
PYTHONPATH=src python ISSUES/ISSUE-45/word_emotion_extract.py <wav> <words.json> [--backend auto|model|acoustic] [--out out.json]
```

Verified (this machine, CPU, model downloaded once from HF then
`HF_HUB_OFFLINE=1`):

- **English dub of the dash GPU artifact** (`out/dash_en_dub.wav`, 77
  SRT-derived word windows): `out/en_word_dims.json` — arousal range
  0.289–0.799, meaningful *within-line* variation (e.g. "…hunting **with**
  friends": `with`=0.674/valence 0.747 vs `friends`=0.475), zero
  neutral-fallbacks.
- **Korean source audio** (`out/dash_ko.wav` extracted from
  `dash_128_150s.mp4`, 32 VAD speech islands as window proxies — no Korean
  transcript exists in the kept artifacts): `out/ko_region_dims.json` —
  arousal range 0.489–0.819, zero neutral-fallbacks.
- `--self-test` (synthetic 4-word rising-energy clip): acoustic backend ranks
  the loud word highest (0.855 vs 0.295); the dims model's arousal does **not**
  track raw loudness on synthetic tones — expected, it's trained on real
  speech, recorded here so nobody mistakes it for a bug.

Caveats carried forward: (1) `DialogueSegment.words` is the production input —
faster-whisper/whisperx aren't installed on this box, so fixtures come from
`make_words_fixture.py` (documented approximations); (2) per ISSUE-13's
documented cross-lingual bias of the audeering model, arousal is the trusted
dim — valence is English-biased and the acoustic fallback emits
`valence=null`/`dominance=null` rather than fabricate them.

## §4b — cross-lingual alignment: PROVEN (SimAlign), FastAlign not attempted

`word_align_poc.py` runs real `simalign` 0.4 (`pip install simalign` —
installed, `SentenceAligner` on cached `sentence-transformers/LaBSE`,
token_type=bpe, methods `mai`) plus `--aligner mini`, a dependency-free port of
the same method (verified **byte-identical** links to the package on all 8
pairs). transformers 4.57's `_patch_mistral_regex` makes an HTTP call even for
cached models under `HF_HUB_OFFLINE=1`; `_resolve_model()` resolves the local
snapshot dir first — recorded because it will bite the port too.

Results on the built-in set (2 real pairs from `post2_ledger_v35.json` +
6 constructed pairs targeting ko SOV → en SVO reorder) —
`out/align_report_simalign.json`, `out/align_report_mini.json`:

- Mean recall on annotated expected links: **itermax 0.958, mwmf 0.958,
  inter 0.885**. itermax is the right default — the extra links it adds over
  `inter` are mostly correct multi-attachments (e.g. `나가!`→Get+out).
- **Reorders land correctly** — the actual thing §3 of the research doc
  worried about: `갔어→went`, `마→don't`, `몰라→don't/know`,
  `그랬는지→did/that` in a 10-word embedded-clause sentence.
- **Known weakness, documented honestly:** idiomatic paraphrases.
  `엄마가 보고 싶어 → "I miss my mom"` scores 0.33–0.67 — `싶어` ("want")
  attaches to "I", and `보고` ("see")→"miss" only under the relaxed matchers.
  When the LLM translation is non-literal, expect one-word holes — the
  smoothing step (§4c) is the mitigation, plus a possible LLM-literal-gloss
  fallback if it proves frequent on real lines.
- Unaligned target words legitimately produce **sparse anchors** (verified in
  the kill-test plan run: inserted words "We"/"our" → no source anchor) —
  §4c interpolates across them; that is the designed behavior, not a defect.

FastAlign (the doc's stated fallback) needs a C++ build (`clab/fast_align`);
skipped on Windows — SimAlign's measured quality made the fallback unnecessary
for the POC. awesome-align needs a fine-tuning pass, also noted-not-attempted.

## §4c — curve reconstruction: PROVEN

`curve_reconstruct.py` — anchors `(t_mid, {arousal,valence,dominance}, weight)`
→ uniform 25 ms-grid curve. Methods: `pchip` (doc's simplest-first default),
`gp` (sklearn RBF+WhiteKernel — installed locally), `linear` baseline.

`--self-test` (no GPU): known late-peak curve → 9 noisy out-of-order anchors →
reconstruction RMSE linear 0.100 / pchip 0.117 / **gp 0.057**, peak-position
error ≤ 0.05 s for all; sparse-3-anchor stays bounded; output order-invariant.

**Honest finding for the port:** GP beat PCHIP on *noisy* anchors (0.057 vs
0.117 RMSE) — PCHIP interpolates exactly through noisy knots; the GP's
WhiteKernel absorbs the noise. The doc said "move to GP only if the spline is
visibly wrong" — on real anchors from a real extractor, noise is guaranteed;
plan to ship `gp` (or pchip-on-smoothed-anchors) as the default, not linear
pchip. Verified on the real run too: `kill_test.py plan` produces a 7-anchor
curve over the real dash line (`out/kt/plan.json`, `curve_gp.json`), and the
77-word extractor output feeds it directly (`out/en_arousal_curve.json`).

## §7.4 — conditioning: DESIGN ONLY

`indextts_conditioning.md` records the verified upstream IndexTTS2 internals
(`infer_v2.py`: `emo_audio_prompt`→`emo_cond_emb` sequence →
`merge_emovec` → `inference_speech`) and the two injection levels:

- **Level 1** — per-phrase `emo_vector`/`emo_alpha` sweep: zero upstream
  changes; IS the §6 condition-C ablation. Buildable today.
- **Level 2** — frame-level FiLM on `speech_conditioning_latent` at the s2mel
  stage (preferred) or per-token `emovec_t` in the GPT AR loop. Needs an
  upstream patch — explicitly what the kill test exists to justify before
  building.

Autodub touch-points named in the doc: `tts/base.py` synthesize kwarg,
`synthesize.py::_tts_job` + `_prepare_line`, `indextts2.py::
build_indextts_infer_kwargs` `_accepts` pattern, `config.py` flag.

## §6 — kill test: RUNNABLE SKELETON

`kill_test.py` subcommands all run locally now:

- `plan --manifest …` — runs the real §4a→§4b→§4c chain per line, emits target
  curves + `t*` (the timestamp anchor). Verified end-to-end on a real dash
  line (`out/kt/plan.json`, t*=1.3 s, 5/7 words anchored).
- `synthesize` — emits A/B/C job specs; A/C executable on the existing
  backend (still GPU-gated — honestly reported "pending-gpu" locally), B
  carries `blocked-needs-upstream-patch` with the required change named.
  Per-phrase C jobs get curve-derived `emotion_intensity` (0.619 vs 0.557 on
  the demo line — the curve genuinely differentiates).
- `sheet` — blind rating sheet (CSV + HTML) with seeded shuffled A/B/C order
  and a separate `_key.json`. Raters answer the binary timestamp-anchored
  question ("shift inside ±0.35 s window? direction match?"), per §6.
- `score` — per-condition arc-match rate + exact-McNemar B-vs-A / B-vs-C and
  the pass/falsify verdict per the doc's rule.
- `autoscore` — objective pre-screen: re-extract each synthesized output's own
  affect curve (VAD islands as windows) and compare peak position vs the
  intended curve. `--self-test` proves the loop end-to-end: synthetic
  rising-arc take → intended t*=2.55 s, measured 2.525 s, hit=True.

## GPU / RunPod status

- RunPod MCP server: `mcp_list_tools("runpod")` fails — server down, unused.
- GPU-gated pieces: IndexTTS-2.5 real synthesis (conditions A/B/C audio),
  faster-whisper/whisperx word timestamps (CPU-feasible but uninstalled here),
  and the Level-2 FiLM patch itself. Everything else is CPU-verified.
- Pod path (per `RUNPOD_GUIDE.md`): `INSTALL_INDEXTTS=true` image →
  `/workspace/models/indextts2` → the same scripts run with
  `PYTHONPATH=src python ISSUES/ISSUE-45/*.py` on the pod; LaBSE + audeering
  weights cache into `HF_HOME=/workspace/models/hf`.
- Per the repo AGENTS.md RunPod rules (≤$1/pod, batch GPU work, video artifact
  required): the kill-test synthesis should ride along with other GPU-unverified
  `ISSUES.md` items in one pod session, and should render a muxed comparison
  clip (A/B/C side by side against the source line) — not just `ratings.csv`.

## Original context (unchanged from the research pass)

The prior README section stands: `src/autodub/audio/envelope.py::
transfer_intensity_envelope` is the real shipped warp machinery the §2
mechanism extends, and `src/autodub/tts/indextts2.py` is the scaffolded
backend the §7.4 channel would extend. What changed since: per-word dims,
cross-lingual links, and the smoothed target curve now exist and are measured
on real audio in `out/` — the "genuine engineering work" pieces §4a/§4b/§4c
are no longer unproven.
