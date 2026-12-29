# AutoDub architecture

The canonical dub path is the **layering pipeline** in `src/autodub/layering/`, following the v3.2 reference behaviour. The CLI (`autodub dub`) and the Web UI both call `DubPipeline`, which runs that path unless `pipeline_mode=legacy`.

Lip-sync is not part of this system.

## Stages

1. **Separate** — FFmpeg extracts the soundtrack. Demucs `htdemucs` writes `vocals.wav` and `bgm.wav` (`no_vocals`). The background stem stays intact for the final mix.
2. **Extract lines** — Subtitle cues own their windows. Each cue is checked for speech on the vocals stem. A cue with no speech underneath (on-screen text, a message) is skipped and the evidence is logged. Quiet real speech is kept. Intelligible speech with no subtitle is transcribed and dubbed at its original level. Overlapping speakers stay separate lines; they are only mixed together where they overlap.
3. **Voice lock** — Lines are clustered into characters from speaker voiceprints (ECAPA when SpeechBrain is installed, otherwise a compact F0/spectral embedding). Gender and age vote across F0, a classifier when available, and same-speaker consistency. Ambiguous evidence does not flip a label. Each character gets one synthetic anchor matched to gender, age, and F0. The assignment is stored in `voice_bank.json` so a locked character keeps the same voice across a season. Two characters in the same scene do not share a voice. Low-confidence lines fall back to the nearest known character.
4. **Translate and gate** — If the subtitles are already in the target language they are used as the dub text. Otherwise each line is translated. LLM verification is on by default (`--llm-verify` / `--no-llm-verify`). `--one-shot-llm` still loads a local instruct model for translation.
5. **Synthesize, rewrite, place** — Chatterbox-Turbo is used for English targets. Every other Chatterbox language uses the multilingual model. The clone prompt is the character's locked synthetic anchor. Round 0 tries the reference text. Later rounds rewrite only when timing or back-ASR still fails. Each rewrite must pass the 3-layer meaning gate: hard-fact invariants, similarity, and a judge verdict (`faithful` / `context-equivalent` / `rejected`). Names are derived from the reference text. Timing is never fitted by stretch or pitch shift. The end-timing target is ±150 ms. A spoken line is never dropped or silenced. Loudness uses a 2-pass calibration. Gender votes across F0, autocorrelation, and spectral centroid; the 160–185 Hz band does not flip on F0 alone.
6. **Mix and compare** — The mix is `no_vocals + dubbed_fg` only. There is no murmur bed built from the original vocals. Residual `mix − dubbed_fg − no_vocals` is measured to catch a source-language leak. `--audio-only` skips the video mux. The metadata comparator writes a per-line original-vs-dub scorecard.

## Invariants

- `stretch_factor` is always `1.0`.
- `pitch_shift_semitones` is always `0.0`.
- A timing miss is rewritten, not stretched.
- The final mix never reintroduces original dialogue.

## Language routing

`src/autodub/languages.py` maps source and target codes for Whisper, NLLB, Edge-TTS anchors, and Chatterbox Multilingual. Source and target language are selectable in the CLI and the Web UI. Nothing in the layering path is hardcoded to one show, clip, or language pair.

## Runtime

Heavy stages stay on a single GPU and run sequentially, as in the reference scripts. TTS loads once. Each line is an independent unit so a later change can parallelise without rewriting the gates. This PR does not add chunking, worker planning, or runtime targeting. Transient errors retry with a bound. The sync report records total elapsed time.

The published Docker image leaves `INSTALL_INDEXTTS=false`. Chatterbox is the default cloner for the layering pipeline. IndexTTS2 remains an optional extra install for anyone who still wants that backend.

## Legacy path

The older six-stage stretch/pitch/ambient-bed pipeline remains in `src/autodub/stages/` for unit tests of those modules. It is not the default CLI or Web UI path. Set `AUTODUB_PIPELINE_MODE=legacy` only if you need that older path.
