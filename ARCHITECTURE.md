# AutoDub architecture

The canonical dub path is the **layering pipeline** in `src/autodub/layering/`, following the v3.2 reference behaviour. The CLI (`autodub dub`) and the Web UI both call `DubPipeline`, which runs that path unless `pipeline_mode=legacy`.

Lip-sync is not part of this system.

## Stages

1. **Separate** — FFmpeg extracts the soundtrack. Demucs `htdemucs` writes `vocals.wav` and `bgm.wav` (`no_vocals`). The background stem stays intact for the final mix.
2. **Extract lines** — Subtitle cues own their windows. Each cue is checked for speech on the vocals stem. A cue with no speech underneath is skipped. A cue with speech underneath is also skipped when that speech does not match the cue text: source ASR is translated into the cue language and compared by semantic and timing alignment. All-caps is only a weak extra signal, because many scripts have no case. Consecutive fragments merge by script punctuation, gap, and speaker continuity. Quiet real speech is kept. Intelligible speech with no subtitle is transcribed and dubbed at its original level. Overlapping speakers stay separate lines; they are only mixed together where they overlap.
3. **Voice lock** — Lines are clustered into characters from speaker voiceprints. Each new episode matches those characters against the show registry in `shows/<show_id>/characters.json` before anyone new is registered. A match needs cosine similarity ≥ 0.82, the same gender, and an F0 gap of at most 40 Hz. Scores between 0.70 and 0.82 are logged and rejected. A new character is auto-registered with a voice that matches gender and age and does not collide with a voice already used in the show. Locked voices stay fixed. Merge candidates are logged and never auto-merged.
4. **Translate and gate** — If the subtitles are already in the target language they are used as the dub text. Otherwise each line is translated. LLM verification is on by default (`--llm-verify` / `--no-llm-verify`). `--one-shot-llm` still loads a local instruct model for translation.
5. **Synthesize, rewrite, place** — Chatterbox-Turbo is used for English targets. Every other Chatterbox language uses the multilingual model. The clone prompt is the character's locked synthetic anchor. Round 0 tries the reference text. Later rounds rewrite only when timing or back-ASR still fails. Each rewrite must pass the 3-layer meaning gate: hard-fact invariants, similarity, and a judge verdict (`faithful` / `context-equivalent` / `rejected`). Names are derived from the reference text. Timing is never fitted by stretch or pitch shift. The end-timing target is ±150 ms. A spoken line is never dropped or silenced. Loudness uses a 2-pass calibration. Gender votes across F0, autocorrelation, and spectral centroid; the 160–185 Hz band does not flip on F0 alone.
6. **Mix and compare** — The mix is `no_vocals + dubbed_fg` only. There is no murmur bed built from the original vocals. Residual `mix − dubbed_fg − no_vocals` is measured to catch a source-language leak. `--audio-only` skips the video mux. The metadata comparator writes a per-line original-vs-dub scorecard.

## Invariants

- `stretch_factor` is always `1.0`.
- `pitch_shift_semitones` is always `0.0`.
- A timing miss is rewritten, not stretched.
- The final mix never reintroduces original dialogue.

## Per-show reference dataset

Every episode of a show reads and writes `shows/<show_id>/` (`--show-id`, `--show-dir`). Schema version 1:

| File | Contents |
| --- | --- |
| `manifest.json` | Show id, languages, schema version, match thresholds |
| `characters.json` | Character registry: id, display name, embedding centroid, gender/age with evidence, anchor voice, lock flag, sample paths, first-seen episode and line ids |
| `glossary.json` | Names and terms with fixed target spellings and TTS respellings |
| `translations.jsonl` | Source subtitles/transcripts and final translations |
| `rewrites.jsonl` | Rewrite notes: reason, target vs achieved duration, justification, verdict |
| `notes.jsonl` | Human notes |
| `lines.jsonl` | Per-line timing, syllables, pauses, F0, gender/age, RMS, emotion, meaning scores, back-ASR, character and voice |
| `events.jsonl` | Match, ambiguous reject, register, and merge-candidate decisions |
| `samples/` | Reference vocal clips |

New episodes use the glossary and earlier translations as context. The compare stage checks the new episode against this dataset as well as against its own source audio: the same character keeps the same voice and a similar F0, and glossary terms stay spelled and pronounced consistently.

## Language routing

`src/autodub/languages.py` maps source and target codes for Whisper, NLLB, Edge-TTS anchors, and Chatterbox Multilingual. Source and target language are selectable in the CLI and the Web UI. Nothing in the layering path is hardcoded to one show, clip, or language pair.

## Runtime

Heavy stages stay on a single GPU and run sequentially, as in the reference scripts. TTS loads once. Each line is an independent unit so a later change can parallelise without rewriting the gates. This PR does not add chunking, worker planning, or runtime targeting. Transient errors retry with a bound. The sync report records total elapsed time.

The published Docker image leaves `INSTALL_INDEXTTS=false`. Chatterbox is the default cloner for the layering pipeline. IndexTTS2 remains an optional extra install for anyone who still wants that backend.

## Legacy path

The older six-stage stretch/pitch/ambient-bed pipeline remains in `src/autodub/stages/` for unit tests of those modules. It is not the default CLI or Web UI path. Set `AUTODUB_PIPELINE_MODE=legacy` only if you need that older path.
