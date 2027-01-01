# Subtitle-only / no-audio mode — design (ISSUE-105 row 9, FEATURES.md row 52)

**Status:** design + skeleton (`subtitle_only_plan.py`). Not wired into `src/autodub` —
this is a draft for review before any port, per the ISSUES staging rules.

## The gap

Input class: a video that **has usable subtitles but no usable audio** — the audio
track is missing, silent, corrupt, or all music/SFX with no speech (dubbed-archive
rips, mute screen-recordings, silent-film-era scans with fan subs).

What happens today, stage by stage:

| Stage | Behavior with no usable audio |
|---|---|
| 1 extract | `extract_audio` fails when there is no audio stream at all (job dies), or produces a silent `audio.wav`/`vocals.wav` when the track exists but is empty. |
| 2 transcribe | Whisper returns `[]` (or `_stub_transcribe` fabricates on silence — see edge cases). `snap_cues_to_vocals(discovery, [])` *does* mint cue-pinned segments when `subtitle_first` is on (unmatched cues → `DialogueSegment` at cue times, `SPEAKER_00`). So segments exist... |
| 2 gating | ...then `classify_vocal_layers` measures each cue window's energy on a silent vocals track: `active_speech_rms ≈ 0` → `snr` deeply negative → `quieter` false → every segment lands on `LAYER_AMBIENT_BED`. `is_dubbed` → False. |
| 3-5 | No dubbed segments → no translation targets → no TTS calls. |
| 6 assemble | Mix = original (silent or music-only) audio. **Nothing is produced** — the confirmed row-52 gap. |

Two further silent-killers on the same path: `align_segments_to_vocals` itself
survives (no voiced frames → returns the cue window unchanged), and the
`is_hallucinated_segment` re-check for target subs only demotes segments that
carry ASR confidence fields — cue-derived segments have none, so they pass. The
single point that actually zeros the output is **`classify_vocal_layers`'s
SNR floor** — a measurement that cannot be made when there is no audio.

## Design

A dedicated **subtitle-only mode** — not a special-case flag woven through the
audio path, but a parallel line-planning step that bypasses every
audio-referential stage. The pipeline's spine stays: parse cues → translate (if
source-language subs) → per-cue TTS → place → mux. Everything that *references
the source audio* is skipped explicitly, not "failed silently".

### Trigger

```
discovery.usable (a target- or source-language cue track exists)
AND (no audio stream
     OR extracted audio peak/rms below detectable-speech floor
     OR whisper produced zero segments on the whole media duration
     OR --subtitle-only forced flag)
```

Detection of "no usable audio" is pure logic: ffprobe stream presence +
`detect_speech_regions`/`frame_rms_envelope` count on `audio.wav` — no model,
no threshold table beyond the ones VAD already owns. When the detector can't
decide (e.g. probe fails), the mode does NOT engage and the gap is logged —
the mode must never silently replace the audio path.

### Line planning — `subtitle_only_plan.py`

Cues drive timing directly. There is no vocal snapping because there is nothing
to snap to; the cue's own `[start, end)` display window IS the window:

1. **Dash-dialogue split is already done** — `subtitles/parse.py::_cues_from_lines`
   emits one cue per speaker for `- A / - B` blocks with proportional windows.
   The planner consumes `SubtitleCue`-shaped dicts.
2. **Window hygiene**: clamp to `[0, media_duration]`; resolve inter-cue overlaps
   by midpoint split (same rule as `_separate_overlaps`); enforce `min_gap_s`
   between windows; expand sub-`min_window_s` cues symmetrically into free space
   bounded by neighbours. No borrowing semantics beyond neighbours — cue windows
   are already display-accurate.
3. **Fit classification** (per cue): `est_spoken_s = word_tokens(text)/wps`;
   compare to window → `fits` | `tight` (needs shorter rewrite) | `loose`
   (may need fuller rewrite). This reuses `sync/rewrite.py::rewrite_direction`'s
   band logic so the port shares one vocabulary. Estimated duration is a
   **constraint hint**, not a promise — the real check stays stage-5's
   `needs_rewrite`/`capped_speed` after synthesis.
4. **Speaker**: single default voice (`SPEAKER_00`) unless the cue carries an
   attribution tag — dash-dialogue split preserves per-speaker lines but does
   not name them; `NAME:` prefixes exist in some subs (stripped by
   `clean_cue_text`, so the planner accepts an optional `speaker` field on the
   cue dict; the port decision is whether to preserve that tag through parse).
   When no tags exist: one voice, no diarization, no cloning — there is no
   source voice to clone anyway.
5. **Emotion/affect**: **abstained, not faked.** There is no source performance
   to transfer — `envelope_transfer`, affect-curve, prosody-match,
   intensity-match all emit `skip` markers in the plan. Emotion fields stay
   `None` so the downstream LLM emotion tagger (ISSUE-104 `emotion_tagger.py`,
   context-from-text) can still label lines from text; the plan deliberately
   does not write `neutral` because guessing an emotion is a fake measurement.

### Synthesis & mix

- Per-cue TTS into the fixed window. `time_stretch_to_duration` is the *only*
  fitting tool left (no rewrite against source meaning unless translation ran);
  `capped_speed`'s stretch bound still applies so fit stays natural.
- No bleed-mask / Korean-suppression windows — there is no source speech to
  suppress. The mix is TTS over whatever bed exists (`bgm.wav` if the video has
  a music track; silence otherwise).
- QA degradation: `run_qa_repair`/`scorecard.py` columns that reference source
  audio (BACK_ASR still runs — ASR on the dub itself; MEANING still runs when
  translation ran; GENDER/PITCH/EMOTION/TIMING-drift columns → `n/a`, which the
  scorecard already represents honestly).

### What stays identical

- Subtitle discovery, parsing, dash-dialogue split, language check.
- Translation stage for source-language subs (target subs skip it as today).
- TTS engines, caching, retry/rewrite machinery, stretch caps, mix assembly,
  output muxing, decision-ledger/scorecard reporting.

## Skeleton contract

```python
plan_subtitle_only(cues, media_duration=None, *,
                   default_speaker="SPEAKER_00",
                   min_window_s=0.6, min_gap_s=0.06,
                   words_per_second=2.5, max_stretch_pct=8.0) -> dict
```

`cues`: list of `{"start", "end", "text", "speaker"?}` (already cleaned/split).
Returns `{"lines": [per-cue plan], "summary": {...}}`; each line carries
`window_start/window_end`, `text`, `speaker`, `constraints` (word budget,
duration bounds, fit class, and the explicit `skip_*` markers for every
source-audio transfer), plus `notes`. Cues with empty text or outside media are
dropped into `summary["dropped"]` with reasons — never silently vanished.

## Port points (when approved)

- **Trigger**: `stages/transcribe.py` after `discover_subtitles` — replace the
  `snap_cues_to_vocals` + `classify_vocal_layers` path for the subtitle-only
  branch; segments minted from the plan keep `layer=foreground` unconditionally
  (gating against silence is meaningless).
- **Stage 5**: plans map 1:1 onto `TimedClip` (window = cue window); the rewrite
  loop and stretch machinery run unchanged.
- **Settings**: `subtitle_only: bool | "auto"` — `auto` engages on the trigger,
  `True` forces, `False` never. CLI flag mirrors `subtitle_first`.
- **Reporting**: `subtitle_mode` already propagates (`external_target` etc.);
  add `"subtitle_only"` marker + the plan JSON into `stage2`/`stage5` reports so
  the scorecard can explain its `n/a` columns instead of looking broken.

## Edge cases

- **Partial audio** (some scenes with speech, some without): out of scope for
  this mode — that's the normal path's job (unmatched cues already mint
  segments; the SNR gate demoting them on quiet scenes is a separate bug worth
  its own issue if observed).
- **SDH/non-speech cues**: already filtered by `clean_cue_text`.
- **Cue longer than the media**: clamped, noted.
- **Overlapping fan-sub cues** (two subtitles displayed simultaneously): the
  midpoint split keeps both; if they are genuinely concurrent speakers the
  single-default-voice mode still serializes them — noted as a limitation, not
  silently fixed.
- **`_stub_transcribe` on silence** fabricates a `seg_0000` with Korean text —
  in subtitle-only mode the stub path must not run; the trigger check must
  happen before it. (Recorded, not patched — QA does not touch `src/`.)

## Validation needed before porting

1. GPU/real-media run on a muted video + fan SRT: segments minted, TTS fills
   windows, mix has speech where cues say speech.
2. Same media with `--subtitle-only` off → confirm the mode does NOT engage.
3. Scorecard on the run: expect MEANING/BACK_ASR/TIMING real, source-referential
   columns `n/a` — the honest-gap report is the acceptance signal.
4. Multi-speaker-tagged subs (ASS `Name` field or `NAME:` prefixes): voice
   assignment verified, else single default.
