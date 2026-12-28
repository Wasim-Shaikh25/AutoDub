# AutoDub v9 analysis and plan

Scope of this pass: `ISSUES_AND_SOLUTIONS.md` (v1-v8) and `docs/ARCHITECTURE_REVIEW.md` read in full. Code read in full: `pipeline.py`, `config.py`, `stages/{transcribe,translate,speakers,assemble}.py`, `subtitles/{discover,align}.py`, `translate/{llm,local_llm,nllb}.py`, `sync/{engine,turns}.py`, `audio/{mix,buses}.py`, and the first 700 lines of `audio/diarize.py`. Skimmed or grepped: `stages/synthesize.py` (2050 lines), `stages/qa.py`, `audio/{intensity,ffmpeg}.py`, `translate/base.py`. **Not** read line by line: TTS backends, the server, most of `audio/qa.py`, `vad.py`, `prosody.py`. Tests were not run: this Windows env has no `soundfile`, so `pytest` stops at `conftest.py`. Every claim below is from reading code, not from running it.

## 1. State of the old issues

Fixed and still fixed in code: `compress_english` no longer deletes grammar (`translate/base.py:251`); Stage 5 rewrite never re-translates verified English; the 1.9 s global frame offset is handled in `audio/ffmpeg.py`; the foreground cascade is gone (`sync/engine.py:_enforce_gaps_and_overlap`).

Still open from `ARCHITECTURE_REVIEW.md` (not re-verified here): checkpoint key ignores translator/subtitle settings (confirmed below, N9); voice-bank matching by SPEAKER label; `model_copy` skipping validation (config now has `apply_settings_overrides`, so likely fixed for CLI, unchecked for `server/jobs.py`).

## 2. New findings

Severity: **H** changes output quality or correctness, **M** wrong in some runs, **L** cleanup.

### Translation and subtitles

**N1 (H) Energy-minimum cue splitting is dead code in production.** `stages/transcribe.py:110-114` calls `snap_cues_to_vocals(discovery, segments, subtitle_first=...)` without `vocals_mono` / `sample_rate`, so `_snap_to_energy_minimum` (`subtitles/align.py:180`) always returns the raw cue midpoint. The v8 fix #4 claim "snapped to local energy minima" is not what runs. Fix: load `vocals.wav` once in Stage 2 and pass it.

**N2 (H) Translation has no context.** NLLB translates one cue at a time (`nllb.py:translate_batch` batches strings but they are independent). `LLMTranslator.translate_line` sends one line plus `Speaker: SPEAKER_03`. `Translator.translate_batch` in `base.py:42` is a plain loop. Korean drops subjects and pronouns, so he/she/I/you, honorific level and names cannot be resolved per line. This is the root of wrong-gender pronouns and "Ma'am" -> "Grandma" style errors.

**N3 (H) The LLM only touches lines a heuristic flags.** `stages/translate.py:_verify_suspicious_translations` runs `is_suspicious_translation` and repairs only those. Everything else NLLB wrote is kept, even though NLLB is weak on colloquial Korean. Also `apply_llm_vram_guard` can silently turn verification off, leaving raw NLLB.

**N4 (M) No cross-check that a subtitle belongs to the audio line.** `meaning_mismatch` (`subtitles/align.py:137`) is named for meaning but only compares timestamps. A shifted or wrong-episode English track passes language check and timing check, then is declared authoritative (`discovery.is_target` -> `seg.translated = cue.text`). Nothing compares English cue vs Korean ASR text.

**N5 (M) Dash-dialogue cues are not split.** `subtitles/parse.py` has no handling of `- Line one\n- Line two` (two speakers in one cue); grep finds none. Both speakers' lines are voiced as one turn by one speaker. Not tested by running.

**N9 (M) Resume reuses stale stages.** `_checkpoint_dirname` (`pipeline.py:181`) keys on stem, tts, target_lang, audio-only, lipsync. Changing `--subtitle`, `--translator`, `--llm-verify`, source language, whisper model, or `--dialogue-pitch-semitones` resumes into the old Stage 2/4/5 output.

### Gender and speaker identity

**N6 (H) Gender comes from one number, and every "guard" reuses it.** `classify_gender` (`audio/diarize.py:91`) uses median YIN F0 over the loudest 2.5 s of a Demucs vocal stem: <=160 Hz male, >=175 Hz female, between is unknown. Failure modes: shouted or emotional male lines rise past 175 Hz and become female; low female voices under 160 Hz become male; whisper and breathy speech lose pitch and become unknown; music bleed in the vocal stem shifts the median. Then `_gender_safe_ref`, `gender_pure_segments`, `VoiceBank.match`, `lock_speaker_genders` and the QA gender check all call the same estimator (`estimate_wav_gender`), so they agree with each other and cannot catch a systematic error. Worse, `_split_mixed_gender_clusters` splits a cluster by that label, so one wrong line can create a new speaker.

**N7 (M) Speaker assignment runs twice.** `assign_speakers` runs in Stage 2 (`transcribe.py:189`) and again in Stage 3 (`speakers.py:50`) with different `collapsed_hint`, so IDs and gender can be reshuffled after Stage 2 already saved them.

**N8 (M) Gender never reaches translation.** Stage 4 receives only `speaker` ID. The LLM prompt cannot know whether SPEAKER_03 is a man, woman or child.

### Mix and loudness

**N10 (H) Final `loudnorm` is single-pass dynamic** (`audio/ffmpeg.py:336`, no `linear=true`, no measured values). It applies time-varying gain after `master_bus`, which can pump music and undo the dialogue-to-music ratio that `_relevel_layer` and the sidechain just set.

**N11 (H) "Auto-increase main dialogue" is relative to music only.** `_relevel_layer` (`mix.py:313`) lifts a line only if it sits below `bed + 10.5 dB` or the -22 dB floor. Nothing anchors dialogue loudness itself (for example gated dialogue LUFS), nothing compares dialogue level to the *original* dialogue level, and ducking is capped at 6 dB (`max_duck_db=6.0`). `drums` and recovered non-speech vocals are added after the duck (`mix.py:201-216`) so loud percussion competes with speech un-ducked.

**N12 (M) Per-sample Python loop in the ducker.** `mix.py:424-431` iterates every sample for the hold logic, twice per run (fg and bg). About 26 million iterations per call on a 10 minute clip at 44.1 kHz. The rest of the function already works at 20 ms frames; the hold can too.

**N13 (L) Dead parameters.** `vocal_duck_db` and `speech_vocal_duck_db` are accepted by `mix_timeline` and discarded (`mix.py:217`). `fade` in `_sidechain_duck` is discarded.

### Lip-sync removal

**N14 (L, but you asked for it) Lip-sync is 2,259 lines in `lipsync/` + `stages/lipsync.py`, plus ~539 lines of tests**, MuseTalk/LatentSync install scripts, Docker layers, `face_gate_*`, `min_face_px`, `min_av_sync` settings. It is already off by default (`lipsync="none"`). Referenced from `ffmpeg.py`, `cli.py`, `config.py`, `gpu.py`, `models.py`, `pipeline.py`, `server/app.py`, `server/jobs.py`, `stages/__init__.py`.

## 3. Proposed design

### 3.1 Translation ladder (subtitle first, tools second, AI judge last)

```
Stage 4a  Candidates per line
  A  Human target-language subtitle (sidecar / embedded)          -> trusted source
  B  Whisper task=translate from the Korean audio (or Seamless)   -> independent audio-grounded draft
  C  NLLB                                                         -> cheap fallback
Stage 4b  Cross-verify (A vs ASR text)
  multilingual sentence embedding (e.g. LaBSE) similarity between cue(A) and Korean ASR line
  low similarity or timing offset -> mark "untrusted", fall through to B/C
Stage 4c  Context LLM pass over the whole episode, not per line
  sliding window of +-6 cues, speaker, gender, glossary of names/terms, previous English lines
  input: best candidate + Korean line + neighbours; output: natural spoken English + emotion
  a human subtitle (A, verified) is only edited for length, never retranslated
Stage 4d  Duration-fit (existing rewrite/variants logic)
```

When no English subtitle exists, run B and C and let the LLM merge them with the Korean text. This is the "existing tool, then AI" path you described. Online subtitle download (OpenSubtitles etc.) is possible but needs network and an account; I would leave it as an explicit opt-in.

### 3.2 Gender and speaker cross-verification

Decide gender once per speaker cluster, not per line, by voting across independent evidence:

| Evidence | How | Catches |
|---|---|---|
| Neural voice classifier | wav2vec2 age/gender model on the cluster's 6-10 s of clean speech | pitch-only errors from shouting, whispering, low female voices |
| F0 (existing) | keep as one vote, not the decision | sanity check |
| Source text | Korean address terms (오빠, 형, 누나, 언니), name suffixes, neighbouring English lines containing he/she | casting-level truth |
| Video | face detection + mouth-motion vs voice-activity correlation per speaker, face gender | who is actually speaking |
| LLM judge | per-speaker transcript sample plus the above votes | tie-breaks |

Output `stage3/speakers.json` with each vote and a confidence, and `speaker_overrides.json` that a human can edit to force a gender or merge two IDs and re-run from Stage 3. Any speaker with disagreeing votes is flagged, not silently resolved. Lines then inherit the cluster gender; the F0 estimate stays only for child/adult checks. This also removes N7 (assign once) and feeds N8.

The face code already in `lipsync/faces.py` can be kept for this and the rest of lip-sync deleted.

### 3.3 Layering and dialogue level

1. Measure gated dialogue loudness per scene on the dubbed foreground stem. Target the original dialogue level (never below about -20 LUFS short-term), instead of a bed-relative lift only.
2. Put drums, SFX and recovered non-speech vocals under the same sidechain as music; raise `max_duck_db` to 8-10 dB when dialogue is under the SMR target.
3. Replace single-pass `loudnorm` with two-pass `linear=true` using measured values so the balance survives.
4. Vectorize the hold loop (N12).
5. Add a "flow" report to `qa_report.json`: foreground LUFS per minute (variance), music-to-dialogue ratio per scene, voice-switch count per speaker, clicks at clip joins.

### 3.4 Frame and dialogue match without lip-sync

Keep what v8 landed (global start_time offset, onset-anchored lines, borrow caps). Add: snap `placed_start` / `placed_end` to video frame boundaries (1/fps); avoid a dubbed line straddling a hard scene cut when the original did not (cheap ffmpeg scene-detect); keep per-line drift QA at 0.25 s but also report median drift per minute so a slow wander shows up.

### 3.5 Remove lip-sync

Delete `lipsync/*`, `stages/lipsync.py`, MuseTalk/LatentSync scripts and Docker layers, `lipsync*` / `face_gate_*` / `min_face_px` / `min_av_sync` settings, CLI and Web options. `STAGE_NAMES` and `TOTAL_STAGES` become 6. `Settings` uses `extra="ignore"`, so old env files keep loading. Old checkpoints with stage 7 marked complete need a one-line tolerance in `CheckpointStore`.

## 4. Suggested order

1. N1, N9, N12, N13 (small, safe, testable).
2. Context translation (3.1) with the LLM already in the repo (Qwen2.5-7B).
3. Gender cross-verify (3.2) plus overrides file.
4. Mix and loudness (3.3).
5. Remove lip-sync (3.5).
6. Frame snap and flow report (3.4).

Each step needs a real GPU run on a 10 minute window to confirm; the unit tests stub the models.

## 5. Status

Implemented on branch `fix/v9-small-fixes`: N1 cue splitting, resume key, ducker, dash dialogue, gender evidence fusion with overrides, subtitle offset and meaning cross-check, whole-episode context translation with emotion, dialogue anchor and drum ducking, two-pass loudness, per-line length budget, frame snapping, flow report, lip-sync removal (see ISSUES_AND_SOLUTIONS.md, "v9 fixes").

Also implemented: scene-cut-aware placement, optional neural and face gender voters, Whisper-translate second draft. All three optional model paths are tested with fakes only; none has run against real weights, a GPU or real video.

## 6. Age groups and accuracy check (follow-up)

* `audio/speaker_age.py` fuses an age group per speaker (child, teen, young_adult, adult, senior) from: the next speaker's address term (할아버지, 아저씨, 학생, 꼬마 ...), self-reference cues in the speaker's own lines, the existing child pitch rule, optional face age (InsightFace, same probe and cache as the gender vote) and an optional neural voice-age model (`AUTODUB_NEURAL_AGE_MODEL`, off by default). Result is in `stage2/speaker_evidence.json` under `age`, in `stage3/speakers.json`, and in the context-translation prompt as `SPEAKER_01 (female, young adult)`. `speaker_overrides.json` accepts `"age": "senior"`.
* Text cues are weak and most dialogue has none, so many speakers will stay `unknown` (treated as adult). The acoustic side of age is only the child rule unless a neural model is configured. Nothing here has been measured on real footage.
* `python -m autodub.audio.speaker_eval --work-dir <work> --cast cast.json` scores gender and age against a cast list you write (`{"SPEAKER_00": {"gender": "female", "age": "young_adult"}}`) and reports per-voter agreement, so thresholds and voters can be tuned on a real episode.
