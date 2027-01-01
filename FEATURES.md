# FEATURES.md — AutoDub feature & problem register

One register of every feature/capability this project has built since day one, and
every problem that motivated it — across **both** code lines that ever existed:

- **`src/autodub/`** — the shipped CLI + web-UI product (v1–v9 fix history in
  `ISSUES_AND_SOLUTIONS.md`, then clean versions 1.0→1.18 in `VERSIONS.md`).
- **the experimental "layer pipeline"** (`v3.0`→`v3.6-rca`; `experiments/layer_pipeline/`
  on `main`, `pipeline/layer_pipeline/` on `feature/clean-versioning`) — **deleted
  2026-12-31** in Phase E of the unification (`VERSIONS.md` 1.16.0) after a 5-phase
  port into `src/autodub`. Its tracked items live in `ISSUES.md` (104 items).

Sources: `ISSUES.md`, `ISSUES_AND_SOLUTIONS.md`, `VERSIONS.md`, `HANDOFF.md`,
`docs/UNIFICATION_PLAN.md`, `docs/V9_ANALYSIS_AND_PLAN.md`, `docs/CHUNKING_DESIGN.md`,
`docs/ARCHITECTURE_REVIEW.md`, `docs/ARCHITECTURE_PROPOSALS.md`,
`AUDIT_LINE_BY_LINE.md`, `ISSUES/ISSUE-*/README.md`, git history + PR titles
(#1–#93), and the deleted tree's own docs read via git (`v3.x/CHANGELOG.md`,
`v3.x/VERSIONS.md`, `v3.x/v3.6/NOTES.md`).

## Status vocabulary used in "Today"

- **in src/autodub** — exists and is wired into the shipped pipeline today.
- **needs GPU validation** — code exists but was never run/scored on a real GPU.
- **merged-unverified-on-GPU** — `ISSUES.md`'s own term: merged, CPU/unit-tested only.
- **ported but unwired** — real tested code in `src/autodub` with no caller.
- **wired but inert** — callable, deliberately does nothing yet.
- **deleted** — removed with the layer_pipeline tree (still exists on `main`'s
  `experiments/layer_pipeline/`); some research docs preserved under `ISSUES/ISSUE-*/`.
- **LOST** — built, then deleted with no replacement in `src/autodub`.
- **ISSUE-N pending** — open, tracked in `ISSUES.md`.
- **research-only** — documented, never coded or tested.
- **removed/rejected** — deliberately taken out or never merged.

`(unverified)` = inferred from docs, not independently confirmed in code this pass.

**This is the living forward register** (owner directive 2026-12-31): when a feature
changes, update its row's "Today" — never delete a row, never renumber (merged
rows keep their number and point at the canonical row). New features append at
the end of their theme with the next free number.

---

## ASR & hallucination guards

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 1 | WhisperX `large-v3-turbo` ASR + wav2vec2 alignment, faster-whisper fallback | Need exact speech text + word times | WhisperX primary, FW fallback | in src/autodub |
| 2 | Whisper hallucination guards | Hallucinated transcript text (credit spam, repeat loops) dubbed as real lines | Confidence gates + repeat/nonsense detection | in src/autodub; KO/EN phrase lists deleted 1.18.0 → **ISSUE-104 draft built** (`transcript_corrector.py`, stub-tested) |
| 3 | Internal-pause segment splitting (>0.9 s) | One ASR segment hiding a real pause | word-timestamp split | in src/autodub |
| 4 | Ungated acoustic diarization fallback | pyannote collapse / no `HF_TOKEN` → wrong-speaker voices | F0+MFCC clustering, gender guards | in src/autodub; needs GPU validation (accuracy unmeasured) |
| 5 | Vocal-layer classification (foreground / background_speech / ambient_bed) | Crowd murmur vanished; every vocal treated as dialogue | SNR + ASR-confidence 3-layer gate | in src/autodub |
| 6 | `unsubtitled` vocal-region detection | Speech with no subtitle cue was invisible | VAD regions vs cue coverage | in src/autodub (flag → discovery) |
| 7 | Background-speech discovery (re-ASR + promote uncovered speech into real dialogue) | "Cover unsubtitled background speech" standing rule; gaps leaked source speech | re-ASR + quality gates (item 44 port, Phase D) | in src/autodub behind `discover_background_speech` (default off); needs GPU validation |
| 8 | Junk background-line filter | Dup/garbage/scream bg candidates dubbed (item 44) | confidence/embedding/dup filters + `[BG-FILTER]` log | in src/autodub inside the same discovery module |
| 9 | Audio-only dialogue discovery (Silero VAD → language-ID → per-span ASR → merge → LLM translate) | No subtitles at all (clip3) | `discover_dialogues_from_vocals` | deleted — src/autodub covers via ASR + #7 |
| 10 | `--dialogues` external JSON ingestion (+ sorted-on-load guard, item 79) | Hand-supplied line lists; unsorted JSON corrupted timing | ingest + sort + warn | deleted |
| 11 | Whisper `auto` language normalization before model/align calls | `language="auto"` rejected by faster-whisper (F-038) | normalize auto→None | in src/autodub (post-audit fix) |
| 12 | Per-span language ID during audio-only discovery | Language-mixed lines misrouted | lang-ID per VAD span | deleted; no code-mix line handling found in src/autodub (unverified) |

## Translation & verify

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 13 | NLLB-200 offline translator | Baseline translation without API keys | NLLB batch backend | in src/autodub |
| 14 | Subtitle-first target text — verified human subtitles are authoritative | NLLB rewrote clean English ("Ma'am!"→"Grandma"; "Call 911"→"Call 119") | trust verified subs; never re-translate | in src/autodub |
| 15 | Whole-episode LLM context pass | Line-by-line translation: wrong pronouns, honorifics, names | windowed LLM pass w/ speaker, gender, glossary; human subs locked | in src/autodub |
| 16 | Context pass also tags emotion + intensity per line | Flat per-line emotion labels | LLM tags in same pass | in src/autodub |
| 17 | `--llm-verify` repair of suspicious NLLB lines (auto-enables when no target subs) | Garbage NLLB lines shipped unreviewed | heuristic flag → LLM repair → re-verify | in src/autodub |
| 18 | `--one-shot-llm` local 4-bit translation (Qwen 7B-class), VRAM-gated ≥10 GiB | No-OpenAI-key local LLM path | local 4-bit one-shot + fallback | in src/autodub; needs GPU validation |
| 19 | Remote OpenAI-compatible LLM (`--llm-base-url`, `--llm-api-key`) | External LLM use without leaking server key | env key only to default endpoint (B1 fix) | in src/autodub |
| 20 | Shared `llm_adapter` (remote→local→none) used by translators + LLM voters | Every caller kept a private completion call | one adaptor, abstains when absent | in src/autodub (PR #91) |
| 21 | `verify_translation_line` per-line sanity gate | Meta-chatter, repetition loops, no-spoken-words output | rule gate + re-verify after repair | in src/autodub; script allowlists deleted 1.18.0 → **ISSUE-104 drafts built** (`llm_verify_checks.py`) |
| 22 | `looks_like_source_language` — target text still in source script rejected | English output still containing Korean/mixed text | language detect on output | in src/autodub but now **abstains** (detection tables deleted) → **ISSUE-104 `line_lang_router.py` draft built** |
| 23 | `--whisper-draft` Whisper audio-translate second opinion | Single translation draft only | Whisper translate task shown to context pass | in src/autodub, off by default, fake-tested only → needs GPU validation |
| 24 | Duration sizing at translate time (~2.5–2.8 wps; per-line actor syllable-rate 2.0–3.4 wps, v9) | Rubber-band stretching ruined cadence | rewrite-first word budgets | in src/autodub |
| 25 | Translator fallback chain remote→local→NLLB→stub | One backend failure shouldn't kill a job | FallbackTranslator chain | in src/autodub |
| 26 | Meaning/fact gate (`_FACT_GROUPS` death/relationship/daughter/suicide; added-fact blocking) | "Cause of death"→"relationship" fact swaps passed meaning check (items 2/30/54) | swapped-fact pattern check in verify batch | **LOST** — layer_pipeline-only, deleted; nearest replacement = glossary + LLM context + verify → **`check_fact_preservation` drafted in ISSUE-104** (ISSUE-105) |
| 27 | Name pronunciation map + respelling (Um/Ume Hye-rin; fuzzy `KNOWN_NAME_RESPELL`, proper-noun back-ASR w/ glossary skip) | Foreign names slurred by TTS, then failed back-ASR (item 30) | LLM romanization fallback + TTS-only respell | **LOST** — mechanism deleted; `--glossary` survives as partial replacement → **`name_respell.py` built in ISSUE-105** (stub-tested) |
| 28 | `--glossary names.json` for names/terms in context pass | Consistent name translation | glossary injected into LLM prompt | in src/autodub |
| 29 | — merged into #107 (same nonverbal keep-original family; this was the translate-side field) | — | — | — |
| 30 | English literal-gloss / contraction-expansion / discourse-marker fitting tables | NLLB word-for-word output; length fitting | rule tables (compress/expand/condense) | **deleted 1.18.0** → **ISSUE-104 `llm_text_fit.py` draft built** |
| 31 | `condense_to_window` text fitting (now en/es/fr/de/pt-gated) | Line too long for its window at translate time | rule-based condense | in src/autodub (English heuristics honest-gated; non-en no-ops) |

## Sync & length fitting

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 32 | Rewrite-first sync, stretch hard-capped ±8% polish band | Speed-stretching destroyed acting | rewrite primary, bounded stretch | in src/autodub; the kept session rule is the v3.2 rule: stretch default 0, rewrite to fit. A caller can still open a polish band. CLI and web UI defaults now match that. |
| 33 | Natural/exact placement modes; per-line onset anchoring; borrow caps (0.25 s before / 0.35 s after); no cascade | One long line pushed every later line (+1.87 s cascade); lines started up to 1.59 s early | onset-anchor + hard end cap at next fg start | in src/autodub; lines no longer start before their original onset. The end cap keeps the line's own acoustic window |
| 34 | Placement-layer overlap allowance for genuinely overlapping speakers | Simultaneous speakers serialized wrongly | allow_overlap for distinct speakers | in src/autodub |
| 35 | 150 ms late-tolerance ceiling (`compute_hard_max_end`, strict/legacy policy) | Overlapping lines ran +450 ms late (items 48/50/51); `max()`/`min()` inversion (item 69) | post-check inside gap/overlap enforcement (Phase C port) | in src/autodub (`late_tolerance_ms`/`late_line_policy`); needs GPU validation in src/autodub |
| 36 | Frame snapping + scene-cut avoidance | Dubbed lines crossed picture cuts / sat between frames | snap to frames; pull back or shift ≤0.35 s (`--no-scene-cuts`) | in src/autodub |
| 37 | Global A/V `start_time` realignment | `-c copy` cuts kept source PTS → 1.88 s mouth drift | probe both streams, trim/pad to first video frame | in src/autodub; extract still aligns the wav to the first video frame. Mux no longer pads that aligned mix a second time |
| 38 | Same-speaker turn merge (~1.0 s gap; different speakers never share a turn) | One sentence synthesized as several cues/voices | merge then expand timings back | in src/autodub; a finished line now keeps its own timestamp. Only an unfinished sentence merges into the next cue |
| 39 | Dialogue variants (tight/standard/expanded; ≤2 synths; rule or LLM `--llm-verify`) | A take missing its window had only one rewrite shot | variant generation + pre-rank + pick best | in src/autodub; rule tables English-only → ISSUE-104 |
| 40 | Beat/pause-aware line splitting + genuine-pause reinsertion (≤0.6 s, room-tone fill) | Digital-zero holes (14.6 s in one window); dramatic beats lost | pause detect + capped reinsert | in src/autodub |
| 41 | Per-take fit loop: silence-trim, internal-gap compress, runaway retry ≤2, intelligibility back-check | Runaway/hallucinated clips placed raw | guarded retry + pick best | in src/autodub; a take far shorter than its words is now retried as a failed render |
| 42 | — merged into #67 (the red `UNFILLED` mark was the scorecard's report format) | — | — | — |
| 43 | Pre-TTS per-speaker syllable calibration | 3.00 takes/line → slow TTS | calibrate wps per speaker (1.83 takes/line) | deleted; replaced by src/autodub's per-line syllable-rate budgets (#24) |
| 44 | `natural_pause` placement simulation + `--snap-mode`/`--scoring-mode`/`--retry-on-late`/`--debias-valence`/`--hybrid-tts` flags | Placement/emotion tuning knobs | CLI toggles | deleted |
| 45 | Emergency concise-rewrite fallback when best take still >150 ms late | Late lines placed verbatim after retries exhausted | proposed next step in v3.6 NOTES | never implemented |

## Subtitles & discovery

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 46 | Subtitle discovery: explicit `--subtitle`, sidecar, embedded track ranking, slice offsets | Needed reliable cue source | discovery + ranking | in src/autodub; a track whose tag is not the target language is kept as source text and translated from that tag language |
| 47 | Track language verification before subtitle-first | Korean/mixed subs treated as English (and vice versa) | script + stopword detect → then verify | in src/autodub; `detect_text_language` still abstains, and ISSUE-104 `line_lang_router.py` is still a draft. A mistagged or untagged sidecar is kept as source text and translated. An explicit `--subtitle` file with no tag stays the chosen track |
| 48 | Cue→vocal snapping at local energy minima, monotonic 1:1 binding | Midpoint splits ignored cue times / acoustics; 20 cues uncovered | snap to energy minima near cue bounds | in src/autodub |
| 49 | Dash-dialogue cue split (`- Hi / - Hello` per speaker) | Two speakers voiced as one turn | per-speaker cue split | in src/autodub |
| 50 | Subtitle offset + meaning crosscheck (ASR offset estimate; optional LaBSE check) | Track shifted / for another cut | offset estimate + untrusted-cue flag | in src/autodub; LaBSE optional, fake-tested → needs GPU validation |
| 51 | Leak-proof subtitle export (dubbed `.srt` + original `.srt`) | Source-language text leaking into target subs | filtered export | in src/autodub |
| 52 | "Cue with no audio underneath gets no dub" (standing rule 4) | Dubbing lines nobody spoke | cues bound to vocal windows only | in src/autodub — **no subtitle-only mode exists (real gap → tracked ISSUE-105)** |
| 53 | `--no-subtitles` forced Whisper-only ASR | Bypass subtitle path when unwanted | flag | in src/autodub |
| 54 | `--pick-dense-window` / `find-dense-window` (densest dialogue window; clean-cut helper) | Testing on quiet openings wastes GPU time | cue-overlap or energy scan + ffmpeg cut | in src/autodub |

## Speakers & multi-character

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 55 | Per-speaker reference clips (6–12 s, same-gender concat, expressive-over-loud, SNR double-denoise `MIN_REF_SNR_DB=18`, `find_misassigned`/`strong_match`) | Short/noisy clone refs → robotic slurred dubs (items 25, BACK_ASR fails) | scored selection + denoise + flags | in src/autodub (`voice_reference.py`, Phase A); needs GPU validation |
| 56 | Cross-episode voice bank / voice-lock (`--voice-bank`, `prepare-voice-bank`; WavLM-SV `VoiceIdentityRegistry`, same-gender filter) | "One locked voice per character across sections/episodes" (rule 9); VoiceBank MFCC didn't separate voices | learned-embedding registry replaces MFCC fingerprint | in src/autodub; `MATCH_COS=0.82` is a documented placeholder → needs GPU validation/recalibration |
| 57 | Fragment merge to 6–10 speakers (duration/line-count gates; minority class ≥2 lines + ≥1.5 s) | 40 invented speakers per 10-min clip | consolidation gates | in src/autodub |
| 58 | Gender evidence fusion (F0 + F3 formant + text kinship terms + optional neural + face votes; disagreement → `speaker_evidence.json` / `speakers_needing_review`; `--speaker-overrides` forces label/merge) | Pitch-only gender swaps (shouted male→female, low female→male) | multi-voter fusion, abstain + flag | in src/autodub; kinship text voter deleted 1.18.0 → **ISSUE-104 `speaker_gender_voter.py` draft built**; neural/face voters fake-tested → needs GPU validation |
| 59 | Age groups (child/teen/young adult/adult/senior; child pitch rule + LLM text voter + optional face ≥5 frames / neural) | "Child voice given to adult"; no age signal | fused voters | in src/autodub; needs GPU validation (unmeasured on real footage) |
| 60 | Child-voice ban + F0 pitch clamps (adult ±2 st; child +6/+7 st) + global dialogue lift `--dialogue-pitch-semitones` (+0.8) | Female→child pitch (v3.3 rejected); child voice −6.8 st too deep | ban + formant-preserving pitch | in src/autodub; default pitch shift is 0, and F0 matching no longer shifts a take |
| 61 | Post-TTS voice-identity gate (re-embed take, cosine own-vs-other chars, ≤2 rerenders through timing guard) | Take rendered with wrong character's voice (items 41/42) | `tts_identity_gate` port (Phase B) | in src/autodub (`_guard_voice_identity_takes`, `verify_tts_voice_identity` on); no-ops <2 embeddable refs; needs GPU validation |
| 62 | Per-character stems: extract→analyze→dub→stack (VAD→WavLM-SV cluster→SepFormer→stems; user-designed rule 12) | Mixed-speaker audio poisoned per-line analysis; item-24 VAD regression (dropped bg line, swapped voice) | additive-only stems after voice-lock, `.copy()`+RNG snapshot | ported to `audio/char_stems.py` — **ported but unwired, ISSUE-102 pending GPU A/B** |
| 63 | — merged into #62 (same capability, kept number for reference stability) | — | — | — |
| 64 | Voice order: dataset fingerprint → wordless keep-original → clone own lines; synthetic voices flag-only | Ready-made synthetic voices broke identity (rule 10) | 3-branch per-line decision + enforcement | **LOST** as mechanism — layer_pipeline deleted; src/autodub covers via registry match + line refs; wordless branch inert (ISSUE-56) |
| 65 | Per-show character dataset (registry JSON, auto-registration, WavLM cosine ≥0.82, translation refs) | Voice consistency across episodes/sections | show-dataset store | deleted; replaced by voice bank (#56) |
| 66 | Frozen per-line decision ledger (10 steps, freeze/conflict log) | Later stages silently overwrote earlier decisions | `pipeline_ledger.py` | **LOST** — not ported (UNIFICATION_PLAN §1.8 "optional"); no ledger in src/autodub → **`decision_ledger.py` built in ISSUE-105** (self-test green) |
| 67 | Full-column scorecard (`compare_timing_report`: MEANING/BACK_ASR/GENDER/TRUNC/OVERLAP/TIMING_LATE/PM150/EMOTION/ROBOTIC-UTMOS/AGE/EARLY_ONSET/INTERNAL_SILENCE/PITCH_DISTANCE) + CPU scorecard runner | "Mandatory per-line comparison before stacking" (rule 15); judge quality without listening | per-line metrics vs source | **LOST** — deleted w/ tools; src/autodub has `qa_report`/`sync_report`/`speaker_eval` (different tools) — scorecard-column rebuild tracked ISSUE-105 |
| 68 | `speaker_eval` CLI: score fused gender/age vs hand-written cast list | Voters never measured on ground truth | eval script | in src/autodub; needs real-episode run |
| 69 | Gender/pitch from each character's own track (item 28) | Shared/mixed track degraded gender/pitch decisions | design depended on item 24 | never completed — blocked, then tree deleted; partially covered by #62 when wired |
| 70 | `drop_bg_same_character` (never stack a bg chatter line on same character's fg line) | One character's bg line clobbered own fg line | post-cluster drop + ledger entry | **LOST** — layer_pipeline-only; not ported → **`drop_bg_same_character.py` built in ISSUE-105** (self-test green) |

## Emotion

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 71 | 15-label emotion taxonomy + per-line `emotion`/`emotion_intensity` → TTS controls (Chatterbox exaggeration/cfg, IndexTTS vector) | Flat announcer reads | lexical cues + acoustic arousal + classifier | in src/autodub; KO/EN lexical cue lists deleted 1.18.0 → punctuation-only; **ISSUE-104 `emotion_tagger.py` draft built**. Whisper is applied only when the line is quiet relative to that speaker |
| 72 | Speaker-relative acoustic intensity scoring (median-RMS, pitch std/slope, rate, `!`/interjections) | 0/119 lines tagged angry; shouts came out calm | acoustic + textual scoring (v8) | in src/autodub |
| 73 | Multi-model emotion fusion (SenseVoice category → emotion2vec tiebreak → WavLM-dims intensity; confidence-gated polarity override `DIMS_OVERRIDE_MIN_VAL_Z=0.55`) | Two of three detectors never ran; dims override flipped confident labels w/o gate (items 26/65/70/76) | priority-chain fusion (Phase C port) | **ported but unwired** — `emotion_fusion.py` orphan (audit-confirmed; only its test imports it) |
| 74 | audeering wav2vec2 A/D/V dims model (real learned arousal/valence) | Only hand-tuned arousal heuristic existed | model wrapper | **ported but unwired** — `audio/emotion_dims.py` (Phase C) |
| 75 | Death/violence-topic + negative-text polarity override — sad/death lines can never render `happy` (item 43) | Negative/death lines tagged happy/fearful | text-polarity/topic override + Korean death keywords + neighbor rule | **LOST** — the only real-GPU-A/B-verified fix; never ported to src/autodub — **rebuild: ISSUE-105** (LLM `emotion_tagger` + ISSUE-45 curve cover it semantically) |
| 76 | Expressive-emotion routing (`HybridExpressiveTTSBackend`): calm→Turbo, high-emotion + QA repairs→IndexTTS-2.5 else standard Chatterbox w/ exaggeration 0.65–0.95 | Turbo drops exaggeration/cfg kwargs → flat acting; repairs re-ran through flat path | per-line backend routing | in src/autodub; needs GPU validation (listening) |
| 77 | Turbo paralinguistic cues `[laugh]`/`[sigh]`/`[gasp]` | Wordless emotion moments flattened | paralinguistic tags | in src/autodub (`--turbo-paralinguistics`; CLI-only, no web field — F-069) |
| 78 | Intensity-envelope transfer (duration-preserving RMS rises/drops original→dub) | Flat energy vs actor's delivery | bounded gain time-warp | in src/autodub (`audio/envelope.py`) — ahead of layer_pipeline's equivalent (deliberately not ported) |
| 79 | Emotion prosody: per-line intensity/F0/cadence from actor's window drives TTS params | Dub ignores actor delivery | `audio/prosody.py` mapping | in src/autodub |
| 80 | Continuous arousal/valence affect-curve transfer (FiLM conditioning, IndexTTS-2.5 dual-prompt) | One label/line too coarse | research doc + kill test | research-only — `ISSUES/ISSUE-45/EMOTION_AFFECT_CURVE_RESEARCH.md`, PR #77 doc open, not implemented |
| 81 | Shared-Space Calibrated Emotion Metric (cross-lingual SER bias) | English-only SER models biased comparing KO source vs EN dub | research doc | research-only — `ISSUES/ISSUE-13/EMOTION_RESEARCH.md`; dims port accepted the known bias as intensity-only signal |
| 82 | Expression-match score 0–100 (continuous metric for ranking takes) | "Emotions still not good" needed a number | `expression_metric.py` | deleted (tools); `tts/selection.py` gate-4 keeps an **unfed** `expr_score` hook |
| 83 | Directional valence debias (`ko_val > dub_val` only) | Dubs read flatter than source | conditional debias | deleted |
| 84 | Detector benchmark + `--emotion-model`/`--speaker-model`/`--emotion-fusion` flags | Pick best SER/speaker models empirically | benchmark + selectable detectors | deleted |

## TTS backends & take selection

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 85 | Chatterbox zero-shot voice cloning (production TTS) | Edge-TTS fixed voice, no acting | clone per speaker ref | in src/autodub |
| 86 | Chatterbox-Turbo (350M 1-step; ≥5.2 s prompt → pad/loop; per-line Turbo→Chatterbox fallback) | Faster, still expressive cloning | Turbo backend + fallback | in src/autodub |
| 87 | IndexTTS2/2.5 backend (dual prompt `spk`+`emo`, emotion vector, duration_factor) | Speaker+emotion entangled in one prompt → flat dubs; best GPU-POC expression score (54 vs 38) | backend + hybrid routing target | in src/autodub (`tts/indextts2.py`); real inference never run → needs GPU validation (item 49 open; checkpoints + `install_indextts2.sh`) |
| 88 | Edge-TTS | Free CPU-debug path | edge backend + per-language voice table | in src/autodub debug-only; voice table re-enabled 1.18.0 (F-063) |
| 89 | — merged into #76 (same capability, kept number for reference stability) | — | — | — |
| 90 | 4-gate best-of-N take selection (timing→back-ASR→identity→expression; `--rerank-n` origin) | Single take or duration-only pick | `select_best_of_n` merged with `pick_best_take` (Phase B) | in src/autodub, **wired but gates 2–4 unfed** → currently degrades to gate-1 duration ranking |
| 91 | Runaway/hallucinated-take guard (word-count vs duration bounds, tighter-param retries) | Absurdly long/garbled takes placed | duration/runaway gate + retry | in src/autodub; also retries a take that is far shorter than the words |
| 92 | Per-line take cache + content-fingerprint resume (`seg_XXXX.wav`) | Crash mid-Stage-5 = full redo | cached takes + resume | in src/autodub |
| 93 | VRAM-sized parallel TTS worker pool (auto count, OOM step-down ~25%, resume unfinished) | 241 CUDA OOMs; per-line model reloads | worker pool + step-down | in src/autodub |
| 94 | 1-word-line crash retry with safer punctuation/carrier variants | Chatterbox crashed on 1-word lines | retry phrasings | in src/autodub; English carrier phrases deleted 1.18.0 → **ISSUE-104 `llm_text_fit.py` draft built** |
| 95 | `TTSBackend` abstraction + `--tts-backend` + `--indextts-emo-alpha`/`--rerank-n`/`--energy-transfer` | If/else backend sprawl; IndexTTS-2.5 integration | interface + flags | deleted (layer_pipeline `tts_backends.py`); src/autodub has its own backend factory — flags differ |
| 96 | — merged into #78 (same capability, kept number for reference stability) | — | — | — |
| 97 | CosyVoice3 backend | Alternative expressive TTS | GPU POC — env conflict (NumPy/pyarrow), failed | never integrated; separate-venv plan untouched |
| 98 | Fun-CosyVoice3 | Same | GPU POC failed | never integrated |
| 99 | Emotional reference anchors (v3.5) + per-line emo ref (`use_line_emotion_ref`) | Calm cluster clip pulled every line to neutral | emotional refs / line's own Korean take as emo prompt | in src/autodub (line emotion ref; anchors concept folded into refs + hybrid) |
| 100 | Exaggeration/cfg robustness caps (≤0.75 / ≥0.30) + calmer-retry on UTMOS fail | High exag + short refs → robotic (item 25) | clamped TTS controls | partially LOST — SNR/ref half ported (#55); the exag/cfg caps were layer_pipeline-only, deleted; src/autodub has own mapping (unverified whether equivalent caps exist) |

## Mix, QA & audio metrics

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 101 | 4-bus mix (Music `bass+other` / Percussive-SFX `drums`+non-speech vocal transients / Dialogue / room-tone ambience) | Raw `vocals.wav` re-added → 12.8 s Korean leaks; music pumping; crushed SFX | one Demucs pass → 4 buses | in src/autodub |
| 102 | Vocal-bleed suppression (spectral gate, speech windows only, −12 dB floor) + mute original vocals on dubbed windows | Korean bleed at line starts/tails | vocal-aware gated suppression | in src/autodub; in-window floor is now about −18 dB and windows are widened by 80 ms. GPU listen still open |
| 103 | Three dialogue layers at original intensities (fg / bg-speech ~7–10 dB down / ambient bed) | Crowd layer missing or too loud | layered mix at measured levels | in src/autodub |
| 104 | Cinema blend (spectrum match, air rolloff, early reflections, edge fades) | Dry studio-paste sound | per-clip acoustic blend | in src/autodub; default is off |
| 105 | Room-tone fill for silent holes (quietest grain; no digital zeros) | −240 dB holes in windows/clips | room-tone fill | in src/autodub |
| 106 | Non-speech vocal recovery (laughs/breaths/transients at unity on SFX bus) | Non-verbal sounds crushed by ducking | transient recovery bus | in src/autodub — the audio-level piece of "keep original" |
| 107 | Segment-level non-verbal keep-original gate (wordless vocalisations never dubbed; `keep_original` policy; mixed word+vocalisation split) | Laughs/screams turned into words (items 40/53/60/73) | `nonverbal_gate.classify`/`split_mixed` | **LOST as built** — classifiers deleted; `discovery/nonverbal.py` is **wired but inert** pending ISSUE-56 decision; sub-span audio splicing never implemented anywhere → replacement = SenseVoice events + ISSUE-104 `line_lang_router` non-lexical flag + keep-original |
| 108 | Per-line layer-by-layer QA (words/WER, length/frame timing, RMS/intensity, pitch/arousal/rate, layer overlap → `needs_resynth`) | QA passed wrong words/gender/timing | `compare_vocal_layers` per line | in src/autodub; timing and overlap still use planned cue windows, not the rendered wav length |
| 109 | QA auto-repair (resynth on expressive backend w/ line emo ref, cleared-span splice + room tone + crossfade, rewrite `qa_report.json`) | Repairs left old tails / made mix worse | bounded resynth + clean splice | in src/autodub (`MAX_QA_RESYNTH` bounded) |
| 110 | Post-TTS intelligibility back-check (faster-whisper tiny/base **multilingual per target lang**, WER/overlap, signal fallback) | Garbled takes shipped | back-ASR verify + retry | in src/autodub; extended any-target PR #91 |
| 111 | `sync_report.json` (drift fail >0.25 s start / >0.35 s end, frame records, `speakers_needing_review`, flow data) + `qa_report.json` | No machine-checkable per-run evidence | structured reports | in src/autodub; overlap audit flags same-speaker overlap only |
| 112 | `flow_report` (per-minute dialogue level, music:dialogue ratio, voice switches, drift, clicks) | No whole-episode sanity view | per-minute metrics | in src/autodub; needs real-episode look |
| 113 | Loudness: match source w/ **−23 LUFS floor**, linear two-pass, dialogue anchor (−20 dB shared lift, max +6 dB), drums ducked with bed, master bus (glue comp, −1 dBTP, equal-power fades) | −28.8 LUFS quiet output; pumping | floors + anchor + two-pass | in src/autodub |
| 114 | Per-stem level matching to character's own track (removed −19.5 dB floor) + pitch-distance ≤4 st telemetry | Uniform level wrong per character; pitch drift untracked | per-stem target + telemetry | deleted; src/autodub equivalent = per-layer targets + active-speech RMS (LvlDiff column gone) |
| 115 | — merged into #67 (same capability, kept number for reference stability) | — | — | — |
| 116 | — merged into #67 (same capability, kept number for reference stability) | — | — | — |
| 117 | `.webm` output mux (VP9+Opus) | `.webm` input died at final mux (F-029) | codec per suffix | in src/autodub (post-audit fix) |
| 118 | `--audio-only` output path (skip video mux) | Debug/listen without video | flag + separate outputs | in src/autodub |
| 119 | NVDEC/NVENC hwcodec probes | Speed + container codec support | cached probes | in src/autodub |

## Chunking & performance

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 120 | `--chunks` mode: keyframe-snapped cuts at speech gaps, shared prepare pass (stems/transcript/speakers reused), **one whole-episode translation + one loudness target**, merge places audio after real footage + `joins_report.json` | Per-chunk names/tone/loudness diverged; keyframe mis-cuts repeated footage; per-chunk Demucs/Whisper redo | prepare pass + keyframe snaps + join report | in src/autodub; **needs GPU/real-episode validation** (`measure_chunking.py` exists, never run on real media) |
| 121 | Checkpoint/resume (atomic; fingerprint = all settings + video size/first-MiB; separate mix-only key for Stage 6) | Stale stages reused after option change; pod death = redo | content fingerprinted checkpoints | in src/autodub |
| 122 | Season `batch` runner (stage-major, per-stage resume, `--auto-stop-pod`) | 12-episode runs need orchestration | stage-major loop + pod stop | in src/autodub |
| 123 | Bounded retry policy (deterministic fail-once; transient WinLock retry; ffmpeg-timeout no-retry; CUDA-OOM cache cleanup; per-call timeouts) | Deterministic errors retried 3×3; hung ffmpeg stalled forever | `retry_call` + timeout discipline | in src/autodub |
| 124 | Model lifecycle: load once per stage, sequential unload, in-place CPU offload, locked shared `tiny`/`base` across Stages 5–6 | 49× tiny.en reloads; VRAM thrash | singletons + lock + real offload | in src/autodub |
| 125 | Speed work: parallel line prep, cached intelligibility, fitted durations (no re-decode), loudness on extracted WAV | 10-min clip >15 min | per-hotspot fixes | in src/autodub; <10-min target **needs GPU validation** |
| 126 | Silence-based section chunking + real N-thread parallelism on one GPU (v3.5; "4 threads = 1 thread" fixed, item 3) | Serial wall-clock; fake threading | section split + threads | deleted; src/autodub covers via chunks + worker pool |
| 127 | Multi-instance K processes on one GPU (MPS, frozen `0444` snapshot, coordinator, shared vLLM AWQ; measured 1.87–2.71× at K≤3) | ~25% GPU utilization single-process | process-level parallelism (item 14 design + POC) | **LOST** — deleted w/ tree; design preserved `ISSUES/ISSUE-14/`; K=4 startup open (ISSUE-34) |
| 128 | Batched TTS synthesis | TTS throughput | batching (item 36) | never implemented — ISSUE-36 pending next GPU |
| 129 | One-change ablation ladder R0–R5 | Isolate which change causes which effect | ladder harness (item 35) | deleted w/ tools; R0/R1 s3tokenizer dtype crash possibly still live — ISSUE-35 pending |
| 130 | CPU preflight before every GPU launch (compile/import, dry run, disk, one cache per model) | Expensive GPU failures discovered late | `preflight_check.py` | **LOST** — deleted w/ tree; RUNPOD_GUIDE discipline covers partially |
| 131 | Single-GPU rule (`cuda:0` pinning, `gpuCount:1`) | Same actor's intensity jumped across GPUs | strict pin | in src/autodub |
| 132 | 4-bit NF4 quantized Qwen load (`AUTODUB_LLM_4BIT`) | 7B LLM VRAM pressure | NF4 load path | in src/autodub; `AUTODUB_LLM_4BIT` and `AUTODUB_LLM_MODEL` are read. Load verified on A40 run, quality unverified |
| 133 | Demucs CPU-input per-segment moves + OOM→CPU retry + honest fail (no silent source-mix fallback) | Whole-episode tensor → GPU OOM; silent Korean-mix fallback | chunked device moves | in src/autodub |
| 134 | Speed research (vLLM continuous batching, `chatterbox-vllm`, 4-bit AWQ, cached speaker conditionals → <30 min/episode) | 161 min/episode | research doc | research-only — `ISSUES/ISSUE-7/SPEED_RESEARCH.md`; NF4 implemented in spirit (#132) |
| 135 | `--gpu` cost estimate + RunPod stop/terminate REST helper | Forgotten billing | `cost.py` + `batch --auto-stop-pod` | in src/autodub |

## Deployment / RunPod / ops

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 136 | Docker image `ghcr.io/.../autodub` (CUDA 12.4 runtime, cuDNN 9.1.0.70 pin + assert, torch 2.6, slimmed w/ size guardrails, heredoc-safe RUN lines) | cuDNN-13 shadowed cuDNN-9 → Demucs/WhisperX crash; bloated image; unparsed Dockerfile | pinned+asserted deps, split RUNs, slim pass | in src/autodub |
| 137 | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` workaround + pip-NVIDIA `LD_LIBRARY_PATH` preload | torch 2.6 safe-load broke WhisperX/pyannote loads | env + ctypes preload | in src/autodub |
| 138 | `scripts/runpod_start.sh` (cache-once + ready marker, token gen, serve or one-shot CLI) + `download_models.sh` + `install_indextts2.sh` | Cold-start friction; marker written on failed downloads | hardened start script | in src/autodub |
| 139 | `docker-compose.yml` local NVIDIA path + `INSTALL_INDEXTTS` build arg | Local/container parity | compose + build arg | in src/autodub |
| 140 | Web UI `autodub serve` (FastAPI: job queue, stage progress, timing-audit table, preview, downloads, uploads, media browse w/ traversal guard; 127.0.0.1 default, token required for network) | Non-CLI operation; open-0.0.0.0+no-token exposure | token-gated server + UI | in src/autodub |
| 141 | CLI `dub`/`batch`/`find-dense-window`/`prepare-voice-bank`/`merge-chunks`/`serve` | Scriptable + parity with UI | Typer app | in src/autodub (known parity gaps F-007/F-069/F-071) |
| 142 | CI: docker-publish on merge, `validate-version.yml` (base-ref scoped), `release-version.yml` (`app-v*` tags + GitHub Release), Dockerfile heredoc parse check | Unversioned releases; unvalidated Dockerfiles; CI scoping bug (item 101) | workflows | in src/autodub |
| 143 | RunPod ops playbook (one pod, terminate-not-EXITED, watchdog, shared `HF_HOME`, container-disk outputs, budget ≤$1–1.50, staggered instance starts, actual-GPU reporting) | Pod-swap misreport, EXITED billing, disk-quota OOMs | doc discipline (`HANDOFF.md` §8-9, `RUNPOD_GUIDE.md`) | docs retained; the box-side launch/watchdog/terminate scripts were never in git |
| 144 | `constraints-gpu.txt` GPU stack pins | Dependency drift | pinned constraints | in src/autodub |
| 145 | MuseTalk/LatentSync lip-sync (~2.3k lines + stage 7) | Owner removed lip sync; complexity | **removed entirely** (PR #21); 6 stages now | removed — never re-add (standing rule 3) |

## Docs / tooling

| # | Feature/capability | Problem it solved | How it was solved | Today |
|---|---|---|---|---|
| 146 | `ISSUES.md` single numbered tracker (104 items) + `ISSUES/ISSUE-<N>/` staging registry | Scattered issue knowledge; unvalidated code reaching pipeline | tracker + staging-ground workflow | in repo (AGENTS.md-binding) |
| 147 | `VERSIONS.md` clean semver ledger (1.0→1.18) + `VERSION` file + `app-v*` tags | `v*`/`vv*`/`exp-*` tag chaos; no linear release history | one append-only ledger + CI enforcement | in repo |
| 148 | `ISSUES_AND_SOLUTIONS.md` (v1–v9 product bug log), `HANDOFF.md` (agent handoff + standing rules + judging methodology), `AUDIT_LINE_BY_LINE.md` (+`AUDIT_NOTES.md`), `FINDINGS.md`, `docs/*` | Lost history/rationale | living + historical docs | in repo (historical where marked) |
| 149 | 119-file line-by-line audit + F-### findings; 4 high + F-025 fixed in post-audit commit | Unknown correctness of shipped tree | deterministic read-through | in repo; fixes landed (`eb358df`, `55af9cb`, `d0a8430`) |
| 150 | `MD_DIVERGENCE.md` M/D feature map | "Which line has what" confusion | structural diff doc | deleted w/ tree; content summarized in `VERSIONS.md` 1.11.4 / `ISSUES.md` #98 |
| 151 | `pipeline/layer_pipeline/` tree itself: monolith→phases split (item 85), `_shared/` M/D dedup (items 88/89), naming cleanup | 1400+ line monolith; byte-identical hand-maintained copies causing double-application bugs | restructure PRs #76/#78/#79 | tree deleted after ports verified (Phase E) |
| 152 | `--baseline v3.2` golden reproduction + parity test ("every version must reproduce v3.2") | Prevent silent regression vs owner's reference version | compat preset + parity test | **LOST** — deleted w/ tree; no reproduction mode in src/autodub (tags still exist on main) |
| 153 | `v3.0`→`v3.5.2` frozen snapshots + `same_ruler` comparison tooling | Traceable experimental history | tagged snapshots + scorer pinning | deleted (still on `main`); git tags `v3.*`/`exp-*` remain |
| 154 | Generic naming rule (no version-baked/`_vN` filenames) | Cryptic `_v34`/`_v353` names hid meaning | AGENTS.md rule + renames | in repo (10 test filenames grandfathered, F-075) |
| 155 | `ISSUES/ISSUE-*` preserved research (speed #7, emotion #13, multi-instance #14, affect-curve #45, stems design #102, nonverbal classifiers #56, LLM replacements #104) | Don't lose unimplemented work when deleting trees | registry folders | in repo |
| 156 | "How audio is judged" methodology (scorecard gates vs listening) | No human ear in the loop | metrics-first judgment (HANDOFF §11) | docs retained; tools deleted (#67) |
| 157 | Post-TTS per-take gender gate | A rendered take could flip gender after the speaker label was chosen | measure take gender, rerender on conflict, flag if still wrong | in src/autodub; needs GPU validation. After rewrites, a conflict is rerendered again, including from a same-gender line reference. A remaining conflict stays flagged for QA repair and is not marked PASS. The line is not silenced |
| 158 | Mux length follows the video, without `-shortest` | Subtitle or audio ending early cut the dubbed video | clamp mux to probed video duration | in src/autodub |
| 159 | Skip a tiny cue that repeats the previous line | A sliced track repeated one sentence in a window too short to speak | drop the repeated short cue before dubbing | in src/autodub |
| 160 | Rendered-wav overlap check against the next timestamp | Planned end and stacked audio length can disagree after the ±8% stretch cap | compare fitted wav duration with the next line start | in src/autodub; the mixer and the foreground stem stop a wav at the next line start, and QA records a rendered overlap. GPU listen still open |
| 161 | Original-vs-dub scoreboard in the v3.2 compare_metadata layout | Session-2 findings were hard to compare with the old two-video report | `ISSUES/ISSUE-107/compare_orig_vs_dub.py` writes `SCOREBOARD_SESSION2.txt` | staging report for the uploaded session-2 dub. Meaning and source-language leak stay unscored without back-ASR and residual stems. A new GPU dub still needs its own scoreboard |

---

## GPU-validation checklist (the owner's testing punch list)

Everything above whose honest status is **needs GPU validation** or
**merged-unverified-on-GPU**, ordered roughly cheapest-first:

1. **`--pick-dense-window` 10-min smoke** — confirms env, extract, Demucs on the pod (cheap gate before anything else).
2. **Basic 10-min dub on `--tts chatterbox-turbo` + `--translator nllb`** — core loop health; `qa_report.json`/`sync_report.json` drift ≤0.25 s.
3. **IndexTTS-2.5 real inference** (`scripts/install_indextts2.sh`, `--tts indextts2`, hybrid routing) — item 49's open question; compare expression vs Chatterbox on angry lines (party/dash material if clips exist).
4. **Emotion quality listen** — hybrid routing (#76), speaker-relative intensity (#72), paralinguistics (#77); check no angry→neutral at low intensity. Note: fusion/dims ports (#73/#74) are **unwired** — decide whether to wire before testing.
5. **Voice identity end-to-end** — VoiceIdentityRegistry match behavior + post-TTS identity gate (#56/#61); recalibrate `MATCH_COS=0.82`; confirm rerenders stay inside the timing window.
6. **Late-tolerance ceiling** (#35) — the ported 150 ms rule under `strict`/`legacy` incl. an `is_overlapping` case (original fix was GPU-verified in layer_pipeline, not re-verified in src/autodub).
7. **Gender/age evidence on a real cast** — `speaker_eval` vs `cast.json`; neural/face voters with real weights (not fakes); age groups.
8. **`char_stems`/`overlap_audio` A/B** (ISSUE-102) — GPU A/B separation quality *before* wiring them into stages; then wire at Stage 2/3.
9. **Background-speech discovery flag on** (#7/#8) — uncovered-speech promotion on a party scene; junk-filter behavior.
10. **Chunk mode** — `scripts/measure_chunking.py` on a real episode: wall time, VRAM, `joins_report.json`, speaker-ID consistency vs single run.
11. **Resume/cost sanity** — crash mid-Stage-5 → resume from `seg_XXXX.wav`; `batch --auto-stop-pod` actually terminates.
12. **Speed targets** — 10-min clip <10 min; then full 60-min episode vs 30-min goal (items 37/39, ISSUE-33/37).
13. **whisper-draft + LaBSE crosscheck + 4-bit NF4 path** — optional-model paths all fake-tested only.
14. **Language-generalization edge cases** — non-{en,ko,ja,zh} pair smoke (F-031/F-054/F-062/F-025 fixed post-audit; verify on real audio), `--target-lang` non-English intelligibility model pick.
15. **s3tokenizer dtype crash retry** (ISSUE-35 R0/R1) — may still reproduce on current Chatterbox-Turbo stack.
16. **ISSUE-104 LLM replacements** — drafts built (`transcript_corrector`, `line_lang_router`, `llm_verify_checks`, `llm_text_fit`, `emotion_tagger`, `speaker_gender_voter`; 18/18 stub tests) — each needs a real-adapter validation pass per `ISSUES/ISSUE-104/README.md`.
17. **Nonverbal classifier decision** (ISSUE-56) — once a human picks M-copy vs merged, `discovery/nonverbal.py` activates; then test laughs/screams stay original.
18. **K=4 multi-instance** (ISSUE-34) — only if the deleted multi-process design is ever rebuilt; design doc in `ISSUES/ISSUE-14/`.

## Genuinely LOST (built, then deleted with no replacement in src/autodub)

- **Death/violence-topic emotion override** (#75) — the only real-GPU-A/B-verified fix in the project; **not ported by design** — returns via ISSUE-104 `emotion_tagger` (semantic) + ISSUE-45 curve (prosodic). Tracked ISSUE-105.
- **Frozen per-line decision ledger** (#66) — **REBUILT** `ISSUES/ISSUE-105/decision_ledger.py` (self-test green; port after GPU run).
- **Full-column scorecard + CPU scorecard runner + UTMOS gate** (#67/#115) — tracked ISSUE-105 as a report extension over `qa_report`/`sync_report` + optional UTMOS gate.
- **`--baseline v3.2` golden reproduction + parity test** (#152).
- **Multi-instance K-process single-GPU runner** (#127) — design doc survives in `ISSUES/ISSUE-14/`; code gone.
- **CPU preflight script** (#130) — `preflight_check.py`.
- **Meaning/fact gate + name-pronunciation/respell machinery** (#26/#27) — **REBUILT** as `check_fact_preservation` (ISSUE-104) + `name_respell.py` (ISSUE-105), stub-tested.
- **`drop_bg_same_character`** (#70) — **REBUILT** `ISSUES/ISSUE-105/drop_bg_same_character.py` (self-test green).
- **Detector benchmark + model-selection flags** (#84), ablation ladder harness (#129), scorecard red-mark/UNFILLED report (#42), `--dialogues` JSON ingestion (#10), Silero-VAD audio-only discovery w/ per-span lang-ID (#9/#12).
- **Static language heuristics** (script regexes, stopwords, kinship terms, emotion cue lists, meta-chatter patterns, English fitting tables, hallucination phrases, interjection lists, carrier phrases) — deliberately deleted 1.18.0; consumers abstain honestly; **LLM replacements all pending — ISSUE-104**.

_Last updated 2027-01-01 against `cursor/session2-stack-timestamps-b017` (VERSION 1.18.3), based on `fix/audit-followups`. Rows 32, 157, and 160 were rechecked after the conflict pass. Row 161 records the session-2 scoreboard. Claims marked `(unverified)` were not independently re-confirmed in code this pass._
