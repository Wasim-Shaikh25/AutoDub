# ISSUE-104 — LLM-based dynamic language checks (replacing removed heuristics)

## Design rule (binding — owner directive)
**No hardcode, no glossary, no fixed lists — everything comes from the AI
model.** A module may not contain lookup tables keyed by language, word lists,
cue lists, or hand-set name/pronunciation data. Where a normal (non-AI) tool
cannot determine something, record the gap and abstain — never hand-wire a
heuristic substitute. The only exceptions are mechanical identifiers a backend
requires (e.g. `languages.py` code/voice maps) and the TTS control vocabulary
(`emotion.py`'s label taxonomy) — the latter is itself transitional and
deprecates once `emo_text`-style free-form emotion conditioning lands (ISSUE-45).

## Status
**Ported into `src/autodub/lang_llm.py` and wired into subtitle discovery, translation verify, ASR correction, text fit, emotion tagging, and gender text votes.** Live answer quality still needs a real-adapter GPU listen. Without an adapter every check abstains. Prompts name only the job's source and target language.
The static approximations below were deleted in the language-agnostic cleanup
(feature/clean-versioning). Their consumers abstain honestly. This folder now
holds the draft modules that were ported into `src/autodub/lang_llm.py`.
Each replacement is an LLM call via `translate/llm_adapter` (`complete_json`,
strict-JSON contracts, honest abstain/fallback on any failure). A real-adapter
GPU listen is still required for answer quality.

Each module imports `autodub` via `PYTHONPATH=src` (with a self-locating
`sys.path` bootstrap so it also runs without the env var), has a docstring
naming the src function it replaces, and a standalone `__main__` self-test
driven by the deterministic `_StubAdapter` in `tests_104.py`:

    PYTHONPATH=src python ISSUES/ISSUE-104/tests_104.py   # 18 tests, all passing (re-verified)

| Draft module | Replaces | Entry point |
|---|---|---|
| `transcript_corrector.py` | `HALLUCINATION_PHRASES`/`_CREDIT_RE`, `_is_nonsense_token` filler set (`asr/hallucination.py`), `_looks_like_laugh_or_murmur` (`audio/gating.py`) | `correct_transcript_segments(segments, source_lang, adapter)` |
| `line_lang_router.py` | `detect_text_language`/`cue_matches_language` script-regex + stop-word stack (`subtitles/language.py`) | `route_lines(texts, (source_lang, target_lang), adapter)` |
| `llm_verify_checks.py` | `_META_RE`/`_is_sure_meta`, `SOURCE_SCRIPT_RULES`, literal-gloss function-word check, `_is_interjection` (`translate/verify.py`) | `check_meta_chatter` / `check_source_language_leak` / `check_literal_gloss` / `check_fact_preservation` / `is_bare_interjection` / `run_verify_checks` |
| `llm_text_fit.py` | `_TEXT_FIT_RULES`, `FILLER`/`PROTECTED`, `STOCK_TAILS`, `EXPAND_MARKERS`, `EXPAND_MAP` (`translate/base.py`, `sync/variants.py`) | `fit_text_to_window(text, target_seconds, lang, adapter, mode)` + `*_llm` signature-shape wrappers |
| `emotion_tagger.py` | `EMOTION_CUES` ko/en lists (`emotion.py`'s `infer_emotion_offline`) | `tag_emotion(text, context_window, adapter)` |
| `speaker_gender_voter.py` | `KINSHIP_TERMS` Korean address terms (`audio/speaker_evidence.py`'s `text_gender_votes`) | `llm_text_gender_votes(speaker_lines, source_lang, adapter)` |

## Removed heuristics — reimplement via LLM

| Removed | Was | Deferred replacement | Draft status |
|---|---|---|---|
| `SCRIPT_LANGS` script-range regexes | detected ko/ja/zh/ru/ar/hi/th subtitles by Unicode block | LLM language-id call on cue samples (`verify_cues_language`) | **drafted** — `line_lang_router.py` is the per-line language-id primitive `verify_cues_language` would consume; stub-tested |
| `STOPWORDS` Latin stop-word votes | en/es/fr/de/pt/id/vi subtitle detection | same LLM language-id call | **drafted** — `line_lang_router.py` |
| `SOURCE_SCRIPT_RULES` | flagged target text still in source script | LLM "is this still <source_lang>?" check in `verify_candidate` | **drafted** — `llm_verify_checks.py::check_source_language_leak` |
| `LLM_META_RES` patterns | caught "Sure, here is..." / "(from Korean)" meta-chatter | LLM verifier prompt asking whether output is clean dialogue | **drafted** — `llm_verify_checks.py::check_meta_chatter` |
| English contraction/expansion/discourse tables (`_TEXT_FIT_RULES`, `FILLER`/`PROTECTED`, `STOCK_TAILS`, `EXPAND_MARKERS`, `EXPAND_MAP`) | `compress_target_text`/`expand_target_text`/`condense_to_window`/`_tighten`/`_expand` | LLM rewrite prompts (rewrite_concise/fuller already exist; make them the primary path) | **drafted** — `llm_text_fit.py` (`compress`/`expand`/`condense` modes; numbers+entities preserved by contract check) |
| `EMOTION_CUES` ko/en cue lists | `infer_emotion_offline` lexical emotion tagging | reuse existing SenseVoice/LLM emotion path for all languages | **drafted** — `emotion_tagger.py` (text-side path; labels constrained to `emotion.EMOTIONS` via `normalize_emotion`, falls back to `infer_emotion_offline` punctuation rules) |
| `KINSHIP_TERMS` Korean address terms | `text_gender_votes` speaker-gender evidence | LLM per-cluster gender vote (mirrors `llm_text_age_votes`) | **drafted** — `speaker_gender_voter.py::llm_text_gender_votes`, same abstain-to-zero semantics as the age voter |
| `INTERJECTION_WORDS` | `_is_interjection` no-LLM fallback | always route through `llm_adapter` classification | **drafted** — `llm_verify_checks.py::is_bare_interjection` (no word list; `False` on failure = stricter side, matching the old LLM-failure path) |
| `HALLUCINATION_PHRASES` + `_CREDIT_RE` | Whisper "thanks for watching" / subtitle-credit hallucinations | LLM hallucination classifier on low-confidence segments | **drafted** — `transcript_corrector.py` (`drop` flag → `drop_candidate`; Whisper confidence hints fed into the prompt) |
| `_is_nonsense_token`'s `{"음","어","아","uh","um","ah",...}` ko/en filler set | `is_hallucinated_text` all-filler-tokens guard | LLM filler/interjection check, same classifier as the `HALLUCINATION_PHRASES` row above | **drafted** — `transcript_corrector.py` (same prompt; `vocalization` flag distinguishes filler from dialogue) |
| `_looks_like_laugh_or_murmur`'s `{"ha","haha","hmm","uh","laugh","laughter",...}` en word set | `classify_vocal_layers` ambient-bed-vs-dubbed layer gate | LLM "is this a non-lexical vocalization (laugh/murmur/filler)?" check per segment, or fold into the hallucination classifier above | **drafted** — `transcript_corrector.py` `vocalization` flag → `correction.nonlexical` (folded in, as the table allows) |
| English literal-gloss function-word check | `looks_awkward_english` NLLB word-for-word detection | LLM translation-quality gate | **drafted** — `llm_verify_checks.py::check_literal_gloss` |
| `STUB_PHRASES` KO→EN table + English stand-in | `StubTranslator` output | stub now passes text through; tests that need realistic output use the LLM path | **no module needed** — done as stated; `tests_104.py`'s `_StubAdapter` is the deterministic LLM-path stand-in |
| `CHATTERBOX_RETRY_CARRIERS` | crash-retry carrier phrases | TTS retry candidates come from LLM rephrasing | **covered** — `llm_text_fit.py` is the rephrasing primitive the retry path would call; no separate carrier table needed |

## What remains language-keyed (intentionally)

`languages.py` keeps **mechanical identifier mappings only**: backend code
tables (`NLLB_CODES`, `WHISPER_LANGS`), voice/label ids (`EDGE_VOICES`,
`CHATTERBOX_LANG_IDS`, `INDEXTTS_LABELS`), model capability sets
(`TURBO_LANGS`, `SENSEVOICE_LANGS`, `WHISPER_TRANSLATE_TARGETS`,
`WHISPER_MONO_MODEL_LANGS`, `LATIN_LANGS`), and `LANG_ALIASES` normalization.
These are API facts, not heuristics — a missing language abstains loudly.

## Behavior impact until replaced

- `detect_text_language` returns "" → subtitle language verification accepts tracks unverified
- `text_gender_votes` → (0,0): text channel contributes no gender evidence (audio voters still run)
- `compress/expand/condense` → near-no-ops; Stage-5 LLM rewrites are now the only fitting path
- `infer_emotion_offline` → punctuation-only (still catches "!"/"…")
- `_is_interjection` → LLM adapter required, else abstains
- `is_hallucinated_text` → confidence metrics + repetition/nonsense-shape checks only; single-token fillers ("uh"/"um"/"음"/"어") no longer special-cased, only empty/single-repeated-char/≥3-char-loop tokens
- `classify_vocal_layers` → laugh/murmur lines with decent ASR confidence now classify by acoustic SNR alone (foreground/background_speech) instead of being forced to `ambient_bed`; only empty-text or low-confidence/short lines still land in `ambient_bed`

## What porting still needs (step 4 gate)

1. A real-adapter validation run (local `LocalLLMAdapter` or a remote
   OpenAI-compatible endpoint) against real ASR/subtitle output — the stub
   tests prove contract handling, not answer quality.
2. Wiring decisions at each consumer call site (e.g. `verify_translation_line`
   gains the three checks behind its existing `llm_adapter` parameter;
   `fuse_speaker_gender` maps `{male, female}` counts onto `Vote("text", …)`
   weights the same way it used `(female_hits, male_hits)`).
3. Re-run the full existing test suite after each port, per `ISSUES/README.md`
   step 4.
