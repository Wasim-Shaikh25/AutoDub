# ISSUE-104 — LLM-based dynamic language checks (replacing removed heuristics)

## Status
**Open — deferred.** The static approximations below were deleted in the
language-agnostic cleanup (feature/clean-versioning). Their consumers now
abstain honestly. Each should be reimplemented as an LLM call (via
`translate/llm_adapter.complete_*`) rather than per-language data tables.

## Removed heuristics — reimplement via LLM

| Removed | Was | Deferred replacement |
|---|---|---|
| `SCRIPT_LANGS` script-range regexes | detected ko/ja/zh/ru/ar/hi/th subtitles by Unicode block | LLM language-id call on cue samples (`verify_cues_language`) |
| `STOPWORDS` Latin stop-word votes | en/es/fr/de/pt/id/vi subtitle detection | same LLM language-id call |
| `SOURCE_SCRIPT_RULES` | flagged target text still in source script | LLM "is this still <source_lang>?" check in `verify_candidate` |
| `LLM_META_RES` patterns | caught "Sure, here is..." / "(from Korean)" meta-chatter | LLM verifier prompt asking whether output is clean dialogue |
| English contraction/expansion/discourse tables (`_TEXT_FIT_RULES`, `FILLER`/`PROTECTED`, `STOCK_TAILS`, `EXPAND_MARKERS`, `EXPAND_MAP`) | `compress_target_text`/`expand_target_text`/`condense_to_window`/`_tighten`/`_expand` | LLM rewrite prompts (rewrite_concise/fuller already exist; make them the primary path) |
| `EMOTION_CUES` ko/en cue lists | `infer_emotion_offline` lexical emotion tagging | reuse existing SenseVoice/LLM emotion path for all languages |
| `KINSHIP_TERMS` Korean address terms | `text_gender_votes` speaker-gender evidence | LLM per-cluster gender vote (mirrors `llm_text_age_votes`) |
| `INTERJECTION_WORDS` | `_is_interjection` no-LLM fallback | always route through `llm_adapter` classification |
| `HALLUCINATION_PHRASES` + `_CREDIT_RE` | Whisper "thanks for watching" / subtitle-credit hallucinations | LLM hallucination classifier on low-confidence segments |
| `_is_nonsense_token`'s `{"음","어","아","uh","um","ah",...}` ko/en filler set | `is_hallucinated_text` all-filler-tokens guard | LLM filler/interjection check, same classifier as the `HALLUCINATION_PHRASES` row above |
| `_looks_like_laugh_or_murmur`'s `{"ha","haha","hmm","uh","laugh","laughter",...}` en word set | `classify_vocal_layers` ambient-bed-vs-dubbed layer gate | LLM "is this a non-lexical vocalization (laugh/murmur/filler)?" check per segment, or fold into the hallucination classifier above |
| English literal-gloss function-word check | `looks_awkward_english` NLLB word-for-word detection | LLM translation-quality gate |
| `STUB_PHRASES` KO→EN table + English stand-in | `StubTranslator` output | stub now passes text through; tests that need realistic output use the LLM path |
| `CHATTERBOX_RETRY_CARRIERS` | crash-retry carrier phrases | TTS retry candidates come from LLM rephrasing |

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
