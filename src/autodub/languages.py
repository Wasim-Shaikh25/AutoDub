"""Single registry for language-keyed *identifiers* in AutoDub.

RULE: this is the only module allowed to contain ISO language codes or
language names. It holds mechanical mappings only — backend code tables,
voice/label ids, and model capability sets. Everywhere else passes a runtime
language code into the accessors below; a language absent from a table means
the feature abstains or degrades loudly — never silently borrows another
language's data.

Heuristic language data (script regexes, stop-word lists, emotion cue lists,
kinship terms, meta-phrase patterns, text-fitting rule tables, interjection
allowlists) was REMOVED — those were static approximations that silently
mis-gated other languages. Their consumers now abstain honestly; LLM-based
dynamic replacements are tracked in ISSUES/ISSUE-104.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Product defaults. The only place a concrete default language may appear.
# ---------------------------------------------------------------------------

DEFAULT_SOURCE_LANG = "auto"
DEFAULT_TARGET_LANG = "en"

# ---------------------------------------------------------------------------
# Normalization: every accepted spelling/ISO-3/name -> the canonical short code.
# ---------------------------------------------------------------------------

LANG_ALIASES: dict[str, str] = {
    # full names
    "korean": "ko", "english": "en", "japanese": "ja", "chinese": "zh",
    "spanish": "es", "french": "fr", "german": "de", "portuguese": "pt",
    "hindi": "hi", "indonesian": "id", "vietnamese": "vi", "thai": "th",
    "russian": "ru", "arabic": "ar",
    # ISO-639-2/3 bibliographic+terminology tags
    "kor": "ko", "eng": "en", "jpn": "ja", "chi": "zh", "zho": "zh",
    "spa": "es", "fra": "fr", "fre": "fr", "deu": "de", "ger": "de",
    "por": "pt", "hin": "hi", "ind": "id", "vie": "vi", "tha": "th",
    "rus": "ru", "ara": "ar", "arb": "ar",
    # already-canonical codes self-map so callers can pass either form
    "ko": "ko", "en": "en", "ja": "ja", "zh": "zh", "zh-cn": "zh-cn",
    "zh-tw": "zh-tw", "es": "es", "fr": "fr", "de": "de", "pt": "pt",
    "hi": "hi", "id": "id", "vi": "vi", "th": "th", "ru": "ru", "ar": "ar",
}


def normalize_lang(lang: str) -> str:
    """Canonical short code for any accepted spelling, tag, or name."""
    value = (lang or "").strip().lower()
    return LANG_ALIASES.get(value, value)


# ---------------------------------------------------------------------------
# Backend code maps.
# ---------------------------------------------------------------------------

NLLB_CODES = {
    "ko": "kor_Hang", "en": "eng_Latn", "ja": "jpn_Jpan",
    "zh": "zho_Hans", "zh-cn": "zho_Hans", "zh-tw": "zho_Hant",
    "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", "pt": "por_Latn",
    "hi": "hin_Deva", "id": "ind_Latn", "vi": "vie_Latn", "th": "tha_Thai",
    "ru": "rus_Cyrl", "ar": "arb_Arab",
}

EDGE_VOICES = {
    "en": "en-US-JennyNeural", "ko": "ko-KR-SunHiNeural", "ja": "ja-JP-NanamiNeural",
    "zh": "zh-CN-XiaoxiaoNeural", "es": "es-ES-ElviraNeural", "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural", "pt": "pt-BR-FranciscaNeural", "hi": "hi-IN-SwaraNeural",
    "id": "id-ID-GadisNeural", "vi": "vi-VN-HoaiMyNeural", "th": "th-TH-PremwadeeNeural",
    "ru": "ru-RU-SvetlanaNeural", "ar": "ar-SA-ZariyahNeural",
}

# Whisper's own language-name spellings (names the tokenizer accepts).
WHISPER_LANGS = {
    "korean": "ko", "english": "en", "japanese": "ja", "chinese": "zh",
    "spanish": "es", "french": "fr", "german": "de", "portuguese": "pt",
    "hindi": "hi", "indonesian": "id", "vietnamese": "vi", "thai": "th",
    "russian": "ru", "arabic": "ar",
}

# Language ids the multilingual Chatterbox checkpoint advertises.
CHATTERBOX_LANG_IDS = frozenset({
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
})

# IndexTTS-2 emotion-label tokens the checkpoint was trained with.
INDEXTTS_LABELS = {"en": "EN", "zh": "ZH", "ja": "JA", "es": "ES"}

# Chatterbox-Turbo (the 350M one-step checkpoint) is English-only.
TURBO_LANGS = frozenset({"en"})

# SenseVoice-small emotion tagger understands exactly these.
SENSEVOICE_LANGS = frozenset({"zh", "en", "yue", "ja", "ko"})


def nllb_code(lang: str) -> str:
    if not lang:
        raise ValueError("nllb_code requires a language code (got empty input)")
    key = lang.lower()
    if key not in NLLB_CODES:
        raise ValueError(f"Unsupported NLLB language: {lang}")
    return NLLB_CODES[key]


def whisper_code(lang: str) -> str:
    if not lang:
        raise ValueError("whisper_code requires a language code (got empty input)")
    key = lang.lower()
    return WHISPER_LANGS.get(key, key)


def edge_voice_for(lang: str, override: str | None = None) -> str:
    if override:
        return override
    if not lang:
        raise ValueError("edge_voice_for requires a language code (got empty input)")
    voice = EDGE_VOICES.get(lang.lower())
    if voice is None:
        logger.warning("No Edge-TTS voice mapped for language %r; falling back to en-US", lang)
        voice = EDGE_VOICES[DEFAULT_TARGET_LANG]
    return voice


def chatterbox_lang_id(lang: str) -> str:
    """Checkpoint language_id, or DEFAULT_TARGET_LANG with a warning when unmapped."""
    key = (lang or "").lower()
    if not key:
        raise ValueError("chatterbox_lang_id requires a language code (got empty input)")
    if key in CHATTERBOX_LANG_IDS:
        return key
    base = key.split("-")[0]
    if base in CHATTERBOX_LANG_IDS:
        return base
    logger.warning("Chatterbox has no language_id for %r; using %r", lang, DEFAULT_TARGET_LANG)
    return DEFAULT_TARGET_LANG


def indextts_label(lang: str) -> str:
    """Emotion-label token for the IndexTTS-2 checkpoint; warns on unmapped langs."""
    key = (lang or "").lower()
    label = INDEXTTS_LABELS.get(key)
    if label is None:
        logger.warning("IndexTTS-2 has no emotion label for %r; using %r", lang, INDEXTTS_LABELS[DEFAULT_TARGET_LANG])
        label = INDEXTTS_LABELS[DEFAULT_TARGET_LANG]
    return label


def turbo_supports(lang: str) -> bool:
    return normalize_lang(lang) in TURBO_LANGS or (lang or "").lower() in TURBO_LANGS


# ---------------------------------------------------------------------------
# Model capability sets.
# ---------------------------------------------------------------------------

# Whisper's translate task can only output English.
WHISPER_TRANSLATE_TARGETS = frozenset({"en"})
# tiny.en/base.en monolingual checkpoints exist only for English.
WHISPER_MONO_MODEL_LANGS = frozenset({"en"})
# Latin-script target languages (token-level checks treat them alike).
LATIN_LANGS = frozenset({"en", "es", "fr", "de", "pt", "id", "vi"})


def whisper_translate_supports(target_lang: str) -> bool:
    return normalize_lang(target_lang) in WHISPER_TRANSLATE_TARGETS


def whisper_translate_output_lang() -> str:
    """The language Whisper's translate task emits, regardless of source."""
    return DEFAULT_TARGET_LANG


def intelligibility_whisper_models(lang: str) -> tuple[str, ...]:
    """faster-whisper model names for back-ASR checks on this language."""
    if normalize_lang(lang) in WHISPER_MONO_MODEL_LANGS:
        return ("tiny.en", "base.en")
    return ("tiny", "base")
