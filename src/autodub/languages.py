"""Language code maps for Whisper, NLLB, and Edge-TTS."""

from __future__ import annotations

NLLB_CODES = {
    "ko": "kor_Hang",
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-tw": "zho_Hant",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "pt": "por_Latn",
    "hi": "hin_Deva",
    "id": "ind_Latn",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
}

EDGE_VOICES = {
    "en": "en-US-JennyNeural",
    "ko": "ko-KR-SunHiNeural",
    "ja": "ja-JP-NanamiNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "es": "es-ES-ElviraNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
}

WHISPER_LANGS = {
    "korean": "ko",
    "english": "en",
    "japanese": "ja",
    "chinese": "zh",
}


def nllb_code(lang: str) -> str:
    key = (lang or "en").lower()
    if key not in NLLB_CODES:
        raise ValueError(f"Unsupported NLLB language: {lang}")
    return NLLB_CODES[key]


def whisper_code(lang: str) -> str:
    key = (lang or "ko").lower()
    return WHISPER_LANGS.get(key, key)


def edge_voice_for(lang: str, override: str | None = None) -> str:
    if override:
        return override
    return EDGE_VOICES.get((lang or "en").lower(), "en-US-JennyNeural")
