"""Language code maps for Whisper, NLLB, Edge-TTS, and Chatterbox Multilingual."""

from __future__ import annotations

# Chatterbox Multilingual language_id values (ResembleAI). English is included
# so the map is complete; English synthesis still prefers Chatterbox-Turbo.
CHATTERBOX_MULTILINGUAL_LANGS: dict[str, str] = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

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
    "da": "dan_Latn",
    "el": "ell_Grek",
    "fi": "fin_Latn",
    "he": "heb_Hebr",
    "it": "ita_Latn",
    "ms": "zsm_Latn",
    "nl": "nld_Latn",
    "no": "nob_Latn",
    "pl": "pol_Latn",
    "sv": "swe_Latn",
    "sw": "swh_Latn",
    "tr": "tur_Latn",
}

# Female / male Edge-TTS neural voices keyed by ISO-639-1. Used for generic
# native target-language anchors; missing keys fall back to a Chatterbox prompt.
EDGE_VOICE_BANK: dict[str, dict[str, str]] = {
    "en": {"female": "en-US-JennyNeural", "male": "en-US-GuyNeural"},
    "ko": {"female": "ko-KR-SunHiNeural", "male": "ko-KR-InJoonNeural"},
    "ja": {"female": "ja-JP-NanamiNeural", "male": "ja-JP-KeitaNeural"},
    "zh": {"female": "zh-CN-XiaoxiaoNeural", "male": "zh-CN-YunxiNeural"},
    "es": {"female": "es-ES-ElviraNeural", "male": "es-ES-AlvaroNeural"},
    "fr": {"female": "fr-FR-DeniseNeural", "male": "fr-FR-HenriNeural"},
    "de": {"female": "de-DE-KatjaNeural", "male": "de-DE-ConradNeural"},
    "pt": {"female": "pt-BR-FranciscaNeural", "male": "pt-BR-AntonioNeural"},
    "hi": {"female": "hi-IN-SwaraNeural", "male": "hi-IN-MadhurNeural"},
    "ar": {"female": "ar-SA-ZariyahNeural", "male": "ar-SA-HamedNeural"},
    "ru": {"female": "ru-RU-SvetlanaNeural", "male": "ru-RU-DmitryNeural"},
    "it": {"female": "it-IT-ElsaNeural", "male": "it-IT-DiegoNeural"},
    "nl": {"female": "nl-NL-ColetteNeural", "male": "nl-NL-MaartenNeural"},
    "pl": {"female": "pl-PL-ZofiaNeural", "male": "pl-PL-MarekNeural"},
    "tr": {"female": "tr-TR-EmelNeural", "male": "tr-TR-AhmetNeural"},
    "sv": {"female": "sv-SE-SofieNeural", "male": "sv-SE-MattiasNeural"},
    "da": {"female": "da-DK-ChristelNeural", "male": "da-DK-JeppeNeural"},
    "fi": {"female": "fi-FI-NooraNeural", "male": "fi-FI-HarriNeural"},
    "no": {"female": "nb-NO-PernilleNeural", "male": "nb-NO-FinnNeural"},
    "el": {"female": "el-GR-AthinaNeural", "male": "el-GR-NestorasNeural"},
    "he": {"female": "he-IL-HilaNeural", "male": "he-IL-AvriNeural"},
    "ms": {"female": "ms-MY-YasminNeural", "male": "ms-MY-OsmanNeural"},
    "sw": {"female": "sw-KE-ZuriNeural", "male": "sw-KE-RafikiNeural"},
    "id": {"female": "id-ID-GadisNeural", "male": "id-ID-ArdiNeural"},
    "vi": {"female": "vi-VN-HoaiMyNeural", "male": "vi-VN-NamMinhNeural"},
    "th": {"female": "th-TH-PremwadeeNeural", "male": "th-TH-NiwatNeural"},
}

EDGE_VOICES = {code: voices["female"] for code, voices in EDGE_VOICE_BANK.items()}

WHISPER_LANGS = {
    "korean": "ko",
    "english": "en",
    "japanese": "ja",
    "chinese": "zh",
    "hindi": "hi",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "portuguese": "pt",
    "arabic": "ar",
    "russian": "ru",
}

# Short native prompt used only to build a clean TTS clone anchor.
ANCHOR_PROMPTS: dict[str, str] = {
    "en": "The documentary examines how modern networks operate across cities, tracing every step with clear and steady narration.",
    "ko": "이 다큐멘터리는 도시 곳곳의 현대 네트워크가 어떻게 움직이는지 차분하고 분명한 목소리로 살펴봅니다.",
    "ja": "このドキュメンタリーは、都市に広がる現代のネットワークがどのように動くのかを、落ち着いたはっきりした声でたどります。",
    "zh": "这部纪录片用平稳清晰的旁白，讲述现代网络如何在城市之间运转。",
    "es": "El documental examina cómo funcionan las redes modernas en las ciudades, con una narración clara y serena.",
    "fr": "Le documentaire examine comment les réseaux modernes fonctionnent dans les villes, avec une narration claire et posée.",
    "de": "Die Dokumentation zeigt, wie moderne Netze in den Städten arbeiten, mit klarer und ruhiger Erzählstimme.",
    "pt": "O documentário examina como as redes modernas funcionam nas cidades, com uma narração clara e estável.",
    "hi": "यह वृत्तचित्र शहरों में आधुनिक नेटवर्क के काम करने के तरीके को साफ और स्थिर आवाज़ में बताता है।",
    "ar": "يستعرض هذا الفيلم الوثائقي كيف تعمل الشبكات الحديثة في المدن بصوت واضح وهادئ.",
    "ru": "Документальный фильм спокойным и ясным голосом рассказывает, как современные сети работают в городах.",
    "it": "Il documentario spiega come funzionano le reti moderne nelle città, con una narrazione chiara e ferma.",
    "nl": "De documentaire laat horen hoe moderne netwerken in steden werken, met een heldere en rustige stem.",
    "pl": "Dokument pokazuje, jak nowoczesne sieci działają w miastach, spokojnym i wyraźnym głosem.",
    "tr": "Belgesel, modern ağların şehirlerde nasıl çalıştığını net ve sakin bir anlatımla inceler.",
    "sv": "Dokumentären visar hur moderna nätverk fungerar i städerna, med en tydlig och lugn berättarröst.",
    "da": "Dokumentaren viser, hvordan moderne netværk fungerer i byerne, med en klar og rolig fortællerstemme.",
    "fi": "Dokumentti kertoo selkeällä ja rauhallisella äänellä, miten modernit verkot toimivat kaupungeissa.",
    "no": "Dokumentaren viser hvordan moderne nettverk fungerer i byene, med en klar og rolig fortellerstemme.",
    "el": "Το ντοκιμαντέρ εξηγεί πώς λειτουργούν τα σύγχρονα δίκτυα στις πόλεις, με καθαρή και ήρεμη αφήγηση.",
    "he": "הסרט הדוקומנטרי בוחן כיצד רשתות מודרניות פועלות בערים, בקריינות ברורה ורגועה.",
    "ms": "Dokumentari ini meneliti bagaimana rangkaian moden beroperasi di bandar, dengan narasi yang jelas dan tenang.",
    "sw": "Makala haya yanaeleza jinsi mitandao ya kisasa inavyofanya kazi mijini, kwa sauti iliyo wazi na tulivu.",
}


def normalize_lang(lang: str | None, default: str = "en") -> str:
    key = (lang or default or "en").strip().lower().replace("_", "-")
    if not key:
        return default
    aliases = {
        "eng": "en",
        "english": "en",
        "kor": "ko",
        "korean": "ko",
        "jpn": "ja",
        "japanese": "ja",
        "zho": "zh",
        "chi": "zh",
        "chinese": "zh",
        "cmn": "zh",
        "hin": "hi",
        "hindi": "hi",
        "spa": "es",
        "fra": "fr",
        "fre": "fr",
        "deu": "de",
        "ger": "de",
        "por": "pt",
        "ara": "ar",
        "rus": "ru",
        "nld": "nl",
        "dut": "nl",
        "ell": "el",
        "gre": "el",
        "heb": "he",
        "msa": "ms",
        "may": "ms",
        "nob": "no",
        "nb": "no",
        "nn": "no",
        "swe": "sv",
        "tur": "tr",
        "pol": "pl",
        "ita": "it",
        "fin": "fi",
        "dan": "da",
    }
    if key in aliases:
        return aliases[key]
    return key.split("-", 1)[0]


def is_english(lang: str | None) -> bool:
    return normalize_lang(lang, default="en") == "en"


def chatterbox_supported_languages() -> dict[str, str]:
    """Return Chatterbox Multilingual language_id -> display name.

    Prefer the installed package map when present so new Chatterbox languages
    appear without a code change. Fall back to the documented 23-language set.
    """
    discovered = _discover_chatterbox_languages()
    if discovered:
        merged = dict(CHATTERBOX_MULTILINGUAL_LANGS)
        merged.update(discovered)
        return merged
    return dict(CHATTERBOX_MULTILINGUAL_LANGS)


def supported_target_languages() -> list[tuple[str, str]]:
    langs = chatterbox_supported_languages()
    return [(code, langs[code]) for code in sorted(langs, key=lambda c: (c != "en", langs[c].lower()))]


def is_supported_target_language(lang: str | None) -> bool:
    return normalize_lang(lang) in chatterbox_supported_languages()


def chatterbox_language_id(lang: str | None) -> str:
    code = normalize_lang(lang)
    supported = chatterbox_supported_languages()
    if code in supported:
        return code
    raise ValueError(
        f"Unsupported Chatterbox target language: {lang!r}. "
        f"Supported: {', '.join(sorted(supported))}"
    )


def nllb_code(lang: str) -> str:
    key = normalize_lang(lang, default="en")
    raw = (lang or "en").lower()
    if raw in NLLB_CODES:
        return NLLB_CODES[raw]
    if key not in NLLB_CODES:
        raise ValueError(f"Unsupported NLLB language: {lang}")
    return NLLB_CODES[key]


def whisper_code(lang: str) -> str:
    key = (lang or "ko").lower()
    mapped = WHISPER_LANGS.get(key)
    if mapped:
        return mapped
    return normalize_lang(lang, default="ko")


def edge_voice_for(lang: str, override: str | None = None, *, gender: str = "female") -> str:
    if override:
        return override
    code = normalize_lang(lang, default="en")
    bank = EDGE_VOICE_BANK.get(code) or EDGE_VOICE_BANK["en"]
    g = (gender or "female").strip().lower()
    if g in {"male", "m"}:
        return bank.get("male") or bank["female"]
    return bank.get("female") or next(iter(bank.values()))


def edge_voices_for(lang: str) -> dict[str, str]:
    code = normalize_lang(lang, default="en")
    return dict(EDGE_VOICE_BANK.get(code) or {})


def anchor_prompt_for(lang: str) -> str:
    code = normalize_lang(lang, default="en")
    return ANCHOR_PROMPTS.get(code) or ANCHOR_PROMPTS["en"]


def back_asr_model_for(lang: str | None) -> tuple[str, str]:
    """Return (faster-whisper model, language) for in-loop TTS verification."""
    code = normalize_lang(lang, default="en")
    if code == "en":
        return "small.en", "en"
    return "small", code


def tts_route_for(target_lang: str | None, requested: str = "chatterbox") -> str:
    """English targets may use Turbo; every other Chatterbox language uses Multilingual."""
    name = (requested or "chatterbox").strip().lower()
    if name in {"stub", "edge", "indextts2"}:
        return name
    if is_english(target_lang):
        return name if name in {"chatterbox", "chatterbox-turbo"} else "chatterbox"
    return "chatterbox"


def _discover_chatterbox_languages() -> dict[str, str]:
    for module_name in ("chatterbox.mtl_tts", "chatterbox.models.mtl_tts", "chatterbox"):
        try:
            module = __import__(module_name, fromlist=["SUPPORTED_LANGUAGES"])
        except Exception:
            continue
        raw = getattr(module, "SUPPORTED_LANGUAGES", None)
        parsed = _parse_language_map(raw)
        if parsed:
            return parsed
        cls = getattr(module, "ChatterboxMultilingualTTS", None)
        if cls is not None:
            parsed = _parse_language_map(getattr(cls, "SUPPORTED_LANGUAGES", None))
            if parsed:
                return parsed
    return {}


def _parse_language_map(raw: object) -> dict[str, str]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        out = {}
        for key, value in raw.items():
            code = normalize_lang(str(key), default="")
            if not code:
                continue
            label = str(value).strip() if not isinstance(value, dict) else str(value.get("name") or code)
            out[code] = label or CHATTERBOX_MULTILINGUAL_LANGS.get(code, code)
        return out
    if isinstance(raw, (list, tuple, set)):
        out = {}
        for item in raw:
            code = normalize_lang(str(item), default="")
            if code:
                out[code] = CHATTERBOX_MULTILINGUAL_LANGS.get(code, code)
        return out
    return {}
