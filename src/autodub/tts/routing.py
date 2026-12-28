"""Language-agnostic TTS and back-ASR routing."""

from __future__ import annotations

from autodub.languages import (
    back_asr_model_for,
    chatterbox_language_id,
    is_english,
    is_supported_target_language,
    normalize_lang,
)

ENGLISH_TTS = "chatterbox-turbo"
MULTILINGUAL_TTS = "chatterbox"
PASSTHROUGH_TTS = {"stub", "edge", "indextts2"}


def resolve_tts_backend(tts: str | None, target_lang: str | None) -> str:
    """Pick the synthesis engine from the requested backend and target language.

    English keeps Chatterbox-Turbo when that (or auto/chatterbox) is requested.
    Every other Chatterbox-supported language routes to Chatterbox Multilingual.
    Stub, Edge, and IndexTTS2 stay as the caller asked.
    """
    name = (tts or MULTILINGUAL_TTS).strip().lower().replace("_", "-")
    if name in PASSTHROUGH_TTS:
        return name
    lang = normalize_lang(target_lang, default="en")
    if is_english(lang):
        if name in {"chatterbox-turbo", "chatterboxturbo", "turbo", "auto", ""}:
            return ENGLISH_TTS
        if name == "chatterbox":
            return "chatterbox"
        return ENGLISH_TTS if name.startswith("chatterbox") else name
    if not is_supported_target_language(lang):
        raise ValueError(
            f"Target language {target_lang!r} is not supported by Chatterbox Multilingual"
        )
    # Turbo is English-only; any non-English target uses the multilingual model.
    return MULTILINGUAL_TTS


def resolve_tts_language_id(target_lang: str | None) -> str | None:
    """language_id for Chatterbox Multilingual; None for the English Turbo path."""
    lang = normalize_lang(target_lang, default="en")
    if is_english(lang):
        return None
    return chatterbox_language_id(lang)


def resolve_back_asr(target_lang: str | None) -> dict[str, str]:
    model, language = back_asr_model_for(target_lang)
    return {"model": model, "language": language}


def uses_native_target_anchors(source_lang: str | None, target_lang: str | None) -> bool:
    """Cross-language dubs clone from native target-language anchors, not source refs."""
    src = normalize_lang(source_lang, default="ko")
    tgt = normalize_lang(target_lang, default="en")
    return src != tgt
