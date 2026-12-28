from __future__ import annotations

from pathlib import Path

import pytest

from autodub.audio.intelligibility import normalize_words, word_error_rate
from autodub.config import get_settings
from autodub.languages import (
    back_asr_model_for,
    chatterbox_language_id,
    is_supported_target_language,
    nllb_code,
    supported_target_languages,
)
from autodub.tts.anchors import ensure_native_anchors, pick_native_anchor
from autodub.tts.chatterbox import _chatterbox_lang
from autodub.tts.factory import build_tts
from autodub.tts.routing import resolve_back_asr, resolve_tts_backend, uses_native_target_anchors


def test_supported_languages_include_all_chatterbox_codes():
    codes = {code for code, _name in supported_target_languages()}
    for code in ("en", "hi", "ar", "zh", "ja", "ko", "fr", "de", "es", "pt", "ru", "tr", "pl"):
        assert code in codes
        assert is_supported_target_language(code)
        assert chatterbox_language_id(code) == code
        assert nllb_code(code)


def test_english_routes_to_turbo_and_small_en():
    assert resolve_tts_backend("chatterbox-turbo", "en") == "chatterbox-turbo"
    assert resolve_tts_backend("chatterbox", "en") == "chatterbox"
    assert back_asr_model_for("en") == ("small.en", "en")
    assert resolve_back_asr("en")["model"] == "small.en"


@pytest.mark.parametrize("lang", ["hi", "fr", "ar", "zh", "ja", "ko", "de"])
def test_non_english_routes_to_multilingual_and_small(lang: str):
    assert resolve_tts_backend("chatterbox-turbo", lang) == "chatterbox"
    assert resolve_tts_backend("chatterbox", lang) == "chatterbox"
    assert _chatterbox_lang(lang) == lang
    model, language = back_asr_model_for(lang)
    assert model == "small"
    assert language == lang
    settings = get_settings(backend="auto", tts="chatterbox-turbo", translator="stub", device="cpu", target_lang=lang)
    assert settings.tts == "chatterbox"
    assert settings.target_lang == lang


def test_unsupported_target_language_is_rejected():
    with pytest.raises(ValueError):
        get_settings(backend="auto", tts="chatterbox", translator="stub", device="cpu", target_lang="xx")


def test_native_anchors_are_selected_by_language_and_gender(tmp_path: Path):
    def fake_synth(text: str, wav_path: Path, voice: str) -> None:
        wav_path.write_bytes(b"RIFF" + b"\x00" * 80)

    anchors = ensure_native_anchors(tmp_path, "fr", synthesize_fn=fake_synth)
    assert "female" in anchors and "male" in anchors
    assert Path(anchors["female"]["path"]).exists()
    picked = pick_native_anchor(anchors, gender="male")
    assert picked is not None and picked.name in {"male.wav", "male_mid.wav"}
    assert uses_native_target_anchors("en", "fr")
    assert not uses_native_target_anchors("en", "en")


def test_intelligibility_tokenizer_handles_non_latin_scripts():
    assert normalize_words("नमस्ते दुनिया") 
    assert word_error_rate("नमस्ते दुनिया", "नमस्ते दुनिया") == 0.0
    assert word_error_rate("مرحبا بالعالم", "") == 1.0


def test_factory_keeps_stub_passthrough(tmp_data: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", target_lang="hi")
    assert build_tts(settings).name == "stub"
