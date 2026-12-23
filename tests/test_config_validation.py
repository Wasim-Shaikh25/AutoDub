from __future__ import annotations

import pytest
from pydantic import ValidationError

from autodub.config import get_settings


@pytest.mark.parametrize(
    "overrides",
    [
        {"tts": "foo"},
        {"lipsync": "xyz"},
        {"sync_mode": "zzz"},
        {"translator": "qq"},
        {"loudness_mode": "loud"},
        {"device": "tpu"},
        {"backend": "gpu"},
    ],
)
def test_invalid_enum_overrides_raise_validation_error(tmp_data, overrides):
    with pytest.raises(ValidationError):
        get_settings(**overrides)


def test_valid_overrides_still_apply(tmp_data):
    settings = get_settings(tts="stub", translator="stub", lipsync="none", sync_mode="exact", backend="stub", device="cpu")
    assert settings.tts == "stub"
    assert settings.translator == "stub"
    assert settings.sync_mode == "exact"
