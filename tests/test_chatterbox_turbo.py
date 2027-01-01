from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from autodub.audio.io import duration_seconds, load_wav
from autodub.config import get_settings
from autodub.gpu import auto_tts_workers, fake_gpu, tts_budget_for_backend, tts_workers_for_gpu
from autodub.tts.cache import segment_fingerprint
from autodub.tts.chatterbox import ChatterboxTTSBackend
from autodub.tts.chatterbox_turbo import (
    ChatterboxTurboTTSBackend,
    filter_turbo_generate_kwargs,
    inject_turbo_paralinguistics,
)
from tests.conftest import write_tone
from autodub.tts.factory import build_tts
from autodub.vram import (
    CHATTERBOX_TURBO_HEADROOM_GB,
    CHATTERBOX_TURBO_MAX_WORKERS,
    CHATTERBOX_TURBO_VRAM_PER_WORKER_GB,
)


class _TurboModel:
    sr = 24000

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def generate(
        self,
        text,
        repetition_penalty=1.2,
        min_p=0.00,
        top_p=0.95,
        audio_prompt_path=None,
        exaggeration=0.0,
        cfg_weight=0.0,
        temperature=0.8,
        top_k=1000,
        norm_loudness=True,
    ):
        self.calls.append(
            (
                text,
                {
                    "audio_prompt_path": audio_prompt_path,
                    "exaggeration": exaggeration,
                    "cfg_weight": cfg_weight,
                    "temperature": temperature,
                },
            )
        )
        return np.zeros(2400, dtype=np.float32)


def test_turbo_budget_constants_match_calibrated_plan():
    # A5000 session measured 3.3-6.4 GiB/Turbo worker (KV spikes on long
    # contexts); the old 3.5 budget oversubscribed 24 GB at 5 workers.
    assert CHATTERBOX_TURBO_VRAM_PER_WORKER_GB == 6.5
    assert CHATTERBOX_TURBO_HEADROOM_GB == 3.5
    assert CHATTERBOX_TURBO_MAX_WORKERS == 16
    per, reserve, cap = tts_budget_for_backend("chatterbox-turbo")
    assert (per, reserve, cap) == (6.5, 3.5, 16)
    # Standard Chatterbox / IndexTTS2 stay on their existing budgets.
    assert tts_budget_for_backend("chatterbox") == (4.0, 3.25, 16)
    assert tts_budget_for_backend("indextts2")[0] == 6.0


def test_turbo_vram_autoscaling_across_gpu_classes():
    assert tts_workers_for_gpu(12, backend="chatterbox-turbo") == 1
    assert tts_workers_for_gpu(16, backend="chatterbox-turbo") == 1
    assert tts_workers_for_gpu(20, backend="chatterbox-turbo") == 2
    assert tts_workers_for_gpu(24, backend="chatterbox-turbo") == 3
    assert tts_workers_for_gpu(48, backend="chatterbox-turbo") == 6
    assert tts_workers_for_gpu(80, backend="chatterbox-turbo") == 11
    # Unchanged standard Chatterbox sizing.
    assert tts_workers_for_gpu(12) == 2
    assert tts_workers_for_gpu(16) == 3
    assert tts_workers_for_gpu(24) == 5
    assert tts_workers_for_gpu(48) == 11
    assert tts_workers_for_gpu(80) == 16


def test_turbo_auto_workers_clamp_to_cpu_and_pending():
    a40 = [fake_gpu(48, name="NVIDIA A40")]
    assert auto_tts_workers(a40, backend="chatterbox-turbo", device="cuda", cpu_count=9) == 6
    assert auto_tts_workers(a40, backend="chatterbox-turbo", device="cuda", cpu_count=32) == 6
    assert auto_tts_workers(a40, backend="chatterbox-turbo", device="cuda", cpu_count=32, pending=4) == 4
    assert auto_tts_workers([fake_gpu(12)], backend="chatterbox-turbo", device="cuda", cpu_count=32) == 1
    assert auto_tts_workers([fake_gpu(16)], backend="chatterbox-turbo", device="cuda", cpu_count=32) == 1
    assert auto_tts_workers([fake_gpu(20)], backend="chatterbox-turbo", device="cuda", cpu_count=32) == 2
    assert auto_tts_workers([fake_gpu(24)], backend="chatterbox-turbo", device="cuda", cpu_count=32) == 3
    assert auto_tts_workers([fake_gpu(80)], backend="chatterbox-turbo", device="cuda", cpu_count=32) == 11


def test_settings_cli_and_factory_register_chatterbox_turbo(tmp_data: Path):
    settings = get_settings(backend="auto", tts="chatterbox-turbo", translator="stub", device="cpu")
    assert settings.tts == "chatterbox-turbo"
    aliased = get_settings(tts="chatterbox_turbo")
    assert aliased.tts == "chatterbox-turbo"
    backend = build_tts(settings)
    turbo = getattr(backend, "turbo", backend)
    assert isinstance(turbo, ChatterboxTurboTTSBackend)
    assert backend.name == "chatterbox-turbo"


def test_fingerprint_distinguishes_turbo_from_standard_chatterbox():
    common = dict(
        text="Don't go.",
        speaker="SPEAKER_00",
        emotion="urgent",
        emotion_intensity=0.7,
        target_lang="en",
        sample_rate=44100,
        exaggeration=0.5,
        cfg_weight=0.5,
    )
    turbo = segment_fingerprint(tts="chatterbox-turbo", **common)
    standard = segment_fingerprint(tts="chatterbox", **common)
    assert turbo != standard


def test_filter_turbo_kwargs_drops_unsupported_and_ignored_fields():
    def generate(text, audio_prompt_path=None, temperature=0.8, top_p=0.95):
        return text

    filtered = filter_turbo_generate_kwargs(
        generate,
        {
            "audio_prompt_path": "ref.wav",
            "temperature": 0.7,
            "exaggeration": 0.9,
            "cfg_weight": 0.3,
            "language_id": "en",
            "min_p": 0.1,
            "unknown_flag": True,
        },
    )
    assert filtered == {"audio_prompt_path": "ref.wav", "temperature": 0.7}


def test_turbo_synthesize_does_not_pass_blocked_kwargs(tmp_path: Path):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = _TurboModel()
    out = tmp_path / "line.wav"
    backend.synthesize(
        "Don't go.",
        out,
        language="en",
        exaggeration=0.9,
        cfg_weight=0.2,
        emotion="sad",
        emotion_intensity=0.8,
        temperature=0.75,
    )
    assert out.exists()
    text, kwargs = backend._model.calls[0]
    assert text == "Don't go."
    assert "[sigh]" not in text
    assert kwargs["exaggeration"] == 0.0
    assert kwargs["cfg_weight"] == 0.0
    assert kwargs["temperature"] == 0.75


def test_turbo_falls_back_when_import_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(sys.modules, "chatterbox.tts_turbo", None)

    loaded = {"standard": False}

    def fake_standard_load(self):
        loaded["standard"] = True
        self._model = _TurboModel()
        self._multilingual = False

    monkeypatch.setattr(ChatterboxTTSBackend, "_load", fake_standard_load)
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._load()
    assert backend._using_fallback is True
    assert loaded["standard"] is True
    assert isinstance(backend._fallback, ChatterboxTTSBackend)


def test_turbo_falls_back_when_weights_fail(monkeypatch: pytest.MonkeyPatch):
    fake_mod = types.ModuleType("chatterbox.tts_turbo")

    class BoomTurbo:
        @classmethod
        def from_pretrained(cls, device="cpu"):
            raise RuntimeError("network error downloading turbo weights")

    fake_mod.ChatterboxTurboTTS = BoomTurbo
    monkeypatch.setitem(sys.modules, "chatterbox", types.ModuleType("chatterbox"))
    monkeypatch.setitem(sys.modules, "chatterbox.tts_turbo", fake_mod)

    def fake_standard_load(self):
        self._model = object()
        self._multilingual = False

    monkeypatch.setattr(ChatterboxTTSBackend, "_load", fake_standard_load)
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._load()
    assert backend._using_fallback is True
    assert backend._fallback is not None


def test_factory_falls_back_to_standard_chatterbox_when_turbo_class_missing(monkeypatch: pytest.MonkeyPatch, tmp_data: Path):
    import autodub.tts.chatterbox_turbo as turbo_mod

    def boom(*_a, **_k):
        raise ImportError("ChatterboxTurboTTS missing")

    monkeypatch.setattr(turbo_mod, "ChatterboxTurboTTSBackend", boom)
    settings = get_settings(backend="auto", tts="chatterbox-turbo", translator="stub", device="cpu")
    backend = build_tts(settings)
    assert isinstance(backend, ChatterboxTTSBackend)


def test_paralinguistic_cues_preserve_existing_tags():
    assert inject_turbo_paralinguistics("Wait [gasp] what?", emotion="sad", intensity=0.9) == "Wait [gasp] what?"
    assert inject_turbo_paralinguistics("Don't go.", emotion="fearful", intensity=0.9) == "Don't go."
    assert inject_turbo_paralinguistics("Don't go.", emotion="fearful", intensity=0.9, enabled=True).startswith("[gasp]")
    assert inject_turbo_paralinguistics("Hello.", emotion="neutral", intensity=0.2) == "Hello."


def test_paralinguistic_tags_are_not_injected_by_default(tmp_path: Path):
    settings = get_settings(backend="auto", tts="chatterbox-turbo", translator="stub", device="cpu")
    assert settings.turbo_paralinguistics is False
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = _TurboModel()
    out = tmp_path / "sad.wav"
    backend.synthesize("Don't go.", out, language="en", emotion="sad", emotion_intensity=0.9)
    text, _kwargs = backend._model.calls[0]
    assert text == "Don't go."
    assert not text.startswith("[")


def test_turbo_short_refs_are_looped_past_five_seconds(tmp_path: Path):
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = _TurboModel()
    for duration in (1.5, 3.0):
        ref = write_tone(tmp_path / f"ref_{duration:.1f}.wav", duration)
        out = tmp_path / f"line_{duration:.1f}.wav"
        backend.synthesize("Stay with me.", out, language="en", speaker_ref=ref)
        _text, kwargs = backend._model.calls[-1]
        prompt = Path(kwargs["audio_prompt_path"])
        audio, sr = load_wav(prompt)
        assert duration_seconds(audio, sr) > 5.2


def test_turbo_line_error_falls_back_to_standard_chatterbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class BoomTurbo(_TurboModel):
        def generate(self, text, **kwargs):
            raise AssertionError("Audio prompt must be longer than 5 seconds!")

    seen = {"fallback": 0}

    def fake_standard(self, text, output_wav, **kwargs):
        seen["fallback"] += 1
        Path(output_wav).write_bytes(b"RIFF" + b"\x00" * 64)
        return Path(output_wav)

    monkeypatch.setattr(ChatterboxTTSBackend, "_load", lambda self: setattr(self, "_model", object()) or setattr(self, "_multilingual", False))
    monkeypatch.setattr(ChatterboxTTSBackend, "synthesize", fake_standard)
    backend = ChatterboxTurboTTSBackend(device="cpu")
    backend._model = BoomTurbo()
    out = tmp_path / "fallback.wav"
    backend.synthesize("Don't go.", out, language="en")
    assert seen["fallback"] == 1
    assert out.exists()
    assert out.stat().st_size > 0


def test_dockerfile_pins_chatterbox_and_installs_diffusers():
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    assert "diffusers==0.29.0" in text
    assert "chatterbox-tts==0.1.7" in text
    assert "torch==2.6.0" in text
    assert "transformers==5.2.0" in text
    assert "numpy>=1.26,<2.0" in text
    assert "from chatterbox.tts_turbo import ChatterboxTurboTTS" in text

