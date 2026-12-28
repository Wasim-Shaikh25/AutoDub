from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.audio.intelligibility import STRICT_OVERLAP, check_intelligibility
from autodub.audio.intensity import FG_FLOOR_DB, dialogue_target_db, match_intensity, rms_to_db
from autodub.audio.io import load_wav, to_mono
from autodub.sync.engine import SyncConfig, line_fits_window
from autodub.translate.base import expand_english, spoken_budget_seconds, target_word_budget
from autodub.tts.names import normalize_tts_names
from tests.conftest import write_tone


def test_active_speech_loudness_ignores_internal_pauses(tmp_path: Path):
    sr = 16000
    speech = 0.25 * np.sin(2 * np.pi * 180 * np.arange(int(0.6 * sr)) / sr)
    silence = np.zeros(int(0.8 * sr), dtype=np.float32)
    clip = np.concatenate([speech, silence, speech]).astype(np.float32)
    src = tmp_path / "paused.wav"
    dst = tmp_path / "norm.wav"
    sf.write(str(src), clip, sr)
    target = dialogue_target_db("foreground", -28.0)
    assert target >= FG_FLOOR_DB - 1e-6
    assert -18.0 <= FG_FLOOR_DB <= -16.0
    _rms, out_db = match_intensity(src, dst, target_db=target)
    audio, out_sr = load_wav(dst)
    # Whole-clip RMS is diluted by the pause; active-speech level should sit near the floor.
    whole = rms_to_db(float(np.sqrt(np.mean(np.square(to_mono(audio))))))
    assert out_db >= target - 1.5
    assert whole < out_db - 0.5


def test_clarity_floor_lifts_quiet_foreground():
    assert dialogue_target_db("foreground", -30.0) >= -18.0
    assert dialogue_target_db("foreground", -12.5) <= -12.0


def test_natural_timing_rejects_lines_that_finish_1_5s_early():
    natural = SyncConfig(mode="natural")
    assert line_fits_window(2.22, 2.40, natural)
    assert line_fits_window(1.10, 2.40, natural)  # 1.3s early stays acceptable
    assert not line_fits_window(1.00, 2.60, natural)  # 1.6s early
    assert spoken_budget_seconds(4.0, 0.6) == 3.4
    assert target_word_budget(spoken_budget_seconds(4.0, 0.6), 2.5) >= 8


def test_proper_name_tts_preprocessing_is_language_agnostic():
    assert normalize_tts_names("Is she the daughter of Ume Hye-rin?") == "Is she the daughter of Ume Hye rin?"
    assert normalize_tts_names("Park Wang-yeol arrived.") == "Park Wang yeol arrived."
    assert normalize_tts_names("a well-known plan") == "a well-known plan"
    assert "Hye-rin" not in normalize_tts_names("Hye-rin")
    assert normalize_tts_names("Don't go, I'm here.") == "Don't go, I'm here."


def test_expand_english_does_not_add_english_tails_to_other_languages():
    hindi = "क्या वह उमे ह्ये रिन की बेटी है?"
    assert expand_english(hindi, 4.0, target_lang="hi") == hindi
    english = expand_english("Stay.", 4.0, target_lang="en")
    assert english != "Stay."


def test_strict_back_asr_overlap_gate(tmp_path: Path):
    wav = write_tone(tmp_path / "line.wav", 0.8)
    weak = check_intelligibility(
        wav,
        "Stay with me tonight please",
        transcribe_fn=lambda _p: "Stay with someone else",
    )
    assert weak.overlap < STRICT_OVERLAP
    assert not weak.ok
    good = check_intelligibility(
        wav,
        "Stay with me tonight please",
        transcribe_fn=lambda _p: "Stay with me tonight please",
    )
    assert good.ok
    assert good.overlap >= STRICT_OVERLAP
