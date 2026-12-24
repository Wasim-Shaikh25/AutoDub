from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from autodub.tts.indextts2 import IndexTTS2Backend, build_indextts_infer_kwargs, duration_factor_for
from tests.conftest import write_tone


class FakeIndexTTS2Duration:
    def __init__(self) -> None:
        self.last: dict = {}

    def infer(
        self,
        spk_audio_prompt,
        text,
        output_path,
        emo_audio_prompt=None,
        emo_alpha=1.0,
        emo_vector=None,
        use_speed=False,
        target_dur=None,
        verbose=False,
        **kwargs,
    ):
        self.last = {
            "spk_audio_prompt": spk_audio_prompt,
            "text": text,
            "output_path": output_path,
            "emo_audio_prompt": emo_audio_prompt,
            "emo_alpha": emo_alpha,
            "emo_vector": emo_vector,
            "use_speed": use_speed,
            "target_dur": target_dur,
        }
        sr = 22050
        seconds = float(target_dur or 0.8)
        t = np.arange(int(seconds * sr), dtype=np.float32) / sr
        wav = 0.2 * np.sin(2 * np.pi * 196 * t)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, wav, sr)
        return output_path


class FakeIndexTTS25:
    def infer(
        self,
        spk_audio_prompt,
        text,
        output_path,
        lang="EN",
        emo_vector=None,
        duration_factor=1.0,
        **kwargs,
    ):
        self.last = {
            "lang": lang,
            "emo_vector": emo_vector,
            "duration_factor": duration_factor,
        }
        return output_path


def test_duration_factor_clamps_to_model_range():
    assert duration_factor_for("Hi", 10.0) == 2.0
    assert duration_factor_for("This is a much longer spoken English sentence", 0.2) == 0.5


def test_adapter_passes_clone_emotion_vector_and_target_duration(tmp_path: Path):
    speaker = write_tone(tmp_path / "spk.wav", 1.0)
    fake = FakeIndexTTS2Duration()
    kwargs = build_indextts_infer_kwargs(
        fake.infer,
        text="Don't go.",
        output_path=tmp_path / "out.wav",
        speaker_ref=speaker,
        emotion="angry",
        emotion_intensity=0.9,
        emotion_ref=None,
        target_duration=1.75,
        language="en",
    )
    assert kwargs["spk_audio_prompt"] == str(speaker)
    assert kwargs["use_speed"] is True
    assert kwargs["target_dur"] == 1.75
    assert kwargs["emo_vector"][1] > 0
    assert "emo_audio_prompt" not in kwargs


def test_adapter_prefers_line_emotion_audio_when_provided(tmp_path: Path):
    speaker = write_tone(tmp_path / "spk.wav", 1.0)
    line = write_tone(tmp_path / "line.wav", 0.8, freq=330)
    fake = FakeIndexTTS2Duration()
    kwargs = build_indextts_infer_kwargs(
        fake.infer,
        text="Wait.",
        output_path=tmp_path / "out.wav",
        speaker_ref=speaker,
        emotion="sad",
        emotion_intensity=0.7,
        emotion_ref=line,
        target_duration=1.1,
        language="en",
    )
    assert kwargs["emo_audio_prompt"] == str(line)
    assert kwargs["emo_alpha"] == 0.7
    assert kwargs["emo_vector"][2] > 0
    assert kwargs["target_dur"] == 1.1


def test_indextts2_backend_synthesize_writes_wav(tmp_path: Path):
    speaker = write_tone(tmp_path / "spk.wav", 1.2)
    fake = FakeIndexTTS2Duration()
    backend = IndexTTS2Backend(tmp_path, model=fake, sample_rate=44100)
    out = tmp_path / "line.wav"
    backend.synthesize(
        "I love you.",
        out,
        language="en",
        speaker_ref=speaker,
        emotion="happy",
        emotion_intensity=0.8,
        target_duration=1.4,
    )
    assert out.exists()
    assert fake.last["spk_audio_prompt"] == str(speaker)
    assert fake.last["target_dur"] == 1.4
    assert fake.last["emo_vector"][0] > 0


def test_duration_factor_path_for_indextts_25(tmp_path: Path):
    speaker = write_tone(tmp_path / "spk.wav", 1.0)
    fake = FakeIndexTTS25()
    kwargs = build_indextts_infer_kwargs(
        fake.infer,
        text="Stay with me tonight",
        output_path=tmp_path / "out.wav",
        speaker_ref=speaker,
        emotion="sad",
        emotion_intensity=0.6,
        emotion_ref=None,
        target_duration=2.4,
        language="en",
    )
    assert kwargs["lang"] == "EN"
    assert 0.5 <= kwargs["duration_factor"] <= 2.0
    assert "target_dur" not in kwargs
