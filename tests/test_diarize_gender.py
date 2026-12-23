from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.audio.diarize import (
    assign_speakers,
    classify_gender,
    estimate_clip_acoustics,
    estimate_wav_gender,
    gender_pure_segments,
    genders_conflict,
)
from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.speakers import load_refs, run_speaker_refs
from autodub.stages.synthesize import _select_line_refs
from autodub.stages.transcribe import load_segments, save_segments


SR = 16000


def _sawtooth(freq: float, duration: float, sr: int = SR, amp: float = 0.4) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    wave = 2.0 * (t * freq - np.floor(0.5 + t * freq))
    return (amp * wave).astype(np.float32)


def _pulse_train(freq: float, duration: float, sr: int = SR, amp: float = 0.9) -> np.ndarray:
    n = int(duration * sr)
    audio = np.zeros(n, dtype=np.float32)
    period = max(1, int(round(sr / freq)))
    audio[::period] = amp
    kernel = np.hanning(9).astype(np.float32)
    kernel /= float(kernel.sum()) or 1.0
    return np.convolve(audio, kernel, mode="same").astype(np.float32)


def _write_voiced_bed(
    path: Path,
    spans: list[tuple[float, float, float, str]],
    *,
    duration: float,
    sr: int = SR,
    kind: str = "saw",
) -> Path:
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    synth = _sawtooth if kind == "saw" else _pulse_train
    for start, end, freq, name in spans:
        a, b = int(start * sr), int(end * sr)
        clip = synth(freq, (b - a) / sr, sr=sr)
        audio[a:b] = clip[: b - a]
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)
    return path


def _segments_from_spans(spans: list[tuple[float, float, float, str]], speaker: str = "SPEAKER_00") -> list[DialogueSegment]:
    segs = []
    for i, (start, end, _freq, name) in enumerate(spans):
        segs.append(
            DialogueSegment(
                id=f"seg_{i:04d}",
                start=start,
                end=end,
                text=name,
                speaker=speaker,
            )
        )
    return segs


MIXED_SPANS = [
    (0.30, 2.40, 115.0, "male-a"),
    (2.70, 4.80, 225.0, "female-a"),
    (5.10, 7.20, 118.0, "male-b"),
    (7.50, 9.60, 230.0, "female-b"),
    (9.90, 12.00, 320.0, "child-a"),
]


def test_classify_gender_pitch_bands():
    assert classify_gender(115.0, duration_s=1.0, voiced_frames=20) == "male"
    assert classify_gender(160.0, duration_s=1.0, voiced_frames=20) == "male"
    assert classify_gender(168.0, duration_s=1.0, voiced_frames=20) == "unknown"
    assert classify_gender(175.0, duration_s=1.0, voiced_frames=20) == "female"
    assert classify_gender(225.0, duration_s=1.0, voiced_frames=20) == "female"
    assert classify_gender(255.0, duration_s=1.0, voiced_frames=20) == "female"
    assert classify_gender(280.0, duration_s=1.0, voiced_frames=20) == "female"
    assert classify_gender(320.0, duration_s=1.0, voiced_frames=20) == "female"
    assert (
        classify_gender(
            320.0,
            duration_s=1.0,
            voiced_frames=20,
            f0_p10=310.0,
            spectral_centroid_hz=1950.0,
            highband_ratio=0.22,
        )
        == "child"
    )
    assert classify_gender(0.0, duration_s=1.0, voiced_frames=20) == "unknown"
    assert classify_gender(120.0, duration_s=0.05, voiced_frames=1) == "unknown"
    assert genders_conflict("male", "female")
    assert genders_conflict("female", "child")
    assert not genders_conflict("male", "unknown")


def _child_voice(duration: float, sr: int = SR, f0: float = 320.0) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    period = max(1, int(round(sr / f0)))
    pulse = np.zeros(n, dtype=np.float32)
    pulse[::period] = 1.0
    env = np.convolve(pulse, np.hanning(max(9, int(0.01 * sr))).astype(np.float32), mode="same")
    env /= float(env.max()) or 1.0
    wave = (
        1.00 * np.sin(2 * np.pi * 1000 * t)
        + 0.80 * np.sin(2 * np.pi * 2200 * t)
        + 0.55 * np.sin(2 * np.pi * 3400 * t)
    )
    return (0.35 * wave * env).astype(np.float32)


@pytest.mark.parametrize("kind", ["saw", "pulse"])
@pytest.mark.parametrize(
    "freq,gender",
    [(115.0, "male"), (225.0, "female"), (280.0, "female")],
)
def test_f0_and_gender_on_synthetic_voices(kind: str, freq: float, gender: str):
    clip = _sawtooth(freq, 1.2) if kind == "saw" else _pulse_train(freq, 1.2)
    acoustics = estimate_clip_acoustics(clip, SR)
    assert acoustics.gender == gender
    assert acoustics.median_f0_hz == pytest.approx(freq, rel=0.08)


def test_child_voice_requires_high_f0_and_spectral_cues():
    acoustics = estimate_clip_acoustics(_sawtooth(320.0, 1.2), SR)
    assert acoustics.median_f0_hz == pytest.approx(320.0, rel=0.08)
    assert acoustics.gender == "child"
    high_female = estimate_clip_acoustics(_sawtooth(270.0, 1.2), SR)
    assert high_female.gender == "female"


def test_segment_model_gender_defaults_are_backwards_compatible():
    old = DialogueSegment.from_dict(
        {"id": "seg_0000", "start": 0.0, "end": 1.0, "text": "hello", "speaker": "SPEAKER_00"}
    )
    assert old.gender == "unknown"
    assert old.median_f0_hz == 0.0
    fresh = DialogueSegment.from_dict(
        {
            "id": "seg_0001",
            "start": 0.0,
            "end": 1.0,
            "text": "hello",
            "gender": "female",
            "median_f0_hz": 221.5,
        }
    )
    assert fresh.gender == "female"
    assert fresh.median_f0_hz == pytest.approx(221.5)


def test_ungated_fallback_separates_male_female_child_without_hf_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    vocals = _write_voiced_bed(tmp_path / "vocals.wav", MIXED_SPANS, duration=12.3)
    segs = _segments_from_spans(MIXED_SPANS, speaker="SPEAKER_00")
    assign_speakers(segs, vocals, collapsed_hint=True)

    by_name = {s.text: s for s in segs}
    assert by_name["male-a"].gender == "male"
    assert by_name["female-a"].gender == "female"
    assert by_name["child-a"].gender == "child"
    assert by_name["male-a"].speaker == by_name["male-b"].speaker
    assert by_name["female-a"].speaker == by_name["female-b"].speaker
    speakers = {s.speaker for s in segs}
    assert len(speakers) >= 3
    assert by_name["male-a"].speaker != by_name["female-a"].speaker
    assert by_name["female-a"].speaker != by_name["child-a"].speaker
    assert by_name["male-a"].speaker != by_name["child-a"].speaker
    # Opposite genders never share a cluster.
    clusters: dict[str, set[str]] = {}
    for seg in segs:
        clusters.setdefault(seg.speaker, set()).add(seg.gender)
    for genders in clusters.values():
        known = genders - {"unknown"}
        assert len(known) <= 1


def test_gender_guard_splits_pyannote_single_speaker_collapse(tmp_path: Path):
    vocals = _write_voiced_bed(tmp_path / "vocals.wav", MIXED_SPANS, duration=12.3)
    segs = _segments_from_spans(MIXED_SPANS, speaker="SPEAKER_00")
    # Pretend pyannote ran and collapsed every actor onto SPEAKER_00.
    assign_speakers(segs, vocals, collapsed_hint=True)
    males = [s for s in segs if s.gender == "male"]
    females = [s for s in segs if s.gender == "female"]
    children = [s for s in segs if s.gender == "child"]
    assert males and females and children
    assert {s.speaker for s in males}.isdisjoint({s.speaker for s in females})
    assert {s.speaker for s in females}.isdisjoint({s.speaker for s in children})
    assert {s.speaker for s in males}.isdisjoint({s.speaker for s in children})


def test_gender_guard_splits_mixed_pyannote_clusters(tmp_path: Path):
    vocals = _write_voiced_bed(tmp_path / "vocals.wav", MIXED_SPANS, duration=12.3)
    segs = _segments_from_spans(MIXED_SPANS)
    # Two pyannote IDs, but each cluster still mixes genders.
    segs[0].speaker = "SPEAKER_00"  # male
    segs[1].speaker = "SPEAKER_00"  # female
    segs[2].speaker = "SPEAKER_01"  # male
    segs[3].speaker = "SPEAKER_01"  # female
    segs[4].speaker = "SPEAKER_01"  # child
    assign_speakers(segs, vocals, collapsed_hint=False)
    by_speaker: dict[str, set[str]] = {}
    for seg in segs:
        by_speaker.setdefault(seg.speaker, set()).add(seg.gender)
    for genders in by_speaker.values():
        assert len(genders - {"unknown"}) <= 1
    assert segs[0].speaker != segs[1].speaker
    assert segs[2].speaker != segs[3].speaker
    assert segs[3].speaker != segs[4].speaker


def test_stage3_refs_are_gender_pure_without_hf_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    work = tmp_path / "work"
    vocals = work / "stage1" / "vocals.wav"
    _write_voiced_bed(vocals, MIXED_SPANS, duration=12.3)
    segs = _segments_from_spans(MIXED_SPANS, speaker="SPEAKER_00")
    save_segments(work, segs)

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    refs = run_speaker_refs(work, settings)
    assert len(refs) >= 3
    stored = load_segments(work)
    genders = {s.speaker: s.gender for s in stored if s.is_dubbed}
    assert set(genders.values()) >= {"male", "female", "child"}

    speakers_meta = json.loads((work / "stage3" / "speakers.json").read_text(encoding="utf-8"))
    assert len(speakers_meta) >= 3
    for row in speakers_meta:
        assert row["gender"] in {"male", "female", "child"}
        assert row["lines"] >= 1
        assert row["median_f0_hz"] > 0

    for speaker, ref in refs.items():
        gender, f0 = estimate_wav_gender(ref)
        expected = genders[speaker]
        assert not genders_conflict(expected, gender)
        if expected == "male":
            assert f0 <= 160.0
        elif expected == "female":
            assert 175.0 <= f0 < 255.0
        elif expected == "child":
            assert f0 >= 295.0

    loaded = load_refs(work)
    assert set(loaded) == set(refs)


def test_gender_pure_reference_rejects_opposite_f0_outliers():
    segs = [
        DialogueSegment("a", 0.0, 1.0, "m", speaker="SPEAKER_00", gender="male", median_f0_hz=118.0),
        DialogueSegment("b", 1.2, 2.2, "f", speaker="SPEAKER_00", gender="female", median_f0_hz=220.0),
        DialogueSegment("c", 2.4, 3.4, "m2", speaker="SPEAKER_00", gender="male", median_f0_hz=112.0),
    ]
    pure = gender_pure_segments(segs, "male")
    assert {s.id for s in pure} == {"a", "c"}


def test_stage5_never_assigns_opposite_gender_reference(tmp_path: Path):
    work = tmp_path / "work"
    stage3 = work / "stage3"
    lines = stage3 / "lines"
    lines.mkdir(parents=True)
    male_ref = stage3 / "SPEAKER_00.wav"
    female_ref = stage3 / "SPEAKER_01.wav"
    sf.write(str(male_ref), _sawtooth(115.0, 2.4), SR)
    sf.write(str(female_ref), _sawtooth(225.0, 2.4), SR)

    female_line = DialogueSegment(
        "seg_0001",
        0.0,
        2.2,
        "female line",
        speaker="SPEAKER_00",  # deliberately wrong cluster id
        gender="female",
        median_f0_hz=225.0,
    )
    male_line = DialogueSegment(
        "seg_0000",
        0.0,
        2.2,
        "male line",
        speaker="SPEAKER_01",
        gender="male",
        median_f0_hz=115.0,
    )
    sf.write(str(lines / "seg_0001.wav"), _sawtooth(225.0, 2.2), SR)
    sf.write(str(lines / "seg_0000.wav"), _sawtooth(115.0, 2.2), SR)
    # Extra opposite-gender line that intensity matching must ignore.
    sf.write(str(lines / "seg_0099.wav"), _sawtooth(118.0, 2.2), SR)

    refs = {"SPEAKER_00": str(male_ref), "SPEAKER_01": str(female_ref)}
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")

    class _Feat:
        intensity_class = "normal"
        intensity_mean = 0.1

    female_speaker_ref, _emo = _select_line_refs(work, refs, female_line, _Feat(), settings)
    male_speaker_ref, _emo = _select_line_refs(work, refs, male_line, _Feat(), settings)
    assert female_speaker_ref is not None
    assert male_speaker_ref is not None
    female_gender, _ = estimate_wav_gender(female_speaker_ref)
    male_gender, _ = estimate_wav_gender(male_speaker_ref)
    assert female_gender != "male"
    assert male_gender != "female"
    assert not genders_conflict("female", female_gender)
    assert not genders_conflict("male", male_gender)


def test_stage5_short_female_line_does_not_fall_back_to_male_cluster_ref(tmp_path: Path):
    work = tmp_path / "work"
    stage3 = work / "stage3"
    lines = stage3 / "lines"
    lines.mkdir(parents=True)
    male_ref = stage3 / "SPEAKER_00.wav"
    sf.write(str(male_ref), _sawtooth(115.0, 3.0), SR)
    # Short female slice: below the 2s / 1.2s clone preference, so Stage 5
    # must still refuse the male cluster reference.
    female_line = DialogueSegment(
        "seg_0003",
        0.0,
        0.8,
        "short female",
        speaker="SPEAKER_00",
        gender="female",
        median_f0_hz=225.0,
    )
    sf.write(str(lines / "seg_0003.wav"), _sawtooth(225.0, 0.8), SR)
    refs = {"SPEAKER_00": str(male_ref)}
    settings = get_settings(backend="stub", tts="indextts2", translator="stub", device="cpu")

    class _Feat:
        intensity_class = "normal"
        intensity_mean = 0.1

    speaker_ref, _emo = _select_line_refs(work, refs, female_line, _Feat(), settings)
    assert speaker_ref is not None
    gender, f0 = estimate_wav_gender(speaker_ref)
    assert gender != "male"
    assert f0 == 0.0 or f0 >= 175.0
