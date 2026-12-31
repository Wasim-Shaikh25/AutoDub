from __future__ import annotations

import json

import numpy as np
import pytest

from autodub.audio.speaker_evidence import (
    apply_speaker_overrides,
    estimate_formants,
    formant_vote,
    fuse_speaker_gender,
    load_overrides,
    text_gender_votes,
)
from autodub.models import DialogueSegment

SR = 16000


def _vowel(f0: float, formants: tuple[float, float, float], seconds: float = 2.0) -> np.ndarray:
    n = int(seconds * SR)
    src = np.zeros(n, dtype=np.float64)
    src[:: int(SR / f0)] = 1.0
    out = src
    for fc in formants:
        r = np.exp(-np.pi * 90.0 / SR)
        theta = 2 * np.pi * fc / SR
        b1, b2 = 2 * r * np.cos(theta), -r * r
        y = np.zeros(n)
        y1 = y2 = 0.0
        for i in range(n):
            v = out[i] + b1 * y1 + b2 * y2
            y[i] = v
            y2, y1 = y1, v
        out = y
    out = out / (np.max(np.abs(out)) + 1e-9) * 0.5
    return out.astype(np.float32)


def test_formant_estimator_separates_male_and_female_tracts():
    male = estimate_formants(_vowel(120, (500, 1500, 2450)), SR)
    female = estimate_formants(_vowel(210, (600, 1800, 3050)), SR)
    assert male and female
    assert female["f3"] > male["f3"] + 300
    assert formant_vote(_vowel(120, (500, 1500, 2450)), SR).gender == "male"
    assert formant_vote(_vowel(210, (600, 1800, 3050)), SR).gender == "female"


def test_text_votes_use_address_terms_not_substrings():
    # Kinship-term tables removed (ISSUE-104, LLM replacement): the text voter
    # now abstains on every language instead of silently voting Korean-only.
    assert text_gender_votes(["오빠, 어디 가?", "언니!"]) == (0, 0)
    assert text_gender_votes(["형, 도와줘", "누나가 왔어"]) == (0, 0)
    assert text_gender_votes(["형사가 왔다", "형제"]) == (0, 0)


def _seg(i, text="", gender="unknown", f0=0.0, dur=2.0):
    return DialogueSegment(id=f"seg_{i}", start=i * 3.0, end=i * 3.0 + dur, text=text, speaker="SPEAKER_00",
                           gender=gender, median_f0_hz=f0)


@pytest.mark.skip(reason="text-voter abstains until the LLM replacement lands -- ISSUE-104")
def test_text_evidence_overrules_borderline_pitch():
    mono = np.zeros(SR * 30, dtype=np.float32)
    segs = [_seg(0, "오빠, 가지 마", "male", 168.0), _seg(1, "오빠!", "male", 170.0)]
    d = fuse_speaker_gender("SPEAKER_00", segs, mono, SR, f0_gender="male", f0_hz=169.0)
    assert d.gender == "female"
    assert any(v.name == "text" for v in d.votes)


def test_clear_pitch_with_no_other_evidence_is_kept():
    mono = np.zeros(SR * 30, dtype=np.float32)
    segs = [_seg(0, "안녕", "male", 110.0, 3.0), _seg(1, "그래", "male", 112.0, 3.0)]
    d = fuse_speaker_gender("SPEAKER_00", segs, mono, SR, f0_gender="male", f0_hz=111.0)
    assert d.gender == "male" and not d.review


def test_disagreement_is_flagged_for_review():
    mono = _vowel(210, (600, 1800, 3050), seconds=6.0)
    mono = np.concatenate([mono, np.zeros(SR * 10, dtype=np.float32)])
    segs = [_seg(0, "x", "male", 150.0, 3.0), _seg(1, "y", "male", 150.0, 3.0)]
    for s in segs:
        s.start, s.end = (0.0, 3.0) if s.id == "seg_0" else (3.0, 6.0)
    d = fuse_speaker_gender("SPEAKER_00", segs, mono, SR, f0_gender="male", f0_hz=150.0)
    assert d.review
    assert {v.name for v in d.votes} >= {"f0", "formant"}


def test_overrides_merge_and_force_gender(tmp_path):
    path = tmp_path / "speaker_overrides.json"
    path.write_text(json.dumps({"merge": {"SPEAKER_07": "SPEAKER_02"}, "SPEAKER_02": {"gender": "female"}}))
    segs = [_seg(0, gender="male"), _seg(1, gender="male")]
    segs[0].speaker = "SPEAKER_02"
    segs[1].speaker = "SPEAKER_07"
    forced = apply_speaker_overrides(segs, load_overrides(path))
    assert [s.speaker for s in segs] == ["SPEAKER_02", "SPEAKER_02"]
    assert [s.gender for s in segs] == ["female", "female"]
    assert forced["SPEAKER_02"].source == "override"


def test_formant_downsampling_removes_energy_above_the_new_nyquist():
    import numpy as np

    from autodub.audio.speaker_evidence import _resample_lowpass

    sr = 44100
    t = np.arange(sr) / sr
    wanted = np.sin(2 * np.pi * 1000 * t)
    out_of_band = np.sin(2 * np.pi * 9000 * t)  # would alias to 1 kHz at 10 kHz sampling
    low = _resample_lowpass((wanted + out_of_band).astype(np.float32), sr, 10000)
    clean = _resample_lowpass(wanted.astype(np.float32), sr, 10000)
    assert low.size == 10000
    assert float(np.max(np.abs(low - clean))) < 0.02


def test_speakers_needing_review_lists_only_unsettled_speakers(tmp_path):
    import json

    from autodub.stages.speakers import speakers_needing_review

    stage3 = tmp_path / "stage3"
    stage3.mkdir()
    (stage3 / "speakers.json").write_text(json.dumps([
        {"speaker": "SPEAKER_00", "gender": "male", "gender_review": False},
        {"speaker": "SPEAKER_01", "gender": "female", "gender_review": True, "gender_confidence": 0.55},
        {"speaker": "SPEAKER_02", "gender": "male", "age_group": "senior", "age_review": True},
    ]), encoding="utf-8")
    flagged = speakers_needing_review(tmp_path)
    assert [r["speaker"] for r in flagged] == ["SPEAKER_01", "SPEAKER_02"]
    assert speakers_needing_review(tmp_path / "missing") == []


def test_review_list_can_be_limited_to_speakers_present_in_the_chunk(tmp_path):
    import json

    from autodub.stages.speakers import speakers_needing_review

    stage3 = tmp_path / "stage3"
    stage3.mkdir()
    (stage3 / "speakers.json").write_text(json.dumps([
        {"speaker": "SPEAKER_01", "gender": "female", "gender_review": True},
        {"speaker": "SPEAKER_02", "gender": "male", "gender_review": True},
    ]), encoding="utf-8")
    assert [r["speaker"] for r in speakers_needing_review(tmp_path, only={"SPEAKER_02"})] == ["SPEAKER_02"]
    assert len(speakers_needing_review(tmp_path)) == 2


def test_merge_collects_flagged_speakers_from_every_chunk(tmp_path):
    import json

    from autodub.chunks import _collect_speakers_needing_review

    metas = []
    for i, speakers in enumerate((["SPEAKER_01"], ["SPEAKER_01", "SPEAKER_03"], [])):
        report = tmp_path / f"r{i}.json"
        report.write_text(json.dumps({"speakers_needing_review": [{"speaker": s, "gender": "female"} for s in speakers]}), encoding="utf-8")
        metas.append({"index": i, "outputs": {"sync_report": str(report)}})
    metas.append({"index": 3, "outputs": {"sync_report": str(tmp_path / "missing.json")}})
    flagged = _collect_speakers_needing_review(metas)
    assert [r["speaker"] for r in flagged] == ["SPEAKER_01", "SPEAKER_03"]
    assert flagged[0]["chunks"] == [0, 1] and flagged[1]["chunks"] == [1]


def test_web_ui_shows_speakers_that_need_review():
    from pathlib import Path

    js = (Path(__file__).resolve().parents[1] / "src" / "autodub" / "server" / "static" / "app.js").read_text(encoding="utf-8")
    assert "speakers_needing_review" in js and "Check speakers" in js
