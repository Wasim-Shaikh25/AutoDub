from __future__ import annotations

import json

import numpy as np

from autodub.audio.speaker_age import (
    AGE_CHILD, AGE_SENIOR, AGE_TEEN, AGE_UNKNOWN, AGE_YOUNG,
    age_to_group, fuse_all_ages, label_to_group, make_face_age_voter, norm_age_group,
)
from autodub.audio.speaker_evidence import apply_speaker_overrides, temporary_voters
from autodub.models import DialogueSegment


def seg(i, speaker, start, end, text, gender="unknown"):
    return DialogueSegment(id=f"s{i}", start=start, end=end, text=text, speaker=speaker, gender=gender)


MONO = np.zeros(16000, dtype=np.float32)


def test_age_groups_and_labels():
    assert [age_to_group(a) for a in (8, 15, 25, 45, 70)] == ["child", "teen", "young_adult", "adult", "senior"]
    assert label_to_group("20s") == AGE_YOUNG and label_to_group("sixties") == AGE_SENIOR
    assert label_to_group("child") == AGE_CHILD and label_to_group("???") == AGE_UNKNOWN
    assert norm_age_group("Young Adult") == AGE_YOUNG and norm_age_group("elderly") == AGE_SENIOR


def test_next_speaker_address_term_sets_age():
    segs = [seg(0, "A", 0, 2, "저기요"), seg(1, "B", 2.2, 4, "할아버지, 이쪽으로 오세요"), seg(2, "A", 4.5, 6, "그래")]
    groups = {"A": [segs[0], segs[2]], "B": [segs[1]]}
    d = fuse_all_ages(groups, MONO, 16000)
    assert d["A"].group == AGE_SENIOR and segs[0].age_group == AGE_SENIOR
    assert d["B"].group == AGE_UNKNOWN  # nothing said about B


def test_address_ignored_when_far_away_or_same_speaker():
    segs = [seg(0, "A", 0, 2, "응"), seg(1, "B", 20, 22, "할머니")]
    assert fuse_all_ages({"A": [segs[0]], "B": [segs[1]]}, MONO, 16000)["A"].group == AGE_UNKNOWN
    same = [seg(0, "A", 0, 2, "응"), seg(1, "A", 2.2, 4, "할머니")]
    assert fuse_all_ages({"A": same}, MONO, 16000)["A"].group == AGE_UNKNOWN


def test_아가씨_is_not_a_child_term():
    segs = [seg(0, "A", 0, 2, "네"), seg(1, "B", 2.1, 3, "아가씨, 잠깐만요")]
    d = fuse_all_ages({"A": [segs[0]], "B": [segs[1]]}, MONO, 16000)
    assert d["A"].group == AGE_YOUNG


def test_child_pitch_rule_and_self_cues():
    kid = [seg(0, "K", 0, 2, "응", gender="child"), seg(1, "K", 3, 5, "응", gender="child")]
    assert fuse_all_ages({"K": kid}, MONO, 16000)["K"].group == AGE_CHILD
    teen = [seg(2, "T", 0, 2, "숙제 해야 돼, 담임 선생님이 시켰어")]
    assert fuse_all_ages({"T": teen}, MONO, 16000)["T"].group == AGE_TEEN


def test_conflicting_far_groups_are_flagged_for_review():
    segs = [seg(0, "A", 0, 2, "손주가 있어", gender="child"), seg(1, "A", 3, 5, "응", gender="child")]
    d = fuse_all_ages({"A": segs}, MONO, 16000)["A"]
    assert d.review


def test_face_age_voter_and_temporary_routing():
    class Probe:
        def ages_at(self, t):
            return [68]

    voter = make_face_age_voter(Probe())
    segs = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(4)]
    vote = voter("A", segs, MONO, 16000)
    assert vote.group == AGE_SENIOR
    with temporary_voters([voter]):
        assert fuse_all_ages({"A": segs}, MONO, 16000)["A"].group == AGE_SENIOR
    assert fuse_all_ages({"A": segs}, MONO, 16000)["A"].group == AGE_UNKNOWN  # no leak


def test_age_override_and_segment_roundtrip():
    segs = [seg(0, "A", 0, 2, "x"), seg(1, "B", 3, 5, "y")]
    apply_speaker_overrides(segs, {"A": {"age": "senior"}})
    assert segs[0].age_group == AGE_SENIOR and segs[1].age_group == "unknown"
    back = DialogueSegment.from_dict(segs[0].to_dict())
    assert back.age_group == AGE_SENIOR
    assert DialogueSegment.from_dict({**segs[1].to_dict(), "age_group": "bogus"}).age_group == "unknown"


def test_prompt_label_includes_age():
    from autodub.translate.context import _speaker_label

    s = seg(0, "A", 0, 1, "x", gender="female")
    s.age_group = "young_adult"
    assert _speaker_label(s) == "A (female, young adult)"


def test_eval_scores_gender_age_flags_and_voters(tmp_path):
    from autodub.audio.speaker_eval import evaluate, format_report, main

    evidence = {
        "S0": {"gender": "female", "review": False, "votes": [{"name": "f0", "gender": "female"}, {"name": "formant", "gender": "male"}],
               "age": {"group": "young_adult", "votes": [{"name": "face_age", "group": "young_adult"}]}},
        "S1": {"gender": "male", "review": True, "votes": [{"name": "f0", "gender": "male"}],
               "age": {"group": "adult", "votes": []}},
    }
    cast = {"S0": {"gender": "female", "age": "young_adult"}, "S1": {"gender": "female", "age": "senior"}, "S9": {"gender": "male"}}
    r = evaluate(evidence, cast)
    assert r["gender_accuracy"] == 0.5 and r["gender_n"] == 2
    assert r["age_accuracy"] == 0.5 and r["age_within_one_group"] == 1.0
    assert r["wrong_gender_flagged_for_review"] == "1/1"
    assert r["voter_agreement"]["f0"]["agree"] == 1 and r["voter_agreement"]["f0"]["votes"] == 2
    assert "not found" in format_report(r)
    ev, ct = tmp_path / "e.json", tmp_path / "c.json"
    ev.write_text(json.dumps(evidence), encoding="utf-8")
    ct.write_text(json.dumps(cast), encoding="utf-8")
    assert main(["--evidence", str(ev), "--cast", str(ct)]) == 0
    assert main(["--evidence", str(tmp_path / "none.json"), "--cast", str(ct)]) == 2


def test_gain_is_limited_when_true_peak_is_missing(tmp_path, monkeypatch):
    from autodub.audio import ffmpeg

    calls = []
    monkeypatch.setattr("autodub.audio.loudness.measure_loudness_and_peak", lambda p: (-40.0, None))
    monkeypatch.setattr(ffmpeg, "run_ffmpeg", lambda args, *a, **k: calls.append(args))
    ffmpeg.apply_loudnorm_two_pass(tmp_path / "a.wav", tmp_path / "b.wav", lufs=-23.0)
    assert "volume=3.000dB" in calls[0]


def test_frame_snap_overlap_guard_at_ntsc_rate_with_origin():
    from autodub.models import SyncDecision
    from autodub.sync.frames import snap_decisions_to_frames

    def dec(i, s, e, tts):
        return SyncDecision(segment_id=f"s{i}", speaker="A", original_start=s, original_end=e, original_duration=e - s,
                            tts_duration=tts, placed_start=s, placed_end=s + tts, target_duration=tts, stretch_ratio=1.0,
                            speed_factor=1.0, rewrite_count=0, borrowed_before=0.0, borrowed_after=0.0,
                            sync_mode="natural", status="polish")

    fps = 24000 / 1001
    a, b = dec(0, 1.0, 2.0, 1.0), dec(1, 2.03, 3.0, 0.9)
    snap_decisions_to_frames([a, b], fps, min_speed=0.92, max_speed=1.08, gap_s=0.05, media_duration=10.0, start_time=0.04)
    assert b.placed_start >= a.placed_end + 0.05 - 1e-6
    frame = 1.0 / fps
    assert abs((b.placed_start - 0.04) / frame - round((b.placed_start - 0.04) / frame)) < 1e-6
