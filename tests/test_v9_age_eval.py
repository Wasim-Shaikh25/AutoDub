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


class FakeAgeLLMAdapter:
    """Stub for the shared LLM adaptor used by speaker_age.py's language-agnostic
    text-cue voter (autodub.audio.speaker_age.llm_text_age_votes). Real production
    code calls autodub.translate.llm_adapter.LLMAdapter.complete_json against an
    actual model; these tests exercise the vote-fusion machinery (thresholds,
    confidence weighting, review flagging) with a scripted response keyed on
    *which section of the prompt* a cue appears in -- "addressed" (what other
    speakers call this speaker) vs. "self" (what this speaker says about themself)
    -- standing in for a real model correctly attributing the cue to the right
    speaker instead of a naive substring match."""

    _SELF_HEADER = "Lines this speaker says about themself"

    def __init__(self, rules: list[tuple[str, str, dict]]):
        # Each rule: (section, needle, response) where section is "addressed" or "self".
        self.rules = rules

    def complete_json(self, prompt: str, *, system: str = "", temperature: float = 0.0) -> dict:
        split = prompt.find(self._SELF_HEADER)
        addressed_part, self_part = prompt[:split], prompt[split:]
        for section, needle, response in self.rules:
            haystack = addressed_part if section == "addressed" else self_part
            if needle in haystack:
                return dict(response)
        return {"age_group": "none", "confidence": 0.0}


def test_age_groups_and_labels():
    assert [age_to_group(a) for a in (8, 15, 25, 45, 70)] == ["child", "teen", "young_adult", "adult", "senior"]
    assert label_to_group("20s") == AGE_YOUNG and label_to_group("sixties") == AGE_SENIOR
    assert label_to_group("child") == AGE_CHILD and label_to_group("???") == AGE_UNKNOWN
    assert norm_age_group("Young Adult") == AGE_YOUNG and norm_age_group("elderly") == AGE_SENIOR


def test_next_speaker_address_term_sets_age():
    segs = [seg(0, "A", 0, 2, "저기요"), seg(1, "B", 2.2, 4, "할아버지, 이쪽으로 오세요"), seg(2, "A", 4.5, 6, "그래")]
    groups = {"A": [segs[0], segs[2]], "B": [segs[1]]}
    # No LLM adapter configured: the language-agnostic text voter abstains (no word
    # list fallback), so no text-based vote is cast -- this is the known tradeoff
    # vs. the old hardcoded Korean address-term list.
    d = fuse_all_ages(groups, MONO, 16000)
    assert d["A"].group == AGE_UNKNOWN and d["B"].group == AGE_UNKNOWN

    # With an LLM adapter wired in, the same address term ("할아버지" in the next
    # speaker's line) is read directly from the text, in this case still Korean, but
    # not via any hardcoded word list -- the fake adapter stands in for an LLM that
    # would read the actual words in whatever language they are.
    adapter = FakeAgeLLMAdapter([("addressed", "할아버지", {"age_group": "senior", "confidence": 0.8})])
    d = fuse_all_ages(groups, MONO, 16000, llm_adapter=adapter)
    assert d["A"].group == AGE_SENIOR and segs[0].age_group == AGE_SENIOR
    assert d["B"].group == AGE_UNKNOWN  # nothing said about B


def test_address_ignored_when_far_away_or_same_speaker():
    segs = [seg(0, "A", 0, 2, "응"), seg(1, "B", 20, 22, "할머니")]
    assert fuse_all_ages({"A": [segs[0]], "B": [segs[1]]}, MONO, 16000)["A"].group == AGE_UNKNOWN
    same = [seg(0, "A", 0, 2, "응"), seg(1, "A", 2.2, 4, "할머니")]
    assert fuse_all_ages({"A": same}, MONO, 16000)["A"].group == AGE_UNKNOWN


def test_llm_text_cue_confidence_gates_the_vote():
    # The old regex voter needed two accumulated weak cues before it crossed
    # MIN_AGE_EVIDENCE. With a single LLM call per speaker there is no cue count to
    # accumulate; the analogous gate is the model's own reported confidence.
    one = [seg(0, "A", 0, 2, "네"), seg(1, "B", 2.1, 3, "아가씨, 잠깐만요")]
    low_conf = FakeAgeLLMAdapter([("addressed", "아가씨", {"age_group": "young_adult", "confidence": 0.5})])
    # weight = 1.5 * 0.5 = 0.75 < MIN_AGE_EVIDENCE (1.0): too weak to decide alone.
    assert fuse_all_ages({"A": [one[0]], "B": [one[1]]}, MONO, 16000, llm_adapter=low_conf)["A"].group == AGE_UNKNOWN

    two = [seg(0, "A", 0, 2, "네"), seg(1, "B", 2.1, 3, "아가씨, 잠깐만요"), seg(2, "A", 5, 7, "왜요"), seg(3, "B", 7.2, 8, "아가씨!")]
    high_conf = FakeAgeLLMAdapter([("addressed", "아가씨", {"age_group": "young_adult", "confidence": 0.8})])
    d = fuse_all_ages({"A": [two[0], two[2]], "B": [two[1], two[3]]}, MONO, 16000, llm_adapter=high_conf)
    assert d["A"].group == AGE_YOUNG


def test_one_weak_cue_does_not_label_a_speaker():
    segs = [seg(0, "A", 0, 2, "네"), seg(1, "B", 2.1, 3, "학생, 이쪽으로")]  # 0.8 < 1.0
    d = fuse_all_ages({"A": [segs[0]], "B": [segs[1]]}, MONO, 16000)["A"]
    assert d.group == AGE_UNKNOWN and d.confidence == 0.0 and segs[0].age_group == "unknown"


def test_address_term_about_a_third_person_is_not_a_vote():
    segs = [seg(0, "A", 0, 2, "네"), seg(1, "B", 2.1, 4, "할머니가 그러셨어"), seg(2, "A", 5, 6, "응"), seg(3, "B", 6.1, 8, "할머니께 드려")]
    d = fuse_all_ages({"A": [segs[0], segs[2]], "B": [segs[1], segs[3]]}, MONO, 16000)
    assert d["A"].group == AGE_UNKNOWN


def test_age_estimation_off_leaves_age_unknown_and_writes_no_age_evidence():
    from autodub.audio.diarize import _fuse_genders

    segs = [seg(0, "K", 0, 2, "응", gender="child"), seg(1, "K", 3, 5, "응", gender="child")]
    evidence: dict = {}
    _fuse_genders(segs, np.zeros(16000 * 6, dtype=np.float32), 16000, evidence, estimate_age=False)
    assert all(s.age_group == "unknown" for s in segs)
    assert all("age" not in v for v in evidence.values())
    evidence_on: dict = {}
    _fuse_genders(segs, np.zeros(16000 * 6, dtype=np.float32), 16000, evidence_on, estimate_age=True)
    assert all(s.age_group == AGE_CHILD for s in segs) and "age" in evidence_on["K"]


def test_face_age_missing_is_none_and_voter_abstains():
    class Probe:
        def ages_at(self, t):
            return [None]

    segs = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(5)]
    assert make_face_age_voter(Probe())("A", segs, MONO, 16000) is None


def test_face_probe_reports_none_age_when_model_has_no_age():
    from autodub.audio.face_gender import _FaceProbe

    class Face:
        gender = 1

    class Cap:
        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def read(self):
            import numpy as _np

            return True, _np.zeros((10, 10, 3), dtype=_np.uint8)

    class CV2:
        CAP_PROP_POS_MSEC = 0

    probe = _FaceProbe.__new__(_FaceProbe)
    probe._cap, probe._cv2, probe._max_width = Cap(), CV2(), 640
    probe._app = type("App", (), {"get": staticmethod(lambda frame: [Face()])})()
    assert probe.ages_at(1.0) == [None]
    assert probe(1.0) == ["male"]


def test_neural_age_model_uses_resolved_device(monkeypatch):
    from pathlib import Path

    from autodub.audio.speaker_evidence import build_optional_voters

    seen = {}
    monkeypatch.setattr("autodub.audio.speaker_age.load_hf_age_classifier",
                        lambda model, device="cpu", cache_dir=None: seen.update(device=device) or (lambda a: {"adult": 1.0}))
    monkeypatch.setattr("autodub.device.resolve_device", lambda requested="auto": "cuda")

    class S:
        backend = "auto"
        neural_gender = False
        face_gender = False
        age_estimation = True
        neural_age_model = "org/age"
        device = "auto"
        models_dir = Path("/tmp/models")

    assert build_optional_voters(S())
    assert seen["device"] == "cuda"


def test_stage3_age_override_hides_fused_confidence(tmp_path):
    import json

    from autodub.config import get_settings
    from autodub.models import DialogueSegment
    from autodub.audio.io import save_wav
    from autodub.stages.speakers import run_speaker_refs

    work = tmp_path / "w"
    (work / "stage1").mkdir(parents=True)
    (work / "stage2").mkdir()
    save_wav(work / "stage1" / "vocals.wav", np.zeros(16000 * 8, dtype=np.float32), 16000)
    segs = [DialogueSegment(id="s0", start=0, end=3, text="a", speaker="SPEAKER_00", gender="male", age_group="adult"),
            DialogueSegment(id="s1", start=4, end=7, text="b", speaker="SPEAKER_01", gender="female", age_group="young_adult")]
    from autodub.stages.transcribe import save_segments

    save_segments(work, segs)
    (work / "stage2" / "speaker_evidence.json").write_text(json.dumps({
        "SPEAKER_00": {"gender": "male", "confidence": 0.9, "review": False, "votes": [],
                       "age": {"group": "adult", "confidence": 0.7, "review": True, "votes": [{"name": "x"}]}},
        "SPEAKER_01": {"gender": "female", "confidence": 0.9, "review": False, "votes": [],
                       "age": {"group": "young_adult", "confidence": 0.8, "review": False, "votes": []}},
    }), encoding="utf-8")
    (work / "speaker_overrides.json").write_text('{"SPEAKER_00": {"age": "senior"}}', encoding="utf-8")
    run_speaker_refs(work, get_settings())
    rows = {r["speaker"]: r for r in json.loads((work / "stage3" / "speakers.json").read_text(encoding="utf-8"))}
    assert rows["SPEAKER_00"]["age_group"] == "senior" and rows["SPEAKER_00"]["age_source"] == "override"
    assert "age_confidence" not in rows["SPEAKER_00"] and "age_votes" not in rows["SPEAKER_00"]
    assert rows["SPEAKER_01"]["age_source"] == "fusion" and rows["SPEAKER_01"]["age_confidence"] == 0.8


def test_child_pitch_rule_and_self_cues():
    kid = [seg(0, "K", 0, 2, "응", gender="child"), seg(1, "K", 3, 5, "응", gender="child")]
    assert fuse_all_ages({"K": kid}, MONO, 16000)["K"].group == AGE_CHILD
    teen = [seg(2, "T", 0, 2, "숙제 해야 돼, 담임 선생님이 시켰어")]
    # The pitch rule above is acoustic (source-language-agnostic, no LLM needed). The
    # self-reference cue below is lexical, so -- like the address-term case -- it now
    # needs the LLM adaptor; with none configured it abstains (AGE_UNKNOWN).
    assert fuse_all_ages({"T": teen}, MONO, 16000)["T"].group == AGE_UNKNOWN
    teen_adapter = FakeAgeLLMAdapter([("self", "숙제", {"age_group": "teen", "confidence": 0.7})])
    assert fuse_all_ages({"T": teen}, MONO, 16000, llm_adapter=teen_adapter)["T"].group == AGE_TEEN


def test_conflicting_far_groups_are_flagged_for_review():
    segs = [seg(0, "A", 0, 2, "손주가 있어", gender="child"), seg(1, "A", 3, 5, "응", gender="child")]
    # The pitch rule alone (no text cue, no adapter) does not conflict with anything.
    assert not fuse_all_ages({"A": segs}, MONO, 16000)["A"].review
    # A senior self-reference cue ("손주가 있어" = "I have a grandchild") directly
    # conflicts with the child-pitch vote on the same speaker -- far enough apart
    # (child vs. senior) to be flagged for human review instead of silently picking one.
    senior_adapter = FakeAgeLLMAdapter([("self", "손주", {"age_group": "senior", "confidence": 0.8})])
    d = fuse_all_ages({"A": segs}, MONO, 16000, llm_adapter=senior_adapter)["A"]
    assert d.review


def test_face_age_voter_and_temporary_routing():
    class Probe:
        def ages_at(self, t):
            return [68]

    voter = make_face_age_voter(Probe())
    segs = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(5)]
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


def test_face_only_speaker_is_named_when_two_thirds_of_frames_agree():
    class Probe:
        def __init__(self, ages):
            self.ages = iter(ages)

        def ages_at(self, t):
            return [next(self.ages)]

    segs = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(6)]
    # 4 of 6 frames say senior (share 0.67 -> weight 1.0), 2 say adult
    vote = make_face_age_voter(Probe([68, 70, 66, 72, 45, 50]))("A", segs, MONO, 16000)
    assert vote is not None and vote.group == AGE_SENIOR and vote.weight >= 1.0
    with temporary_voters([make_face_age_voter(Probe([68, 70, 66, 72, 45, 50]))]):
        assert fuse_all_ages({"A": segs}, MONO, 16000)["A"].group == AGE_SENIOR
    # a face split down the middle abstains
    assert make_face_age_voter(Probe([68, 45, 68, 45, 68, 45]))("A", segs, MONO, 16000) is None


def test_weak_cues_for_different_groups_do_not_add_up():
    segs = [seg(0, "A", 0, 2, "네"), seg(1, "B", 2.1, 3, "아가씨, 잠깐만요"), seg(2, "A", 5, 7, "왜요"), seg(3, "B", 7.2, 8, "학생, 이쪽으로")]
    d = fuse_all_ages({"A": [segs[0], segs[2]], "B": [segs[1], segs[3]]}, MONO, 16000)["A"]
    assert d.group == AGE_UNKNOWN  # 0.6 young + 0.8 teen: neither reaches 1.0 on its own


def test_age_estimation_off_clears_stale_ages_from_a_checkpoint():
    from autodub.audio.diarize import _fuse_genders

    segs = [seg(0, "A", 0, 2, "응"), seg(1, "A", 3, 5, "응")]
    for s in segs:
        s.age_group = "senior"
    _fuse_genders(segs, np.zeros(16000 * 6, dtype=np.float32), 16000, {}, estimate_age=False)
    assert all(s.age_group == "unknown" for s in segs)


def test_face_vote_needs_five_single_face_frames_to_decide():
    class Probe:
        def ages_at(self, t):
            return [70]

    few = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(4)]
    assert make_face_age_voter(Probe())("A", few, MONO, 16000) is None  # 4 frames: too few
    five = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(5)]
    assert make_face_age_voter(Probe())("A", five, MONO, 16000).group == AGE_SENIOR


def test_five_frame_face_vote_needs_four_agreeing_frames_to_decide_alone():
    class Probe:
        def __init__(self, ages):
            self.ages = iter(ages)

        def ages_at(self, t):
            return [next(self.ages)]

    segs = [seg(i, "A", i * 3.0, i * 3.0 + 2.0, "네") for i in range(5)]
    # 4 senior + 1 adult: share 0.8, weight 1.2, names senior alone
    vote = make_face_age_voter(Probe([68, 70, 66, 72, 45]))("A", segs, MONO, 16000)
    assert vote is not None and vote.group == AGE_SENIOR and vote.weight == 1.2
    with temporary_voters([make_face_age_voter(Probe([68, 70, 66, 72, 45]))]):
        decision = fuse_all_ages({"A": segs}, MONO, 16000)["A"]
        assert decision.group == AGE_SENIOR
        assert any(v.name == "face_age" and v.weight == 1.2 for v in decision.votes)
    # 3 senior + 2 adult: share 0.6 passes the share floor, weight 0.9 stays unknown
    vote = make_face_age_voter(Probe([68, 70, 66, 45, 50]))("A", segs, MONO, 16000)
    assert vote is not None and vote.group == AGE_SENIOR and vote.weight == 0.9
    with temporary_voters([make_face_age_voter(Probe([68, 70, 66, 45, 50]))]):
        decision = fuse_all_ages({"A": segs}, MONO, 16000)["A"]
        assert decision.group == AGE_UNKNOWN
        assert any(v.name == "face_age" and v.weight == 0.9 for v in decision.votes)
