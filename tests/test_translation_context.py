from __future__ import annotations

import json

import numpy as np

from autodub.audio.align import split_segments_on_internal_gaps
from autodub.models import DialogueSegment
from autodub.subtitles.crosscheck import estimate_cue_offset, shift_cues, untrusted_cues
from autodub.subtitles.models import SubtitleCue
from autodub.subtitles.parse import parse_subtitle_file
from autodub.translate.context import build_prompt, parse_response, polish_with_context


def _seg(i, text, translated, gender="female", start=None, dur=2.0):
    s = i * 3.0 if start is None else start
    return DialogueSegment(id=f"seg_{i:04d}", start=s, end=s + dur, text=text, translated=translated,
                           speaker="SPEAKER_01", gender=gender)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def _complete_raw(self, prompt):
        self.prompts.append(prompt)
        return self.reply(prompt) if callable(self.reply) else self.reply


def test_prompt_carries_gender_context_and_locks_human_lines():
    segs = [_seg(0, "안녕", "Hello.", "male"), _seg(1, "어디 가?", "Where is going?")]
    prompt = build_prompt(segs, [], [], locked_ids={"seg_0000"}, source_lang="ko", target_lang="en", glossary={"민수": "Minsu"})
    assert "SPEAKER_01 (female)" in prompt and "SPEAKER_01 (male)" in prompt
    assert "target~" not in prompt  # budgets are optional
    assert "[LOCKED] id=seg_0000" in prompt and "[EDIT] id=seg_0001" in prompt
    assert "민수 = Minsu" in prompt


def test_parse_response_handles_fences_and_prose():
    raw = 'Sure!\n```json\n[{"id": "seg_0001", "translation": "Where are you going?"}]\n```'
    assert parse_response(raw, ["seg_0001"]) == {"seg_0001": {"translation": "Where are you going?"}}
    assert parse_response("nonsense", ["seg_0001"]) == {}
    assert parse_response('[{"id": "other", "translation": "x"}]', ["seg_0001"]) == {}


def test_polish_edits_machine_lines_and_never_touches_locked():
    segs = [_seg(0, "안녕하세요", "Hello there."), _seg(1, "어디 가?", "Where is going?")]
    llm = FakeLLM(json.dumps([{"id": "seg_0001", "translation": "Where are you going?"},
                              {"id": "seg_0000", "translation": "HACKED"}]))
    stats = polish_with_context(segs, llm, locked_ids={"seg_0000"}, source_lang="ko", target_lang="en")
    assert segs[0].translated == "Hello there."
    assert segs[1].translated == "Where are you going?"
    assert stats.edited == 1 and stats.locked == 1


def test_polish_keeps_old_line_when_reply_is_unusable_or_worse():
    segs = [_seg(0, "정말 고마워요 진짜로", "Thank you so much, really."), _seg(1, "x", "Fine.")]
    llm = FakeLLM("I cannot do that")
    stats = polish_with_context(segs, llm, locked_ids=set(), source_lang="ko", target_lang="en")
    assert segs[0].translated == "Thank you so much, really."
    assert stats.failed_windows == 1 and len(llm.prompts) == 2  # one strict retry
    llm2 = FakeLLM(json.dumps([{"id": "seg_0000", "translation": "Thanks."}]))
    polish_with_context(segs[:1], llm2, locked_ids=set(), source_lang="ko", target_lang="en")
    assert segs[0].translated  # not blanked


def test_offset_detected_and_corrected_for_shifted_track():
    asr = [DialogueSegment(id=f"a{i}", start=10.0 * i, end=10.0 * i + 3.0, text="x", speaker="S") for i in range(12)]
    cues = [SubtitleCue(start=10.0 * i + 2.0 + 0.0, end=10.0 * i + 5.0, text="x") for i in range(12)]
    # cues start 2 s late and end 2 s after speech: best shift is about -2 s
    report = estimate_cue_offset(cues, asr)
    assert report["applied"] and -2.6 <= report["offset"] <= -1.4
    fixed = shift_cues(cues, report["offset"])
    assert abs(fixed[0].start - 0.0) < 0.7


def test_aligned_track_is_left_alone():
    asr = [DialogueSegment(id=f"a{i}", start=10.0 * i, end=10.0 * i + 3.0, text="x", speaker="S") for i in range(12)]
    cues = [SubtitleCue(start=10.0 * i, end=10.0 * i + 3.0, text="x") for i in range(12)]
    assert not estimate_cue_offset(cues, asr)["applied"]


def test_untrusted_cues_uses_similarity_and_skips_without_embedder():
    seg = _seg(0, "안녕하세요", "Hello")
    seg.original_translated = "Hello"
    seg2 = _seg(1, "어디 가?", "Totally unrelated")
    seg2.original_translated = "Totally unrelated"
    out = untrusted_cues([seg, seg2], model_name="m", min_similarity=0.3, scorer=lambda pairs, m: [0.8, 0.05])
    assert out["untrusted_ids"] == ["seg_0001"]
    none = untrusted_cues([seg], model_name="m", min_similarity=0.3, scorer=lambda pairs, m: None)
    assert none["untrusted_ids"] == [] and none["skipped"]


def test_dash_dialogue_cue_becomes_two_cues(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:05,000\n- Where are you going?\n- Home.\n\n"
                   "2\n00:00:06,000 --> 00:00:08,000\nA well-known state-of-the-art plan\nstill pending\n", encoding="utf-8")
    cues = parse_subtitle_file(srt)
    texts = [c.text for c in cues]
    assert texts[:2] == ["Where are you going?", "Home."]
    assert cues[0].end <= cues[1].start + 1e-6 and cues[0].start == 1.0 and abs(cues[1].end - 5.0) < 1e-6
    assert len(cues) == 3  # ordinary two-line cue is not split


def test_gap_split_never_produces_duplicate_ids():
    sr = 16000
    n = sr * 20
    t = np.arange(n) / sr
    audio = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    audio[int(6.0 * sr) : int(8.0 * sr)] = 0.0
    segs = [DialogueSegment(id=f"seg_{i:04d}", start=a, end=b, text="x", speaker="S")
            for i, (a, b) in enumerate([(0.5, 3.0), (4.0, 10.0), (11.0, 14.0), (15.0, 18.0)])]
    out = split_segments_on_internal_gaps(segs, audio, sr)
    ids = [s.id for s in out]
    assert len(set(ids)) == len(ids)


def test_context_pass_tags_emotion_for_locked_lines_too_and_shows_length_targets():
    segs = [_seg(0, "고마워요", "Thank you."), _seg(1, "어디 가?", "Where is going?")]
    llm = FakeLLM(json.dumps([
        {"id": "seg_0000", "emotion": "tender", "emotion_intensity": 0.7},
        {"id": "seg_0001", "translation": "Where are you going?", "emotion": "anxious", "emotion_intensity": 0.6},
    ]))
    stats = polish_with_context(segs, llm, locked_ids={"seg_0000"}, source_lang="ko", target_lang="en")
    assert (segs[0].emotion, segs[0].emotion_intensity) == ("tender", 0.7)
    assert segs[0].translated == "Thank you."  # locked wording untouched
    assert segs[1].emotion == "anxious" and segs[1].translated == "Where are you going?"
    assert stats.emotions == 2
    assert "target~" in llm.prompts[0] and "tender" in llm.prompts[0]


def test_budget_follows_original_pace():
    from autodub.sync.length import line_word_budget, speaker_median_rates

    def seg(i, text, dur):
        return DialogueSegment(id=f"s{i}", start=i * 5.0, end=i * 5.0 + dur, text=text, speaker="A")

    slow = seg(0, "안녕하세요 반갑습니다", 4.0)      # 10 syllables / 4 s
    mid = seg(1, "안녕하세요 반갑습니다", 2.5)       # 4 syl/s
    fast = seg(2, "안녕하세요 반갑습니다", 1.6)      # 6.25 syl/s
    medians = speaker_median_rates([slow, mid, fast])
    per_second = [line_word_budget(x, medians) / x.duration for x in (slow, mid, fast)]
    assert per_second[0] < per_second[1] < per_second[2]
    assert 1.9 <= per_second[0] and per_second[2] <= 3.6


def test_frame_snap_lands_on_frame_boundaries_and_keeps_speed_band():
    from autodub.models import SyncDecision
    from autodub.sync.frames import snap_decisions_to_frames

    def dec(i, start, end, tts):
        return SyncDecision(segment_id=f"s{i}", speaker="A", original_start=start, original_end=end,
                            original_duration=end - start, tts_duration=tts, placed_start=start,
                            placed_end=start + tts, target_duration=tts, stretch_ratio=1.0, speed_factor=1.0,
                            rewrite_count=0, borrowed_before=0.0, borrowed_after=0.0, sync_mode="natural", status="polish")

    ds = [dec(0, 1.013, 2.531, 1.49), dec(1, 4.0, 5.2, 1.18)]
    fps = 24000 / 1001
    snap_decisions_to_frames(ds, fps, min_speed=0.92, max_speed=1.08, gap_s=0.15, media_duration=10.0)
    for d in ds:
        assert abs(d.placed_start * fps - round(d.placed_start * fps)) < 1e-6
        assert abs(d.target_duration * fps - round(d.target_duration * fps)) < 1e-6
        assert 0.92 - 1e-6 <= d.tts_duration / d.target_duration <= 1.08 + 1e-6
        assert d.end_frame - d.start_frame == round(d.target_duration * fps)
    assert ds[0].original_frames == round((2.531 - 1.013) * fps)


def test_new_emotions_are_valid_everywhere_and_question_is_not_urgent():
    from autodub.emotion import (
        EMOTIONS, chatterbox_prosody, indextts_emotion_vector, infer_emotion_offline, normalize_emotion,
    )

    for name in ("surprised", "disgusted", "tender", "anxious", "determined", "playful"):
        assert name in EMOTIONS
        assert normalize_emotion(name) == name
        assert len(indextts_emotion_vector(name, 0.7)) == 8
        assert chatterbox_prosody(name, 0.7)[0] > 0.3
    assert normalize_emotion("shocked") == "surprised"
    assert infer_emotion_offline("Where are you going?").emotion != "urgent"
    # Cue lists removed (ISSUE-104): lexical emotion inference abstains to neutral
    # until the LLM-based replacement lands.
    assert infer_emotion_offline("I'm worried about you").emotion == "neutral"
    assert infer_emotion_offline("괜찮아, 걱정 마").emotion == "neutral"  # cues removed (ISSUE-104)


def _dec(i, start, end, tts, **kw):
    from autodub.models import SyncDecision

    return SyncDecision(segment_id=f"s{i}", speaker="A", original_start=start, original_end=end,
                        original_duration=end - start, tts_duration=tts, placed_start=start,
                        placed_end=start + tts, target_duration=tts, stretch_ratio=1.0, speed_factor=1.0,
                        rewrite_count=0, borrowed_before=0.0, borrowed_after=0.0, sync_mode="natural",
                        status="polish", **kw)


def test_line_that_crosses_a_new_cut_is_pulled_back_or_shifted():
    from autodub.sync.scenes import avoid_cut_straddle

    # original 1.0-2.0 stays before the cut at 2.1; the dub runs 1.0-2.3 and crosses it
    d = _dec(0, 1.0, 2.0, 1.25)
    d.placed_end = 2.3
    assert avoid_cut_straddle([d], [2.1], min_speed=0.92, max_speed=1.08, fps=25.0) == 1
    assert d.placed_end < 2.1 or (d.placed_start < 1.0 and d.placed_end <= 2.1)
    # a cut the original line already crossed is left alone
    e = _dec(1, 5.0, 6.5, 1.5)
    assert avoid_cut_straddle([e], [5.8], min_speed=0.92, max_speed=1.08, fps=25.0) == 0


def test_scene_cut_detection_on_synthetic_video(tmp_path):
    import shutil
    import subprocess

    from autodub.sync.scenes import detect_scene_cuts

    if not shutil.which("ffmpeg"):
        import pytest

        pytest.skip("ffmpeg missing")
    out = tmp_path / "cut.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=1:r=25",
         "-f", "lavfi", "-i", "color=c=white:s=160x90:d=1:r=25", "-filter_complex", "[0][1]concat=n=2:v=1:a=0",
         str(out)], check=True)
    cuts = detect_scene_cuts(out, cache=tmp_path / "cuts.json")
    assert cuts and abs(cuts[0] - 1.0) < 0.1
    assert (tmp_path / "cuts.json").exists()


def test_neural_and_face_voters_vote_and_abstain():
    import numpy as np

    from autodub.audio.face_gender import make_face_voter
    from autodub.audio.neural_gender import make_neural_voter
    from autodub.audio.speaker_evidence import build_optional_voters, temporary_voters, _EXTRA_VOTERS

    sr = 16000
    mono = np.random.default_rng(0).normal(0, 0.05, sr * 6).astype("float32")
    segs = [DialogueSegment(id=f"s{i}", start=float(i), end=float(i) + 1.0, text="x", speaker="A") for i in range(5)]
    sure = make_neural_voter(lambda a: {"male": 0.05, "female": 0.95})
    vote = sure("A", segs, mono, sr)
    assert vote and vote.gender == "female" and vote.weight > 1.0
    assert make_neural_voter(lambda a: {"male": 0.55, "female": 0.45})("A", segs, mono, sr) is None
    face = make_face_voter(lambda t: ["male"])
    assert face("A", segs, mono, sr).gender == "male"
    assert make_face_voter(lambda t: ["male", "female"])("A", segs, mono, sr) is None  # two faces: can't tell who speaks
    with temporary_voters([sure]):
        assert sure in _EXTRA_VOTERS
    assert sure not in _EXTRA_VOTERS

    class S:  # stub backend never loads models
        backend = "stub"

    assert build_optional_voters(S()) == []


def test_neural_vote_can_outvote_a_wrong_pitch_label():
    import numpy as np

    from autodub.audio.neural_gender import make_neural_voter
    from autodub.audio.speaker_evidence import fuse_speaker_gender, temporary_voters

    sr = 16000
    mono = np.zeros(sr * 6, dtype="float32")
    segs = [DialogueSegment(id=f"s{i}", start=float(i), end=float(i) + 1.0, text="안녕", speaker="A") for i in range(5)]
    base = fuse_speaker_gender("A", segs, mono, sr, f0_gender="male", f0_hz=150.0)
    assert base.gender == "male"
    with temporary_voters([make_neural_voter(lambda a: {"male": 0.02, "female": 0.98}, max_weight=4.0)]):
        mixed = fuse_speaker_gender("A", segs, mono, sr, f0_gender="male", f0_hz=150.0)
    assert mixed.gender == "female" or mixed.review


def test_whisper_draft_reaches_the_context_prompt(tmp_path):
    import numpy as np
    import soundfile as sf

    from autodub.translate.whisper_draft import whisper_translate_segments

    sr = 16000
    sf.write(tmp_path / "v.wav", (0.1 * np.sin(np.arange(sr * 4) / 20)).astype("float32"), sr)

    class Part:
        def __init__(self, text):
            self.text = text

    class FakeModel:
        def transcribe(self, clip, **kw):
            assert kw["task"] == "translate"
            return [Part(" Where are "), Part("you going?")], None

    segs = [_seg(0, "어디 가?", "Where is going?"), _seg(1, "고마워요", "Thanks.")]
    got = whisper_translate_segments(tmp_path / "v.wav", segs, source_lang="ko", skip_ids={"seg_0001"}, model=FakeModel())
    assert got == {"seg_0000": "Where are you going?"}
    from autodub.translate.context import build_prompt

    prompt = build_prompt(segs, [], [], locked_ids=set(), source_lang="ko", target_lang="en", glossary={}, alts=got)
    assert "second opinion" in prompt and "Where are you going?" in prompt
