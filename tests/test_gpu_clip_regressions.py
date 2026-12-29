from __future__ import annotations

import json
from pathlib import Path

from autodub.audio.ffmpeg import mux_video, probe_duration
from autodub.layering.anchors import assign_character_anchors
from autodub.layering.lines import looks_like_title_card, merge_subtitle_cues
from autodub.layering.meaning import extract_proper_nouns
from autodub.layering.show_dataset import ShowDataset, match_characters_to_registry, register_new_characters
from autodub.layering.voice import CharacterVoice
from autodub.subtitles.language import filter_cues_for_language
from autodub.subtitles.models import SubtitleCue
from tests.conftest import write_tone

FIXTURE = Path(__file__).parent / "fixtures" / "clip_dialogues.json"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_short_english_cues_are_not_dropped_as_portuguese():
    texts = [
        "24 hours a day.",
        "It was like a menu at a restaurant.",
        "suddenly became a drug dealer...",
        "has grown into a giant corporation",
        "It took less than a week,",
        "사랑합니다",
    ]
    cues = [SubtitleCue(index=i, start=float(i), end=float(i) + 0.8, text=text) for i, text in enumerate(texts, start=1)]
    kept, dropped = filter_cues_for_language(cues, "en")
    assert dropped == 1
    assert [c.text for c in kept] == texts[:-1]


def test_clip_fragments_merge_into_reference_sentences():
    data = _fixture()
    cues = [
        SubtitleCue(index=i, start=float(c["start"]), end=float(c["end"]), text=c["text"])
        for i, c in enumerate(data["dialogue_cues"], start=1)
    ]
    merged = merge_subtitle_cues(cues)
    assert len(merged) == 24
    got = [c.text for c in merged]
    expected = [s["ref_text"] for s in data["expected_sentences"]]
    assert [g.lower() for g in got] == [e.lower() for e in expected]
    assert merged[1].start == 5
    assert merged[1].end == 8
    assert "Ultimately, not a single person was held accountable." in got


def test_title_cards_are_detected_and_not_merged_into_dialogue():
    for text in (
        "DO YOU HAVE ICE?",
        "WOW",
        "A STORY THAT HAS NEVER BEEN TOLD",
        "HIGH KOREA UNDER THE INFLUENCE",
    ):
        assert looks_like_title_card(text)
    assert not looks_like_title_card("Hello?")
    assert not looks_like_title_card("I can't talk for long.")


def test_glossary_keeps_real_names_and_drops_ordinary_words():
    assert extract_proper_nouns("DO YOU HAVE ICE?") == []
    assert extract_proper_nouns("This is actually the reason.") == []
    names = extract_proper_nouns("The system Park Wang-yeol created has grown.")
    assert any("Park" in n or "Wang" in n for n in names)
    assert "This" not in names
    burning = extract_proper_nouns("before and after the Burning Sun Scandal.")
    assert any("Burning" in n for n in burning)


def test_matched_character_keeps_saved_voice_and_gender(tmp_path: Path):
    show = ShowDataset(tmp_path / "shows", "clip-show")
    show.ensure()
    show.save_characters(
        [
            {
                "id": "CHAR_03",
                "embedding_centroid": [0.0, 1.0, 0.0],
                "gender": "F",
                "age": "older",
                "f0_hz": 188.0,
                "anchor_voice": "female_jenny",
                "anchor_path": str(tmp_path / "jenny.wav"),
                "locked": False,
            }
        ]
    )
    (tmp_path / "jenny.wav").write_bytes(b"RIFF")
    matched = CharacterVoice("CHAR_00", "F", "older", 190.0, embedding=[0.0, 1.0, 0.0], line_ids=["a"])
    out = match_characters_to_registry([matched], show.load_characters(), show, episode_id="ep02")
    assert out[0].character_id == "CHAR_03"
    assert out[0].anchor_voice == "female_jenny"
    assert out[0].gender == "F"
    anchors = {
        "male_guy": {"path": str(tmp_path / "guy.wav"), "gender": "M", "f0_hz": 120.0, "voice": "male_guy"},
        "female_jenny": {"path": str(tmp_path / "jenny.wav"), "gender": "F", "f0_hz": 188.0, "voice": "female_jenny"},
    }
    (tmp_path / "guy.wav").write_bytes(b"RIFF")
    assign_character_anchors(out, anchors, reserved_voices=set())
    assert out[0].anchor_voice == "female_jenny"
    registry = register_new_characters(out, show.load_characters(), show, episode_id="ep02")
    saved = next(row for row in registry if row["id"] == "CHAR_03")
    assert saved["anchor_voice"] == "female_jenny"
    assert saved["gender"] == "F"


def test_mux_keeps_full_video_when_subtitles_end_early(tmp_path: Path, synth_video: Path):
    wav = write_tone(tmp_path / "dub.wav", duration=6.0, freq=220)
    srt = tmp_path / "early.srt"
    srt.write_text("1\n00:00:00,200 --> 00:00:01,000\nHello there\n", encoding="utf-8")
    out = tmp_path / "muxed.mp4"
    mux_video(synth_video, wav, out, subtitle=srt)
    assert probe_duration(out) >= 5.5
    assert probe_duration(synth_video) >= 5.5
