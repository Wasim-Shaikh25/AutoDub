from __future__ import annotations

import json
from pathlib import Path

import pytest

from autodub.config import get_settings
from autodub.pipeline import DubPipeline
from autodub.subtitles.discover import discover_subtitles, extract_embedded_subtitles, find_sidecar
from autodub.subtitles.language import (
    cue_matches_language,
    detect_text_language,
    filter_cues_for_language,
    verify_cues_language,
)
from autodub.subtitles.models import SubtitleCue
from autodub.subtitles.parse import parse_subtitle_file


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_detect_english_korean_and_spanish_from_cue_text():
    # Script-range and stop-word detection were removed (ISSUE-104, LLM
    # replacement) -- the detector abstains ("unknown") and matching accepts
    # unknown lines rather than guessing.
    assert detect_text_language("Hello there, don't go") == ""
    assert detect_text_language("사랑합니다") == ""
    assert detect_text_language("Hola, ¿cómo estás? Gracias.") == ""
    assert cue_matches_language("Wait for me", "en")
    assert cue_matches_language("사랑합니다", "en")  # unknown abstains-accepts for cue filtering


def test_untagged_track_is_source_when_detection_abstains(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    _write(tmp_path / "episode.srt", "1\n00:00:00,400 --> 00:00:01,400\n사랑합니다\n")
    found = find_sidecar(video, source_lang="ko", target_lang="en")
    assert found is not None
    assert found.mode == "external_source"
    assert found.language_check["accepted_as"] == "source"


def test_mistagged_track_is_kept_as_source_when_detection_abstains(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    _write(tmp_path / "episode.ar.srt", "1\n00:00:00,400 --> 00:00:01,400\nمرحبا\n")
    found = find_sidecar(video, source_lang="ko", target_lang="en")
    assert found is not None
    assert found.mode == "external_source"
    assert found.language_check["accepted_as"] == "source"
    assert found.cues[0].text == "مرحبا"


def test_matching_target_language_subtitles_are_accepted(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    _write(tmp_path / "episode.en.srt", "1\n00:00:00,400 --> 00:00:01,400\nHello there\n")
    found = find_sidecar(video, source_lang="ko", target_lang="en")
    assert found is not None
    assert found.mode == "external_target"
    assert found.cues[0].text == "Hello there"
    assert found.language_check["matched"] is True
    assert found.language_check["accepted_as"] == "target"


@pytest.mark.skip(reason="subtitle language verification deferred to LLM -- ISSUE-104")
def test_mislabeled_english_sidecar_with_korean_text_is_not_target(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    _write(tmp_path / "episode.en.srt", "1\n00:00:00,400 --> 00:00:01,400\n사랑합니다\n")
    _write(tmp_path / "episode.ko.srt", "1\n00:00:00,400 --> 00:00:01,400\n가지 마\n")
    found = find_sidecar(video, source_lang="ko", target_lang="en")
    assert found is not None
    assert found.mode == "external_source"
    assert found.cues[0].text in {"사랑합니다", "가지 마"}
    assert found.language_check["accepted_as"] == "source"


@pytest.mark.skip(reason="subtitle language verification deferred to LLM -- ISSUE-104")
def test_mislabeled_embedded_eng_track_falls_back_to_real_english(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "episode.mkv"
    video.write_bytes(b"fake")

    def fake_probe(_video):
        return [
            {"index": 2, "codec_name": "subrip", "language": "eng", "title": "English"},
            {"index": 3, "codec_name": "mov_text", "language": "eng", "title": "SDH"},
            {"index": 4, "codec_name": "subrip", "language": "kor", "title": "Korean"},
        ]

    def fake_ffmpeg(args, check=True):
        mapped = str(args[args.index("-map") + 1]).split(":")[-1]
        dest = tmp_path / "work" / f"embedded_{mapped}.srt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        texts = {
            "2": "사랑합니다. 가지 마.",
            "3": "Hello there. Don't go.",
            "4": "안녕하세요",
        }
        dest.write_text(f"1\n00:00:00,400 --> 00:00:01,400\n{texts[mapped]}\n", encoding="utf-8")

    monkeypatch.setattr("autodub.subtitles.discover.probe_subtitle_streams", fake_probe)
    monkeypatch.setattr("autodub.subtitles.discover.run_ffmpeg", fake_ffmpeg)
    found = extract_embedded_subtitles(
        video,
        source_lang="ko",
        target_lang="en",
        work_dir=tmp_path / "work",
    )
    assert found is not None
    assert found.mode == "embedded_target"
    assert found.stream_index == 3
    assert "Hello there" in found.cues[0].text
    rejected = found.language_check.get("rejected_tracks") or []
    assert any(item.get("stream_index") == 2 for item in rejected)


@pytest.mark.skip(reason="subtitle language verification deferred to LLM -- ISSUE-104")
def test_mislabeled_target_track_falls_back_to_source_translation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "episode.mkv"
    video.write_bytes(b"fake")

    def fake_probe(_video):
        return [
            {"index": 2, "codec_name": "subrip", "language": "eng", "title": "English"},
            {"index": 3, "codec_name": "subrip", "language": "kor", "title": "Korean"},
        ]

    def fake_ffmpeg(args, check=True):
        mapped = str(args[args.index("-map") + 1]).split(":")[-1]
        dest = tmp_path / "work" / f"embedded_{mapped}.srt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = "사랑합니다" if mapped == "2" else "가지 마"
        dest.write_text(f"1\n00:00:00,400 --> 00:00:01,400\n{text}\n", encoding="utf-8")

    monkeypatch.setattr("autodub.subtitles.discover.probe_subtitle_streams", fake_probe)
    monkeypatch.setattr("autodub.subtitles.discover.run_ffmpeg", fake_ffmpeg)
    found = extract_embedded_subtitles(
        video,
        source_lang="ko",
        target_lang="en",
        work_dir=tmp_path / "work",
    )
    assert found is not None
    assert found.mode == "embedded_source"
    assert found.language_check["accepted_as"] == "source"


@pytest.mark.skip(reason="subtitle language verification deferred to LLM -- ISSUE-104")
def test_mixed_language_cues_are_filtered_from_target_track(tmp_path: Path):
    path = _write(
        tmp_path / "mixed.srt",
        """1
00:00:00,400 --> 00:00:01,400
Hello there

2
00:00:02,000 --> 00:00:03,000
사랑합니다

3
00:00:03,200 --> 00:00:04,200
Don't go
""",
    )
    cues = parse_subtitle_file(path)
    check = verify_cues_language(cues, "en", source_lang="ko", tagged_language="eng")
    assert check.accepted_as == "target"
    kept, dropped = filter_cues_for_language(cues, "en")
    assert dropped == 1
    assert [c.text for c in kept] == ["Hello there", "Don't go"]

    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    found = discover_subtitles(
        video,
        source_lang="ko",
        target_lang="en",
        explicit=path,
        work_dir=tmp_path / "work",
    )
    assert found.mode == "external_target"
    assert [c.text for c in found.cues] == ["Hello there", "Don't go"]
    assert found.language_check["dropped_cues"] == 1


@pytest.mark.skip(reason="subtitle language verification deferred to LLM -- ISSUE-104")
def test_pipeline_records_language_check_and_keeps_korean_out_of_tts(tmp_data: Path, synth_video: Path):
    _write(
        synth_video.with_name("episode.en.srt"),
        """1
00:00:00,100 --> 00:00:01,800
Hello there

2
00:00:02,000 --> 00:00:03,800
가지 마

3
00:00:03,900 --> 00:00:05,800
Wait for me
""",
    )
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "mixed_lang"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    dubbed = Path(outputs["dubbed_srt"]).read_text(encoding="utf-8")
    assert report["subtitle_mode"] == "external_target"
    assert report["subtitle_language_check"]["accepted_as"] == "target"
    assert report["subtitle_language_check"]["dropped_cues"] >= 1
    assert "가지 마" not in dubbed
    assert not any("\uac00" <= ch <= "\ud7af" for ch in dubbed)
    translations = " ".join(seg.get("rewritten_text") or seg.get("original_text") or "" for seg in report["segments"])
    assert "가지 마" not in translations
