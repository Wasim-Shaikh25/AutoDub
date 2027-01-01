from __future__ import annotations

import json
from pathlib import Path

import pytest

from autodub.config import get_settings
from autodub.models import LAYER_AMBIENT_BED, LAYER_FOREGROUND, DialogueSegment
from autodub.pipeline import DubPipeline
from autodub.stages.transcribe import run_transcribe
from autodub.subtitles.align import snap_cues_to_vocals
from autodub.subtitles.discover import (
    discover_subtitles,
    extract_embedded_subtitles,
    find_sidecar,
    select_embedded_stream,
)
from autodub.subtitles.models import SubtitleCue, SubtitleDiscovery
from autodub.subtitles.parse import clean_cue_text, parse_subtitle_file


SRT = """1
00:00:00,100 --> 00:00:01,800
{\\an8}<i>Hello there</i>

2
00:00:02,000 --> 00:00:03,500
[music playing]

3
00:00:04,000 --> 00:00:05,200
Don't go (sighs)
"""

VTT = """WEBVTT

00:00:00.100 --> 00:00:01.800
Hello there

00:00:04.000 --> 00:00:05.200
Don't go
"""

ASS = """[Script Info]
Title: Demo

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.10,0:00:01.80,Default,,0,0,0,,{\\an8}Hello there
Dialogue: 0,0:00:02.00,0:00:03.50,Default,,0,0,0,,[music playing]
Dialogue: 0,0:00:04.00,0:00:05.20,Default,,0,0,0,,Don't go (sighs)
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_srt_vtt_ass_and_strip_sdh(tmp_path: Path):
    srt = parse_subtitle_file(_write(tmp_path / "a.srt", SRT))
    vtt = parse_subtitle_file(_write(tmp_path / "a.vtt", VTT))
    ass = parse_subtitle_file(_write(tmp_path / "a.ass", ASS))
    assert [c.text for c in srt] == ["Hello there", "Don't go"]
    assert [c.text for c in vtt] == ["Hello there", "Don't go"]
    assert [c.text for c in ass] == ["Hello there", "Don't go"]
    assert srt[0].start == pytest.approx(0.1)
    assert srt[0].end == pytest.approx(1.8)


def test_clean_cue_text_strips_style_and_nonspeech():
    assert clean_cue_text(r"{\an8}<i>Wait</i>") == "Wait"
    assert clean_cue_text("[music playing]") == ""
    assert clean_cue_text("(sighs)") == ""
    assert clean_cue_text("JOHN: Stay here.") == "Stay here."
    assert clean_cue_text("Don't go (sighs)") == "Don't go"


def test_sidecar_prefers_target_language(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    _write(tmp_path / "episode.ko.srt", "1\n00:00:00,400 --> 00:00:01,400\n안녕하세요\n")
    _write(tmp_path / "episode.en.srt", "1\n00:00:00,400 --> 00:00:01,400\nHello there\n")
    found = find_sidecar(video, source_lang="ko", target_lang="en")
    assert found is not None
    assert found.mode == "external_target"
    assert found.cues[0].text == "Hello there"


def test_select_embedded_stream_prefers_target_then_source():
    streams = [
        {"index": 2, "codec_name": "subrip", "language": "kor", "title": "Korean"},
        {"index": 3, "codec_name": "ass", "language": "eng", "title": "English"},
        {"index": 4, "codec_name": "hdmv_pgs_subtitle", "language": "eng", "title": "PGS"},
    ]
    chosen, role = select_embedded_stream(streams, source_lang="ko", target_lang="en")
    assert chosen["index"] == 3
    assert role == "target"
    chosen, role = select_embedded_stream(streams[:1], source_lang="ko", target_lang="en")
    assert chosen["index"] == 2
    assert role == "source"


def test_embedded_extract_uses_mocked_ffprobe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "episode.mkv"
    video.write_bytes(b"fake")
    extracted = tmp_path / "work" / "embedded_3.srt"

    def fake_probe(_video):
        return [
            {"index": 2, "codec_name": "subrip", "language": "kor", "title": ""},
            {"index": 3, "codec_name": "mov_text", "language": "eng", "title": ""},
        ]

    def fake_ffmpeg(args, check=True):
        extracted.parent.mkdir(parents=True, exist_ok=True)
        mapped = "3"
        if "-map" in args:
            mapped = str(args[args.index("-map") + 1]).split(":")[-1]
        dest = tmp_path / "work" / f"embedded_{mapped}.srt"
        text = "Hello there" if mapped == "3" else "안녕하세요"
        dest.write_text(f"1\n00:00:00,400 --> 00:00:01,400\n{text}\n", encoding="utf-8")
        return None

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
    assert found.cues[0].text == "Hello there"


def test_discover_priority_explicit_over_sidecar(tmp_path: Path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"fake")
    _write(tmp_path / "episode.en.srt", "1\n00:00:00,400 --> 00:00:01,400\nSidecar line\n")
    explicit = _write(tmp_path / "forced.srt", "1\n00:00:00,400 --> 00:00:01,400\nExplicit line\n")
    found = discover_subtitles(
        video,
        source_lang="ko",
        target_lang="en",
        explicit=explicit,
        work_dir=tmp_path / "work",
    )
    assert found.mode == "external_target"
    assert found.cues[0].text == "Explicit line"


def test_snap_cues_to_vocal_windows_keeps_speaker_and_db():
    vocals = [
        DialogueSegment(
            id="seg_0000",
            start=0.40,
            end=1.50,
            text="안녕하세요",
            speaker="SPEAKER_00",
            layer=LAYER_FOREGROUND,
            original_db=-12.5,
            target_db=-12.5,
        ),
        DialogueSegment(
            id="seg_0001",
            start=2.30,
            end=3.40,
            text="가지 마",
            speaker="SPEAKER_01",
            layer=LAYER_FOREGROUND,
            original_db=-14.0,
            target_db=-14.0,
        ),
        DialogueSegment(
            id="seg_0002",
            start=4.20,
            end=5.40,
            text="음",
            speaker="SPEAKER_00",
            layer=LAYER_AMBIENT_BED,
            original_db=-28.0,
        ),
    ]
    discovery = SubtitleDiscovery(
        mode="external_target",
        cues=[
            SubtitleCue(start=0.10, end=1.80, text="Hello there"),
            SubtitleCue(start=2.00, end=3.80, text="Don't go"),
        ],
    )
    snapped = snap_cues_to_vocals(discovery, vocals)
    dubbed = [s for s in snapped if s.is_dubbed]
    ambient = [s for s in snapped if s.is_ambient_bed]
    assert len(dubbed) == 2
    assert dubbed[0].start == pytest.approx(0.40)
    assert dubbed[0].end == pytest.approx(1.50)
    assert dubbed[0].speaker == "SPEAKER_00"
    assert dubbed[0].original_db == pytest.approx(-12.5)
    assert dubbed[0].translated == "Hello there"
    assert dubbed[1].speaker == "SPEAKER_01"
    assert dubbed[1].translated == "Don't go"
    assert ambient and ambient[0].layer == LAYER_AMBIENT_BED


def test_target_sidecar_skips_translator(tmp_data: Path, synth_video: Path, monkeypatch: pytest.MonkeyPatch):
    _write(
        synth_video.with_name("episode.en.srt"),
        """1
00:00:00,100 --> 00:00:01,800
Hello there

2
00:00:02,000 --> 00:00:03,800
Don't go

3
00:00:03,900 --> 00:00:05,800
Wait for me
""",
    )

    def boom(_settings):
        raise AssertionError("translator should be skipped when target subtitles are present")

    monkeypatch.setattr("autodub.stages.translate.build_translator", boom)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "target_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    dubbed = Path(outputs["dubbed_srt"]).read_text(encoding="utf-8")
    assert report["subtitle_mode"] == "external_target"
    assert report["subtitle_cue_count"] == 3
    originals = " ".join(seg.get("original_text") or "" for seg in report["segments"]).lower()
    dubbed_l = dubbed.lower()
    assert "hello there" in originals or "hello there" in dubbed_l
    assert "don't go" in originals or "don't go" in dubbed_l
    assert "wait for me" in originals or "wait for me" in dubbed_l
    work_dirs = sorted(out.glob(".work_episode*"))
    assert work_dirs
    snapped = json.loads((work_dirs[0] / "stage2" / "segments.json").read_text(encoding="utf-8"))
    dubbed_windows = [s for s in snapped if s.get("layer") != "ambient_bed"]
    assert len(dubbed_windows) == 3
    # Display times were early/late; VAD snaps to the true acoustic speech bounds.
    assert dubbed_windows[0]["start"] == pytest.approx(0.40, abs=0.12)
    assert dubbed_windows[0]["end"] == pytest.approx(1.50, abs=0.15)
    assert dubbed_windows[0]["start"] < 0.55
    assert dubbed_windows[0]["end"] > 1.35
    for seg in report["segments"]:
        assert 0.92 - 1e-6 <= float(seg["speed_factor"]) <= 1.08 + 1e-6


def test_source_sidecar_replaces_asr_text(tmp_data: Path, synth_video: Path):
    _write(
        synth_video.with_name("episode.ko.srt"),
        """1
00:00:00,100 --> 00:00:01,800
사랑해

2
00:00:02,000 --> 00:00:03,800
뭐라고?

3
00:00:03,900 --> 00:00:05,800
미안해
""",
    )
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu")
    out = tmp_data / "source_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    original = Path(outputs["original_srt"]).read_text(encoding="utf-8")
    dubbed = Path(outputs["dubbed_srt"]).read_text(encoding="utf-8")
    assert report["subtitle_mode"] == "external_source"
    assert report["subtitle_cue_count"] == 3
    assert "사랑해" in original
    # Stub translator's phrase table was removed (ISSUE-104): text passes
    # through unchanged, so the dubbed srt carries the sidecar's own cues.
    assert "사랑해" in dubbed


def test_no_subtitles_falls_back_to_whisper(tmp_data: Path, synth_video: Path):
    _write(
        synth_video.with_name("episode.en.srt"),
        "1\n00:00:00,100 --> 00:00:01,800\nSidecarOnlyPhrase\n",
    )
    settings = get_settings(
        backend="stub",
        tts="stub",
        translator="stub",
        device="cpu",
        use_subtitles=False,
    )
    out = tmp_data / "nosub_out"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    report = json.loads(Path(outputs["sync_report"]).read_text(encoding="utf-8"))
    dubbed = Path(outputs["dubbed_srt"]).read_text(encoding="utf-8")
    original = Path(outputs["original_srt"]).read_text(encoding="utf-8")
    assert report["subtitle_mode"] == "none"
    assert report["subtitle_cue_count"] == 0
    assert "안녕하세요" in original or "가지 마" in original
    assert "SidecarOnlyPhrase" not in dubbed


def test_explicit_subtitle_path(tmp_data: Path, synth_video: Path, tmp_path: Path):
    explicit = _write(
        tmp_path / "forced.vtt",
        """WEBVTT

00:00:00.100 --> 00:00:01.800
Hello there

00:00:02.000 --> 00:00:03.800
Don't go

00:00:03.900 --> 00:00:05.800
Wait for me
""",
    )
    settings = get_settings(
        backend="stub",
        tts="stub",
        translator="stub",
        device="cpu",
        subtitle_path=explicit,
    )
    work = tmp_data / "explicit_work"
    # Stage 1+2 only: confirm discovery honors the explicit file.
    from autodub.stages.extract import run_extract

    run_extract(synth_video, work, settings)
    segments = run_transcribe(work, settings, "ko", video=synth_video)
    meta = json.loads((work / "stage2" / "subtitle_meta.json").read_text(encoding="utf-8"))
    assert meta["subtitle_mode"] == "external_target"
    assert any(seg.translated == "Hello there" for seg in segments)
