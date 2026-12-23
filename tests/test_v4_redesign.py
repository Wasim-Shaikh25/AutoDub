from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.asr.hallucination import (
    drop_hallucinated_segments,
    is_hallucinated_text,
    looks_like_source_language,
)
from autodub.audio.cinema import blend_clip_for_cinema, high_frequency_ratio
from autodub.chunks import merge_chunks, parse_chunk_spec, plan_chunks
from autodub.config import get_settings
from autodub.dense import find_dense_window
from autodub.emotion import chatterbox_prosody, intensity_from_waveform
from autodub.lipsync.encode import concat_copy, probe_keyframes, snap_to_keyframe, stitch_windows
from autodub.models import DialogueSegment
from autodub.pipeline import DubPipeline
from autodub.subtitles.align import snap_cues_to_vocals
from autodub.subtitles.export import dubbed_export_segments, dubbed_subtitle_text
from autodub.subtitles.models import SubtitleCue, SubtitleDiscovery
from autodub.translate.base import expand_english
from tests.conftest import write_tone


def test_hallucination_phrase_and_credit_guards():
    assert is_hallucinated_text("한글자막 by 한효정")
    assert is_hallucinated_text("다음 영상에서 만나요.")
    assert is_hallucinated_text("아멘 아멘")
    assert is_hallucinated_text("리이이")
    assert is_hallucinated_text("Thanks for watching")
    assert not is_hallucinated_text("사랑합니다.")
    segs = [
        DialogueSegment("a", 0.0, 1.0, "한글자막 by 한효정", no_speech_prob=0.1, avg_logprob=-0.2),
        DialogueSegment("b", 1.2, 2.4, "사랑합니다.", no_speech_prob=0.05, avg_logprob=-0.2),
        DialogueSegment("c", 3.0, 4.0, "hello", no_speech_prob=0.9, avg_logprob=-0.2),
        DialogueSegment("d", 4.2, 5.0, "repeat", compression_ratio=3.1, avg_logprob=-0.2),
    ]
    kept = drop_hallucinated_segments(segs)
    assert [s.id for s in kept] == ["b"]


def test_source_language_detector():
    assert looks_like_source_language("고맙습니다.", "ko", "en")
    assert looks_like_source_language("아빠?", "ko", "en")
    assert not looks_like_source_language("Thank you.", "ko", "en")


def test_expand_english_avoids_repeated_boilerplate():
    first = expand_english("Hello.", 2.0)
    assert first != "Hello."
    padded = expand_english("Oh, my God.", 7.0)
    assert "i mean it" not in padded.lower()
    assert "you know" not in padded.lower()
    again = expand_english(padded, 7.0)
    assert again.lower().count("please,") <= 1
    # A second expansion must not stamp the live-run filler onto the line.
    live = expand_english("Please, i love the name of Grecma. I mean it, you know.", 8.0)
    assert live.lower().count("i mean it") == 1


def test_subtitle_first_drops_unmatched_asr_and_keeps_cues():
    vocals = [
        DialogueSegment("seg_0000", 0.4, 1.5, "안녕하세요", speaker="SPEAKER_00"),
        DialogueSegment("seg_0001", 4.0, 8.0, "한글자막 by 한효정", speaker="SPEAKER_00"),
    ]
    discovery = SubtitleDiscovery(
        mode="embedded_target",
        cues=[SubtitleCue(start=0.1, end=1.8, text="Hello there")],
    )
    snapped = snap_cues_to_vocals(discovery, vocals, subtitle_first=True)
    dubbed = [s for s in snapped if s.is_dubbed]
    assert len(dubbed) == 1
    assert dubbed[0].translated == "Hello there"
    assert all("한글자막" not in (s.text or "") for s in dubbed)


def test_unmatched_asr_does_not_copy_korean_into_translated():
    vocals = [
        DialogueSegment("seg_0000", 0.4, 1.5, "안녕하세요", speaker="SPEAKER_00"),
        DialogueSegment("seg_0001", 2.3, 3.4, "가지 마", speaker="SPEAKER_01"),
    ]
    discovery = SubtitleDiscovery(
        mode="embedded_target",
        cues=[SubtitleCue(start=0.1, end=1.8, text="Hello there")],
    )
    snapped = snap_cues_to_vocals(discovery, vocals, subtitle_first=False)
    leftover = [s for s in snapped if s.text == "가지 마"]
    assert leftover
    assert leftover[0].translated == ""


def test_dubbed_srt_never_leaks_korean():
    segs = [
        DialogueSegment("a", 0.0, 1.0, "아빠?", translated="아빠?"),
        DialogueSegment("b", 1.2, 2.0, "사랑해", translated="I love you."),
        DialogueSegment("c", 2.2, 2.4, "음", translated="", layer="ambient_bed"),
        DialogueSegment("d", 3.0, 4.0, "고맙습니다.", translated=""),
    ]
    exported = dubbed_export_segments(segs, source_lang="ko", target_lang="en")
    assert [s.translated for s in exported] == ["I love you."]
    assert dubbed_subtitle_text(segs[0], source_lang="ko", target_lang="en") == ""


def test_cinema_blend_reduces_air_and_fades_edges(tmp_path: Path):
    sr = 44100
    t = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    bright = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 9000 * t)).astype(np.float32)
    dull = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.04 * np.sin(2 * np.pi * 9000 * t)).astype(np.float32)
    src = tmp_path / "tts.wav"
    ref = tmp_path / "ref.wav"
    dst = tmp_path / "cinema.wav"
    sf.write(str(src), bright, sr)
    sf.write(str(ref), dull, sr)
    blend_clip_for_cinema(src, dst, reference_wav=ref, start=0.0, end=0.6, layer="foreground", sample_rate=sr)
    out, _ = sf.read(str(dst), dtype="float32")
    mono = out.mean(axis=1) if out.ndim > 1 else out
    assert mono.shape[0] > 0
    assert abs(float(mono[0])) < 0.05
    assert high_frequency_ratio(mono, sr) <= high_frequency_ratio(bright, sr) + 0.02


def test_excited_line_is_more_expressive_than_before():
    excited_ex, excited_cfg = chatterbox_prosody("excited", 0.95)
    calm_ex, calm_cfg = chatterbox_prosody("neutral", 0.2)
    assert excited_ex > calm_ex
    assert excited_cfg < calm_cfg
    wav = 0.4 * np.sin(2 * np.pi * 180 * np.arange(44100) / 44100).astype(np.float32)
    assert 0.15 <= intensity_from_waveform(wav, 44100) <= 1.0


def test_plan_chunks_snaps_to_silence_gaps():
    spans = [(1.0, 8.0), (12.0, 20.0), (40.0, 55.0), (70.0, 88.0)]
    chunks = plan_chunks(100.0, chunk_seconds=30.0, speech_spans=spans)
    assert chunks[0]["start"] == 0.0
    assert chunks[-1]["end"] == 100.0
    for chunk in chunks[:-1]:
        # Boundaries should land in a gap, not inside 1-8 / 12-20 / 40-55 / 70-88.
        cut = chunk["end"]
        assert not any(a + 0.05 < cut < b - 0.05 for a, b in spans)


def test_parse_chunk_spec_accepts_one_based():
    assert parse_chunk_spec("2/6") == (1, 6)
    with pytest.raises(ValueError):
        parse_chunk_spec("9/6")


def test_dense_window_prefers_dialogue_cluster(tmp_path: Path, synth_video: Path):
    srt = synth_video.with_suffix(".en.srt")
    srt.write_text(
        "1\n00:00:00,400 --> 00:00:01,500\nHello there\n\n"
        "2\n00:00:02,300 --> 00:00:03,400\nDon't go\n\n"
        "3\n00:00:04,200 --> 00:00:05,400\nWait for me\n",
        encoding="utf-8",
    )
    report = find_dense_window(synth_video, seconds=3.0, subtitle=srt, work_dir=tmp_path)
    assert report["end"] > report["start"]
    assert report["duration"] <= 3.1
    # The 6s fixture is shorter than a 10-minute request, so a 3s request should
    # land on the spoken region rather than inventing a window past EOF.
    assert 0.0 <= report["start"] < 6.0


def test_keyframe_helpers_and_stream_copy_concat(tmp_path: Path, synth_video: Path):
    keys = probe_keyframes(synth_video)
    assert keys
    assert snap_to_keyframe(0.5, keys, direction="before") <= 0.5 + 1e-3
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    from autodub.lipsync.encode import cut_copy

    cut_copy(synth_video, a, 0.0, 2.0)
    cut_copy(synth_video, b, 2.0, 4.0)
    out = tmp_path / "joined.mp4"
    concat_copy([a, b], out)
    assert out.exists() and out.stat().st_size > 0


def test_stitch_windows_keeps_output(tmp_path: Path, synth_video: Path):
    from autodub.audio.ffmpeg import probe_duration

    dst = tmp_path / "stitched.mp4"
    stitch_windows(synth_video, [(0.4, 1.5, None)], dst, duration=probe_duration(synth_video), fps=25.0)
    assert dst.exists() and dst.stat().st_size > 0


def test_pipeline_dubbed_srt_has_no_hangul(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="stub")
    out = tmp_data / "clean_srt"
    outputs = DubPipeline(settings).run(synth_video, out, resume=False)
    dubbed = Path(outputs["dubbed_srt"]).read_text(encoding="utf-8")
    assert dubbed.strip()
    assert not any("\uac00" <= ch <= "\ud7af" for ch in dubbed)


def test_chunked_stub_episode_merges(tmp_data: Path, synth_video: Path):
    from autodub.chunks import run_chunked_episode

    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", lipsync="stub")
    out = tmp_data / "chunked"
    summary = run_chunked_episode(synth_video, out, settings, chunk_seconds=3.0, workers=1, resume=False)
    assert summary["merged"]["video"]
    assert Path(summary["merged"]["video"]).exists()
    assert (out / "voice_bank").exists()
    assert (out / "chunks.json").exists()


def test_merge_chunks_offsets_subtitles(tmp_path: Path):
    root = tmp_path / "chunks"
    for i, start in enumerate((0.0, 3.0)):
        chunk = root / f"chunk_{i:03d}"
        chunk.mkdir(parents=True)
        srt = chunk / "c.dubbed.srt"
        srt.write_text("1\n00:00:00,400 --> 00:00:01,200\nHello\n", encoding="utf-8")
        wav = chunk / "c.wav"
        write_tone(wav, 3.0, freq=220 + i * 40)
        meta = {
            "index": i,
            "start": start,
            "end": start + 3.0,
            "outputs": {"dubbed_srt": str(srt), "mixed_wav": str(wav), "video": ""},
        }
        (chunk / "chunk_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    merged = merge_chunks(root, "episode", duration=6.0)
    text = Path(merged["dubbed_srt"]).read_text(encoding="utf-8")
    assert "00:00:00,400" in text
    assert "00:00:03,400" in text
    assert Path(merged["mixed_wav"]).exists()
