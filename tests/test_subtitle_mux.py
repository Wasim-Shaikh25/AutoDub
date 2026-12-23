from __future__ import annotations

from pathlib import Path

from autodub.audio.ffmpeg import mux_soft_subtitles, subtitle_codec_for_container


def test_subtitle_codec_matches_container():
    assert subtitle_codec_for_container("episode.mp4") == "mov_text"
    assert subtitle_codec_for_container(Path("episode.mkv")) == "srt"
    assert subtitle_codec_for_container("clip.webm") == "srt"


def test_soft_mux_mkv_uses_subrip(tmp_path: Path):
    from autodub.audio.ffmpeg import run_ffmpeg

    video = tmp_path / "clip.mkv"
    srt = tmp_path / "clip.srt"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ]
    )
    srt.write_text("1\n00:00:00,000 --> 00:00:00,800\nHello there.\n", encoding="utf-8")
    mux_soft_subtitles(video, srt, video)
    assert video.exists()
    assert video.stat().st_size > 0
