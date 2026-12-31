"""Find the most dialogue-heavy window in an episode for fast verification tests."""

from __future__ import annotations

import logging

import json
from pathlib import Path

from autodub.audio.ffmpeg import extract_audio, probe_duration
from autodub.languages import DEFAULT_SOURCE_LANG, DEFAULT_TARGET_LANG
from autodub.audio.io import load_wav, to_mono
from autodub.subtitles.discover import discover_subtitles
from autodub.subtitles.parse import parse_subtitle_file


def find_dense_window(
    video: Path,
    *,
    seconds: float = 600.0,
    source_lang: str = DEFAULT_SOURCE_LANG,
    target_lang: str = DEFAULT_TARGET_LANG,
    subtitle: Path | None = None,
    work_dir: Path | None = None,
) -> dict:
    """Return the start/end of the densest `seconds`-long dialogue window."""
    video = Path(video)
    duration = probe_duration(video)
    window = max(1.0, float(seconds))
    if duration <= window + 0.5:
        return {
            "start": 0.0,
            "end": duration,
            "duration": duration,
            "score": 1.0,
            "method": "full_clip",
            "video": str(video),
        }

    cues = _load_cues(video, source_lang=source_lang, target_lang=target_lang, subtitle=subtitle, work_dir=work_dir)
    if cues:
        start, score = _best_cue_window(cues, duration, window)
        method = "subtitles"
    else:
        start, score = _best_energy_window(video, duration, window, work_dir=work_dir)
        method = "speech_energy"
    end = min(duration, start + window)
    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "duration": round(end - start, 3),
        "score": round(float(score), 4),
        "method": method,
        "video": str(video),
        "requested_seconds": window,
    }


def cut_window(video: Path, dst: Path, start: float, end: float) -> Path:
    from autodub.audio.ffmpeg import run_ffmpeg

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-ss",
            f"{start:.3f}",
            "-i",
            str(video),
            "-t",
            f"{max(0.2, end - start):.3f}",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-muxpreload",
            "0",
            "-muxdelay",
            "0",
            str(dst),
        ]
    )
    try:
        from autodub.audio.ffmpeg import normalize_container_pts, probe_av_timing

        normalize_container_pts(dst, dst)
        timing = probe_av_timing(dst)
        if abs(float(timing.get("offset_s") or 0.0)) > 0.030:
            logging.getLogger(__name__).warning(
                "Dense cut still has A/V start offset %.3fs (video=%.3fs audio=%.3fs); Stage 1 will realign audio",
                timing.get("offset_s", 0.0),
                timing.get("video_start", 0.0),
                timing.get("audio_start", 0.0),
            )
    except Exception:
        pass
    return dst


def _load_cues(
    video: Path,
    *,
    source_lang: str,
    target_lang: str,
    subtitle: Path | None,
    work_dir: Path | None,
) -> list[tuple[float, float]]:
    if subtitle and Path(subtitle).exists():
        cues = parse_subtitle_file(subtitle)
        return [(c.start, c.end) for c in cues]
    discovery = discover_subtitles(
        video,
        source_lang=source_lang,
        target_lang=target_lang,
        explicit=subtitle,
        work_dir=work_dir or video.parent,
        enabled=True,
    )
    if discovery.usable:
        return [(c.start, c.end) for c in discovery.cues]
    sidecar = video.with_suffix(".srt")
    if sidecar.exists():
        cues = parse_subtitle_file(sidecar)
        return [(c.start, c.end) for c in cues]
    return []


def _best_cue_window(cues: list[tuple[float, float]], duration: float, window: float) -> tuple[float, float]:
    step = max(1.0, window / 20.0)
    best_start = 0.0
    best_score = -1.0
    t = 0.0
    while t + window <= duration + 1e-6:
        score = 0.0
        end = t + window
        for a, b in cues:
            overlap = min(b, end) - max(a, t)
            if overlap > 0:
                score += overlap
        if score > best_score:
            best_score = score
            best_start = t
        t += step
    return best_start, max(0.0, best_score)


def _best_energy_window(
    video: Path,
    duration: float,
    window: float,
    *,
    work_dir: Path | None,
) -> tuple[float, float]:
    work = Path(work_dir) if work_dir else video.parent / ".dense_scan"
    work.mkdir(parents=True, exist_ok=True)
    wav = work / f"{video.stem}.dense.wav"
    extract_audio(video, wav, sample_rate=16000)
    audio, sr = load_wav(wav)
    mono = to_mono(audio)
    hop = max(1, int(0.05 * sr))
    energies = []
    for i in range(0, len(mono), hop):
        frame = mono[i : i + hop]
        energies.append(float((frame ** 2).mean() ** 0.5) if frame.size else 0.0)
    if not energies:
        return 0.0, 0.0
    frames_per_window = max(1, int(window / 0.05))
    best_i = 0
    best_score = -1.0
    running = sum(energies[:frames_per_window])
    best_score = running
    for i in range(1, max(1, len(energies) - frames_per_window + 1)):
        running += energies[i + frames_per_window - 1] - energies[i - 1]
        if running > best_score:
            best_score = running
            best_i = i
    start = min(duration - window, best_i * 0.05)
    return max(0.0, start), float(best_score)


def write_dense_report(report: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
