"""Chunked parallel dubbing: shared voice bank, silence-snapped splits, merge."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autodub.audio.ffmpeg import encode_audio, extract_audio, probe_av_timing, probe_duration, run_ffmpeg
from autodub.audio.io import load_wav, load_wav_slice, save_wav, to_mono
from autodub.audio.loudness import resolve_target_lufs
from autodub.config import Settings
from autodub.device import resolve_device
from autodub.gpu import plan_chunk_workers
from autodub.pipeline import DubPipeline
from autodub.proc import set_long_timeout
from autodub.stages.extract import run_extract
from autodub.stages.speakers import run_speaker_refs
from autodub.stages.transcribe import load_segments, run_transcribe
from autodub.stages.translate import run_translate

logger = logging.getLogger(__name__)


def plan_chunks(
    duration: float,
    *,
    chunk_seconds: float = 300.0,
    speech_spans: list[tuple[float, float]] | None = None,
    min_silence_s: float = 0.35,
) -> list[dict]:
    """Split a timeline into chunks whose boundaries sit in non-speech gaps."""
    duration = max(0.2, float(duration))
    target = max(15.0, float(chunk_seconds))
    # Smart chunking prefers a 3–5 minute window around the requested length.
    if 180.0 <= target <= 300.0 or target >= 180.0:
        target = min(300.0, max(180.0, target)) if target <= 360.0 else target
    if duration <= target * 1.15:
        return [{"index": 0, "start": 0.0, "end": duration, "count": 1}]

    gaps = _silence_gaps(duration, speech_spans or [], min_silence_s=min_silence_s)
    cuts = [0.0]
    cursor = target
    while cursor < duration - target * 0.4:
        snap = _nearest_gap_mid(cursor, gaps, search=min(45.0, target * 0.25))
        if snap <= cuts[-1] + 8.0 or not _cut_in_gap(snap, gaps):
            snap = _nearest_gap_mid(cursor, gaps, search=min(90.0, target * 0.45))
        if snap <= cuts[-1] + 8.0 or not _cut_in_gap(snap, gaps):
            # Never cut through an active utterance: wait for the next silence.
            later = [((a + b) / 2.0) for a, b in gaps if a >= cuts[-1] + 8.0 and _cut_in_gap((a + b) / 2.0, gaps)]
            snap = later[0] if later else duration
        if snap >= duration - 1e-3:
            break
        cuts.append(snap)
        cursor = snap + target
    cuts.append(duration)
    # Deduplicate near-identical cuts.
    cleaned = [cuts[0]]
    for cut in cuts[1:]:
        if cut - cleaned[-1] >= 8.0 or cut >= duration - 1e-3:
            cleaned.append(cut)
    if cleaned[-1] < duration:
        cleaned.append(duration)
    chunks = []
    count = len(cleaned) - 1
    for i in range(count):
        chunks.append({"index": i, "start": cleaned[i], "end": cleaned[i + 1], "count": count})
    return chunks


def snap_cuts_to_keyframes(
    video: Path,
    chunks: list[dict],
    *,
    format_start: float = 0.0,
    speech_spans: list[tuple[float, float]] | None = None,
    lookback_s: float = 30.0,
    lookahead_s: float = 10.0,
    margin_s: float = 0.05,
) -> list[dict]:
    """Move each internal cut onto a video keyframe that sits in a speech gap.

    ``ffmpeg -ss T -c copy`` starts at the last keyframe before T. With a cut between keyframes the next
    slice began seconds early, so the merged video repeated that footage. The planned cut already sits in
    a gap, so the new one is the keyframe nearest to it that is also outside every dialogue line (a cut
    through a line would clip it and shrink its dub window). When no such keyframe exists the cut is left
    where it was and the chunk is marked ``"keyframe_cut": False``; the join report lists those.
    """
    out = [dict(c) for c in chunks]
    spans = sorted(speech_spans or [])
    for i in range(1, len(out)):
        cut = float(out[i]["start"])
        lo_bound, hi_bound = float(out[i - 1]["start"]) + 8.0, float(out[i]["end"]) - 8.0
        best = None
        for key in keyframes_between(video, cut + format_start - lookback_s, cut + format_start + lookahead_s):
            t = math.ceil((key - format_start) * 1000.0) / 1000.0  # never round below the keyframe
            if not (lo_bound < t < hi_bound):
                continue
            if any(a - margin_s < t < b + margin_s for a, b in spans):
                continue
            if best is None or abs(t - cut) < abs(best - cut):
                best = t
        if best is None:
            out[i]["keyframe_cut"] = False
            logger.warning("No keyframe in a speech gap near %.1fs; that cut stays between keyframes", cut)
            continue
        out[i]["start"] = best
        out[i - 1]["end"] = best
        out[i]["keyframe_cut"] = True
    return out


def _shared_translation_key(work_dir: Path, settings: Settings) -> str:
    """Fingerprint of what the whole-episode translation depends on: the transcript and the settings."""
    from autodub.pipeline import _FINGERPRINT_EXCLUDED, _MIX_ONLY

    digest = hashlib.sha1()
    try:
        digest.update((Path(work_dir) / "stage2" / "segments.json").read_bytes())
    except OSError:
        digest.update(b"no-segments")
    skip = set(_FINGERPRINT_EXCLUDED) | set(_MIX_ONLY)
    data = {k: v for k, v in settings.model_dump(mode="json").items() if k not in skip}
    digest.update(json.dumps(data, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


def prepare_shared_voice_bank(
    video: Path,
    work_dir: Path,
    settings: Settings,
    *,
    voice_bank_dir: Path | None = None,
    translate: bool = False,
) -> dict:
    """Run extract + transcribe + speaker refs once so every chunk clones the same voices.

    With ``translate`` the whole episode is also translated once (one context pass, one glossary) and
    the loudness target is measured once on the whole episode, so chunks no longer each decide their own.
    """
    set_long_timeout(settings.ffmpeg_timeout_s)  # these stages run outside DubPipeline
    video = Path(video).resolve()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    bank = Path(voice_bank_dir) if voice_bank_dir else work_dir / "voice_bank"
    bank.mkdir(parents=True, exist_ok=True)
    extract = run_extract(video, work_dir, settings)
    segments = run_transcribe(work_dir, settings, settings.source_lang, video=video)
    refs = run_speaker_refs(work_dir, settings, bank)
    translated = False
    shared_translation = work_dir / "stage4" / "translated.json"
    key_file = work_dir / "stage4" / "shared_translation.key"
    target_lufs = None
    if translate:
        key = _shared_translation_key(work_dir, settings)
        try:
            reusable = shared_translation.exists() and key_file.read_text(encoding="utf-8") == key
        except OSError:
            reusable = False
        if reusable:
            # Same transcript and translation settings as the run that wrote it: no second LLM pass, and
            # every `--chunks i/N` call sees identical lines.
            translated = True
            logger.info("Reusing the whole-episode translation from an earlier prepare pass")
        else:
            shared_translation.unlink(missing_ok=True)  # never keep one that no longer matches
            key_file.unlink(missing_ok=True)
            # Stage 4 flips settings such as llm_verify; work on a copy so the caller's settings stay put.
            try:
                run_translate(work_dir, settings.model_copy(deep=True))
                translated = shared_translation.exists()
                if translated:
                    key_file.write_text(key, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001 - chunks translate for themselves instead
                logger.warning("Whole-episode translation failed (%s); each chunk will translate its own lines", exc)
    else:
        shared_translation.unlink(missing_ok=True)
        key_file.unlink(missing_ok=True)
    if translate:
        try:
            loud_src = work_dir / "stage1" / "audio.wav"
            target_lufs = float(
                resolve_target_lufs(
                    loud_src if loud_src.exists() else video,
                    mode=settings.loudness_mode,
                    fallback_lufs=settings.loudness_lufs,
                    explicit_lufs=settings.loudness_lufs if settings.loudness_mode == "fixed" else None,
                )
            )
        except Exception as exc:  # noqa: BLE001 - chunks measure their own loudness instead
            logger.warning("Whole-episode loudness measurement failed (%s)", exc)
    try:
        timing = probe_av_timing(video)
    except Exception:  # noqa: BLE001 - a missing start time just means 0
        timing = {}
    payload = {
        "video": str(video),
        # Needed to line a chunk's copy-slice up with the prepared timeline: ffmpeg -ss counts from the
        # container's start time (format_start), while the prepared stems start at the first video frame.
        "video_start": float(extract.get("video_start") or timing.get("video_start") or 0.0),
        "format_start": float(timing.get("format_start") or 0.0),
        "duration": float(extract.get("duration") or probe_duration(video)),
        "voice_bank": str(bank),
        "refs": refs,
        "speakers": sorted({s.speaker for s in segments if s.is_dubbed}),
        "segment_count": len(segments),
        "work_dir": str(work_dir),
        "translated": translated,
        "target_lufs": target_lufs,
    }
    (work_dir / "voice_bank.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def slice_media(video: Path, dst: Path, start: float, end: float) -> Path:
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
            str(dst),
        ]
    )
    return dst


def keyframes_between(video: Path, lo: float, hi: float) -> list[float]:
    """Video keyframe times in ``[lo, hi]`` (container time), ascending; empty when ffprobe fails."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
                "-show_entries", "frame=pts_time", "-of", "csv=p=0",
                "-read_intervals", f"{max(0.0, lo):.3f}%{hi + 0.001:.3f}", str(video),
            ],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    times = []
    for line in (proc.stdout or "").splitlines():
        try:
            value = float(line.strip().split(",")[0])
        except ValueError:
            continue
        if lo - 1e-3 <= value <= hi + 1e-3:
            times.append(value)
    return sorted(times)


def keyframe_at_or_before(
    video: Path,
    t: float,
    *,
    lookback_s: float = 60.0,
    lookahead_s: float = 0.25,
) -> float | None:
    """Time of the last video keyframe at or before ``t`` (what ``ffmpeg -ss t -c copy`` seeks to).

    The first keyframe can sit a few dozen milliseconds after ``format_start`` (edit lists, AAC
    priming, MKV with a negative audio start). When nothing is at or before ``t``, accept the
    first keyframe in a short lookahead so chunk 0 still reuses the prepare pass.
    """
    times = keyframes_between(video, t - lookback_s, t)
    if times:
        return max(times)
    ahead = keyframes_between(video, t, t + max(0.0, float(lookahead_s)))
    return min(ahead) if ahead else None


def _shift_row(item: dict, k: float, chunk_duration: float) -> dict | None:
    """Move a prepared segment onto a chunk's own timeline (which starts at ``k``)."""
    a, b = float(item.get("start", 0.0)), float(item.get("end", 0.0))
    moved = dict(item)
    moved["start"] = max(0.0, a - k)
    moved["end"] = min(chunk_duration, b - k)
    if moved["end"] <= moved["start"]:
        return None
    words = []
    for w in item.get("words") or []:
        w = dict(w)
        for field in ("start", "end"):
            if field in w and w[field] is not None:
                w[field] = min(chunk_duration, max(0.0, float(w[field]) - k))
        words.append(w)
    moved["words"] = words
    return moved


def _seed_translation(prep_dir: Path, work_dir: Path, kept_ids: set[str], k: float, chunk_duration: float) -> bool:
    """Give a chunk its lines from the whole-episode translation; False means it translates itself."""
    src = Path(prep_dir) / "stage4" / "translated.json"
    out4 = Path(work_dir) / "stage4"
    shutil.rmtree(out4, ignore_errors=True)
    try:
        items = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    by_id = {str(item.get("id")): item for item in items}
    if not kept_ids <= set(by_id):
        return False  # a line has no shared translation; do the stage normally rather than guess
    rows = []
    for item in items:
        if str(item.get("id")) not in kept_ids:
            continue
        moved = _shift_row(item, k, chunk_duration)
        if moved is None:
            return False
        rows.append(moved)
    out4.mkdir(parents=True, exist_ok=True)
    (out4 / "translated.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def _slice_bounds(
    source_video: Path,
    sliced_video: Path,
    start: float,
    *,
    video_start: float,
    format_start: float,
) -> tuple[float, float] | None:
    """Slice start and end on the prepared timeline, or None if the slice cannot be read."""
    key = keyframe_at_or_before(source_video, start + format_start)
    if key is None and float(start) <= 0.1:
        key = float(video_start or format_start or 0.0)
    if key is None:
        return None
    k = max(0.0, key - video_start)
    if float(start) <= 0.1 and k <= 0.1:
        k = 0.0
    try:
        duration = float(probe_duration(sliced_video))
    except Exception:  # noqa: BLE001
        return None
    if duration <= 0.05:
        return None
    return k, k + duration


def _slice_overlap(start: float, end: float, slice_start: float, slice_end: float) -> float:
    return max(0.0, min(float(end), float(slice_end)) - max(float(start), float(slice_start)))


def _estimated_slice_bounds(
    source_video: Path,
    sliced_video: Path | None,
    planned_start: float,
    planned_end: float,
    *,
    video_start: float,
    format_start: float,
) -> tuple[float, float] | None:
    """Prefer a probed slice. Otherwise estimate the window from the keyframe and the planned end."""
    if sliced_video is not None and Path(sliced_video).exists():
        probed = _slice_bounds(
            source_video,
            Path(sliced_video),
            planned_start,
            video_start=video_start,
            format_start=format_start,
        )
        if probed is not None:
            return probed
    key = keyframe_at_or_before(source_video, float(planned_start) + format_start)
    if key is None and float(planned_start) <= 0.1:
        key = float(video_start or format_start or 0.0)
    if key is None:
        return None
    k = max(0.0, key - video_start)
    if float(planned_start) <= 0.1 and k <= 0.1:
        k = 0.0
    return k, max(k, float(planned_end))


def make_prepare_seeder(
    prep_dir: Path,
    *,
    source_video: Path,
    sliced_video: Path,
    start: float,
    end: float,
    prev_start: float | None = None,
    prev_end: float | None = None,
    prev_sliced_video: Path | None = None,
    next_start: float | None = None,
    next_end: float | None = None,
    next_sliced_video: Path | None = None,
):
    """Build the ``preseed`` hook that gives a chunk the prepare pass's stage 1-3 results.

    The chunk timeline is the sliced file's own (it starts at the keyframe ffmpeg seeks to,
    ``k``, not at ``start``), exactly as when the chunk re-ran stages 1-3 itself, so merge and
    sync behave as before. Speaker IDs, gender/age labels and voice references stay global,
    which is what keeps one character the same voice and gender in every chunk. Returns
    False (so the chunk runs stages 1-3 normally) when the slice cannot be matched to the
    prepared timeline.
    """
    prep_dir = Path(prep_dir)

    def seed(work_dir: Path, ckpt) -> bool:
        stage1, stage2, stage3 = prep_dir / "stage1", prep_dir / "stage2", prep_dir / "stage3"
        if not (stage1 / "vocals.wav").exists() or not (stage2 / "segments.json").exists() or not stage3.exists():
            return False
        try:
            meta = json.loads((prep_dir / "voice_bank.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        video_start = float(meta.get("video_start") or 0.0)
        format_start = float(meta.get("format_start") or 0.0)
        key = keyframe_at_or_before(source_video, start + format_start)
        # chunk_000 often starts at 0.000 while the first keyframe sits a few
        # dozen milliseconds later (edit lists / AAC priming). Treat that as aligned.
        if key is None and float(start) <= 0.1:
            key = float(video_start or format_start or 0.0)
            logger.info(
                "chunk_000 start %.3fs is within the 0.1s video_start tolerance; reusing prepare",
                float(start),
            )
        if key is None:
            logger.warning(
                "No keyframe near %.3fs (format_start=%.3fs); running stages 1-3 for this chunk",
                start + format_start,
                format_start,
            )
            return False
        k = max(0.0, key - video_start)
        if float(start) <= 0.1 and k <= 0.1:
            k = 0.0
        expected = end - k
        chunk_duration = probe_duration(sliced_video)
        # Copy-sliced containers differ by AAC priming or one GOP (measured HEVC ~0.5 s).
        # A multi-second miss means the slice is not this window, so stages 1-3 must run.
        slack = max(0.75, min(1.0, 0.02 * max(expected, 0.2)))
        delta = abs(chunk_duration - expected)
        if delta > 0.1:
            logger.info(
                "Chunk slice duration differs from the prepared window by %.3fs (slack %.2fs)",
                delta,
                slack,
            )
        if chunk_duration <= 0.05 or delta > slack:
            logger.warning(
                "Chunk slice is %.2fs but the prepared timeline expects %.2fs; running stages 1-3 for this chunk",
                chunk_duration, expected,
            )
            return False
        window_end = k + chunk_duration

        work_dir = Path(work_dir)
        out1, out2, out3 = work_dir / "stage1", work_dir / "stage2", work_dir / "stage3"
        for d in (out1, out2, out3):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)

        for wav in sorted(stage1.glob("*.wav")):
            audio, sr = load_wav_slice(wav, k, window_end)
            save_wav(out1 / wav.name, audio, sr)

        kept_ids: set[str] = set()
        rows = []
        prev_bounds = None
        if prev_start is not None:
            prev_bounds = _estimated_slice_bounds(
                source_video,
                prev_sliced_video,
                float(prev_start),
                float(prev_end if prev_end is not None else start),
                video_start=video_start,
                format_start=format_start,
            )
        next_bounds = None
        if next_start is not None and next_end is not None:
            next_bounds = _estimated_slice_bounds(
                source_video,
                next_sliced_video,
                float(next_start),
                float(next_end),
                video_start=video_start,
                format_start=format_start,
            )
        for item in json.loads((stage2 / "segments.json").read_text(encoding="utf-8")):
            a, b = float(item.get("start", 0.0)), float(item.get("end", 0.0))
            mid = (a + b) / 2.0
            kept_here = _slice_overlap(a, b, k, window_end)
            # One owner per line: the planned half-open cut, not the keyframe overlap.
            owned = float(start) <= mid < float(end)
            prev_kept = _slice_overlap(a, b, prev_bounds[0], prev_bounds[1]) if prev_bounds else 0.0
            next_kept = _slice_overlap(a, b, next_bounds[0], next_bounds[1]) if next_bounds else 0.0
            # Keep the line in the slice that holds the larger share. The midpoint owner wins a tie.
            if kept_here <= 1e-6:
                if owned:
                    logger.warning(
                        "Chunk line %s (%.3f-%.3f) is outside slice %.3f-%.3f; this chunk does not keep it",
                        item.get("id"),
                        a,
                        b,
                        k,
                        window_end,
                    )
                continue
            if owned:
                if next_kept > kept_here + 1e-9 or prev_kept > kept_here + 1e-9:
                    logger.info(
                        "Chunk line %s (%.3f-%.3f) goes to the slice that holds more of it (here %.3fs, previous %.3fs, next %.3fs)",
                        item.get("id"),
                        a,
                        b,
                        kept_here,
                        prev_kept,
                        next_kept,
                    )
                    continue
            elif not (mid < float(start) and kept_here > prev_kept + 1e-9 and kept_here + 1e-9 >= next_kept):
                continue
            moved = _shift_row(item, k, chunk_duration)
            if moved is None:
                logger.warning(
                    "Chunk line %s (%.3f-%.3f, midpoint %.3f) is outside slice %.3f-%.3f; planned owner [%.3f, %.3f) could not place it",
                    item.get("id"),
                    a,
                    b,
                    mid,
                    k,
                    window_end,
                    float(start),
                    float(end),
                )
                continue
            if not owned:
                logger.info(
                    "Chunk adopted line %s at %.3f-%.3f; this slice holds %.3fs and the previous slice holds %.3fs",
                    item.get("id"),
                    a,
                    b,
                    kept_here,
                    prev_kept,
                )
            if b > window_end + 1e-3:
                logger.warning(
                    "Chunk line %s (%.3f-%.3f) runs past slice end %.3f and was clipped to %.3f",
                    item.get("id"),
                    a,
                    b,
                    window_end,
                    float(moved["end"]) + k,
                )
            rows.append(moved)
            kept_ids.add(str(item.get("id")))
        (out2 / "segments.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        for name in ("speaker_evidence.json", "subtitle_meta.json", "subtitle_crosscheck.json", "asr_telemetry.json", "vad_alignment.json"):
            if (stage2 / name).exists():
                shutil.copy2(stage2 / name, out2 / name)

        for f in stage3.glob("*"):
            if f.is_file() and f.name != "refs.json":
                shutil.copy2(f, out3 / f.name)
        (out3 / "lines").mkdir(exist_ok=True)
        for sid in kept_ids:
            line = stage3 / "lines" / f"{sid}.wav"
            if line.exists():
                shutil.copy2(line, out3 / "lines" / line.name)
        refs = json.loads((stage3 / "refs.json").read_text(encoding="utf-8")) if (stage3 / "refs.json").exists() else {}
        local_refs = {}
        for speaker, path in refs.items():
            local = out3 / Path(path).name
            local_refs[speaker] = str(local) if Path(path).parent.resolve() == stage3.resolve() and local.exists() else path
        (out3 / "refs.json").write_text(json.dumps(local_refs, indent=2), encoding="utf-8")

        base = {
            "audio": str(out1 / "audio.wav"),
            "vocals": str(out1 / "vocals.wav"),
            "bgm": str(out1 / "bgm.wav"),
            "duration": str(chunk_duration),
            "video_start": "0.0",
            "audio_start": "0.0",
            "av_offset_s": "0.0",
        }
        ckpt.mark_complete(1, base)
        ckpt.mark_complete(2)
        ckpt.mark_complete(3)
        shared4 = _seed_translation(prep_dir, work_dir, kept_ids, k, chunk_duration)
        if shared4:
            ckpt.mark_complete(4)
        logger.info(
            "Chunk reuses the prepare pass: %s lines, timeline starts at %.3fs%s",
            len(rows), k, ", translation shared" if shared4 else "",
        )
        return True

    return seed


def _shared_loudness_target(prep_dir: Path | None) -> float | None:
    if prep_dir is None:
        return None
    try:
        value = json.loads((Path(prep_dir) / "voice_bank.json").read_text(encoding="utf-8")).get("target_lufs")
    except (OSError, ValueError):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def run_chunk(
    video: Path,
    output_dir: Path,
    settings: Settings,
    *,
    start: float,
    end: float,
    index: int,
    count: int,
    voice_bank_dir: Path | None = None,
    resume: bool = True,
    reuse_prepared: Path | None = None,
    next_end: float | None = None,
) -> dict:
    output_dir = Path(output_dir)
    chunk_dir = output_dir / f"chunk_{index:03d}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    sliced = chunk_dir / f"chunk_{index:03d}{Path(video).suffix or '.mp4'}"
    marker = chunk_dir / "slice.json"
    planned = {"start": round(float(start), 3), "end": round(float(end), 3)}
    try:
        previous = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = None
    # A different chunk_seconds moves the cut points; the old slice (and its resume key) must not be reused.
    if not sliced.exists() or previous != planned:
        slice_media(video, sliced, start, end)
        marker.write_text(json.dumps(planned), encoding="utf-8")
    from autodub.subtitles.discover import write_sliced_sidecars

    write_sliced_sidecars(
        video,
        sliced,
        start=start,
        end=end,
        source_lang=settings.source_lang,
        target_lang=settings.target_lang,
        explicit=settings.subtitle_path,
    )
    # Stage 4 flips fields such as llm_verify on the settings it is given, and those fields are part of
    # the resume key. A private copy keeps one chunk's run from changing the next chunk's key.
    chunk_settings = settings.model_copy(deep=True)
    shared_target = _shared_loudness_target(reuse_prepared)
    if shared_target is not None and chunk_settings.loudness_mode == "match":
        # One target for the whole episode instead of each chunk matching its own five minutes.
        chunk_settings.loudness_mode = "fixed"
        chunk_settings.loudness_lufs = shared_target
    if bool(getattr(settings, "mux_once", True)):
        # Mix this window only; the episode video is muxed once after the audio concat.
        chunk_settings.audio_only = True
    pipeline = DubPipeline(chunk_settings)
    seeder = None
    if reuse_prepared is not None:
        prev_sliced = None
        prev_start = None
        next_sliced = None
        if index > 0:
            prev_dir = output_dir / f"chunk_{index - 1:03d}"
            prev_sliced = prev_dir / f"chunk_{index - 1:03d}{Path(video).suffix or '.mp4'}"
            try:
                prev_marker = json.loads((prev_dir / "slice.json").read_text(encoding="utf-8"))
                prev_start = float(prev_marker.get("start"))
            except (OSError, ValueError, TypeError):
                prev_start = None
        if next_end is not None:
            next_dir = output_dir / f"chunk_{index + 1:03d}"
            next_sliced = next_dir / f"chunk_{index + 1:03d}{Path(video).suffix or '.mp4'}"
        seeder = make_prepare_seeder(
            reuse_prepared,
            source_video=video,
            sliced_video=sliced,
            start=start,
            end=end,
            prev_start=prev_start,
            prev_end=float(start) if prev_start is not None else None,
            prev_sliced_video=prev_sliced,
            next_start=float(end) if next_end is not None else None,
            next_end=next_end,
            next_sliced_video=next_sliced,
        )
    seed_tag = "none"
    if reuse_prepared is not None:
        try:
            digest = hashlib.sha1((Path(reuse_prepared) / "stage2" / "segments.json").read_bytes())
            shared = Path(reuse_prepared) / "stage4" / "translated.json"
            if shared.exists():
                digest.update(shared.read_bytes())
            seed_tag = digest.hexdigest()[:12]
        except OSError:
            seed_tag = "missing"
    # The resume key records the cut and whether/what stages 1-3 were seeded from, so changing chunk_seconds
    # or toggling --reuse-prepare on --resume starts the chunk over instead of keeping the old stages.
    outputs = pipeline.run(
        sliced,
        chunk_dir,
        resume=resume,
        voice_bank_dir=voice_bank_dir,
        preseed=seeder,
        key_extra=f"slice:{planned['start']}-{planned['end']}|seed:{seed_tag}",
    )
    meta = {
        "index": index,
        "count": count,
        "start": start,
        "end": end,
        "video": str(sliced),
        "outputs": outputs,
        "output_dir": str(chunk_dir),
    }
    (chunk_dir / "chunk_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_chunked_episode(
    video: Path,
    output_dir: Path,
    settings: Settings,
    *,
    chunk_seconds: float = 240.0,
    workers: int | str = "auto",
    resume: bool = True,
    chunk_spec: str | None = None,
    reuse_prepare: bool = True,
    voice_bank_dir: Path | None = None,
) -> dict:
    """Prepare a shared voice bank, dub chunks, then merge unless a single chunk was requested."""
    t0 = time.time()
    video = Path(video).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    from autodub.model_pool import keep_models, release_all, set_keep_models

    keep = bool(getattr(settings, "keep_models_loaded", True))
    previous_keep = keep_models()
    if keep:
        set_keep_models(True)
    prep_dir = output_dir / "_prepare"
    bank = Path(voice_bank_dir) if voice_bank_dir else output_dir / "voice_bank"
    prepared = prepare_shared_voice_bank(video, prep_dir, settings, voice_bank_dir=bank, translate=reuse_prepare)
    duration = float(prepared["duration"])
    spans = _speech_spans_from_prepare(prep_dir)
    target_seconds = float(chunk_seconds or settings.chunk_seconds or 240.0)
    if bool(getattr(settings, "smart_chunking", True)):
        target_seconds = min(300.0, max(180.0, target_seconds)) if target_seconds <= 360.0 else target_seconds
    chunks = plan_chunks(duration, chunk_seconds=target_seconds, speech_spans=spans)
    chunks = snap_cuts_to_keyframes(
        video, chunks, format_start=float(prepared.get("format_start") or 0.0), speech_spans=spans
    )
    (output_dir / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")

    selected = chunks
    if chunk_spec:
        index, count = parse_chunk_spec(chunk_spec)
        if count != len(chunks):
            logger.warning("Chunk spec count %s != planned %s; using planned layout", count, len(chunks))
        selected = [c for c in chunks if c["index"] == index]
        if not selected:
            raise ValueError(f"chunk index {index} is outside 0..{len(chunks) - 1}")

    requested = workers if workers not in {None, ""} else getattr(settings, "chunk_workers", "auto")
    plan = plan_chunk_workers(
        device=resolve_device(settings.device),
        backend="stub" if settings.backend == "stub" else settings.tts,
        requested=requested,
        pending=len(selected),
        include_llm=bool(settings.one_shot_llm or settings.translator == "llm"),
    )
    worker_count = int(plan.clamped)
    settings = settings.model_copy(update={"chunk_workers": str(worker_count)})
    logger.info(
        "Chunk worker plan: workers=%s sequential=%s reason=%s vram_workers=%s ram_workers=%s",
        worker_count,
        plan.sequential,
        plan.reason,
        plan.vram_workers,
        plan.ram_workers,
    )

    results = []
    # GPU chunks stay in-process so Demucs/Whisper/TTS/back-ASR remain loaded.
    # Stage 5 still fans lines across RAM/VRAM-sized TTS workers on cuda:0.
    # Stub/CPU can still run chunk processes in parallel.
    allow_chunk_procs = settings.backend == "stub" or resolve_device(settings.device) == "cpu"
    if worker_count > 1 and len(selected) > 1 and allow_chunk_procs:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            futs = [
                pool.submit(
                    _chunk_worker,
                    str(video),
                    str(output_dir),
                    settings.model_dump(),
                    {**chunk, "next_end": next((item["end"] for item in chunks if item["index"] == chunk["index"] + 1), None)},
                    str(bank),
                    resume,
                    str(prep_dir) if reuse_prepare else None,
                )
                for chunk in selected
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda item: item["index"])
    else:
        for chunk in selected:
            results.append(
                run_chunk(
                    video,
                    output_dir,
                    settings,
                    start=chunk["start"],
                    end=chunk["end"],
                    index=chunk["index"],
                    count=chunk["count"],
                    voice_bank_dir=bank,
                    resume=resume,
                    reuse_prepared=prep_dir if reuse_prepare else None,
                    next_end=next((item["end"] for item in chunks if item["index"] == chunk["index"] + 1), None),
                )
            )

    elapsed = round(time.time() - t0, 2)
    summary = {
        "prepared": prepared,
        "chunks": results,
        "planned": chunks,
        "worker_plan": plan.to_dict(),
        "elapsed_s": elapsed,
        "chunk_seconds": target_seconds,
    }
    logger.info("Chunked episode finished in %.1fs (%s chunks, %s workers)", elapsed, len(chunks), worker_count)
    try:
        if chunk_spec:
            summary["partial"] = True
            (output_dir / "chunk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary
        mux_once = bool(getattr(settings, "mux_once", True))
        merged = merge_chunks(
            output_dir,
            video.stem,
            duration=duration,
            audio_only=True if mux_once else bool(settings.audio_only),
        )
        if mux_once and not settings.audio_only:
            merged = _mux_episode_once(video, output_dir, video.stem, merged)
        summary["merged"] = merged
        summary["elapsed_s"] = round(time.time() - t0, 2)
        summary["stage_times"] = _collect_chunk_stage_times(results)
        logger.info(
            "Episode wall clock %.1fs (target < 1800s for a 60-64 min episode) | %s",
            summary["elapsed_s"],
            summary["stage_times"],
        )
        (output_dir / "chunk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output_dir / f"{video.stem}.timing.json").write_text(
            json.dumps(
                {
                    "elapsed_s": summary["elapsed_s"],
                    "chunk_seconds": target_seconds,
                    "workers": worker_count,
                    "stages": summary["stage_times"],
                    "target_s": 1800,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return summary
    finally:
        if keep:
            release_all()
            if not previous_keep:
                set_keep_models(False)


def _collect_chunk_stage_times(results: list[dict]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for meta in results:
        raw = (meta.get("outputs") or {}).get("stage_times")
        if not raw:
            continue
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (TypeError, ValueError):
            continue
        for name, secs in parsed.items():
            totals[name] = round(totals.get(name, 0.0) + float(secs), 2)
    return totals


def _mux_episode_once(video: Path, output_dir: Path, stem: str, merged: dict[str, str]) -> dict[str, str]:
    from autodub.audio.ffmpeg import mux_video

    wav = Path(merged.get("mixed_wav") or merged.get("dubbed_audio") or "")
    if not wav.is_file():
        return merged
    dubbed = Path(output_dir) / f"{stem}.dubbed{Path(video).suffix or '.mp4'}"
    mux_video(video, wav, dubbed)
    merged = dict(merged)
    merged["video"] = str(dubbed)
    logger.info("Muxed the original picture once with the concatenated dubbed audio -> %s", dubbed.name)
    return merged


def merge_chunks(
    chunk_root: Path,
    stem: str,
    *,
    duration: float | None = None,
    audio_only: bool = False,
) -> dict[str, str]:
    """Concatenate chunk videos, wavs, and SRTs with short audio crossfades."""
    chunk_root = Path(chunk_root)
    metas = []
    for meta_path in sorted(chunk_root.glob("chunk_*/chunk_meta.json")):
        metas.append(json.loads(meta_path.read_text(encoding="utf-8")))
    if not metas:
        raise FileNotFoundError(f"No chunk_meta.json files under {chunk_root}")
    metas.sort(key=lambda m: int(m["index"]))

    offsets = chunk_offsets(metas)
    videos = []
    wavs = []
    srt_parts = []
    chunk_audio_only = True
    for meta in metas:
        out = meta.get("outputs") or {}
        video = Path(out.get("video") or "")
        wav = Path(out.get("mixed_wav") or out.get("dubbed_audio") or "")
        srt = Path(out.get("dubbed_srt") or "")
        if video.is_file():
            videos.append(video)
            chunk_audio_only = False
        offset = offsets[int(meta["index"])]
        if wav.is_file():
            wavs.append((offset, wav))
        elif Path(out.get("dubbed_audio") or "").is_file():
            wavs.append((offset, Path(out["dubbed_audio"])))
        if srt.is_file():
            srt_parts.append((offset, srt))
        if out.get("video"):
            chunk_audio_only = False

    audio_only = bool(audio_only or (chunk_audio_only and wavs and not videos))
    merged_video = chunk_root / f"{stem}.dubbed.mp4"
    merged_wav = chunk_root / f"{stem}.dubbed.wav"
    merged_m4a = chunk_root / f"{stem}.dubbed.m4a"
    merged_srt = chunk_root / f"{stem}.dubbed.srt"
    if videos and not audio_only:
        listing = chunk_root / "merge_concat.txt"
        listing.write_text("".join(f"file '{p.resolve()}'\n" for p in videos), encoding="utf-8")
        try:
            run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(merged_video)])
        except Exception:
            run_ffmpeg(
                [
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(listing),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-c:a",
                    "aac",
                    str(merged_video),
                ]
            )
    elif audio_only:
        logger.info("Audio-only merge: skipping video concat; writing dubbed audio only")
    if wavs:
        _merge_wavs_crossfade(wavs, merged_wav, duration=duration)
    if srt_parts:
        _merge_srts(srt_parts, merged_srt)
    outputs = {
        "video": str(merged_video) if merged_video.exists() and not audio_only else "",
        "mixed_wav": str(merged_wav) if merged_wav.exists() else "",
        "dubbed_srt": str(merged_srt) if merged_srt.exists() else "",
    }
    if audio_only and merged_wav.exists():
        try:
            encode_audio(merged_wav, merged_m4a)
            outputs["dubbed_audio"] = str(merged_m4a)
            outputs["mixed_m4a"] = str(merged_m4a)
        except Exception as exc:  # noqa: BLE001 — WAV remains a valid primary output
            logger.warning("AAC encode skipped during audio-only merge (%s); using dubbed WAV", exc)
            outputs["dubbed_audio"] = str(merged_wav)
        outputs = {
            "dubbed_audio": outputs.get("dubbed_audio") or outputs["mixed_wav"],
            **{k: v for k, v in outputs.items() if k != "dubbed_audio"},
        }
        outputs["video"] = ""
    try:
        report = check_joins(chunk_root, metas, offsets, merged_wav, merged_video if outputs.get("video") else None)
        outputs["joins_report"] = str(report)
    except Exception as exc:  # noqa: BLE001 - the report is advice; never fail a finished merge for it
        logger.warning("Join check skipped (%s)", exc)
    flagged = _collect_speakers_needing_review(metas)
    if flagged:
        review_path = chunk_root / f"{stem}.speakers_review.json"
        review_path.write_text(json.dumps(flagged, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs["speakers_review"] = str(review_path)
        logger.warning(
            "Check these speakers (low-confidence gender/age) across the episode: %s. See %s",
            ", ".join(str(r["speaker"]) for r in flagged),
            review_path.name,
        )
    (chunk_root / "merge.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    return outputs


def _collect_speakers_needing_review(metas: list[dict]) -> list[dict]:
    """Union of every chunk's flagged speakers, each listed once with the chunks it was flagged in."""
    merged: dict[str, dict] = {}
    for meta in metas:
        path = Path((meta.get("outputs") or {}).get("sync_report") or "")
        try:
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, ValueError):
            continue
        for row in report.get("speakers_needing_review") or []:
            key = str(row.get("speaker"))
            entry = merged.setdefault(key, {**row, "chunks": []})
            entry["chunks"].append(int(meta.get("index", 0)))
    return sorted(merged.values(), key=lambda r: str(r["speaker"]))


def parse_chunk_spec(spec: str) -> tuple[int, int]:
    text = (spec or "").strip()
    if "/" not in text:
        raise ValueError("chunk spec must look like i/N, e.g. 2/6")
    left, right = text.split("/", 1)
    index = int(left)
    count = int(right)
    # Accept both 0-based and 1-based; CLI documents 1-based i/N.
    if index >= 1:
        index -= 1
    if index < 0 or count <= 0 or index >= count:
        raise ValueError(f"invalid chunk spec {spec}")
    return index, count


def _chunk_worker(
    video: str, output_dir: str, settings_data: dict, chunk: dict, bank: str, resume: bool, prepared: str | None = None
) -> dict:
    settings = Settings(**{k: v for k, v in settings_data.items() if k in Settings.model_fields})
    return run_chunk(
        Path(video),
        Path(output_dir),
        settings,
        start=float(chunk["start"]),
        end=float(chunk["end"]),
        index=int(chunk["index"]),
        count=int(chunk["count"]),
        voice_bank_dir=Path(bank),
        resume=resume,
        reuse_prepared=Path(prepared) if prepared else None,
        next_end=float(chunk["next_end"]) if chunk.get("next_end") is not None else None,
    )


def _speech_spans_from_prepare(prep_dir: Path) -> list[tuple[float, float]]:
    try:
        segments = load_segments(prep_dir)
    except Exception:
        return []
    spans = [(s.start, s.end) for s in segments if s.is_dubbed]
    # Keep ambient uncovered speech out of cut points too, so a chunk never
    # starts or ends inside a spoken region.
    spans.extend((s.start, s.end) for s in segments if getattr(s, "origin", "") == "uncovered")
    return spans


def _silence_gaps(
    duration: float,
    spans: list[tuple[float, float]],
    *,
    min_silence_s: float,
) -> list[tuple[float, float]]:
    if not spans:
        return [(0.0, duration)]
    ordered = sorted((max(0.0, a), min(duration, b)) for a, b in spans if b > a)
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in ordered:
        if start - cursor >= min_silence_s:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= min_silence_s:
        gaps.append((cursor, duration))
    return gaps


def _cut_in_gap(cut: float, gaps: list[tuple[float, float]], *, margin: float = 0.05) -> bool:
    return any(a + margin <= cut <= b - margin for a, b in gaps)


def _nearest_gap_mid(target: float, gaps: list[tuple[float, float]], *, search: float) -> float:
    best = target
    best_dist = 1e9
    for a, b in gaps:
        mid = (a + b) / 2.0
        if mid < a + 0.05 or mid > b - 0.05:
            continue
        dist = abs(mid - target)
        if dist <= search and dist < best_dist:
            best = mid
            best_dist = dist
    return best


def _meta_media_seconds(meta: dict) -> float | None:
    out = meta.get("outputs") or {}
    # Footage length only: an audio mix can be padded or trimmed, and without video there is nothing
    # the audio has to line up with, so the planned start is the better answer.
    for candidate in (out.get("video"), meta.get("video")):
        if candidate and Path(candidate).is_file():
            try:
                value = float(probe_duration(Path(candidate)))
            except Exception:  # noqa: BLE001
                continue
            if value > 0.0:
                return value
    return None


def chunk_offsets(metas: list[dict]) -> dict[int, float]:
    """Where each chunk's audio goes: right after the footage the concatenated video already holds.

    The merged video is the chunk videos end to end, so its position of chunk i is the summed length of
    the chunks before it. Placing audio at the planned cut time instead drifts by any footage a slice
    repeats (a cut between keyframes). Falls back to the planned starts when any chunk's footage length
    can't be read (including chunks that have no video).
    """
    offsets: dict[int, float] = {}
    cursor = 0.0
    exact = True
    for meta in metas:
        index = int(meta["index"])
        offsets[index] = cursor if exact else float(meta["start"])
        length = _meta_media_seconds(meta)
        if length is None:
            exact = False
            cursor = float(meta["end"])
        else:
            cursor += length
    if not exact:
        return {int(m["index"]): float(m["start"]) for m in metas}
    return offsets


def _speech_level_db(audio: np.ndarray, sr: int) -> float | None:
    mono = to_mono(audio)
    win = max(1, int(0.5 * sr))
    levels = []
    for i in range(0, len(mono) - win + 1, win):
        rms = float(np.sqrt(np.mean(np.square(mono[i : i + win]))))
        if rms > 1e-4:  # about -80 dBFS: ignore digital silence
            levels.append(20.0 * math.log10(rms))
    levels = [v for v in levels if v > -60.0]
    return float(np.median(levels)) if levels else None


def check_joins(
    chunk_root: Path,
    metas: list[dict],
    offsets: dict[int, float],
    merged_wav: Path,
    merged_video: Path | None,
    *,
    window_s: float = 3.0,
    jump_warn_db: float = 4.0,
    drift_warn_s: float = 0.12,
) -> Path:
    """Write ``joins_report.json``: level step and audio/video length gap at every chunk join."""
    report: dict = {"joins": [], "chunks": [], "warnings": []}
    for meta in metas:
        out = meta.get("outputs") or {}
        entry = {"index": int(meta["index"]), "offset_s": round(offsets[int(meta["index"])], 3)}
        try:
            a = probe_duration(Path(out["mixed_wav"] if out.get("mixed_wav") else out["dubbed_audio"]))
            v = probe_duration(Path(out["video"])) if out.get("video") else None
            entry["audio_s"] = round(float(a), 3)
            if v is not None:
                entry["video_s"] = round(float(v), 3)
                entry["audio_minus_video_s"] = round(float(a) - float(v), 3)
                if abs(float(a) - float(v)) > drift_warn_s:
                    report["warnings"].append(f"chunk {entry['index']}: audio and video differ by {float(a) - float(v):+.2f}s")
        except Exception:  # noqa: BLE001
            pass
        report["chunks"].append(entry)
    for meta in metas[1:]:
        index = int(meta["index"])
        t = offsets[index]
        try:
            before, sr = load_wav_slice(merged_wav, max(0.0, t - window_s), t)
            after, _ = load_wav_slice(merged_wav, t, t + window_s)
        except Exception:  # noqa: BLE001
            continue
        lo, hi = _speech_level_db(before, sr), _speech_level_db(after, sr)
        join = {"chunk": index, "at_s": round(t, 3), "level_before_db": lo, "level_after_db": hi}
        if lo is not None and hi is not None:
            join["jump_db"] = round(hi - lo, 2)
            if abs(hi - lo) > jump_warn_db:
                report["warnings"].append(f"join before chunk {index}: level steps {hi - lo:+.1f} dB at {t:.1f}s")
        report["joins"].append(join)
    if merged_video is not None and Path(merged_video).is_file() and Path(merged_wav).is_file():
        try:
            gap = float(probe_duration(merged_wav)) - float(probe_duration(merged_video))
            report["merged_audio_minus_video_s"] = round(gap, 3)
            if abs(gap) > drift_warn_s:
                report["warnings"].append(f"merged audio is {gap:+.2f}s against the merged video")
        except Exception:  # noqa: BLE001
            pass
    try:
        planned = json.loads((Path(chunk_root) / "chunks.json").read_text(encoding="utf-8"))
        loose = [int(c["index"]) for c in planned if c.get("keyframe_cut") is False]
    except (OSError, ValueError, KeyError):
        loose = []
    if loose:
        report["cuts_not_on_keyframe"] = loose
        report["warnings"].append(
            f"cut before chunk(s) {loose} is not on a keyframe (none in a speech gap); that join repeats a little footage"
        )
    for line in report["warnings"]:
        logger.warning("Chunk join check: %s", line)
    path = Path(chunk_root) / "joins_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def _merge_wavs_crossfade(
    parts: list[tuple[float, Path]],
    dst: Path,
    *,
    duration: float | None,
    fade_ms: int = 25,
) -> Path:
    loaded = []
    sr = 44100
    total = 1
    for start, path in parts:
        audio, sr = load_wav(path)
        offset = max(0, int(round(start * sr)))
        loaded.append((offset, audio))
        total = max(total, offset + audio.shape[0])
    if duration:
        total = max(total, int(round(duration * sr)))
    mix = np.zeros((total, 2), dtype=np.float32)
    fade = max(1, int(sr * fade_ms / 1000.0))
    for offset, audio in loaded:
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        end = min(total, offset + audio.shape[0])
        sl = audio[: end - offset].copy()
        n = sl.shape[0]
        ramp = min(fade, n // 4 or 1)
        env = np.ones(n, dtype=np.float32)
        env[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        env[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        mix[offset:end] += sl * env[:, None]
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.99:
        mix *= 0.99 / peak
    save_wav(dst, mix, sr)
    return dst


def _merge_srts(parts: list[tuple[float, Path]], dst: Path) -> Path:
    cues: list[tuple[float, float, str]] = []
    for offset, path in parts:
        cues.extend(_read_srt(path, offset=offset))
    cues.sort(key=lambda c: c[0])
    lines: list[str] = []
    for i, (start, end, text) in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{_ts(start)} --> {_ts(end)}")
        lines.append(text)
        lines.append("")
    dst.write_text("\n".join(lines), encoding="utf-8")
    return dst


def _read_srt(path: Path, *, offset: float) -> list[tuple[float, float, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    blocks = [b for b in raw.split("\n\n") if b.strip()]
    cues = []
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if len(lines) < 2:
            continue
        if "-->" not in lines[0] and len(lines) >= 2 and "-->" in lines[1]:
            lines = lines[1:]
        if "-->" not in lines[0]:
            continue
        start_s, end_s = [p.strip() for p in lines[0].split("-->")]
        text = " ".join(lines[1:]).strip()
        cues.append((_parse_ts(start_s) + offset, _parse_ts(end_s) + offset, text))
    return cues


def _parse_ts(value: str) -> float:
    text = value.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(text)


def _ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"
