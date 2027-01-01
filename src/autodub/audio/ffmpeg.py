"""FFmpeg helpers for extraction, probing, loudness, and muxing."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

from autodub.proc import PROBE_TIMEOUT_S, TIMEOUT_RETURNCODE, long_timeout_s, run_capture
from autodub.retry import NEVER_RETRY

logger = logging.getLogger(__name__)

AV_SYNC_TOLERANCE_S = 0.030


class FFmpegError(RuntimeError):
    pass


class FFmpegTimeout(FFmpegError):
    """A tool was stopped for running past its time limit; retrying a hang is not useful."""


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegError("ffmpeg is not installed or not on PATH")
    return path


def ffmpeg_thread_args() -> list[str]:
    from autodub.gpu import ffmpeg_threads

    return ["-threads", str(ffmpeg_threads())]


def run_ffmpeg(
    args: list[str],
    *,
    check: bool = True,
    attempts: int = 3,
    backoff_s: float = 0.25,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    require_ffmpeg()
    threaded = list(args)
    if "-threads" not in threaded:
        threaded = [*ffmpeg_thread_args(), *threaded]
    cmd = ["ffmpeg", "-hide_banner", "-y", *threaded]
    logger.debug("ffmpeg %s", " ".join(args))

    def _once() -> subprocess.CompletedProcess[str]:
        result = run_capture(cmd, timeout=long_timeout_s() if timeout is None else timeout)
        if result.returncode == TIMEOUT_RETURNCODE:
            raise FFmpegTimeout(result.stderr.strip())
        if check and result.returncode != 0:
            raise FFmpegError(result.stderr.strip() or f"ffmpeg failed: {' '.join(cmd)}")
        return result

    from autodub.retry import retry_call

    try:
        return retry_call(
            _once,
            attempts=attempts,
            backoff_s=backoff_s,
            retry_on=(FFmpegError, OSError),
            no_retry=(*NEVER_RETRY, FFmpegTimeout),
            label="ffmpeg",
        )
    except (FFmpegError, OSError) as exc:
        exc.retries_exhausted = True  # callers wrapping this in their own retry must not repeat it
        raise


def _ffprobe_json(path: Path | str, entries: str) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        entries,
        "-of",
        "json",
        str(path),
    ]

    def _once() -> dict:
        result = run_capture(cmd, timeout=PROBE_TIMEOUT_S)
        if result.returncode == TIMEOUT_RETURNCODE:
            raise FFmpegTimeout(result.stderr.strip())
        if result.returncode != 0:
            raise FFmpegError(result.stderr.strip() or f"ffprobe failed for {path}")
        return json.loads(result.stdout or "{}")

    from autodub.retry import retry_call

    try:
        return retry_call(
            _once,
            attempts=3,
            backoff_s=0.2,
            retry_on=(FFmpegError, OSError, json.JSONDecodeError),
            no_retry=(*NEVER_RETRY, FFmpegTimeout),
            label="ffprobe",
        )
    except (FFmpegError, OSError, json.JSONDecodeError) as exc:
        exc.retries_exhausted = True
        raise


def _stream_start_time(stream: dict | None) -> float:
    if not stream:
        return 0.0
    raw = stream.get("start_time")
    if raw in (None, "N/A", ""):
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def probe_av_timing(path: Path | str) -> dict[str, float]:
    """Return video/audio stream start times and the picture-vs-sound offset."""
    data = _ffprobe_json(path, "stream=index,codec_type,start_time:format=start_time,duration")
    video_start = 0.0
    audio_start = 0.0
    saw_video = False
    saw_audio = False
    for stream in data.get("streams") or []:
        kind = str(stream.get("codec_type") or "")
        if kind == "video" and not saw_video:
            video_start = _stream_start_time(stream)
            saw_video = True
        elif kind == "audio" and not saw_audio:
            audio_start = _stream_start_time(stream)
            saw_audio = True
    format_start = 0.0
    try:
        format_start = float((data.get("format") or {}).get("start_time") or 0.0)
    except (TypeError, ValueError):
        format_start = 0.0
    offset = float(video_start) - float(audio_start)
    return {
        "video_start": float(video_start),
        "audio_start": float(audio_start),
        "format_start": float(format_start),
        "offset_s": float(offset),
        "has_video": 1.0 if saw_video else 0.0,
        "has_audio": 1.0 if saw_audio else 0.0,
    }


def align_wav_to_video_timeline(
    wav_path: Path,
    video_path: Path,
    *,
    sample_rate: int = 44100,
    tolerance_s: float = AV_SYNC_TOLERANCE_S,
) -> dict[str, float]:
    """Trim or pad extracted audio so WAV t=0 matches the first video frame."""
    from autodub.audio.io import load_wav, save_wav, to_stereo

    timing = probe_av_timing(video_path)
    offset = float(timing["offset_s"])
    logger.info(
        "A/V start times for %s: video=%.3fs audio=%.3fs offset=%.3fs",
        Path(video_path).name,
        timing["video_start"],
        timing["audio_start"],
        offset,
    )
    info = {**timing, "aligned": 0.0, "action": "none", "trimmed_s": 0.0, "padded_s": 0.0}
    if abs(offset) <= float(tolerance_s):
        return info
    audio, sr = load_wav(wav_path)
    stereo = to_stereo(audio)
    if offset > 0:
        trim_n = min(stereo.shape[0] - 1, max(0, int(round(offset * sr))))
        if trim_n > 0:
            stereo = stereo[trim_n:]
            info["action"] = "trim"
            info["trimmed_s"] = trim_n / float(sr)
    else:
        pad_n = max(0, int(round(abs(offset) * sr)))
        if pad_n > 0:
            pad = np.zeros((pad_n, stereo.shape[1]), dtype=stereo.dtype)
            stereo = np.concatenate([pad, stereo], axis=0)
            info["action"] = "pad"
            info["padded_s"] = pad_n / float(sr)
    save_wav(wav_path, stereo, sr if sr else sample_rate)
    info["aligned"] = 1.0
    logger.info(
        "Aligned extracted audio to video frames (%s %.3fs) so dubbed speech at t matches picture at t",
        info["action"],
        info["trimmed_s"] or info["padded_s"],
    )
    return info


def delay_wav_for_video_start(
    wav_path: Path,
    video_path: Path,
    dest: Path,
    *,
    tolerance_s: float = AV_SYNC_TOLERANCE_S,
) -> Path:
    """Pad dubbed audio so stream-copied video with a non-zero start_time stays locked."""
    from autodub.audio.io import load_wav, save_wav, to_stereo

    timing = probe_av_timing(video_path)
    video_start = float(timing["video_start"])
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if abs(video_start) <= float(tolerance_s):
        if Path(wav_path).resolve() != dest.resolve():
            dest.write_bytes(Path(wav_path).read_bytes())
        return dest
    audio, sr = load_wav(wav_path)
    stereo = to_stereo(audio)
    if video_start > 0:
        pad_n = max(0, int(round(video_start * sr)))
        pad = np.zeros((pad_n, stereo.shape[1]), dtype=stereo.dtype)
        stereo = np.concatenate([pad, stereo], axis=0)
        logger.info(
            "Mux delay: padded dubbed audio by %.3fs to match video start_time",
            video_start,
        )
    else:
        trim_n = min(stereo.shape[0] - 1, max(0, int(round(abs(video_start) * sr))))
        stereo = stereo[trim_n:]
        logger.info(
            "Mux delay: trimmed dubbed audio by %.3fs to match negative video start_time",
            abs(video_start),
        )
    save_wav(dest, stereo, sr)
    return dest


def normalize_container_pts(src: Path, dst: Path) -> Path:
    """Stream-copy a clip while forcing timestamps toward zero."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pts" + (dst.suffix or ".mp4"))
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-muxpreload",
            "0",
            "-muxdelay",
            "0",
            str(tmp),
        ]
    )
    tmp.replace(dst)
    return dst


def probe_fps(path: Path | str) -> float:
    """Average video frame rate, or 0.0 when there is no video stream."""
    try:
        data = _ffprobe_json(path, "stream=codec_type,avg_frame_rate,r_frame_rate")
    except Exception:  # noqa: BLE001
        return 0.0
    for stream in data.get("streams") or []:
        if stream.get("codec_type") != "video":
            continue
        for key in ("avg_frame_rate", "r_frame_rate"):
            raw = str(stream.get(key) or "0/0")
            try:
                num, _, den = raw.partition("/")
                value = float(num) / float(den or 1)
            except (ValueError, ZeroDivisionError):
                continue
            if 1.0 <= value <= 240.0:
                return value
    return 0.0


def probe_duration(path: Path | str) -> float:
    path = str(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        path,
    ]

    def _once() -> float:
        result = run_capture(cmd, timeout=PROBE_TIMEOUT_S)
        if result.returncode == TIMEOUT_RETURNCODE:
            raise FFmpegTimeout(result.stderr.strip())
        if result.returncode != 0:
            raise FFmpegError(result.stderr.strip() or f"ffprobe failed for {path}")
        data = json.loads(result.stdout or "{}")
        return float((data.get("format") or {}).get("duration") or 0.0)

    from autodub.retry import retry_call

    try:
        return retry_call(
            _once,
            attempts=3,
            backoff_s=0.2,
            retry_on=(FFmpegError, OSError, json.JSONDecodeError),
            no_retry=(*NEVER_RETRY, FFmpegTimeout),
            label="ffprobe",
        )
    except (FFmpegError, OSError, json.JSONDecodeError) as exc:
        exc.retries_exhausted = True
        raise


def cuda_hwaccel_args() -> list[str]:
    """NVDEC decode flags when the local FFmpeg build can use CUDA."""
    from autodub.audio.hwcodec import nvdec_available

    if nvdec_available():
        return ["-hwaccel", "cuda"]
    return []


def extract_audio(video: Path, wav_out: Path, sample_rate: int = 44100) -> Path:
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    tail = [
        "-i",
        str(video),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-avoid_negative_ts",
        "make_zero",
        str(wav_out),
    ]
    hwaccel = cuda_hwaccel_args()
    try:
        run_ffmpeg([*hwaccel, *tail] if hwaccel else tail)
    except FFmpegError:
        if not hwaccel:
            raise
        logger.warning("NVDEC extract failed; retrying audio extract on CPU")
        run_ffmpeg(tail)
    try:
        align_wav_to_video_timeline(wav_out, video, sample_rate=sample_rate)
    except Exception as exc:  # noqa: BLE001 — extraction still succeeded
        logger.warning("Could not align extracted audio to video start times (%s)", exc)
    return wav_out


def resample_wav(src: Path, dst: Path, sample_rate: int = 44100, channels: int = 1) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-acodec",
            "pcm_s16le",
            str(dst),
        ]
    )
    return dst


def convert_to_wav(src: Path, dst: Path, sample_rate: int = 44100, channels: int = 1) -> Path:
    return resample_wav(src, dst, sample_rate=sample_rate, channels=channels)


def apply_loudnorm(src: Path, dst: Path, lufs: float = -23.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-af",
            f"loudnorm=I={lufs}:TP=-1.0:LRA=11",
            "-ar",
            "44100",
            str(dst),
        ]
    )
    return dst


MAX_BLIND_GAIN_DB = 3.0


def apply_loudnorm_two_pass(src: Path, dst: Path, lufs: float = -23.0) -> Path:
    """Measure once (ebur128), then apply one linear gain so the mix balance is untouched.

    ``loudnorm`` in single-pass mode is dynamic: it rides gain over time and can pump
    music against dialogue. Its own first-pass numbers also drift from ebur128 on short
    or stepped material, so the gain here comes from ebur128. The gain is capped so the
    true peak stays under -1 dBTP; falls back to single-pass loudnorm when measurement fails.
    """
    from autodub.audio.loudness import measure_loudness_and_peak

    dst.parent.mkdir(parents=True, exist_ok=True)
    measured, peak_db = measure_loudness_and_peak(src)
    if measured is None:
        return apply_loudnorm(src, dst, lufs=lufs)
    gain = float(lufs) - float(measured)
    if gain > 0.0:
        if peak_db is not None:
            gain = min(gain, -1.0 - peak_db)
        else:
            # No parsable true peak: do not lift blindly, a clipped final mix is worse than a quiet one.
            gain = min(gain, MAX_BLIND_GAIN_DB)
            logger.warning("true peak unavailable; limiting loudness gain to %.1f dB", gain)
    run_ffmpeg(["-i", str(src), "-af", f"volume={gain:.3f}dB", "-ar", "44100", str(dst)])
    return dst


def _parse_loudnorm_json(stderr: str) -> dict | None:
    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(stderr[start : end + 1])
        out = {k: float(data[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh")}
        out["target_offset"] = float(data.get("target_offset", 0.0))
    except (ValueError, KeyError, TypeError):
        return None
    if not all(np.isfinite(v) for v in out.values()) or out["input_i"] < -70.0:
        return None
    return out


def encode_audio(src: Path, dst: Path, *, bitrate: str = "256k") -> Path:
    """Encode a mixed WAV stem to high-quality AAC in an `.m4a` container."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-vn",
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            str(dst),
        ]
    )
    return dst


def mux_video(video: Path, audio: Path, output: Path, subtitle: Path | None = None) -> Path:
    """Mux dubbed audio with the original video stream (copy, no re-encode)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    # WebM accepts only VP8/VP9/AV1 + Opus/Vorbis -- an AAC or copied H.264 stream makes
    # ffmpeg fail at header write.
    audio_codec = "libopus" if suffix == ".webm" else "aac"
    mux_audio = Path(audio)
    delayed = None
    try:
        timing = probe_av_timing(video)
        logger.info(
            "Mux A/V start times for %s: video=%.3fs audio=%.3fs offset=%.3fs",
            Path(video).name,
            timing["video_start"],
            timing["audio_start"],
            timing["offset_s"],
        )
        if abs(float(timing["video_start"])) > AV_SYNC_TOLERANCE_S:
            delayed = output.with_suffix(".muxdelay.wav")
            mux_audio = delay_wav_for_video_start(Path(audio), video, delayed)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not probe mux A/V start times (%s); muxing audio as-is", exc)
        mux_audio = Path(audio)
    args = [
        "-i",
        str(video),
        "-i",
        str(mux_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        audio_codec,
        "-b:a",
        "192k",
        "-avoid_negative_ts",
        "make_zero",
        "-muxpreload",
        "0",
        "-muxdelay",
        "0",
    ]
    try:
        video_dur = probe_duration(video)
        if video_dur > 0:
            args.extend(["-t", f"{video_dur:.3f}"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not probe video duration for mux (%s)", exc)
    if subtitle and Path(subtitle).exists():
        args.extend(["-i", str(subtitle), "-map", "2:0", "-c:s", subtitle_codec_for_container(output)])
    args.append(str(output))
    try:
        if suffix == ".webm":
            # No valid stream-copy target exists for typical H.264 input -- go straight
            # to the re-encode path with WebM-legal codecs.
            logger.info("WebM output requires VP9 + Opus; re-encoding video")
            _mux_video_reencode(video, mux_audio, output, subtitle=subtitle, audio_codec=audio_codec, video_codec="libvpx-vp9")
        else:
            try:
                run_ffmpeg(args)
            except FFmpegError:
                logger.warning("Stream-copy mux failed; re-encoding video")
                _mux_video_reencode(video, mux_audio, output, subtitle=subtitle, audio_codec=audio_codec)
    finally:
        if delayed is not None:
            delayed.unlink(missing_ok=True)
    return output


def _mux_video_reencode(
    video: Path,
    audio: Path,
    output: Path,
    *,
    subtitle: Path | None,
    audio_codec: str,
    video_codec: str | None = None,
) -> None:
    from autodub.audio.hwcodec import video_encoder

    encoder = video_codec or video_encoder()
    args = [
        "-i",
        str(video),
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        audio_codec,
        "-b:a",
        "192k",
        "-avoid_negative_ts",
        "make_zero",
    ]
    try:
        video_dur = probe_duration(video)
        if video_dur > 0:
            args.extend(["-t", f"{video_dur:.3f}"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not probe video duration for re-encode mux (%s)", exc)
    if encoder == "h264_nvenc":
        args.extend(["-preset", "p4", "-cq", "19"])
    else:
        args.extend(["-preset", "veryfast", "-crf", "18"])
    if subtitle and Path(subtitle).exists():
        args.extend(["-i", str(subtitle), "-map", "2:0", "-c:s", subtitle_codec_for_container(output)])
    args.append(str(output))
    try:
        run_ffmpeg(args)
    except FFmpegError:
        if encoder == "libx264":
            raise
        logger.warning("NVENC mux failed; retrying with libx264")
        args = [a if a != encoder else "libx264" for a in args]
        if "-preset" in args:
            preset_at = args.index("-preset")
            args[preset_at + 1] = "veryfast"
        if "-cq" in args:
            cq_at = args.index("-cq")
            args[cq_at] = "-crf"
        run_ffmpeg(args)


def subtitle_codec_for_container(path: Path | str) -> str:
    """MP4 needs mov_text; Matroska/WebM reject that codec and want SubRip."""
    suffix = Path(path).suffix.lower()
    if suffix in {".mkv", ".webm", ".mka"}:
        return "srt"
    return "mov_text"


def mux_soft_subtitles(video: Path, subtitle: Path, output: Path) -> Path:
    """Attach a soft subtitle track while stream-copying video and audio."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".subs" + (output.suffix or ".mp4"))
    codec = subtitle_codec_for_container(output if Path(output).suffix else video)
    run_ffmpeg(
        [
            "-i",
            str(video),
            "-i",
            str(subtitle),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-map",
            "1:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-c:s",
            codec,
            str(tmp),
        ]
    )
    tmp.replace(output)
    return output


def atempo_filter(speed: float) -> str:
    """Chain atempo filters so each stage stays inside FFmpeg's 0.5–2.0 range."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    filters: list[str] = []
    remaining = speed
    while remaining > 2.0 + 1e-9:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5 - 1e-9:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)
