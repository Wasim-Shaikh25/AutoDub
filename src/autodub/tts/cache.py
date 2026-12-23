"""Per-line Stage 5 disk cache so a crash can resume at the unfinished segment."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from autodub.audio.io import duration_seconds, load_wav

logger = logging.getLogger(__name__)

CACHE_VERSION = 3


def file_digest(path: str | Path | None) -> str:
    """Content digest so regenerated refs never reuse stale cached audio."""
    if not path:
        return ""
    target = Path(path)
    if not target.exists() or not target.is_file():
        return str(path)
    hasher = hashlib.sha256()
    stat = target.stat()
    mtime_ns = int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)))
    hasher.update(f"{stat.st_size}:{mtime_ns}".encode("utf-8"))
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def segment_fingerprint(
    *,
    text: str,
    speaker: str,
    emotion: str,
    emotion_intensity: float,
    tts: str,
    target_lang: str,
    sample_rate: int,
    exaggeration: float,
    cfg_weight: float,
    speaker_ref: str = "",
    emotion_ref: str = "",
    sync_mode: str = "natural",
    max_rewrite_attempts: int = 1,
    speaker_ref_digest: str | None = None,
    emotion_ref_digest: str | None = None,
) -> str:
    payload = {
        "v": CACHE_VERSION,
        "text": (text or "").strip(),
        "speaker": speaker or "",
        "emotion": emotion or "neutral",
        "emotion_intensity": round(float(emotion_intensity or 0.0), 4),
        "tts": tts,
        "target_lang": target_lang,
        "sample_rate": int(sample_rate),
        "exaggeration": round(float(exaggeration), 4),
        "cfg_weight": round(float(cfg_weight), 4),
        "speaker_ref": speaker_ref_digest if speaker_ref_digest is not None else (file_digest(speaker_ref) if speaker_ref else ""),
        "emotion_ref": emotion_ref_digest if emotion_ref_digest is not None else (file_digest(emotion_ref) if emotion_ref else ""),
        "sync_mode": sync_mode,
        "max_rewrite_attempts": int(max_rewrite_attempts),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def cache_wav_path(stage_dir: Path, segment_id: str) -> Path:
    return Path(stage_dir) / f"{segment_id}.wav"


def cache_meta_path(stage_dir: Path, segment_id: str) -> Path:
    return Path(stage_dir) / f"{segment_id}.json"


def wav_duration(path: Path) -> float:
    audio, sr = load_wav(path)
    return float(duration_seconds(audio, sr))


def load_cached_segment(
    stage_dir: Path,
    segment_id: str,
    fingerprint: str,
    *,
    require_finalized: bool = True,
) -> dict[str, Any] | None:
    wav = cache_wav_path(stage_dir, segment_id)
    meta_path = cache_meta_path(stage_dir, segment_id)
    if not wav.exists() or wav.stat().st_size <= 0 or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if str(meta.get("fingerprint") or "") != fingerprint:
        return None
    if require_finalized and meta.get("finalized") is False:
        return None
    try:
        duration = float(meta.get("duration") or 0.0) or wav_duration(wav)
    except Exception:
        return None
    if duration < 0.04:
        return None
    meta["duration"] = duration
    meta["path"] = str(wav)
    return meta


def save_cached_segment(
    stage_dir: Path,
    segment_id: str,
    *,
    wav_src: Path,
    fingerprint: str,
    text: str,
    speaker: str,
    duration: float,
    rewrite_count: int,
    attempts: list[dict] | None = None,
    raw_duration: float | None = None,
    emotion: str = "neutral",
    emotion_intensity: float = 0.4,
    finalized: bool = True,
) -> Path:
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_wav_path(stage_dir, segment_id)
    src = Path(wav_src)
    if src.resolve() != dest.resolve():
        tmp = dest.with_suffix(".wav.tmp")
        tmp.write_bytes(src.read_bytes())
        tmp.replace(dest)
    meta = {
        "version": CACHE_VERSION,
        "segment_id": segment_id,
        "fingerprint": fingerprint,
        "text": text,
        "speaker": speaker,
        "duration": float(duration),
        "raw_duration": float(raw_duration if raw_duration is not None else duration),
        "rewrite_count": int(rewrite_count),
        "attempts": attempts or [],
        "emotion": emotion,
        "emotion_intensity": float(emotion_intensity),
        "wav": dest.name,
        "finalized": bool(finalized),
    }
    meta_path = cache_meta_path(stage_dir, segment_id)
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)
    logger.debug("Cached Stage 5 segment %s (%.2fs)", segment_id, duration)
    return dest
