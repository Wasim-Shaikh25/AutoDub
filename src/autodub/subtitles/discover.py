"""Discover sidecar and embedded soft subtitle tracks."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from autodub.audio.ffmpeg import run_ffmpeg
from autodub.subtitles.models import TEXT_SUBTITLE_CODECS, SubtitleDiscovery
from autodub.subtitles.parse import detect_text_language, parse_subtitle_file

logger = logging.getLogger(__name__)

SIDECAR_EXTS = (".srt", ".ass", ".ssa", ".vtt")

LANG_ALIASES = {
    "en": {"en", "eng", "english"},
    "ko": {"ko", "kor", "korean"},
    "ja": {"ja", "jpn", "japanese"},
    "zh": {"zh", "chi", "zho", "chinese"},
    "es": {"es", "spa", "spanish"},
    "fr": {"fr", "fra", "fre", "french"},
    "de": {"de", "deu", "ger", "german"},
}


def discover_subtitles(
    video: Path,
    *,
    source_lang: str,
    target_lang: str,
    explicit: Path | str | None = None,
    work_dir: Path | None = None,
    enabled: bool = True,
) -> SubtitleDiscovery:
    if not enabled:
        return SubtitleDiscovery()
    video = Path(video)
    if explicit:
        path = Path(explicit)
        if path.exists():
            return _from_file(path, source_lang, target_lang, source="explicit")
        logger.warning("Explicit subtitle file not found: %s", path)

    sidecar = find_sidecar(video, source_lang=source_lang, target_lang=target_lang)
    if sidecar:
        return sidecar

    embedded = extract_embedded_subtitles(
        video,
        source_lang=source_lang,
        target_lang=target_lang,
        work_dir=work_dir or video.parent,
    )
    if embedded:
        return embedded
    return SubtitleDiscovery()


def find_sidecar(video: Path, *, source_lang: str, target_lang: str) -> SubtitleDiscovery | None:
    video = Path(video)
    stem = video.stem
    parent = video.parent
    candidates: list[Path] = []
    for lang in _lang_tags(target_lang) + _lang_tags(source_lang):
        for ext in SIDECAR_EXTS:
            candidates.append(parent / f"{stem}.{lang}{ext}")
    for ext in SIDECAR_EXTS:
        candidates.append(parent / f"{stem}{ext}")
    seen: set[Path] = set()
    ranked: list[tuple[int, Path, str]] = []
    for path in candidates:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        lang = _lang_from_name(path, source_lang, target_lang)
        if not lang:
            cues = parse_subtitle_file(path)
            sample = " ".join(c.text for c in cues[:8])
            lang = detect_text_language(sample)
        role = _role_for_lang(lang, source_lang, target_lang)
        if role is None:
            continue
        priority = 0 if role == "target" else 1
        ranked.append((priority, path, lang or ""))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (item[0], item[1].name))
    _priority, path, lang = ranked[0]
    source = "sidecar"
    return _from_file(path, source_lang, target_lang, source=source, language_hint=lang)


def probe_subtitle_streams(video: Path) -> list[dict]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=index,codec_type,codec_name:stream_tags=language,title",
        "-of",
        "json",
        str(video),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning("ffprobe subtitle scan failed: %s", result.stderr.strip())
        return []
    data = json.loads(result.stdout or "{}")
    streams = []
    for stream in data.get("streams") or []:
        if stream.get("codec_type") != "subtitle":
            continue
        codec = str(stream.get("codec_name") or "").lower()
        if codec not in TEXT_SUBTITLE_CODECS:
            continue
        tags = stream.get("tags") or {}
        streams.append(
            {
                "index": int(stream.get("index") or 0),
                "codec_name": codec,
                "language": str(tags.get("language") or "").lower(),
                "title": str(tags.get("title") or ""),
            }
        )
    return streams


def select_embedded_stream(
    streams: list[dict],
    *,
    source_lang: str,
    target_lang: str,
) -> tuple[dict | None, str]:
    target = [s for s in streams if _lang_matches(s.get("language") or "", target_lang)]
    if target:
        return target[0], "target"
    source = [s for s in streams if _lang_matches(s.get("language") or "", source_lang)]
    if source:
        return source[0], "source"
    if streams:
        # Untagged text track: keep it and infer later from cue text.
        return streams[0], "unknown"
    return None, ""


def extract_embedded_subtitles(
    video: Path,
    *,
    source_lang: str,
    target_lang: str,
    work_dir: Path,
    streams: list[dict] | None = None,
) -> SubtitleDiscovery | None:
    streams = streams if streams is not None else probe_subtitle_streams(video)
    chosen, role = select_embedded_stream(streams, source_lang=source_lang, target_lang=target_lang)
    if not chosen:
        return None
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / f"embedded_{chosen['index']}.srt"
    try:
        run_ffmpeg(["-i", str(video), "-map", f"0:{chosen['index']}", "-c:s", "srt", str(out)])
    except Exception as exc:
        logger.warning("Failed to extract embedded subtitles: %s", exc)
        return None
    discovery = _from_file(
        out,
        source_lang,
        target_lang,
        source="embedded",
        language_hint=chosen.get("language") or "",
        stream_index=int(chosen["index"]),
        role_hint=role if role in {"source", "target"} else None,
    )
    return discovery if discovery.usable else None


def _from_file(
    path: Path,
    source_lang: str,
    target_lang: str,
    *,
    source: str,
    language_hint: str = "",
    stream_index: int | None = None,
    role_hint: str | None = None,
) -> SubtitleDiscovery:
    cues = parse_subtitle_file(path)
    sample = " ".join(c.text for c in cues[:12])
    language = _normalize_lang(language_hint) or _lang_from_name(path, source_lang, target_lang) or detect_text_language(sample)
    role = role_hint or _role_for_lang(language, source_lang, target_lang)
    if role is None and source == "explicit":
        role = "target" if detect_text_language(sample) in {"", _normalize_lang(target_lang)} else "source"
        language = language or detect_text_language(sample) or _normalize_lang(target_lang)
    if role is None and source == "embedded":
        role = "source"
        language = language or _normalize_lang(source_lang)
    if role is None:
        return SubtitleDiscovery()
    if source == "embedded":
        mode = "embedded_target" if role == "target" else "embedded_source"
    else:
        mode = "external_target" if role == "target" else "external_source"
    return SubtitleDiscovery(
        mode=mode,
        path=path,
        language=language,
        source=source,
        stream_index=stream_index,
        cues=cues,
    )


def _lang_tags(lang: str) -> list[str]:
    key = (lang or "").lower()
    aliases = LANG_ALIASES.get(key, {key})
    return sorted(aliases)


def _normalize_lang(lang: str) -> str:
    value = (lang or "").lower()
    for key, aliases in LANG_ALIASES.items():
        if value in aliases:
            return key
    return value


def _lang_matches(value: str, lang: str) -> bool:
    return _normalize_lang(value) == _normalize_lang(lang)


def _lang_from_name(path: Path, source_lang: str, target_lang: str) -> str:
    name = path.name.lower()
    for lang in (target_lang, source_lang):
        for tag in _lang_tags(lang):
            if f".{tag}." in name or name.endswith(f".{tag}{path.suffix.lower()}"):
                return _normalize_lang(lang)
    return ""


def _role_for_lang(language: str, source_lang: str, target_lang: str) -> str | None:
    if not language:
        return None
    if _lang_matches(language, target_lang):
        return "target"
    if _lang_matches(language, source_lang):
        return "source"
    return None
