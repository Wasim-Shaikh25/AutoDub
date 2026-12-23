"""Discover sidecar and embedded soft subtitle tracks."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from autodub.audio.ffmpeg import run_ffmpeg
from autodub.subtitles.language import filter_cues_for_language, verify_cues_language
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
            found = _from_file(path, source_lang, target_lang, source="explicit")
            if found.usable:
                return found
            logger.warning(
                "Explicit subtitle file %s failed language verification: %s",
                path,
                (found.language_check or {}).get("reason") or "unusable",
            )
        else:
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
        cues = parse_subtitle_file(path)
        tagged = _lang_from_name(path, source_lang, target_lang)
        check = verify_cues_language(
            cues,
            target_lang,
            source_lang=source_lang,
            tagged_language=tagged,
        )
        if check.accepted_as == "target":
            ranked.append((0, path, target_lang))
            continue
        if check.accepted_as == "source":
            ranked.append((1, path, source_lang))
            continue
        detected = detect_text_language(" ".join(c.text for c in cues[:8]))
        role = _role_for_lang(detected, source_lang, target_lang)
        if role == "source":
            ranked.append((1, path, source_lang))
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
    if not streams:
        return None
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rejected: list[dict] = []
    source_fallback: SubtitleDiscovery | None = None
    for chosen, tagged_role in rank_embedded_streams(streams, source_lang=source_lang, target_lang=target_lang):
        out = work_dir / f"embedded_{chosen['index']}.srt"
        try:
            run_ffmpeg(["-i", str(video), "-map", f"0:{chosen['index']}", "-c:s", "srt", str(out)])
        except Exception as exc:
            logger.warning("Failed to extract embedded subtitles: %s", exc)
            continue
        discovery = _from_file(
            out,
            source_lang,
            target_lang,
            source="embedded",
            language_hint=chosen.get("language") or "",
            stream_index=int(chosen["index"]),
            role_hint=None,
        )
        check = discovery.language_check or {}
        if discovery.usable and discovery.is_target:
            if rejected:
                discovery.language_check = {**check, "rejected_tracks": rejected}
            logger.info(
                "Accepted embedded target subtitles stream %s after cue-text check: %s",
                chosen["index"],
                check.get("reason"),
            )
            return discovery
        rejected.append(
            {
                "stream_index": chosen["index"],
                "tagged_language": chosen.get("language") or "",
                "tagged_role": tagged_role,
                "detected_language": check.get("detected_language"),
                "reason": check.get("reason") or "rejected",
            }
        )
        logger.warning(
            "Rejected embedded stream %s tagged %s: %s",
            chosen["index"],
            chosen.get("language") or "untagged",
            check.get("reason"),
        )
        if discovery.usable and discovery.is_source and source_fallback is None:
            source_fallback = discovery
    if source_fallback is not None:
        source_fallback.language_check = {
            **(source_fallback.language_check or {}),
            "rejected_tracks": rejected,
        }
        return source_fallback
    return None


def rank_embedded_streams(
    streams: list[dict],
    *,
    source_lang: str,
    target_lang: str,
) -> list[tuple[dict, str]]:
    """Prefer tracks tagged as target, then untagged, then source. Tags are hints only."""
    target = [s for s in streams if _lang_matches(s.get("language") or "", target_lang)]
    source = [s for s in streams if _lang_matches(s.get("language") or "", source_lang)]
    unknown = [s for s in streams if s not in target and s not in source]
    ranked: list[tuple[dict, str]] = []
    ranked.extend((s, "target") for s in target)
    ranked.extend((s, "unknown") for s in unknown)
    ranked.extend((s, "source") for s in source)
    return ranked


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
    tagged = _normalize_lang(language_hint) or _lang_from_name(path, source_lang, target_lang)
    check = verify_cues_language(
        cues,
        target_lang,
        source_lang=source_lang,
        tagged_language=tagged or language_hint,
    )
    role = check.accepted_as
    language = _normalize_lang(target_lang) if role == "target" else (
        _normalize_lang(source_lang) if role == "source" else (check.detected_language or tagged)
    )
    if role not in {"target", "source"}:
        logger.warning("Subtitle file %s rejected by cue-text language check: %s", path, check.reason)
        empty = SubtitleDiscovery(language_check=check.to_dict())
        return empty
    kept, dropped = filter_cues_for_language(cues, target_lang if role == "target" else source_lang)
    check.dropped_cues = dropped
    if dropped:
        logger.info("Dropped %s non-%s cues from %s", dropped, language, path)
    if not kept:
        check.reason = (check.reason + "; no cues remained after language filter").strip("; ")
        return SubtitleDiscovery(language_check=check.to_dict())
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
        cues=kept,
        language_check=check.to_dict(),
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
