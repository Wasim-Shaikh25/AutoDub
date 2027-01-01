"""Discover sidecar and embedded soft subtitle tracks."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from autodub.languages import LANG_ALIASES, normalize_lang
from autodub.proc import PROBE_TIMEOUT_S, run_capture
from autodub.audio.ffmpeg import run_ffmpeg
from autodub.subtitles.language import filter_cues_for_language, verify_cues_language
from autodub.subtitles.models import TEXT_SUBTITLE_CODECS, SubtitleDiscovery
from autodub.subtitles.parse import detect_text_language, parse_subtitle_file

logger = logging.getLogger(__name__)

SIDECAR_EXTS = (".srt", ".ass", ".ssa", ".vtt")


def discover_subtitles(
    video: Path,
    *,
    source_lang: str,
    target_lang: str,
    explicit: Path | str | None = None,
    work_dir: Path | None = None,
    enabled: bool = True,
    llm_adapter=None,
) -> SubtitleDiscovery:
    if not enabled:
        return SubtitleDiscovery()
    video = Path(video)
    if explicit:
        path = Path(explicit)
        if path.exists():
            found = _from_file(path, source_lang, target_lang, source="explicit", llm_adapter=llm_adapter)
            if found.usable:
                return found
            logger.warning(
                "Explicit subtitle file %s failed language verification: %s",
                path,
                (found.language_check or {}).get("reason") or "unusable",
            )
        else:
            logger.warning("Explicit subtitle file not found: %s", path)

    sidecar = find_sidecar(video, source_lang=source_lang, target_lang=target_lang, llm_adapter=llm_adapter)
    if sidecar:
        return _apply_slice_offset(sidecar, video)

    embedded = extract_embedded_subtitles(
        video,
        source_lang=source_lang,
        target_lang=target_lang,
        work_dir=work_dir or video.parent,
        llm_adapter=llm_adapter,
    )
    if embedded:
        return embedded
    return SubtitleDiscovery()


def find_sidecar(video: Path, *, source_lang: str, target_lang: str, llm_adapter=None) -> SubtitleDiscovery | None:
    video = Path(video)
    stem = video.stem
    parent = video.parent
    candidates: list[Path] = []
    stems = [stem]
    for suffix in (".dense",):
        if stem.endswith(suffix):
            stems.append(stem[: -len(suffix)])
    if stem.startswith("chunk_"):
        meta = _read_slice_meta(video)
        source_stem = Path(str(meta.get("source") or "")).stem
        if source_stem:
            stems.append(source_stem)
    seen_stems: list[str] = []
    for item in stems:
        if item and item not in seen_stems:
            seen_stems.append(item)
    search_dirs = [parent]
    meta = _read_slice_meta(video)
    source_path = Path(str(meta.get("source") or ""))
    if source_path.parent.exists():
        search_dirs.append(source_path.parent)
    for folder in search_dirs:
        for stem_name in seen_stems:
            for lang in _lang_tags(target_lang) + _lang_tags(source_lang):
                for ext in SIDECAR_EXTS:
                    candidates.append(folder / f"{stem_name}.{lang}{ext}")
            for ext in SIDECAR_EXTS:
                candidates.append(folder / f"{stem_name}{ext}")
                # Any other "{stem}.{lang}{ext}" file — source_lang may be
                # "auto", so its tag was never enumerated above.
                candidates.extend(sorted(folder.glob(f"{stem_name}.*{ext}")))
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
            llm_adapter=llm_adapter,
        )
        if check.accepted_as == "target":
            ranked.append((0, path, target_lang))
            continue
        if check.accepted_as == "source":
            ranked.append((1, path, tagged or source_lang))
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
    return _from_file(path, source_lang, target_lang, source=source, language_hint=lang, llm_adapter=llm_adapter)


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
    result = run_capture(cmd, timeout=PROBE_TIMEOUT_S)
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
    llm_adapter=None,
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
            llm_adapter=llm_adapter,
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
    llm_adapter=None,
) -> SubtitleDiscovery:
    cues = parse_subtitle_file(path)
    tagged = _normalize_lang(language_hint) or _lang_from_name(path, source_lang, target_lang)
    check = verify_cues_language(
        cues,
        target_lang,
        source_lang=source_lang,
        tagged_language=tagged or language_hint,
        llm_adapter=llm_adapter,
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
    key = normalize_lang(lang)
    if not key:
        return []
    return sorted({alias for alias, canon in LANG_ALIASES.items() if canon == key} | {key})


def _normalize_lang(lang: str) -> str:
    return normalize_lang(lang)


def _lang_matches(value: str, lang: str) -> bool:
    return normalize_lang(value) == normalize_lang(lang)


def _lang_from_name(path: Path, source_lang: str, target_lang: str) -> str:
    name = path.name.lower()
    for lang in (target_lang, source_lang):
        for tag in _lang_tags(lang):
            if f".{tag}." in name or name.endswith(f".{tag}{path.suffix.lower()}"):
                return _normalize_lang(lang)
    # Any other known tag (covers source_lang="auto"): resolve the ".xx."
    # segment through the alias map.
    stem = name[: -len(path.suffix)] if path.suffix else name
    if "." in stem:
        code = normalize_lang(stem.rsplit(".", 1)[-1])
        if code in LANG_ALIASES.values():
            return code
    return ""


def slice_meta_path(video: Path) -> Path:
    video = Path(video)
    return video.with_suffix(video.suffix + ".slice.json")


def _read_slice_meta(video: Path) -> dict:
    path = slice_meta_path(video)
    if not path.exists():
        alt = Path(video).with_suffix(".slice.json")
        path = alt if alt.exists() else path
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def offset_cues_for_slice(cues: list, start: float, end: float) -> list:
    from autodub.subtitles.models import SubtitleCue

    shifted = []
    window = max(0.0, float(end) - float(start))
    for i, cue in enumerate(cues, start=1):
        if cue.end <= start or cue.start >= end:
            continue
        shifted.append(
            SubtitleCue(
                start=max(0.0, float(cue.start) - float(start)),
                end=min(window, max(0.04, float(cue.end) - float(start))),
                text=cue.text,
                raw_text=cue.raw_text,
                index=i,
            )
        )
    return shifted


def _format_srt_ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def write_srt_cues(path: Path, cues: list) -> Path:
    lines: list[str] = []
    for i, cue in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{_format_srt_ts(cue.start)} --> {_format_srt_ts(cue.end)}")
        lines.append(cue.text)
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


def write_sliced_sidecars(
    source_video: Path,
    sliced_video: Path,
    *,
    start: float,
    end: float,
    source_lang: str,
    target_lang: str,
    explicit: Path | str | None = None,
) -> None:
    """Write slice metadata and timestamp-shifted sidecars next to a cut clip."""
    source_video = Path(source_video)
    sliced_video = Path(sliced_video)
    meta = {
        "source": str(source_video.resolve()),
        "start": float(start),
        "end": float(end),
        "sidecars_offset": True,
    }
    slice_meta_path(sliced_video).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sources: list[Path] = []
    if explicit:
        explicit_path = Path(explicit)
        if explicit_path.exists():
            sources.append(explicit_path)
    found = find_sidecar(source_video, source_lang=source_lang, target_lang=target_lang)
    if found and found.path:
        sources.append(Path(found.path))
    for lang in _lang_tags(target_lang) + _lang_tags(source_lang):
        for ext in SIDECAR_EXTS:
            candidate = source_video.parent / f"{source_video.stem}.{lang}{ext}"
            if candidate.exists():
                sources.append(candidate)
    seen: set[Path] = set()
    for src in sources:
        src = src.resolve()
        if src in seen or not src.exists():
            continue
        seen.add(src)
        cues = parse_subtitle_file(src)
        shifted = offset_cues_for_slice(cues, start, end)
        lang = _lang_from_name(src, source_lang, target_lang)
        dest_name = f"{sliced_video.stem}.{lang}{src.suffix.lower() or '.srt'}" if lang else f"{sliced_video.stem}{src.suffix.lower() or '.srt'}"
        write_srt_cues(sliced_video.parent / dest_name, shifted)


def _apply_slice_offset(discovery: SubtitleDiscovery, video: Path) -> SubtitleDiscovery:
    meta = _read_slice_meta(video)
    if not meta or not discovery.usable:
        return discovery
    path = Path(discovery.path) if discovery.path else None
    if path is not None and path.stem.startswith(Path(video).stem):
        return discovery
    start = float(meta.get("start") or 0.0)
    end = float(meta.get("end") or start)
    discovery.cues = offset_cues_for_slice(discovery.cues, start, end)
    return discovery


def _role_for_lang(language: str, source_lang: str, target_lang: str) -> str | None:
    if not language:
        return None
    if _lang_matches(language, target_lang):
        return "target"
    if _lang_matches(language, source_lang):
        return "source"
    return None
