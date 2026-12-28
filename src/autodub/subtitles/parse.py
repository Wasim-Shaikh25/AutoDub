"""Parse SRT / ASS / VTT and strip styling plus non-speech SDH cues."""

from __future__ import annotations

import re
from pathlib import Path

from autodub.subtitles.models import SubtitleCue

_ASS_TAG = re.compile(r"\{[^}]*\}")
_HTML_TAG = re.compile(r"</?[^>]+>")
_BRACKET = re.compile(r"\[[^\]]*\]")
_MUSIC = re.compile(r"[♪♫♬]+")
_SDH_PAREN = re.compile(
    r"\((?:[^)]*(?:sighs?|music|laugh(?:s|ter|ing)?|applause|inaudible|"
    r"whisper(?:s|ing|ed)?|cry(?:ing|s)?|coughs?|gasps?|screams?|"
    r"phone|door|footsteps|thunder|silence|chuckles?|sniffs?|groans?|"
    r"clears throat|speaking foreign language)[^)]*)\)",
    re.I,
)
_SPEAKER_PREFIX = re.compile(r"^[A-Z][A-Z0-9 .'-]{1,24}:\s+")
_MULTI_SPACE = re.compile(r"\s+")


def clean_cue_text(text: str) -> str:
    """Remove ASS/HTML styling and SDH / speaker / non-speech cues."""
    cleaned = (text or "").replace("\\N", " ").replace("\\n", " ").replace("\n", " ")
    cleaned = _ASS_TAG.sub("", cleaned)
    cleaned = _HTML_TAG.sub("", cleaned)
    cleaned = _BRACKET.sub(" ", cleaned)
    cleaned = _SDH_PAREN.sub(" ", cleaned)
    cleaned = _MUSIC.sub(" ", cleaned)
    cleaned = cleaned.replace("&nbsp;", " ").replace("&amp;", "&")
    cleaned = _SPEAKER_PREFIX.sub("", cleaned.strip())
    cleaned = _MULTI_SPACE.sub(" ", cleaned).strip(" -–—\t")
    if _is_nonspeech(cleaned):
        return ""
    return cleaned


def parse_subtitle_file(path: Path | str) -> list[SubtitleCue]:
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    suffix = path.suffix.lower()
    if suffix == ".ass" or suffix == ".ssa" or "[Events]" in raw[:400]:
        cues = _parse_ass(raw)
    elif suffix == ".vtt" or raw.lstrip().startswith("WEBVTT"):
        cues = _parse_vtt(raw)
    else:
        cues = _parse_srt(raw)
    cleaned: list[SubtitleCue] = []
    for i, cue in enumerate(cues, start=1):
        text = clean_cue_text(cue.text)
        if not text:
            continue
        cleaned.append(
            SubtitleCue(
                start=cue.start,
                end=cue.end,
                text=text,
                raw_text=cue.text,
                index=i,
                split_group=cue.split_group,
            )
        )
    return cleaned


def detect_text_language(text: str) -> str:
    from autodub.subtitles.language import detect_text_language as detect

    detected = detect(text)
    return "" if detected == "latin" else detected


def _parse_srt(raw: str) -> list[SubtitleCue]:
    blocks = re.split(r"\n\s*\n", raw.replace("\r\n", "\n").strip())
    cues: list[SubtitleCue] = []
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        if re.fullmatch(r"\d+", lines[0].strip()):
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        start_s, end_s = [p.strip() for p in lines[0].split("-->")]
        start, end = _parse_ts(start_s), _parse_ts(end_s)
        cues.extend(_cues_from_lines(start, end, lines[1:]))
    return cues


_DASH_LINE = re.compile(r"^\s*(?:<[^>]+>|\{[^}]*\})*\s*[-\u2013\u2014]\s*\S")
# Allow "-Is she" as well as "- Is she".
_DASH_LINE_TIGHT = re.compile(r"^\s*(?:<[^>]+>|\{[^}]*\})*\s*[-\u2013\u2014]\S")


def split_dash_dialogue(lines: list[str]) -> list[str] | None:
    """Return one string per speaker when a cue is "- A / - B" dialogue, else None."""
    cleaned = [ln.strip() for ln in lines if ln and ln.strip()]
    if len(cleaned) < 2:
        return None
    if not all(_DASH_LINE.match(ln) or _DASH_LINE_TIGHT.match(ln) for ln in cleaned):
        return None
    return cleaned


def _cues_from_lines(start: float, end: float, lines: list[str]) -> list[SubtitleCue]:
    """Build cues for one SRT/VTT block; dash dialogue becomes one cue per speaker."""
    parts = split_dash_dialogue(lines)
    if parts is None:
        text = " ".join(lines).strip()
        return [SubtitleCue(start=start, end=end, text=text, raw_text=text)]
    from autodub.subtitles.multispeaker import proportional_windows

    weights = [max(1, len(re.sub(r"\s+", "", clean_cue_text(p)) or p)) for p in parts]
    group = f"ms_{start:.3f}_{end:.3f}"
    cues: list[SubtitleCue] = []
    for part, (slot_start, slot_end) in zip(parts, proportional_windows(start, end, weights)):
        cues.append(
            SubtitleCue(
                start=slot_start,
                end=slot_end,
                text=part,
                raw_text=part,
                split_group=group,
            )
        )
    return cues


def _parse_vtt(raw: str) -> list[SubtitleCue]:
    body = raw.replace("\r\n", "\n")
    body = re.sub(r"^WEBVTT.*?\n", "", body, count=1, flags=re.I | re.S)
    return _parse_srt(body)


def _parse_ass(raw: str) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    for line in raw.replace("\r\n", "\n").split("\n"):
        if not line.startswith("Dialogue:"):
            continue
        payload = line.split(":", 1)[1].strip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        start = _parse_ts(parts[1].strip())
        end = _parse_ts(parts[2].strip())
        text = parts[9]
        pieces = re.split(r"\\N|\\n", text)
        cues.extend(_cues_from_lines(start, end, pieces if len(pieces) > 1 else [text]))
    return cues


def _parse_ts(value: str) -> float:
    text = value.strip().replace(",", ".")
    text = text.split(" ")[0]
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
        return float(text)
    except ValueError:
        return 0.0


def _is_nonspeech(text: str) -> bool:
    compact = re.sub(r"[^A-Za-z\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff]+", "", text)
    return compact == ""
