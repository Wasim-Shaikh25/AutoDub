"""Context-aware translation polish over the whole episode.

NLLB and per-line LLM calls see one cue at a time, so they cannot resolve what
Korean leaves out: subjects, pronouns, honorific level, names. This pass shows an
LLM a window of neighbouring lines together with each speaker's gender, keeps
human-subtitle lines locked, and only edits lines that came from a machine.
Every edit is re-verified; a rejected or unparseable edit keeps the old line.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from autodub.emotion import EMOTION_LIST, clamp_intensity, normalize_emotion
from autodub.languages import whisper_translate_output_lang
from autodub.models import DialogueSegment
from autodub.sync.length import line_word_budget, speaker_median_rates, word_tokens
from autodub.translate.verify import verify_translation_line

logger = logging.getLogger(__name__)

WINDOW_LINES = 6
CONTEXT_BEFORE = 3
CONTEXT_AFTER = 2


class Completer(Protocol):
    def _complete_raw(self, prompt: str) -> str: ...


@dataclass
class ContextStats:
    edited: int = 0
    kept: int = 0
    failed_windows: int = 0
    emotions: int = 0
    locked: int = 0
    edits: list[dict] = field(default_factory=list)


def load_glossary(path: Path | str | None) -> dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        logger.warning("Glossary file not found: %s", p)
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable glossary %s: %s", p, exc)
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _speaker_label(seg: DialogueSegment) -> str:
    gender = (seg.gender or "unknown").strip().lower() or "unknown"
    age = (getattr(seg, "age_group", "") or "unknown").strip().lower()
    label = gender if age in {"", "unknown"} else f"{gender}, {age.replace('_', ' ')}"
    return f"{seg.speaker or 'SPEAKER_00'} ({label})"


def build_prompt(
    window: list[DialogueSegment],
    before: list[DialogueSegment],
    after: list[DialogueSegment],
    *,
    locked_ids: set[str],
    source_lang: str,
    target_lang: str,
    glossary: dict[str, str],
    budgets: dict[str, int] | None = None,
    alts: dict[str, str] | None = None,
) -> str:
    budgets = budgets or {}
    alts = alts or {}

    def row(seg: DialogueSegment, tag: str) -> str:
        text = (seg.translated or "").strip()
        budget = budgets.get(seg.id)
        size = f" target~{budget} words" if budget else ""
        return (
            f"[{tag}] id={seg.id} speaker={_speaker_label(seg)} window={seg.duration:.1f}s{size}\n"
            f"  {source_lang}: {(seg.text or '').strip()}\n"
            f"  {target_lang} draft: {text}"
            # whisper_draft output is always whisper_translate_output_lang() (Whisper's
            # translate task emits exactly one language), never the target — label it so.
            + (f"\n  {whisper_translate_output_lang()} second opinion (from the audio): {alts[seg.id]}" if alts.get(seg.id) and alts[seg.id].lower() != text.lower() else "")
        )

    lines: list[str] = [
        f"You are the final editor of a {source_lang}->{target_lang} dub script.",
        f"Fix each EDIT line so it is natural spoken {target_lang} that matches the {source_lang} meaning.",
        "Use the surrounding lines to resolve omitted subjects, he/she/you, formality and names. "
        "When a second opinion is shown it was translated straight from the audio: prefer whichever reading fits the context, and keep the draft if unsure. The speaker's gender is given: use it for self-reference and for the people they talk about only "
        "when the context supports it. Never invent facts. Keep each line short enough to speak in its window "
        "(about 2.5 words per second). Keep a draft unchanged when it is already correct.",
        "LOCKED lines are human subtitles: read them for context, never change their wording.",
        "Match the original's length: stay within about +-1 word of each line's target. "
        "If the draft is much longer or shorter than the target, rephrase it to fit without losing meaning.",
        f"For EVERY line in Lines (EDIT and LOCKED) also judge the speaker's feeling in context, one of: "
        f"{EMOTION_LIST}, with emotion_intensity 0.0-1.0. Use the scene, not just the words: "
        "a calm-looking sentence can be sarcastic, afraid, tender or furious.",
    ]
    if glossary:
        lines.append("Glossary (always use these renderings):")
        lines.extend(f"  {src} = {dst}" for src, dst in glossary.items())
    lines.append("")
    lines.append("Previous lines:")
    lines.extend(row(seg, "LOCKED" if seg.id in locked_ids else "CONTEXT") for seg in before)
    lines.append("Lines:")
    lines.extend(row(seg, "LOCKED" if seg.id in locked_ids else "EDIT") for seg in window)
    lines.append("Next lines:")
    lines.extend(row(seg, "CONTEXT") for seg in after)
    edit_ids = [seg.id for seg in window if seg.id not in locked_ids]
    all_ids = [seg.id for seg in window]
    lines.append("")
    lines.append(
        f"Return JSON only: one object per id in {all_ids}. Include \"translation\" only for EDIT ids {edit_ids}. "
        '[{"id": "seg_0001", "translation": "...", "emotion": "tender", "emotion_intensity": 0.6}]'
    )
    return "\n".join(lines)


def parse_response(raw: str, ids: list[str]) -> dict[str, dict]:
    """Pull ``{id: {translation, emotion, emotion_intensity}}`` out of a model reply."""
    text = (raw or "").strip()
    if not text:
        return {}
    candidates = [text]
    match = re.search(r"\[.*\]", text, re.S)
    if match:
        candidates.insert(0, match.group(0))
    for blob in candidates:
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = data.get("lines") or data.get("translations") or [data]
        if not isinstance(data, list):
            continue
        out: dict[str, dict] = {}
        for item in data:
            if not isinstance(item, dict) or item.get("id") not in ids:
                continue
            entry: dict = {}
            value = str(item.get("translation") or "").strip()
            if value:
                entry["translation"] = value
            if item.get("emotion"):
                entry["emotion"] = normalize_emotion(str(item["emotion"]))
                entry["emotion_intensity"] = clamp_intensity(item.get("emotion_intensity"), 0.5)
            if entry:
                out[str(item["id"])] = entry
        if out:
            return out
    return {}


def _worse(original: str, repaired: str, duration: float) -> bool:
    old = word_tokens(original)
    new = word_tokens(repaired)
    if not new:
        return True
    if len(old) >= 3 and len(new) <= 1:
        return True
    budget = max(1, int(round(max(duration, 0.4) * 2.8)))
    return len(new) > max(len(old) * 2, budget * 3)


def polish_with_context(
    segments: list[DialogueSegment],
    completer: Completer,
    *,
    locked_ids: set[str],
    source_lang: str,
    target_lang: str,
    glossary: dict[str, str] | None = None,
    window_lines: int = WINDOW_LINES,
    base_wps: float = 2.6,
    length_from_original: bool = True,
    alts: dict[str, str] | None = None,
) -> ContextStats:
    """Edit ``segments[i].translated`` in place. Returns what changed."""
    stats = ContextStats()
    glossary = glossary or {}
    dubbed = sorted((s for s in segments if s.is_dubbed), key=lambda s: (s.start, s.end))
    stats.locked = sum(1 for s in dubbed if s.id in locked_ids)
    editable = [s for s in dubbed if (s.text or "").strip()]
    if not editable:
        return stats
    medians = speaker_median_rates(dubbed) if length_from_original else {}
    budgets = {s.id: line_word_budget(s, medians, base_wps=base_wps) for s in dubbed}
    index = {seg.id: i for i, seg in enumerate(dubbed)}
    pos = 0
    while pos < len(editable):
        chunk = editable[pos : pos + max(1, int(window_lines))]
        pos += len(chunk)
        first, last = index[chunk[0].id], index[chunk[-1].id]
        window = dubbed[first : last + 1]
        before = dubbed[max(0, first - CONTEXT_BEFORE) : first]
        after = dubbed[last + 1 : last + 1 + CONTEXT_AFTER]
        ids = [seg.id for seg in chunk]
        prompt = build_prompt(
            window, before, after, locked_ids=locked_ids, source_lang=source_lang,
            target_lang=target_lang, glossary=glossary, budgets=budgets, alts=alts,
        )
        replies: dict[str, str] = {}
        for attempt in range(2):
            try:
                raw = completer._complete_raw(prompt if attempt == 0 else prompt + "\nSTRICT: JSON array only.")
            except Exception as exc:  # noqa: BLE001 - one bad window must not stop the episode
                logger.warning("Context polish window %s failed: %s", ids[0], exc)
                raw = ""
            replies = parse_response(raw, ids)
            if replies:
                break
        if not replies:
            stats.failed_windows += 1
            stats.kept += len(chunk)
            continue
        for seg in chunk:
            reply = replies.get(seg.id) or {}
            if reply.get("emotion"):
                seg.emotion = reply["emotion"]
                seg.emotion_intensity = reply["emotion_intensity"]
                stats.emotions += 1
            if seg.id in locked_ids:
                continue
            candidate = reply.get("translation")
            current = (seg.translated or "").strip()
            if not candidate or candidate == current:
                stats.kept += 1
                continue
            checked = verify_translation_line(
                candidate, source_text=seg.text, source_lang=source_lang,
                target_lang=target_lang, duration_s=seg.duration,
            )
            if not checked.ok or _worse(current, checked.text, seg.duration):
                stats.kept += 1
                continue
            stats.edits.append({"id": seg.id, "before": current, "after": checked.text})
            seg.translated = checked.text
            stats.edited += 1
    logger.info(
        "Context polish: edited %s, kept %s, locked %s, emotions tagged %s, failed windows %s",
        stats.edited, stats.kept, stats.locked, stats.emotions, stats.failed_windows,
    )
    return stats
