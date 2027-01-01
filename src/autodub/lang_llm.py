"""Language-agnostic LLM checks for source and target text.

Every decision is an LLM call about the job's source language and target
language. There are no word lists, cue lists, or script tables. When no
adapter is available, or the adapter fails, each check abstains and the
caller keeps its current honest fallback.
"""

from __future__ import annotations

import contextvars
import logging
from typing import Iterable

from autodub.emotion import clamp_intensity, infer_emotion_offline, normalize_emotion
from autodub.languages import normalize_lang
from autodub.translate.base import target_word_budget

logger = logging.getLogger(__name__)

_ADAPTER: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "autodub_language_adapter", default=None
)

MAX_LINES_PER_CALL = 24
MAX_GENDER_LINES = 16
MAX_CONTEXT_LINES = 6
_MAX_GROWTH = 4.0
_MAX_GROWTH_CHARS = 240
_MAX_OUT_CHARS = 1200


def set_language_adapter(adapter) -> contextvars.Token:
    """Bind the adapter used by language checks for the current stage."""
    return _ADAPTER.set(adapter)


def reset_language_adapter(token: contextvars.Token) -> None:
    _ADAPTER.reset(token)


def current_language_adapter():
    return _ADAPTER.get()


def _has_letter(text: str) -> bool:
    return any(ch.isalpha() for ch in text or "")


def _compact_len(text: str) -> int:
    return sum(1 for ch in text or "" if not ch.isspace())


def _digit_groups(text: str) -> list[str]:
    groups: list[str] = []
    current: list[str] = []
    for ch in text or "":
        if ch.isdigit():
            current.append(ch)
        elif current:
            groups.append("".join(current))
            current = []
    if current:
        groups.append("".join(current))
    return groups


def identify_line_language(text: str, source_lang: str, target_lang: str, adapter=None) -> str:
    """Return an ISO code for one line, or "" when the check abstains."""
    routed = route_lines([text], (source_lang, target_lang), adapter if adapter is not None else current_language_adapter())
    if not routed:
        return ""
    lang = str(routed[0].get("lang") or "")
    if not lang or lang == "und":
        return ""
    return lang


def route_lines(texts: list[str], job_langs: tuple[str, str], adapter) -> list[dict]:
    """Label each line and say whether it belongs in this source/target job."""
    source_lang = normalize_lang(job_langs[0] if job_langs else "")
    target_lang = normalize_lang(job_langs[1] if len(job_langs) > 1 else "")
    results = [_job_default(source_lang) for _ in texts]
    sendable: list[tuple[int, str]] = []
    for index, text in enumerate(texts):
        if (text or "").strip():
            sendable.append((index, text.strip()))
        else:
            results[index] = {"lang": "", "in_scope": False}
    if adapter is None or not sendable:
        return results

    for start in range(0, len(sendable), MAX_LINES_PER_CALL):
        batch = sendable[start : start + MAX_LINES_PER_CALL]
        try:
            payload = adapter.complete_json(
                _language_prompt(batch, source_lang, target_lang),
                system=(
                    "You identify the language of dialogue lines for a dubbing pipeline. "
                    "Answer with ISO 639-1 codes only, for any language."
                ),
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("LLM line-language routing unavailable (%s)", exc)
            continue
        lines = payload.get("lines") if isinstance(payload, dict) else None
        if not isinstance(lines, list):
            continue
        wanted = {index for index, _text in batch}
        for entry in lines:
            if not isinstance(entry, dict):
                continue
            try:
                index = int(entry.get("index"))
            except (TypeError, ValueError):
                continue
            if index not in wanted:
                continue
            lang = normalize_lang(str(entry.get("lang") or "").strip())
            if not lang:
                continue
            results[index] = {
                "lang": lang,
                "in_scope": _in_scope(lang, source_lang, target_lang),
            }
    return results


def _job_default(source_lang: str) -> dict:
    return {"lang": normalize_lang(source_lang) or "und", "in_scope": True}


def _in_scope(lang: str, source_lang: str, target_lang: str) -> bool:
    if not lang or lang == "und":
        return True
    if target_lang and lang == target_lang:
        return False
    if source_lang and source_lang != "auto":
        return lang == source_lang
    return True


def _language_prompt(batch: list[tuple[int, str]], source_lang: str, target_lang: str) -> str:
    lines = "\n".join(f"[{index}] {text}" for index, text in batch)
    source = source_lang or "an unknown source language"
    target = target_lang or "the target language"
    return (
        f"Identify the dominant language of each numbered dialogue line. "
        f"The dubbing job translates from {source} into {target}.\n"
        "Return the ISO 639-1 code for each line. If a line mixes languages, "
        "return the dominant one. If it is not identifiable, return und.\n"
        'Return strict JSON only: {"lines": [{"index": <int>, "lang": "<code>"}]}\n'
        f"Lines:\n{lines}"
    )


def check_source_language_leak(
    text: str,
    source_lang: str,
    target_lang: str,
    adapter=None,
) -> bool:
    """True only when the adapter says the candidate is still in the source language."""
    adapter = current_language_adapter() if adapter is None else adapter
    raw = (text or "").strip()
    if not raw or adapter is None:
        return False
    source = normalize_lang(source_lang) or "the source language"
    target = normalize_lang(target_lang) or "the target language"
    if source == target:
        return False
    prompt = (
        f"The dub target language is {target}. Is the candidate still written in "
        f"the source language {source} instead of {target}? A name or a single "
        f"loanword inside {target} text does not count.\n"
        f"Candidate: {raw}\n"
        'Return strict JSON only: {"violation": true or false, "reason": "<short>"}'
    )
    try:
        payload = adapter.complete_json(
            prompt,
            system="You audit one dub line. Answer strict JSON only.",
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("LLM source-language check unavailable (%s)", exc)
        return False
    if not isinstance(payload, dict) or "violation" not in payload:
        return False
    return bool(payload.get("violation"))


def check_translation_candidate(
    candidate: str,
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    adapter=None,
) -> str:
    """Return a failure reason, or "" when every LLM check passes or abstains."""
    adapter = current_language_adapter() if adapter is None else adapter
    if adapter is None or not (candidate or "").strip():
        return ""
    source = normalize_lang(source_lang) or "the source language"
    target = normalize_lang(target_lang) or "the target language"
    checks = (
        (
            "meta_chatter",
            "Does the candidate contain translator commentary, a preface, a refusal, "
            "or a parenthetical note instead of speakable dialogue? Real dialogue "
            "that happens to begin with an ordinary word is fine.",
        ),
        (
            "source_language",
            f"Is the candidate still written in {source} instead of {target}? "
            "A name or a single loanword does not count.",
        ),
        (
            "literal",
            f"Does the {target} candidate read as a word-for-word gloss of the "
            f"{source} source rather than natural spoken {target}?",
        ),
        (
            "fact_drift",
            f"Does the {target} candidate drop, swap, or invent a fact from the "
            f"{source} source, including names, numbers, relationships, negation, "
            "or stated events? A faithful paraphrase is fine.",
        ),
    )
    for reason, question in checks:
        prompt = (
            f"{question}\n\n"
            f"Source ({source}): {source_text or '(none)'}\n"
            f"Candidate: {candidate}\n"
            'Return strict JSON only: {"violation": true or false, "reason": "<short>"}'
        )
        try:
            payload = adapter.complete_json(
                prompt,
                system="You audit one dub line in any language pair. Answer strict JSON only.",
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("LLM translation check %s unavailable (%s)", reason, exc)
            continue
        if isinstance(payload, dict) and payload.get("violation"):
            return reason
    return ""


def correct_transcript_segments(segments: list[dict], source_lang: str, adapter) -> list[dict]:
    """Ask the adapter to correct, drop, or mark non-lexical ASR lines."""
    out = [dict(seg) for seg in segments]
    for seg in out:
        seg["correction"] = {
            "checked": False,
            "changed": False,
            "drop_candidate": False,
            "nonlexical": False,
            "reason": "",
        }
    if adapter is None:
        for seg in out:
            seg["correction"]["reason"] = "no_adapter"
        return out

    sendable: list[tuple[int, dict]] = []
    for index, seg in enumerate(out):
        text = str(seg.get("text") or "")
        if _compact_len(text) < 2 or not _has_letter(text):
            seg["correction"]["reason"] = "skipped_short"
        else:
            sendable.append((index, seg))

    source = normalize_lang(source_lang) or "unknown"
    for start in range(0, len(sendable), MAX_LINES_PER_CALL):
        batch = sendable[start : start + MAX_LINES_PER_CALL]
        try:
            payload = adapter.complete_json(
                _transcript_prompt(batch, source),
                system=(
                    "You correct speech-recognition output for a dubbing pipeline. "
                    "Read any language. Never translate and never invent dialogue."
                ),
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("LLM transcript correction unavailable (%s)", exc)
            for index, _seg in batch:
                out[index]["correction"]["reason"] = "adapter_failure"
            continue
        lines = payload.get("lines") if isinstance(payload, dict) else None
        if not isinstance(lines, list):
            for index, _seg in batch:
                out[index]["correction"]["reason"] = "malformed_response"
            continue
        wanted = {index for index, _seg in batch}
        seen: set[int] = set()
        for entry in lines:
            if not isinstance(entry, dict):
                continue
            try:
                index = int(entry.get("index"))
            except (TypeError, ValueError):
                continue
            if index not in wanted or index in seen:
                continue
            seen.add(index)
            info = out[index]["correction"]
            info["checked"] = True
            if entry.get("drop"):
                info["drop_candidate"] = True
                info["reason"] = "llm_drop_candidate"
                continue
            if entry.get("vocalization"):
                info["nonlexical"] = True
                info["reason"] = "nonlexical_vocalization"
                continue
            corrected = str(entry.get("text") or "").strip()
            original = str(out[index].get("text") or "").strip()
            if _valid_correction(original, corrected):
                out[index]["text"] = corrected
                info["changed"] = True
                info["reason"] = "corrected"
            else:
                info["reason"] = "unchanged"
        for index, _seg in batch:
            if index not in seen:
                out[index]["correction"]["checked"] = True
                out[index]["correction"]["reason"] = "no_response_entry"
    return out


def _transcript_prompt(batch: list[tuple[int, dict]], source_lang: str) -> str:
    lines = []
    for index, seg in batch:
        hints = []
        for key in ("avg_logprob", "no_speech_prob", "compression_ratio"):
            value = seg.get(key)
            if value not in (None, "", 0, 0.0):
                hints.append(f"{key}={value}")
        hint = f" ({', '.join(hints)})" if hints else ""
        lines.append(f"[{index}]{hint} {seg.get('text') or ''}")
    return (
        f"Each numbered line is one speech-recognition segment in {source_lang}. "
        "For every line, choose one:\n"
        "- plausible speech: return the text unchanged, or correct only clear "
        "recognition errors in the same language;\n"
        "- not dialogue: a credit, channel outro, or meaningless loop. Set drop true;\n"
        "- a non-lexical vocalization such as a laugh, murmur, cough, or filler. "
        "Set vocalization true and keep the text.\n"
        "Never translate. Keep names, numbers, and meaning. When unsure, keep the line.\n"
        'Return strict JSON only: {"lines": [{"index": <int>, "text": "<text>", '
        '"drop": <true|false>, "vocalization": <true|false>}]}\n'
        "Lines:\n" + "\n".join(lines)
    )


def _valid_correction(original: str, corrected: str) -> bool:
    if not corrected or not _has_letter(corrected) or corrected == original:
        return False
    cap = max(_MAX_GROWTH * len(original), len(original) + _MAX_GROWTH_CHARS)
    return len(corrected) <= cap


def fit_text_to_window(text: str, target_seconds: float, lang: str, adapter, mode: str = "compress") -> str:
    """Rewrite a target-language line to fit its window. Return the input on any failure."""
    original = (text or "").strip()
    if not original or adapter is None or mode not in {"compress", "expand", "condense"}:
        return text
    budget = target_word_budget(target_seconds)
    language = normalize_lang(lang) or "the target language"
    tasks = {
        "compress": (
            f"Rewrite the {language} line more concisely to fit a {float(target_seconds or 0.0):.2f}s "
            f"speaking window, about {budget} words. Keep the meaning, emotion, and voice."
        ),
        "expand": (
            f"The {language} line is too short for a {float(target_seconds or 0.0):.2f}s speaking "
            f"window. Rewrite it slightly fuller in natural spoken {language}, about {budget} words. "
            "Do not add empty filler."
        ),
        "condense": (
            f"Lightly tighten the {language} line toward about {budget} words for a "
            f"{float(target_seconds or 0.0):.2f}s window. Keep every content word."
        ),
    }
    prompt = (
        f"{tasks[mode]}\n"
        "Preserve every name and number exactly.\n"
        'Return strict JSON only: {"text": "<rewritten line>"}\n'
        f"Line: {original}"
    )
    try:
        payload = adapter.complete_json(
            prompt,
            system="You rewrite dub dialogue to fit a speaking window, in any language. Return strict JSON only.",
            temperature=0.2,
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("LLM text-fit rewrite unavailable (%s)", exc)
        return text
    rewritten = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
    if _valid_rewrite(original, rewritten, mode):
        return rewritten
    return text


def _valid_rewrite(original: str, rewritten: str, mode: str) -> bool:
    if not rewritten or not _has_letter(rewritten) or len(rewritten) > _MAX_OUT_CHARS:
        return False
    for group in set(_digit_groups(original)):
        if group not in rewritten:
            return False
    if mode in {"compress", "condense"} and len(rewritten) > len(original) * 1.2 + 20:
        return False
    if mode == "expand" and len(rewritten) < len(original) * 0.6:
        return False
    return True


def tag_emotion(text: str, context_window: Iterable[str] | None, adapter) -> dict:
    """Label one line. Fall back to punctuation-only tagging when the adapter abstains."""
    if not (text or "").strip():
        return {"label": "neutral", "intensity": 0.0}
    if adapter is None:
        tag = infer_emotion_offline(text)
        return {"label": tag.emotion, "intensity": tag.intensity}
    context = [str(item).strip() for item in (context_window or []) if str(item or "").strip()]
    context = context[:MAX_CONTEXT_LINES]
    shown = "\n".join(f"- {line}" for line in context) or "(none)"
    prompt = (
        "Label the emotional delivery of this dialogue line.\n"
        "Surrounding dialogue:\n"
        f"{shown}\n\n"
        f"Line: {text}\n"
        "Set intensity from 0.0 to 1.0.\n"
        'Return strict JSON only: {"emotion": "<label>", "intensity": <0.0-1.0>}'
    )
    try:
        payload = adapter.complete_json(
            prompt,
            system="You label emotional delivery of dubbed dialogue in any language.",
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("LLM emotion tagging unavailable (%s)", exc)
        tag = infer_emotion_offline(text)
        return {"label": tag.emotion, "intensity": tag.intensity}
    if not isinstance(payload, dict) or not payload.get("emotion"):
        tag = infer_emotion_offline(text)
        return {"label": tag.emotion, "intensity": tag.intensity}
    return {
        "label": normalize_emotion(str(payload.get("emotion"))),
        "intensity": clamp_intensity(payload.get("intensity"), 0.4),
    }


def llm_text_gender_votes(speaker_lines: list[str], source_lang: str, adapter) -> dict:
    """Tally speaker-gender evidence from the speaker's own lines."""
    votes = {"male": 0, "female": 0, "neutral": 0}
    if adapter is None:
        return votes
    lines = [(index, (text or "").strip()) for index, text in enumerate(speaker_lines)]
    lines = [(index, text) for index, text in lines if text][:MAX_GENDER_LINES]
    if not lines:
        return votes
    language = normalize_lang(source_lang) or "an unknown language"
    shown = "\n".join(f"[{index}] {text}" for index, text in lines)
    prompt = (
        f"The numbered lines are all spoken by one character, in {language}. "
        "For each line, decide whether the words show the speaker's own gender. "
        "Use address terms, pronouns, verb forms, and self-reference. "
        "Answer male or female only when the cue is about the speaker. Otherwise answer neutral.\n"
        'Return strict JSON only: {"lines": [{"index": <int>, "evidence": "male|female|neutral"}]}\n'
        f"Lines:\n{shown}"
    )
    try:
        payload = adapter.complete_json(
            prompt,
            system="You infer a speaker's own gender from their dialogue, in any language.",
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("LLM gender text voter unavailable (%s)", exc)
        return votes
    entries = payload.get("lines") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return votes
    wanted = {index for index, _text in lines}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            index = int(entry.get("index"))
        except (TypeError, ValueError):
            continue
        if index not in wanted:
            continue
        evidence = str(entry.get("evidence") or "").strip().lower()
        if evidence in votes:
            votes[evidence] += 1
    return votes
