"""Deterministic verification gate for one-shot LLM translations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from autodub.asr.hallucination import looks_like_source_language
from autodub.subtitles.language import cue_matches_language, detect_text_language
from autodub.translate.base import target_word_budget

_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ']+")
_SPOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff]")
_FENCE_RE = re.compile(r"```.*?```", re.S)
_META_RE = re.compile(
    r"(here is the translation|here's the translation|"
    r"^\s*note\s*:|^\s*translation\s*:|as an ai|as a language model|"
    r"i cannot translate|i can't translate|i cannot fulfill|translated from|"
    r"\(translator|\[translator|translator'?s note)",
    re.I,
)
_SURE_PREFIX_RE = re.compile(r"^\s*sure[,!]\s+", re.I)
_SURE_DIALOGUE_RE = re.compile(r"^\s*sure[,!]\s+(i|we|i'll|i will|we'll|we will)\b", re.I)
_SURE_ASSISTANT_RE = re.compile(r"\b(i can help|translate|translation)\b", re.I)
_BULLET_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
_LATIN_TARGETS = {"en", "es", "fr", "de", "pt", "id", "vi"}


@dataclass
class VerificationResult:
    ok: bool
    text: str = ""
    reason: str = ""
    raw: str = ""

    def to_dict(self) -> dict:
        return {"ok": self.ok, "text": self.text, "reason": self.reason, "raw": self.raw}


def sanitize_llm_output(raw: str) -> str:
    text = (raw or "").strip()
    text = _FENCE_RE.sub("", text).strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    if (text.startswith("“") and text.endswith("”")) or (text.startswith("‘") and text.endswith("’")):
        text = text[1:-1].strip()
    return text.strip()


def parse_structured_output(raw: str) -> tuple[dict | None, str]:
    """Return (payload, error). JSON is preferred; a single spoken line is allowed."""
    cleaned = sanitize_llm_output(raw)
    if not cleaned:
        return None, "empty"
    parsed = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None
        elif "{" in cleaned or "}" in cleaned:
            return None, "malformed_json"
    if isinstance(parsed, dict):
        translation = str(parsed.get("translation") or parsed.get("text") or "").strip()
        if not translation:
            return None, "malformed_json"
        parsed["translation"] = sanitize_llm_output(translation)
        return parsed, ""
    # Strict single-line fallback: one spoken sentence, no JSON braces.
    if "\n" in cleaned:
        return None, "malformed_json"
    return {"translation": cleaned}, ""


def verify_translation_line(
    candidate: str,
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    duration_s: float,
    raw: str = "",
) -> VerificationResult:
    text = sanitize_llm_output(candidate)
    raw = raw or candidate
    if not text:
        return VerificationResult(False, reason="empty", raw=raw)
    if not _SPOKEN_RE.search(text):
        return VerificationResult(False, text=text, reason="no_spoken_words", raw=raw)
    if _META_RE.search(text) or _is_sure_meta(text) or _BULLET_RE.search(text) or "```" in (raw or ""):
        return VerificationResult(False, text=text, reason="meta_chatter", raw=raw)
    if "(" in text and ")" in text and re.search(r"\((note|translation|literally|from korean)[^)]*\)", text, re.I):
        return VerificationResult(False, text=text, reason="meta_chatter", raw=raw)

    tgt = (target_lang or "en").lower()[:2]
    src = (source_lang or "").lower()[:2]
    if _is_repetition_loop(text):
        return VerificationResult(False, text=text, reason="repetition", raw=raw)
    if looks_like_source_language(text, source_lang, target_lang):
        return VerificationResult(False, text=text, reason="source_language", raw=raw)
    if tgt in _LATIN_TARGETS and (_HANGUL_RE.search(text) or _KANA_RE.search(text) or _HAN_RE.search(text)):
        return VerificationResult(False, text=text, reason="source_script_leak", raw=raw)
    detected = detect_text_language(text)
    if detected and src and detected == src and detected != tgt:
        return VerificationResult(False, text=text, reason="source_language", raw=raw)
    if tgt and not cue_matches_language(text, tgt) and detected and detected not in {tgt, "latin"}:
        # Short English interjections such as "No, no, no, no!" can vote as
        # Spanish because "no" is a shared stop-word. Keep those lines.
        if not (tgt == "en" and _looks_like_english_interjection(text)):
            return VerificationResult(False, text=text, reason="target_language", raw=raw)

    words = _spoken_words(text, tgt)
    if not words:
        return VerificationResult(False, text=text, reason="no_spoken_words", raw=raw)
    budget = max(1, target_word_budget(duration_s))
    source_words = max(1, len([w for w in re.split(r"\s+", source_text or "") if w]))
    if len(words) > max(12, int(budget * 3), source_words * 4):
        return VerificationResult(False, text=text, reason="extreme_bloat", raw=raw)
    estimated = len(words) / 2.5
    if duration_s >= 1.6 and source_words >= 4 and len(words) <= 1 and budget >= 4:
        return VerificationResult(False, text=text, reason="extreme_truncation", raw=raw)
    if duration_s >= 0.8 and estimated > max(duration_s * 3.5, duration_s + 3.0) and len(words) > budget + 4:
        return VerificationResult(False, text=text, reason="extreme_bloat", raw=raw)
    return VerificationResult(True, text=text, raw=raw)


def is_suspicious_translation(
    text: str,
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    duration_s: float,
) -> tuple[bool, str]:
    """True when a Stage 4 line is worth an optional LLM repair pass."""
    checked = verify_translation_line(
        text,
        source_text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
        duration_s=duration_s,
    )
    if not checked.ok:
        return True, checked.reason or "verify_failed"
    stripped = (text or "").strip()
    if looks_like_source_language(stripped, source_lang, target_lang):
        return True, "source_language"
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ']+", stripped)]
    if len(words) >= 4 and len(set(words)) == 1:
        return True, "repeated_word_garbage"
    source_words = [w for w in re.split(r"\s+", source_text or "") if w]
    # Literal gloss: English tokens that still mirror a long source line 1:1
    # without English function words are often NLLB word-for-word output.
    if (
        (target_lang or "en").lower().startswith("en")
        and len(source_words) >= 5
        and len(words) >= 5
        and abs(len(words) - len(source_words)) <= 1
    ):
        function = {"the", "a", "an", "to", "of", "and", "is", "are", "was", "i", "you", "it"}
        if not any(tok in function for tok in words):
            return True, "literal"
    if duration_s >= 2.0 and len(words) <= 1:
        return True, "awkward_short"
    if _looks_truncated(stripped):
        return True, "truncated"
    if _looks_garbled_idiom(stripped, source_text):
        return True, "garbled_idiom"
    return False, ""


def _looks_truncated(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if stripped.endswith((",", ";", ":", "-", "—")):
        return True
    last = re.findall(r"[A-Za-z']+", stripped)
    if last and last[-1].lower() in {"was", "were", "is", "are", "the", "a", "an", "to", "of", "and", "or", "by"}:
        return True
    return False


def _looks_garbled_idiom(text: str, source_text: str) -> bool:
    lowered = (text or "").lower()
    source = source_text or ""
    if "마약청정국" in source and "drug-free" not in lowered and "drug free" not in lowered:
        return True
    if "버닝썬" in source or "버닝산" in source:
        if "burning sun" not in lowered and "burning-sun" not in lowered:
            return True
    if "galvanic" in lowered or "corporatised" in lowered or "corporatized" in lowered:
        return True
    return False


def verify_llm_response(
    raw: str,
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    duration_s: float,
) -> VerificationResult:
    payload, err = parse_structured_output(raw)
    if err or not payload:
        return VerificationResult(False, reason=err or "malformed_json", raw=raw)
    return verify_translation_line(
        str(payload.get("translation") or ""),
        source_text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
        duration_s=duration_s,
        raw=raw,
    )


def _looks_like_english_interjection(text: str) -> bool:
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", text or "")]
    if not words:
        return False
    allowed = {"no", "yes", "oh", "ah", "hey", "hi", "ok", "okay", "please", "stop", "wait"}
    return set(words) <= allowed


def _is_sure_meta(text: str) -> bool:
    if not _SURE_PREFIX_RE.search(text or ""):
        return False
    if _SURE_ASSISTANT_RE.search(text or ""):
        return True
    return not bool(_SURE_DIALOGUE_RE.search(text or ""))


def _spoken_words(text: str, target_lang: str) -> list[str]:
    if (target_lang or "en").lower()[:2] in _LATIN_TARGETS:
        return _LATIN_WORD_RE.findall(text)
    return [tok for tok in re.split(r"\s+", text) if _SPOKEN_RE.search(tok)]


def _is_repetition_loop(text: str) -> bool:
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ\uac00-\ud7af']+", text)]
    if not words:
        return False
    # Dramatic repeats such as "No, no, no, no!" or "I did it" x3 are valid.
    if len(words) >= 6 and len(set(words)) == 1:
        return True
    if len(words) >= 10:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.28:
            return True
    if len(words) >= 8:
        bigrams = list(zip(words, words[1:]))
        if bigrams:
            most = max(bigrams.count(bg) for bg in set(bigrams))
            if most >= 5:
                return True
    compact = re.sub(r"\s+", "", text.lower())
    if len(compact) >= 16 and len(set(compact)) <= 2:
        return True
    # Long duplicated clause loops: "please stay" x4.
    if len(words) >= 8:
        for width in (2, 3, 4):
            if len(words) < width * 4:
                continue
            unit = tuple(words[:width])
            repeats = 0
            for i in range(0, len(words) - width + 1, width):
                if tuple(words[i : i + width]) == unit:
                    repeats += 1
                else:
                    break
            if repeats >= 4:
                return True
    return False
