"""Deterministic verification gate for one-shot LLM translations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from autodub.asr.hallucination import looks_like_source_language
from autodub.languages import normalize_lang
from autodub.subtitles.language import cue_matches_language, detect_text_language
from autodub.translate.base import target_word_budget

# Any single Unicode letter (any script), not just the original Latin+Hangul+kana+Han
# allowlist, which made this reject every ar/ru/hi/th/he translation as "no spoken
# words" regardless of correctness.
_SPOKEN_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_FENCE_RE = re.compile(r"```.*?```", re.S)
_BULLET_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")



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
    llm_adapter=None,
) -> VerificationResult:
    text = sanitize_llm_output(candidate)
    raw = raw or candidate
    if not text:
        return VerificationResult(False, reason="empty", raw=raw)
    if not _SPOKEN_RE.search(text):
        return VerificationResult(False, text=text, reason="no_spoken_words", raw=raw)
    tgt = normalize_lang(target_lang)
    src = normalize_lang(source_lang)
    # English meta-phrase/script-leak regex checks were removed (they silently
    # mis-gated other languages) -- ISSUES/ISSUE-104 tracks LLM replacements.
    # Structural checks (code fences, bullet lists) stay: they are format, not language.
    if _BULLET_RE.search(text) or "```" in (raw or ""):
        return VerificationResult(False, text=text, reason="meta_chatter", raw=raw)

    if _is_repetition_loop(text):
        return VerificationResult(False, text=text, reason="repetition", raw=raw)
    if looks_like_source_language(text, source_lang, target_lang):
        return VerificationResult(False, text=text, reason="source_language", raw=raw)
    detected = detect_text_language(text)
    if detected and src and detected == src and detected != tgt:
        return VerificationResult(False, text=text, reason="source_language", raw=raw)
    if tgt and not cue_matches_language(text, tgt) and detected and detected not in {tgt, "latin"}:
        # Short interjections such as "No, no, no, no!" can vote as Spanish because
        # "no" is a shared stop-word. Keep those lines -- an LLM-based, language-agnostic
        # check (see _llm_is_interjection below) decides this when an adapter is
        # available; with none wired in, this exception never fires (see that
        # function's docstring for the known tradeoff).
        if not _is_interjection(text, llm_adapter, target_lang):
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
    llm_adapter=None,
) -> tuple[bool, str]:
    """True when a Stage 4 line is worth an optional LLM repair pass."""
    checked = verify_translation_line(
        text,
        source_text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
        duration_s=duration_s,
        llm_adapter=llm_adapter,
    )
    if not checked.ok:
        return True, checked.reason or "verify_failed"
    stripped = (text or "").strip()
    if looks_like_source_language(stripped, source_lang, target_lang):
        return True, "source_language"
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ']+", stripped)]
    if len(words) >= 4 and len(set(words)) == 1:
        return True, "repeated_word_garbage"
    # The literal-gloss function-word check was removed (English word list —
    # ISSUES/ISSUE-104 tracks the LLM-based replacement).
    if duration_s >= 2.0 and len(words) <= 1:
        return True, "awkward_short"
    return False, ""


def verify_llm_response(
    raw: str,
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    duration_s: float,
    llm_adapter=None,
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
        llm_adapter=llm_adapter,
    )


_INTERJECTION_SYSTEM_PROMPT = (
    "You judge whether a short line of dialogue is a bare interjection/exclamation "
    "(like \"No, no, no!\" or \"Wait!\") with no other content, in any language."
)


def _is_interjection(text: str, llm_adapter, target_lang: str) -> bool:
    """Short-interjection check so lines like "No, no, no!" survive the
    target-language check above even though they share stop-words with other
    languages.

    Prefers the shared LLM adaptor (``autodub.translate.llm_adapter``) when one is
    available: that path is language-agnostic, reading the actual words instead of
    a fixed list, which is what lets this work for any target language.
    ``llm.py``'s ``LLMTranslator``/``LocalLLMTranslator`` pass their own adapter
    through automatically whenever an LLM is configured.

    With no adapter, the fallback uses the per-language interjection allowlist
    in ``autodub.languages.INTERJECTION_WORDS`` -- a language with no list gets
    no fallback (the target-language check then decides).
    """
    stripped = (text or "").strip()
    if not stripped:
        return False
    if llm_adapter is not None:
        try:
            result = llm_adapter.complete_json(
                f'Is this line a bare interjection with no other content? Line: "{stripped}"\n'
                'Return strict JSON only: {"is_interjection": true or false}',
                system=_INTERJECTION_SYSTEM_PROMPT,
                temperature=0.0,
            )
        except Exception:  # noqa: BLE001 - optional check, never fatal to verification
            result = None
        if result:
            return bool(result.get("is_interjection"))
    # The fixed interjection allowlist was removed (ISSUE-104); with no adapter
    # this abstains and the target-language check decides.
    return False


def _spoken_words(text: str, target_lang: str) -> list[str]:
    # Script-agnostic: whitespace-split then keep tokens containing a letter,
    # which works for every script without a per-language word pattern.
    return [tok for tok in re.split(r"\s+", text) if _SPOKEN_RE.search(tok)]


def _is_repetition_loop(text: str) -> bool:
    words = [w.lower() for w in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text, re.UNICODE)]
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
