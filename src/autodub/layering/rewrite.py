"""Timing rewrites with stored change notes and hard-fact / polarity checks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Literal

Verdict = Literal["faithful", "context-equivalent", "rejected"]

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9']+")
_NEGATION_MARKERS = {
    "not",
    "no",
    "never",
    "none",
    "nobody",
    "nothing",
    "nowhere",
    "neither",
    "nor",
    "cannot",
    "can't",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "wouldn't",
    "shouldn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "haven't",
    "hasn't",
    "hadn't",
    "without",
}
# Meaning-level polarity: absence of the word "not" can still be negative.
_NEGATIVE_MEANING = {
    "refuse",
    "refused",
    "deny",
    "denied",
    "forbid",
    "forbidden",
    "stop",
    "stopped",
    "fail",
    "failed",
    "absent",
    "missing",
    "lack",
    "lacks",
    "without",
}
_POSITIVE_FLIP = {
    "agree",
    "agreed",
    "accept",
    "accepted",
    "allow",
    "allowed",
    "succeed",
    "succeeded",
    "present",
}


@dataclass
class RewriteNote:
    original: str
    final: str
    reason: str
    target_duration_s: float
    achieved_duration_s: float
    justification: str
    verdict: Verdict
    needed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FactCheck:
    ok: bool
    missing_numbers: list[str] = field(default_factory=list)
    polarity_flipped: bool = False
    missing_names: list[str] = field(default_factory=list)
    reason: str = ""


def extract_numbers(text: str) -> list[str]:
    return _NUMBER_RE.findall(text or "")


def extract_names(text: str) -> list[str]:
    """Capitalised tokens that look like names or titled nouns."""
    names = []
    for tok in re.findall(r"\b([A-Z][A-Za-z'’-]{1,})\b", text or ""):
        if tok.lower() in {
            "i", "the", "a", "an", "hello", "hi", "hey", "yes", "no", "ok", "okay",
            "what", "what's", "whats", "who", "where", "when", "why", "how",
        }:
            continue
        names.append(tok)
    return names


def polarity_is_negative(text: str) -> bool:
    """Judge polarity by meaning, not by the presence of the word 'not'."""
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    if any(w in _NEGATION_MARKERS or w.endswith("n't") for w in words):
        return True
    if any(w in _NEGATIVE_MEANING for w in words):
        return True
    return False


def check_hard_facts(original: str, rewritten: str, *, source_text: str = "") -> FactCheck:
    """Numbers, polarity, names and key nouns must stay exact."""
    src_numbers = extract_numbers(original) or extract_numbers(source_text)
    new_numbers = extract_numbers(rewritten)
    missing_numbers = [n for n in src_numbers if n not in new_numbers]
    src_neg = polarity_is_negative(original) or polarity_is_negative(source_text)
    new_neg = polarity_is_negative(rewritten)
    polarity_flipped = src_neg != new_neg
    src_names = extract_names(original)
    new_lower = (rewritten or "").lower()
    missing_names = [n for n in src_names if n.lower() not in new_lower]
    ok = not missing_numbers and not polarity_flipped and not missing_names
    reasons = []
    if missing_numbers:
        reasons.append(f"missing numbers {missing_numbers}")
    if polarity_flipped:
        reasons.append("polarity flipped")
    if missing_names:
        reasons.append(f"missing names {missing_names}")
    return FactCheck(
        ok=ok,
        missing_numbers=missing_numbers,
        polarity_flipped=polarity_flipped,
        missing_names=missing_names,
        reason="; ".join(reasons),
    )


def judge_rewrite(
    original: str,
    final: str,
    *,
    source_text: str = "",
    needed_ms: int = 0,
    target_duration_s: float = 0.0,
    achieved_duration_s: float = 0.0,
) -> RewriteNote:
    """Accept faithful or context-equivalent rewrites; reject fact/polarity breaks."""
    facts = check_hard_facts(original, final, source_text=source_text)
    orig_words = set(w.lower() for w in _WORD_RE.findall(original or ""))
    final_words = set(w.lower() for w in _WORD_RE.findall(final or ""))
    overlap = (len(orig_words & final_words) / max(1, len(orig_words))) if orig_words else 1.0
    direction = "shorter" if needed_ms < 0 else "longer" if needed_ms > 0 else "same length"
    reason = f"needed {direction} by {abs(int(needed_ms))} ms"
    if not facts.ok:
        verdict: Verdict = "rejected"
        justification = facts.reason or "hard facts changed"
    elif (original or "").strip() == (final or "").strip():
        verdict = "faithful"
        justification = "wording unchanged"
    elif overlap >= 0.45:
        verdict = "faithful"
        justification = "same meaning with timing-sized wording"
    else:
        verdict = "context-equivalent"
        justification = "scene-equivalent wording; hard facts preserved"
    return RewriteNote(
        original=original,
        final=final,
        reason=reason,
        target_duration_s=round(float(target_duration_s), 3),
        achieved_duration_s=round(float(achieved_duration_s), 3),
        justification=justification,
        verdict=verdict,
        needed_ms=int(needed_ms),
    )


def review_passes(note: RewriteNote) -> bool:
    return note.verdict in {"faithful", "context-equivalent"}


def heuristic_rewrite(text: str, *, shorter: bool) -> str:
    """Deterministic faithful paraphrase. Never pad with fillers or chop a sentence."""
    raw = (text or "").strip()
    if not raw:
        return text
    if shorter:
        # Drop only optional spoken fillers. Never return an incomplete sentence.
        fillers = {"just", "really", "actually", "basically", "simply"}
        words = raw.split()
        kept = [w for w in words if w.lower().strip(".,!?") not in fillers]
        candidate = " ".join(kept).strip()
        if candidate and candidate[-1] in ".!?" and len(kept) >= max(2, len(words) - 2):
            return candidate
        return raw
    # Lengthen with a faithful spoken restatement. Do not append a filler token.
    body = raw[:-1] if raw[-1:] in ".!?" else raw
    punct = raw[-1] if raw[-1:] in ".!?" else "."
    if body.lower().startswith("i "):
        return f"{body}, and I mean that{punct}"
    return f"{body}, as I said{punct}"
