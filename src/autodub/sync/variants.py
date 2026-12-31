"""Multi-variant dialogue length fitting by rewriting, never by hard stretch.

Known limitation: CONTRACTIONS/EXPANSIONS/COMPRESS_TABLE/STOCK_TAILS/EXPAND_MARKERS
below are English-only rule tables. ``target_lang`` is now a required parameter
threaded through ``generate_rule_variants``/``_tighten``/``_expand``/
``request_llm_variants``/``parse_llm_variants``, and for any non-English target these
rule-based tightening/expansion steps no-op (return the text unchanged) instead of
silently applying English rules to another language's text. See ISSUES/ for actually
generalizing these rule tables per target language.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from autodub.translate.base import compress_target_text, expand_target_text

logger = logging.getLogger(__name__)

STOCK_TAILS = ("right now", "over here")
CONTRACTIONS = (
    (re.compile(r"\bdo not\b", re.I), "don't"),
    (re.compile(r"\bcannot\b", re.I), "can't"),
    (re.compile(r"\bwill not\b", re.I), "won't"),
    (re.compile(r"\bit is\b", re.I), "it's"),
    (re.compile(r"\bthat is\b", re.I), "that's"),
    (re.compile(r"\bi am\b", re.I), "I'm"),
    (re.compile(r"\bwe are\b", re.I), "we're"),
    (re.compile(r"\byou are\b", re.I), "you're"),
    (re.compile(r"\bthey are\b", re.I), "they're"),
    (re.compile(r"\bis not\b", re.I), "isn't"),
    (re.compile(r"\bare not\b", re.I), "aren't"),
    (re.compile(r"\bI will\b"), "I'll"),
    (re.compile(r"\bwe will\b", re.I), "we'll"),
)
EXPANSIONS = (
    (re.compile(r"\bdon't\b", re.I), "do not"),
    (re.compile(r"\bcan't\b", re.I), "cannot"),
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bit's\b", re.I), "it is"),
    (re.compile(r"\bthat's\b", re.I), "that is"),
    (re.compile(r"\bI'm\b"), "I am"),
    (re.compile(r"\bwe're\b", re.I), "we are"),
    (re.compile(r"\byou're\b", re.I), "you are"),
    (re.compile(r"\bisn't\b", re.I), "is not"),
)
COMPRESS_TABLE = (
    (re.compile(r"\bI want you to\b", re.I), "Please"),
    (re.compile(r"\bgoing to\b", re.I), "gonna"),
    (re.compile(r"\bwant to\b", re.I), "wanna"),
    (re.compile(r"\ba lot of\b", re.I), "lots of"),
    (re.compile(r"\bin order to\b", re.I), "to"),
    (re.compile(r"\bas well as\b", re.I), "and"),
)
EXPAND_MARKERS = (
    "Listen,",
    "Look,",
    "Please,",
    "Come on,",
)
DISCOURSE_TIGHT = (
    re.compile(r"\b(just|really|actually|basically|literally)\b", re.I),
)


@dataclass
class DialogueVariant:
    kind: str
    text: str
    predicted_duration: float = 0.0
    rank_score: float = 0.0


def estimate_syllables(text: str) -> int:
    words = [w for w in re.findall(r"[A-Za-z']+", text or "") if w]
    total = 0
    for word in words:
        groups = re.findall(r"[aeiouy]+", word.lower())
        total += max(1, len(groups))
    return max(1, total) if words else 0


def predicted_duration(text: str, *, syllables_per_second: float = 4.2) -> float:
    syllables = estimate_syllables(text)
    rate = max(2.4, float(syllables_per_second or 4.2))
    return max(0.12, syllables / rate)


def speaker_syllable_rate(samples: list[tuple[str, float]], default: float = 4.2) -> float:
    rates = []
    for text, duration in samples:
        if duration <= 0.12:
            continue
        rates.append(estimate_syllables(text) / float(duration))
    if not rates:
        return default
    rates.sort()
    return float(rates[len(rates) // 2])


def generate_rule_variants(
    text: str, *, window_s: float, speaker_rate: float = 4.2, target_lang: str
) -> list[DialogueVariant]:
    standard = _clean(text)
    tight = _tighten(standard, window_s, target_lang=target_lang)
    expanded = _expand(standard, window_s, target_lang=target_lang)
    variants = [
        DialogueVariant("tight", tight),
        DialogueVariant("standard", standard),
        DialogueVariant("expanded", expanded),
    ]
    return rank_variants(variants, window_s=window_s, speaker_rate=speaker_rate)


def rank_variants(
    variants: list[DialogueVariant],
    *,
    window_s: float,
    speaker_rate: float = 4.2,
) -> list[DialogueVariant]:
    window = max(0.12, float(window_s or 0.12))
    ranked: list[DialogueVariant] = []
    seen: set[str] = set()
    for item in variants:
        text = _clean(item.text)
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        pred = predicted_duration(text, syllables_per_second=speaker_rate)
        overrun = max(0.0, pred - window)
        underrun = max(0.0, window * 0.72 - pred)
        score = overrun * 4.0 + underrun * 1.2 + abs(pred - window) * 0.4
        if any(tail in text.lower() for tail in STOCK_TAILS):
            score += 1.5
        ranked.append(DialogueVariant(item.kind, text, pred, score))
    ranked.sort(key=lambda row: (row.rank_score, abs(row.predicted_duration - window)))
    return ranked


def top_variants_for_tts(variants: list[DialogueVariant], *, limit: int = 2) -> list[DialogueVariant]:
    return list(variants[: max(1, int(limit))])


def score_fitted_variant(
    *,
    text: str,
    duration: float,
    window: float,
    original_text: str,
) -> float:
    """Lower is better. Overruns are penalized harder than short takes."""
    window = max(0.12, float(window or 0.12))
    duration = max(0.04, float(duration or 0.04))
    ratio = duration / window
    if ratio > 1.0:
        duration_penalty = (ratio - 1.0) * 8.0
    else:
        duration_penalty = (1.0 - ratio) * 1.4
    meaning = meaning_overlap(original_text, text)
    natural = 0.0 if not any(tail in (text or "").lower() for tail in STOCK_TAILS) else 0.8
    return duration_penalty + (1.0 - meaning) * 2.0 + natural


def pick_best_fitted_variant(rows: list[dict], *, window: float, original_text: str) -> dict:
    if not rows:
        raise ValueError("no fitted variants")
    scored = []
    for row in rows:
        score = score_fitted_variant(
            text=str(row.get("text") or ""),
            duration=float(row.get("duration") or 0.0),
            window=window,
            original_text=original_text,
        )
        scored.append((score, row))
    scored.sort(key=lambda item: item[0])
    chosen = dict(scored[0][1])
    chosen["fit_score"] = scored[0][0]
    return chosen


def meaning_overlap(original: str, candidate: str) -> float:
    src = {tok.lower() for tok in re.findall(r"[A-Za-z']+", original or "") if len(tok) > 2}
    dst = {tok.lower() for tok in re.findall(r"[A-Za-z']+", candidate or "") if len(tok) > 2}
    if not src:
        return 1.0 if candidate.strip() else 0.0
    return len(src & dst) / float(len(src))


def llm_variant_prompt(text: str, *, window_s: float, speaker: str = "") -> str:
    return (
        "Rewrite this spoken English dialogue as three natural phrasing variants that keep "
        "the same meaning, tone, names, and intent.\n"
        f"Speaker: {speaker or 'unknown'}. Target window: {window_s:.2f} seconds.\n"
        "tight = shorter spoken phrasing; standard = natural delivery; expanded = slightly fuller.\n"
        "Do not add robotic tails such as 'right now' or 'over here'. Do not add stage directions.\n"
        f"Line: {text}\n"
        'Return JSON only: {"tight":"...","standard":"...","expanded":"..."}'
    )


def parse_llm_variants(raw: str, fallback: str, *, target_lang: str) -> list[DialogueVariant]:
    payload = _extract_json(raw)
    variants = []
    for kind in ("tight", "standard", "expanded"):
        text = _clean(str((payload or {}).get(kind) or ""))
        if text:
            variants.append(DialogueVariant(kind, text))
    if len(variants) < 2:
        return generate_rule_variants(fallback, window_s=2.0, target_lang=target_lang)
    if not any(item.kind == "standard" for item in variants):
        variants.append(DialogueVariant("standard", _clean(fallback)))
    return variants


def request_llm_variants(
    translator, text: str, *, window_s: float, speaker: str = "", target_lang: str
) -> list[DialogueVariant]:
    prompt = llm_variant_prompt(text, window_s=window_s, speaker=speaker)
    raw = ""
    try:
        if hasattr(translator, "_complete_raw"):
            raw = translator._complete_raw(prompt)
        elif hasattr(translator, "_complete"):
            raw = translator._complete(prompt)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM variant request failed: %s", exc)
        raw = ""
    if raw:
        parsed = parse_llm_variants(raw, text, target_lang=target_lang)
        if parsed:
            return parsed
    return generate_rule_variants(text, window_s=window_s, target_lang=target_lang)


def _tighten(text: str, window_s: float, *, target_lang: str) -> str:
    if (target_lang or "en").lower()[:2] != "en":
        return text
    out = text
    for pattern, repl in CONTRACTIONS:
        out = pattern.sub(repl, out)
    for pattern, repl in COMPRESS_TABLE:
        out = pattern.sub(repl, out)
    for pattern in DISCOURSE_TIGHT:
        out = pattern.sub(" ", out)
    out = compress_target_text(out, max(0.4, window_s), target_lang=target_lang)
    return _clean(out) or text


def _expand(text: str, window_s: float, *, target_lang: str) -> str:
    if (target_lang or "en").lower()[:2] != "en":
        return text
    out = text
    for pattern, repl in EXPANSIONS:
        out = pattern.sub(repl, out)
    predicted = predicted_duration(out)
    if predicted < window_s * 0.82:
        marker = EXPAND_MARKERS[sum(ord(ch) for ch in out) % len(EXPAND_MARKERS)]
        body = out[0].lower() + out[1:] if out[:1].isupper() and not out.lower().startswith(("i ", "i'")) else out
        candidate = f"{marker} {body}".strip()
        if not any(tail in candidate.lower() for tail in STOCK_TAILS):
            out = candidate
        else:
            out = expand_target_text(out, window_s, target_lang=target_lang)
            for tail in STOCK_TAILS:
                out = re.sub(rf"\b{re.escape(tail)}\b", "", out, flags=re.I)
    return _clean(out) or text


def _clean(text: str) -> str:
    out = re.sub(r"\s+", " ", (text or "").strip())
    out = re.sub(r"\s+([,.!?])", r"\1", out)
    return out.strip()


def _extract_json(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return {}
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
