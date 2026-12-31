"""Multi-variant dialogue length fitting by rewriting, never by hard stretch.

The per-language rule tables (contractions, compress/expand maps, stock tails,
discourse fillers) were removed -- static regex/word-list heuristics silently
mis-applied to other languages; ISSUES/ISSUE-104 tracks the LLM-based dynamic
replacement. ``_tighten``/``_expand`` currently return text unchanged, so the
rule-generated variants collapse to the standard line; LLM variant requests
remain the real fitting path.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from autodub.sync.length import count_syllables

logger = logging.getLogger(__name__)

@dataclass
class DialogueVariant:
    kind: str
    text: str
    predicted_duration: float = 0.0
    rank_score: float = 0.0


def estimate_syllables(text: str) -> int:
    # Was a Latin-only vowel-group count: any non-Latin target scored 0, which floored
    # predicted_duration at 0.12s and made variant ranking meaningless. Delegates to the
    # script-aware count_syllables; contract kept: 0 for empty text, >=1 otherwise.
    value = (text or "").strip()
    if not value:
        return 0
    return max(1, count_syllables(value))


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
    return duration_penalty + (1.0 - meaning) * 2.0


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


_WORD_TOKEN_RE = re.compile(r"[^\W_']+(?:'[^\W_]+)*", re.UNICODE)


def meaning_overlap(original: str, candidate: str) -> float:
    # Was Latin-only ([A-Za-z']+): any non-Latin text produced an empty source set and the
    # function returned 1.0 for anything non-empty -- the meaning-preservation penalty was
    # vacuous for every non-Latin target.
    src = {tok.lower() for tok in _WORD_TOKEN_RE.findall(original or "") if len(tok) > 2}
    dst = {tok.lower() for tok in _WORD_TOKEN_RE.findall(candidate or "") if len(tok) > 2}
    if not src:
        return 1.0 if candidate.strip() else 0.0
    return len(src & dst) / float(len(src))


def llm_variant_prompt(text: str, *, window_s: float, speaker: str = "", target_lang: str) -> str:
    return (
        f"Rewrite this spoken {target_lang} dialogue as three natural phrasing variants that keep "
        "the same meaning, tone, names, and intent.\n"
        f"Speaker: {speaker or 'unknown'}. Target window: {window_s:.2f} seconds.\n"
        "tight = shorter spoken phrasing; standard = natural delivery; expanded = slightly fuller.\n"
        "Do not add robotic tails such as 'right now' or 'over here'. Do not add stage directions.\n"
        f"Line: {text}\n"
        'Return JSON only: {"tight":"...","standard":"...","expanded":"..."}'
    )


def parse_llm_variants(
    raw: str, fallback: str, *, target_lang: str, window_s: float = 2.0
) -> list[DialogueVariant]:
    payload = _extract_json(raw)
    variants = []
    for kind in ("tight", "standard", "expanded"):
        text = _clean(str((payload or {}).get(kind) or ""))
        if text:
            variants.append(DialogueVariant(kind, text))
    if len(variants) < 2:
        return generate_rule_variants(fallback, window_s=window_s, target_lang=target_lang)
    if not any(item.kind == "standard" for item in variants):
        variants.append(DialogueVariant("standard", _clean(fallback)))
    return variants


def request_llm_variants(
    translator, text: str, *, window_s: float, speaker: str = "", target_lang: str
) -> list[DialogueVariant]:
    prompt = llm_variant_prompt(text, window_s=window_s, speaker=speaker, target_lang=target_lang)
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
        parsed = parse_llm_variants(raw, text, target_lang=target_lang, window_s=window_s)
        if parsed:
            return parsed
    return generate_rule_variants(text, window_s=window_s, target_lang=target_lang)


def _tighten(text: str, window_s: float, *, target_lang: str) -> str:
    # Per-language rewrite tables removed -- ISSUES/ISSUE-104 tracks the
    # LLM-based dynamic replacement. Returns text unchanged for now.
    return text


def _expand(text: str, window_s: float, *, target_lang: str) -> str:
    # Same as _tighten: tables removed, abstains until the LLM path lands.
    return text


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
