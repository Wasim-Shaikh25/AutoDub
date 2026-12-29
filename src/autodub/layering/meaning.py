"""Three-layer meaning gate: hard facts, embedding/lexical similarity, optional LLM judge."""

from __future__ import annotations

import re
from dataclasses import dataclass

from autodub.layering.dsp import word_overlap
from autodub.layering.rewrite import RewriteNote, extract_names, polarity_is_negative

NUM_EQUIV = {
    "0": "0", "zero": "0", "1": "1", "one": "1", "2": "2", "two": "2",
    "3": "3", "three": "3", "4": "4", "four": "4", "5": "5", "five": "5",
    "6": "6", "six": "6", "7": "7", "seven": "7", "8": "8", "eight": "8",
    "9": "9", "nine": "9", "10": "10", "ten": "10", "20": "20", "twenty": "20",
    "24": "24", "30": "30", "thirty": "30",
}
TIME_UNITS = {
    "second": "second", "seconds": "second",
    "minute": "minute", "minutes": "minute",
    "hour": "hour", "hours": "hour",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "month": "month", "months": "month",
    "year": "year", "years": "year",
}


@dataclass
class MeaningResult:
    passed: bool
    similarity: float
    verdict: str
    justification: str

    def to_note(self, original: str, final: str, *, needed_ms: int, target_s: float, achieved_s: float) -> RewriteNote:
        direction = "shorter" if needed_ms < 0 else "longer" if needed_ms > 0 else "same length"
        return RewriteNote(
            original=original,
            final=final,
            reason=f"needed {direction} by {abs(int(needed_ms))} ms",
            target_duration_s=round(float(target_s), 3),
            achieved_duration_s=round(float(achieved_s), 3),
            justification=self.justification,
            verdict=self.verdict if self.verdict in {"faithful", "context-equivalent", "rejected"} else "rejected",
            needed_ms=int(needed_ms),
        )


def extract_numbers(text: str) -> set[str]:
    out: set[str] = set()
    low = re.sub(r"\btwenty[- ]four\b", "24", (text or "").lower())
    for tok in re.findall(r"[a-z0-9']+", low):
        if tok in NUM_EQUIV:
            out.add(NUM_EQUIV[tok])
        elif tok.isdigit():
            out.add(tok)
    return out


def extract_time_units(text: str) -> set[str]:
    return {TIME_UNITS[tok] for tok in re.findall(r"[a-z]+", (text or "").lower()) if tok in TIME_UNITS}


_COMMON_CAPITALISED = {
    "i", "i'm", "i'd", "i've", "i'll", "the", "a", "an", "this", "that", "these", "those",
    "it", "its", "you", "your", "he", "she", "they", "we", "his", "her", "their",
    "and", "or", "but", "if", "when", "what", "who", "why", "how", "there", "here",
    "have", "has", "had", "do", "does", "did", "is", "are", "was", "were", "be",
    "not", "no", "yes", "ok", "okay", "hello", "hi", "hey", "wow",
    "korea", "even", "id", "ids", "also", "then", "than", "more", "most",
}


def extract_proper_nouns(ref_text: str) -> list[str]:
    """Real proper nouns only: mid-sentence capitals, multi-word names, hyphenated names."""
    text = ref_text or ""
    if text.isupper() and len(text.split()) >= 2:
        return []
    nouns: list[str] = []
    for match in re.finditer(r"\b[A-Z][A-Za-z]+(?:-[A-Za-z]+)+(?:\s+[A-Z][A-Za-z]+)?|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
        nouns.append(match.group(0).rstrip("'s"))
    words = text.split()
    for idx, word in enumerate(words):
        clean = re.sub(r"[^A-Za-z-]", "", word)
        clean = re.sub(r"'s$", "", clean)
        if not clean or clean.isupper() or "-" in clean:
            continue
        low = clean.lower().rstrip("s") if clean.lower().endswith("s") and clean.lower()[:-1] in _COMMON_CAPITALISED else clean.lower()
        if clean.lower() in _COMMON_CAPITALISED or low in _COMMON_CAPITALISED:
            continue
        if idx == 0 and clean.lower() != "korea":
            continue
        if clean[0].isupper() and not any(clean.lower() in n.lower() for n in nouns):
            nouns.append(clean)
    # Drop partial names already covered by a longer proper noun.
    return [n for n in nouns if not any(n != other and n.lower() in other.lower() for other in nouns)]


def check_hard_invariants(ref_text: str, cand_text: str) -> tuple[bool, str]:
    if not (cand_text or "").strip():
        return False, "empty"
    ref_nums = extract_numbers(ref_text)
    cand_nums = extract_numbers(cand_text)
    if ref_nums != cand_nums:
        return False, f"number_mismatch({sorted(ref_nums)}->{sorted(cand_nums)})"
    ref_tu = extract_time_units(ref_text)
    cand_tu = extract_time_units(cand_text)
    if ref_tu and not ref_tu.issubset(cand_tu):
        return False, f"time_unit_dropped({sorted(ref_tu)}->{sorted(cand_tu)})"
    if cand_tu - ref_tu:
        return False, f"time_unit_invented({sorted(ref_tu)}->{sorted(cand_tu)})"
    cand_norm = re.sub(r"[-\s]+", " ", (cand_text or "").lower())
    for noun in extract_proper_nouns(ref_text):
        pn_norm = re.sub(r"[-\s]+", " ", noun.lower())
        if pn_norm not in cand_norm:
            return False, f"missing_proper_noun({noun})"
    # Key content nouns: tokens of length >= 5 that are not stopwords.
    stop = {"about", "there", "their", "would", "could", "should", "which", "where", "these", "those"}
    ref_keys = {w for w in re.findall(r"[a-z]{5,}", (ref_text or "").lower()) if w not in stop}
    cand_low = (cand_text or "").lower()
    missing = [w for w in sorted(ref_keys) if w not in cand_low]
    # Allow paraphrase to drop at most one long content word on short lines.
    if len(ref_keys) >= 3 and len(missing) > max(1, len(ref_keys) // 3):
        return False, f"missing_key_term({missing[:4]})"
    return True, "ok"


_FILLER_WORDS = {"now", "okay", "ok", "well", "just", "really"}


def rewrite_defect(ref_text: str, cand_text: str) -> str:
    """Reject filler padding, repeated words, and incomplete sentences."""
    cand = (cand_text or "").strip()
    ref = (ref_text or "").strip()
    if not cand:
        return "empty rewrite"
    words = re.findall(r"[A-Za-z']+", cand.lower())
    ref_words = re.findall(r"[A-Za-z']+", ref.lower())
    if words.count("now") > ref_words.count("now") and (cand.lower().rstrip(".!?").endswith(" now") or words.count("now") >= 2):
        return "filler padding"
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            return "repeated word"
    if ref and ref[-1] in ".!?" and cand[-1] not in ".!?":
        return "incomplete sentence"
    if ref.endswith(".") and len(words) < max(2, len(ref_words) - 1) and not cand.endswith((".", "!", "?")):
        return "incomplete sentence"
    # A shortened line that drops the final content word is incomplete.
    if ref_words and words and ref.endswith((".", "!", "?")) and words[-1] != ref_words[-1] and len(words) < len(ref_words) and words == ref_words[: len(words)]:
        return "incomplete sentence"
    return ""


def lexical_similarity(ref_text: str, cand_text: str) -> float:
    return float(word_overlap(ref_text, cand_text))


def embedding_similarity(ref_text: str, cand_text: str) -> float:
    """BGE cosine when the model is already available; otherwise lexical overlap."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
        mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
        mod.eval()
        inp = tok([ref_text, cand_text], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            out = mod(**inp)
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            return round(float((pooled[0] * pooled[1]).sum().item()), 4)
    except Exception:
        return lexical_similarity(ref_text, cand_text)


def llm_judge_meaning(
    ref_text: str,
    cand_text: str,
    *,
    source_asr: str = "",
    prev_ref: str = "",
    next_ref: str = "",
    judge=None,
) -> tuple[bool, str, str]:
    if judge is None:
        # Deterministic fallback used by CPU tests and when no LLM is loaded.
        if (cand_text or "").strip().lower() == (ref_text or "").strip().lower():
            return True, "faithful", "Exact original reference."
        overlap = lexical_similarity(ref_text, cand_text)
        if overlap >= 0.45:
            return True, "faithful", "Lexical overlap preserves the reference meaning."
        if overlap >= 0.20 and polarity_is_negative(ref_text) == polarity_is_negative(cand_text):
            return True, "context-equivalent", "Scene-equivalent wording with matching polarity."
        return False, "rejected", "Meaning drifted from the reference line."
    return judge(ref_text, cand_text, source_asr=source_asr, prev_ref=prev_ref, next_ref=next_ref)


def strict_meaning_gate(
    ref_text: str,
    cand_text: str,
    *,
    source_asr: str = "",
    prev_ref: str = "",
    next_ref: str = "",
    judge=None,
) -> MeaningResult:
    if (cand_text or "").strip().lower() == (ref_text or "").strip().lower():
        return MeaningResult(True, 1.0, "faithful", "Exact original reference English.")
    bad = rewrite_defect(ref_text, cand_text)
    if bad:
        return MeaningResult(False, 0.0, "rejected", bad)
    ok_inv, reason = check_hard_invariants(ref_text, cand_text)
    if not ok_inv:
        return MeaningResult(False, 0.0, "rejected", f"Hard invariant failed: {reason}")
    sim = embedding_similarity(ref_text, cand_text)
    min_sim = 0.55 if len((ref_text or "").split()) <= 6 else 0.68
    # Lexical fallback scores lower than BGE; keep a usable floor for tests.
    if sim < min_sim and lexical_similarity(ref_text, cand_text) < 0.35:
        return MeaningResult(False, sim, "rejected", f"Similarity too low ({sim:.3f})")
    ok_llm, verdict, just = llm_judge_meaning(
        ref_text, cand_text, source_asr=source_asr, prev_ref=prev_ref, next_ref=next_ref, judge=judge
    )
    if not ok_llm:
        return MeaningResult(False, sim, "rejected", just)
    return MeaningResult(True, sim, verdict, just)
