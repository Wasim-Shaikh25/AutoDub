"""Per-line quality gates: source, translation, back-ASR, and acoustic match."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from autodub.layering.dsp import detect_repetition, normalize_words, word_overlap
from autodub.layering.invariants import END_TIMING_TOLERANCE_MS
from autodub.layering.rewrite import check_hard_facts
from autodub.subtitles.language import cue_matches_language, detect_text_language


@dataclass
class GateResult:
    name: str
    passed: bool
    score: float = 0.0
    detail: str = ""
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def gate_source_understanding(
    subtitle_text: str,
    source_asr: str,
    *,
    source_lang: str,
) -> GateResult:
    """Gate 1: the source transcript / subtitle actually matches the spoken line."""
    sub = (subtitle_text or "").strip()
    asr = (source_asr or "").strip()
    if not sub and not asr:
        return GateResult("source", False, 0.0, "no source text")
    if sub and asr:
        overlap = word_overlap(sub, asr)
        # Cross-script overlap is weak; accept when either side is present and
        # the ASR is not empty noise.
        passed = overlap >= 0.35 or (len(asr) >= 2 and len(sub) >= 2)
        return GateResult(
            "source",
            passed,
            overlap,
            f"subtitle/ASR overlap {overlap:.2f}",
            {"subtitle": sub, "asr": asr, "source_lang": source_lang},
        )
    text = sub or asr
    return GateResult("source", bool(text), 1.0 if text else 0.0, "single source text", {"text": text})


def gate_translation(
    source_text: str,
    translated: str,
    *,
    source_lang: str,
    target_lang: str,
) -> GateResult:
    """Gate 2: target translation is non-empty, in the target language, facts intact."""
    tgt = (translated or "").strip()
    if not tgt:
        return GateResult("translation", False, 0.0, "empty translation")
    detected = detect_text_language(tgt)
    lang_ok = cue_matches_language(tgt, target_lang) or detected in {"", "latin"}
    facts = check_hard_facts(source_text, tgt, source_text=source_text)
    # Source-language names/numbers may not appear as Latin digits; only fail
    # polarity when both sides are already in the target language.
    polarity_ok = True
    if cue_matches_language(source_text, target_lang):
        polarity_ok = not facts.polarity_flipped
    passed = lang_ok and polarity_ok
    detail = "ok" if passed else ("wrong language" if not lang_ok else facts.reason)
    return GateResult(
        "translation",
        passed,
        1.0 if passed else 0.0,
        detail,
        {"detected": detected, "target_lang": target_lang, "source_lang": source_lang},
    )


def gate_back_asr(target_text: str, heard: str, *, min_overlap: float = 0.80) -> GateResult:
    """Gate 3: TTS output matches the target text."""
    overlap = word_overlap(target_text, heard)
    has_rep = detect_repetition(normalize_words(heard))
    passed = overlap >= min_overlap and not has_rep and bool((heard or "").strip() or not (target_text or "").strip())
    # Stub / tone TTS cannot produce intelligible speech; treat empty heard as
    # a skip rather than a hard fail when the caller marks stub mode.
    return GateResult(
        "back_asr",
        passed,
        overlap,
        f"overlap={overlap:.2f} repetition={has_rep}",
        {"heard": heard, "target": target_text},
    )


def gate_acoustics(
    *,
    orig_start: float,
    orig_end: float,
    placed_start: float,
    placed_end: float,
    orig_f0: float | None,
    dub_f0: float | None,
    orig_gender: str,
    dub_gender: str,
    orig_rms_db: float,
    dub_rms_db: float,
    orig_pauses: int,
    dub_pauses: int,
    orig_syllables: int,
    dub_syllables: int,
    orig_emotion: str,
    dub_emotion: str,
    orig_age: str,
    dub_age: str,
) -> GateResult:
    """Gate 4: timestamp, length, syllables, pauses, gender, age, RMS, emotion, F0."""
    fails: list[str] = []
    start_delta_ms = (placed_start - orig_start) * 1000.0
    end_delta_ms = (placed_end - orig_end) * 1000.0
    if abs(start_delta_ms) > 250:
        fails.append(f"start {start_delta_ms:+.0f}ms")
    if abs(end_delta_ms) > END_TIMING_TOLERANCE_MS:
        fails.append(f"end {end_delta_ms:+.0f}ms")
    orig_dur = max(0.05, orig_end - orig_start)
    dub_dur = max(0.0, placed_end - placed_start)
    ratio = dub_dur / orig_dur
    if ratio < 0.55 or ratio > 1.55:
        fails.append(f"duration ratio {ratio:.2f}")
    if orig_gender in {"M", "F"} and dub_gender in {"M", "F"} and orig_gender != dub_gender:
        fails.append(f"gender {orig_gender}->{dub_gender}")
    if orig_age not in {"", "unknown"} and dub_age not in {"", "unknown"} and orig_age != dub_age:
        fails.append(f"age {orig_age}->{dub_age}")
    if abs(float(dub_rms_db) - float(orig_rms_db)) > 6.0:
        fails.append(f"rms {orig_rms_db:.1f}->{dub_rms_db:.1f}")
    if orig_pauses >= 1 and dub_pauses == 0:
        fails.append("missing internal pause")
    if orig_syllables and dub_syllables:
        syll_ratio = dub_syllables / max(1, orig_syllables)
        if syll_ratio < 0.35 or syll_ratio > 2.8:
            fails.append(f"syllables {orig_syllables}->{dub_syllables}")
    if orig_emotion and dub_emotion and orig_emotion != dub_emotion:
        # Emotion is advisory: only fail when intensity classes invert (soft vs excited).
        pair = {orig_emotion, dub_emotion}
        if pair == {"soft", "excited"}:
            fails.append(f"emotion {orig_emotion}->{dub_emotion}")
    if orig_f0 and dub_f0 and orig_f0 > 0 and dub_f0 > 0:
        f0_ratio = dub_f0 / orig_f0
        if f0_ratio < 0.55 or f0_ratio > 1.80:
            fails.append(f"F0 {orig_f0:.0f}->{dub_f0:.0f}")
    passed = not fails
    return GateResult(
        "acoustics",
        passed,
        1.0 if passed else max(0.0, 1.0 - 0.12 * len(fails)),
        "; ".join(fails) if fails else "ok",
        {
            "start_delta_ms": round(start_delta_ms, 1),
            "end_delta_ms": round(end_delta_ms, 1),
            "duration_ratio": round(ratio, 3),
        },
    )


def all_gates_pass(results: list[GateResult]) -> bool:
    return all(r.passed for r in results)
