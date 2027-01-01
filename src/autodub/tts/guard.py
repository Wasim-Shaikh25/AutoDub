"""Runaway / hallucination guards for Stage 5 TTS clips."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Conversational English sits around 0.25–0.45 s/word. Use the middle of that
# band, with a floor so one-word names still have a realistic expected length.
SEC_PER_WORD = 0.35
SEC_PER_WORD_MIN = 0.25
SEC_PER_WORD_MAX = 0.45
EXPECTED_FLOOR_S = 0.80
RUNAWAY_EXPECTED_MULT = 2.2
RUNAWAY_WINDOW_MULT = 1.8
SHORT_PHRASE_WORDS = 6
SHORT_PHRASE_OVERHANG_S = 2.5
MAX_GUARD_RETRIES = 2

# Word = a run of letters/digits in any script; apostrophes join contractions.
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_SPACE_RE = re.compile(r"\s+")
_REPEAT_PUNCT_RE = re.compile(r"([!?.,;:])\1+")


@dataclass
class TakeScore:
    path: str
    duration: float
    runaway: bool
    expected: float
    window: float
    text: str
    attempt: int = 0

    @property
    def rank(self) -> tuple:
        """Lower is better: clean takes first, then closest fit, then shorter."""
        target = min(max(self.window, 0.4), max(self.expected * 1.25, self.window * 0.75))
        fit = abs(self.duration - target)
        too_short = 1 if self.duration < max(0.18, self.expected * 0.35) else 0
        return (1 if self.runaway else 0, too_short, fit, self.duration)


def spoken_word_count(text: str) -> int:
    words = _WORD_RE.findall(text or "")
    if words:
        return len(words)
    tokens = [tok for tok in (text or "").split() if tok.strip(".,!?;:\"'")]
    return max(1, len(tokens))


def expected_spoken_duration(text: str, *, seconds_per_word: float = SEC_PER_WORD) -> float:
    words = spoken_word_count(text)
    rate = min(SEC_PER_WORD_MAX, max(SEC_PER_WORD_MIN, float(seconds_per_word)))
    chars = len(re.sub(r"\s+", "", text or ""))
    by_words = words * rate
    by_chars = chars / 14.5 if chars else 0.0
    expected = max(by_words, min(by_chars, by_words * 1.35) if by_chars else by_words)
    return float(max(EXPECTED_FLOOR_S, expected))


def is_runaway_clip(duration: float, text: str, window_duration: float) -> bool:
    """True when a generated clip is wildly longer than the words or the picture window."""
    dur = max(0.0, float(duration))
    window = max(0.04, float(window_duration))
    expected = expected_spoken_duration(text)
    words = spoken_word_count(text)
    if dur > max(RUNAWAY_EXPECTED_MULT * expected, RUNAWAY_WINDOW_MULT * window):
        return True
    if words <= SHORT_PHRASE_WORDS and dur > window + SHORT_PHRASE_OVERHANG_S:
        return True
    if dur > expected * 2.8 and dur > window + 1.5:
        return True
    # A take far shorter than the words is a failed render, not a fast line.
    if expected >= 0.35 and dur < max(0.12, 0.35 * expected):
        return True
    return False


def clean_tts_punctuation(text: str) -> str:
    cleaned = _SPACE_RE.sub(" ", (text or "").strip())
    cleaned = _REPEAT_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("…", ".")
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def tighter_tts_params(
    *,
    exaggeration: float,
    cfg_weight: float,
    attempt: int,
    temperature: float | None = None,
) -> dict:
    """Retry knobs: higher CFG, slightly lower exaggeration/temperature."""
    step = max(1, int(attempt))
    cfg = min(0.90, float(cfg_weight) + 0.15 * step)
    exag = max(0.22, float(exaggeration) - 0.12 * step)
    temp = 0.70 if temperature is None else float(temperature)
    temp = max(0.45, temp - 0.12 * step)
    return {
        "exaggeration": exag,
        "cfg_weight": cfg,
        "temperature": temp,
    }


def pick_best_take(takes: list[TakeScore]) -> TakeScore:
    if not takes:
        raise ValueError("pick_best_take requires at least one take")
    return sorted(takes, key=lambda item: item.rank)[0]


def score_take(
    *,
    path: str,
    duration: float,
    text: str,
    window: float,
    attempt: int = 0,
) -> TakeScore:
    return TakeScore(
        path=path,
        duration=float(duration),
        runaway=is_runaway_clip(duration, text, window),
        expected=expected_spoken_duration(text),
        window=float(window),
        text=text,
        attempt=int(attempt),
    )
