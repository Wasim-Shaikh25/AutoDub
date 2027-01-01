"""LLM rewrite-to-window text fitting — ISSUE-104 draft (not wired in).

Replaces the deleted English-only fitting tables behind
``translate/base.py``'s ``compress_target_text`` / ``expand_target_text`` /
``condense_to_window`` and ``sync/variants.py``'s ``_tighten`` / ``_expand``
(``_TEXT_FIT_RULES``, ``FILLER``/``PROTECTED``, ``STOCK_TAILS``,
``EXPAND_MARKERS``, ``EXPAND_MAP``): instead of swapping fixed words, the shared
LLM adapter rewrites the line in the *target* language to fit the speaking
window, preserving meaning, named entities, and numbers.

Contract and safety:

- ``(text, target_seconds, lang, adapter, mode) -> str`` with
  ``mode in {"compress", "expand", "condense"}``:

  - ``compress`` — harder rewrite for a line too long for its window
    (Stage 5 ``rewrite_concise`` fallback path / ``compress_target_text``).
  - ``expand`` — slightly fuller natural phrasing for a too-short line
    (``rewrite_fuller`` / ``expand_target_text``).
  - ``condense`` — light, non-destructive tighten (Stage 4 ``condense_to_window``).

- Returns the input string **unchanged** on any failure: ``adapter=None``,
  adapter exception, malformed/empty response, or a rewrite that fails
  validation (no letters, drops a digit group from the original, or blows past
  the length guard). Word budget comes from the existing
  ``translate.base.target_word_budget``.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-104/llm_text_fit.py``
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autodub.translate.base import target_word_budget  # noqa: E402

logger = logging.getLogger(__name__)

MODES = ("compress", "expand", "condense")
_MAX_OUT_CHARS = 1200
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_DIGITS_RE = re.compile(r"\d+")

_SYSTEM_PROMPT = (
    "You rewrite dub dialogue to fit a speaking window, in any language. You "
    "return only the rewritten line — strict JSON, no commentary."
)

_TASKS = {
    "compress": (
        "Rewrite the {lang} line more concisely to fit a {seconds:.2f}s speaking "
        "window (~{budget} words). Keep the meaning, emotion, and character voice; "
        "drop what a speaker would naturally drop."
    ),
    "expand": (
        "The {lang} line is too short for a {seconds:.2f}s speaking window. "
        "Rewrite it slightly fuller in natural conversational {lang} (~{budget} "
        "words) so it matches the speaker's mouth movement — never filler nonsense."
    ),
    "condense": (
        "Lightly tighten the {lang} line toward ~{budget} words for a "
        "{seconds:.2f}s window: drop discourse fillers and contract phrasing, but "
        "keep every content word and the register. Minimal edits only."
    ),
}


def _numbers_preserved(original: str, rewritten: str) -> bool:
    for group in set(_DIGITS_RE.findall(original)):
        if group not in rewritten:
            return False
    return True


def _valid_rewrite(original: str, rewritten: str, mode: str) -> bool:
    if not rewritten or not _LETTER_RE.search(rewritten):
        return False
    if len(rewritten) > _MAX_OUT_CHARS:
        return False
    if not _numbers_preserved(original, rewritten):
        return False
    if mode in {"compress", "condense"} and len(rewritten) > len(original) * 1.2 + 20:
        return False  # a "shorter" rewrite that grew is worse than the input
    if mode == "expand" and len(rewritten) < len(original) * 0.6:
        return False  # an "expanded" rewrite that collapsed is worse than the input
    return True


def fit_text_to_window(
    text: str,
    target_seconds: float,
    lang: str,
    adapter,
    mode: str = "compress",
) -> str:
    """Rewrite ``text`` to fit a ``target_seconds`` dub window via the LLM adapter.

    Language-agnostic replacement for the removed English fitting tables. The
    input is returned untouched whenever the adapter cannot produce a validated
    rewrite — the deterministic no-op behavior the cleaned-up functions keep
    today.
    """
    original = (text or "").strip()
    if not original or adapter is None or mode not in MODES:
        return text
    budget = target_word_budget(target_seconds)
    task = _TASKS[mode].format(lang=lang or "the target language",
                               seconds=float(target_seconds or 0.0), budget=budget)
    prompt = (
        f"{task}\n"
        "Preserve all named entities and numbers exactly as written. "
        "Return only the rewritten line as strict JSON: "
        '{"text": "<rewritten line>"}\n'
        f"Line: {original}"
    )
    try:
        payload = adapter.complete_json(prompt, system=_SYSTEM_PROMPT, temperature=0.2)
    except Exception as exc:  # noqa: BLE001 — fitting must never break the stage
        logger.info("LLM text-fit rewrite unavailable (%s)", exc)
        return text
    rewritten = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
    if _valid_rewrite(original, rewritten, mode):
        return rewritten
    if rewritten:
        logger.info("Rejected LLM text-fit rewrite (validation failed): %s", rewritten[:160])
    return text


def compress_target_text_llm(text: str, duration_s: float, *, target_lang: str, adapter) -> str:
    """``compress_target_text`` signature-shape, LLM-backed."""
    return fit_text_to_window(text, duration_s, target_lang, adapter, "compress")


def expand_target_text_llm(
    text: str, duration_s: float, words_per_second: float = 2.5, *, target_lang: str, adapter
) -> str:
    """``expand_target_text`` signature-shape, LLM-backed (rate arg kept for parity)."""
    return fit_text_to_window(text, duration_s, target_lang, adapter, "expand")


def condense_to_window_llm(
    text: str,
    duration_s: float,
    *,
    words_per_second: float | None = None,
    target_lang: str,
    adapter,
) -> str:
    """``condense_to_window`` signature-shape, LLM-backed."""
    return fit_text_to_window(text, duration_s, target_lang, adapter, "condense")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_104 import _StubAdapter  # noqa: E402

    stub = _StubAdapter([("Line:", {"text": "Run, now."})])
    out = fit_text_to_window("You need to run away right now, hurry!", 1.2, "en", stub, "compress")
    assert out == "Run, now."

    keep_nums = _StubAdapter([("Line:", {"text": "See you at 7."})])
    out = fit_text_to_window("Meet me at 7 pm sharp okay", 2.0, "en", keep_nums, "condense")
    assert "7" in out
    drop_nums = _StubAdapter([("Line:", {"text": "See you later."})])
    out = fit_text_to_window("Meet me at 7 pm sharp okay", 2.0, "en", drop_nums, "condense")
    assert out == "Meet me at 7 pm sharp okay"  # number dropped → input returned
    assert fit_text_to_window("hi", 1.0, "en", None, "compress") == "hi"
    print("llm_text_fit self-test OK")
