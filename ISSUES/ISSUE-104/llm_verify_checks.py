"""LLM verify-layer checks replacing ``translate/verify.py``'s removed gates — ISSUE-104 draft.

Covers the three language-keyed checks the cleanup deleted:

- ``check_meta_chatter`` — replaces the ``_META_RE``/``_is_sure_meta``/parenthetical-note
  patterns (reason ``meta_chatter``): "Sure, here is…" prefaces, translator notes,
  "(from Korean)" asides, markdown/bullet formatting in candidate dialogue.
- ``check_source_language_leak`` — replaces ``SOURCE_SCRIPT_RULES`` and the
  ``detect_text_language``-backed source check (reasons ``source_language`` /
  ``source_script_leak``): candidate text still written in the source language.
- ``check_literal_gloss`` — replaces the English function-word literal-gloss check
  (``looks_awkward_english``, reason ``literal``): word-for-word NLLB output that
  mirrors source order instead of reading as natural target-language dialogue.

Also ships ``is_bare_interjection`` — the LLM path of the deleted
``_is_interjection`` (the ``INTERJECTION_WORDS`` no-adapter fallback is gone for
good; with no adapter this now abstains to ``False`` = "not a bare interjection",
the stricter/safer side, same as the old LLM-failure path).

Each check follows the same contract::

    (source_text, candidate, source_lang, target_lang, adapter)
        -> {"check": <name>, "verdict": "pass"|"fail"|"abstain", "reason": <str>}

``"abstain"`` means the adapter was missing, failed, or answered unparseably —
the caller keeps its own honest-abstention semantics (the deterministic
structural checks in ``verify.py`` still run regardless; these only replace the
*language-keyed* ones).

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-104/llm_verify_checks.py``
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You audit a single candidate dub line for a translation pipeline, in any "
    "language pair. You answer strict JSON only."
)

_JSON_INSTRUCTION = (
    'Return strict JSON only: {"violation": <true|false>, "reason": "<short reason>"}'
)

_QUESTIONS = {
    "meta_chatter": (
        "A dub candidate must contain ONLY speakable dialogue. Does the candidate "
        "contain translator/meta commentary instead of — or wrapped around — the "
        "dialogue: prefaces like \"Sure, here is the translation\", refusals or "
        "\"as an AI\" asides, translator's notes, parenthetical clarifications like "
        "\"(literally …)\" or \"(from {source_lang})\", markdown bullets or list "
        "formatting? A line that merely starts with \"sure\" as real dialogue is fine."
    ),
    "source_language_leak": (
        "The dub's target language is {target_lang}. Is the candidate still written "
        "in the source language {source_lang} instead of {target_lang}? Lone proper "
        "nouns, names, or single loanwords inside {target_lang} text do not count."
    ),
    "literal_gloss": (
        "Does the {target_lang} candidate read as a word-for-word gloss of the "
        "{source_lang} source — mirroring source word order and content tokens "
        "one-to-one without natural {target_lang} function words or idiomatic "
        "phrasing — rather than fluent spoken {target_lang}?"
    ),
    "fact_preservation": (
        "Does the {target_lang} candidate preserve every FACT in the "
        "{source_lang} source — named entities, numbers, kinship/relationship "
        "terms, negations, and stated events? A fluent paraphrase that keeps the "
        "same facts is fine; flag a swap (\"cause of death\"->\"relationship\", "
        "\"daughter\"->\"son\"), a dropped fact, or an invented fact not in the "
        "source. Style or wording differences are not violations."
    ),
}

CHECK_NAMES = tuple(_QUESTIONS)


def _run_check(
    check: str,
    source_text: str,
    candidate: str,
    source_lang: str,
    target_lang: str,
    adapter,
) -> dict:
    result = {"check": check, "verdict": "abstain", "reason": ""}
    if adapter is None:
        result["reason"] = "no_adapter"
        return result
    question = _QUESTIONS[check].format(
        source_lang=source_lang or "the source language",
        target_lang=target_lang or "the target language",
    )
    prompt = (
        f"{question}\n\n"
        f"Source ({source_lang or 'unknown'}): {source_text or '(none)'}\n"
        f"Candidate: {candidate or '(empty)'}\n"
        f"{_JSON_INSTRUCTION}"
    )
    try:
        payload = adapter.complete_json(prompt, system=_SYSTEM_PROMPT, temperature=0.0)
    except Exception as exc:  # noqa: BLE001 — optional check must never crash the gate
        logger.info("LLM verify check %s unavailable (%s)", check, exc)
        result["reason"] = "adapter_failure"
        return result
    if not isinstance(payload, dict) or "violation" not in payload:
        result["reason"] = "malformed_response"
        return result
    result["verdict"] = "fail" if payload.get("violation") else "pass"
    result["reason"] = str(payload.get("reason") or "")[:200]
    return result


def check_meta_chatter(
    source_text: str, candidate: str, source_lang: str, target_lang: str, adapter
) -> dict:
    """Fail when the candidate carries meta commentary instead of clean dialogue."""
    return _run_check("meta_chatter", source_text, candidate, source_lang, target_lang, adapter)


def check_source_language_leak(
    source_text: str, candidate: str, source_lang: str, target_lang: str, adapter
) -> dict:
    """Fail when the candidate is still written in the source language."""
    return _run_check("source_language_leak", source_text, candidate, source_lang, target_lang, adapter)


def check_literal_gloss(
    source_text: str, candidate: str, source_lang: str, target_lang: str, adapter
) -> dict:
    """Fail when the candidate is a word-for-word gloss, not natural target dialogue."""
    return _run_check("literal_gloss", source_text, candidate, source_lang, target_lang, adapter)


def check_fact_preservation(
    source_text: str, candidate: str, source_lang: str, target_lang: str, adapter
) -> dict:
    """Fail when the candidate swaps, drops, or invents a source fact.

    Replaces the deleted layer_pipeline fact gate (``_FACT_GROUPS`` — the
    \"cause of death\"->\"relationship\" class of swaps) with a semantic check:
    no fixed fact-groups list needed, the LLM diffs the facts directly.
    """
    return _run_check("fact_preservation", source_text, candidate, source_lang, target_lang, adapter)


def run_verify_checks(
    source_text: str, candidate: str, source_lang: str, target_lang: str, adapter
) -> list[dict]:
    """Run all replacement checks in ``translate/verify.py`` order."""
    return [
        check_meta_chatter(source_text, candidate, source_lang, target_lang, adapter),
        check_source_language_leak(source_text, candidate, source_lang, target_lang, adapter),
        check_literal_gloss(source_text, candidate, source_lang, target_lang, adapter),
        check_fact_preservation(source_text, candidate, source_lang, target_lang, adapter),
    ]


_INTERJECTION_SYSTEM_PROMPT = (
    "You judge whether a short line of dialogue is a bare interjection/exclamation "
    "(like \"No, no, no!\" or \"Wait!\") with no other content, in any language."
)


def is_bare_interjection(text: str, adapter) -> bool:
    """LLM replacement for verify.py's deleted ``_is_interjection``.

    ``True`` only when the adapter confirms a bare interjection. Any failure or
    ``adapter=None`` returns ``False`` — the line keeps being gated as real
    content (the stricter side), matching the old LLM-failure path; the removed
    ``INTERJECTION_WORDS`` fallback is not reintroduced.
    """
    stripped = (text or "").strip()
    if not stripped or adapter is None:
        return False
    try:
        result = adapter.complete_json(
            f'Is this line a bare interjection with no other content? Line: "{stripped}"\n'
            'Return strict JSON only: {"is_interjection": true or false}',
            system=_INTERJECTION_SYSTEM_PROMPT,
            temperature=0.0,
        )
    except Exception:  # noqa: BLE001 — optional check, never fatal to verification
        return False
    if not result:
        return False
    return bool(result.get("is_interjection"))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_104 import _StubAdapter  # noqa: E402

    chatty = _StubAdapter([("meta commentary", {"violation": True, "reason": "preface"})])
    res = check_meta_chatter("안녕", "Sure, here is the translation: Hello", "ko", "en", chatty)
    assert res == {"check": "meta_chatter", "verdict": "fail", "reason": "preface"}

    clean = _StubAdapter([("", {"violation": False, "reason": ""})])
    res = check_source_language_leak("안녕하세요", "Hello there", "ko", "en", clean)
    assert res["verdict"] == "pass"
    abstained = check_literal_gloss("x", "y", "ko", "en", None)
    assert abstained["verdict"] == "abstain" and abstained["reason"] == "no_adapter"

    tri = _StubAdapter([("", {"violation": False, "reason": "ok"})])
    checks = run_verify_checks("네", "Yes", "ko", "en", tri)
    assert [c["check"] for c in checks] == list(CHECK_NAMES)
    assert all(c["verdict"] == "pass" for c in checks)

    interj = _StubAdapter([("bare interjection", {"is_interjection": True})])
    assert is_bare_interjection("No, no, no!", interj) is True
    assert is_bare_interjection("No, no, no!", None) is False
    print("llm_verify_checks self-test OK")
