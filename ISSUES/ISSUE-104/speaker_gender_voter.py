"""Text-evidence gender voter via LLM — ISSUE-104 draft (not wired in).

Replaces ``audio/speaker_evidence.py``'s deleted ``KINSHIP_TERMS`` Korean address
terms behind ``text_gender_votes(texts, lang)``: instead of two fixed regexes that
only ever fired for Korean, the shared LLM adapter reads the speaker's own lines
in *any* language and judges whether their words carry evidence about the
speaker's own gender — vocative/kinship address terms (who says them reveals the
speaker: e.g. Korean "오빠"/"언니" are said *to* older male/female siblings, so the
speaker is the other gender), gendered pronouns, self-references, grammatical
gender. Mirrors ``audio/speaker_age.py``'s ``llm_text_age_votes`` shape.

Contract and safety:

- ``(speaker_lines: list[str], source_lang, adapter) -> {"male": int, "female":
  int, "neutral": int}`` — a per-line evidence tally, the same signal the old
  ``(female_hits, male_hits)`` counter fed ``fuse_speaker_gender`` (``male``/
  ``female`` here are hit counts; the porting call site maps them onto its
  ``Vote("text", …)`` weights exactly like the current ``min(3.0, hits)`` line).
- ``adapter=None``, an adapter exception, a malformed response, or no usable
  lines abstains to all zeros — the same "text channel contributes no evidence"
  behavior the pipeline has today.
- Lines are capped (``MAX_LINES``) and empties skipped, mirroring
  ``llm_text_age_votes``'s excerpt bounds.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-104/speaker_gender_voter.py``
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autodub.languages import normalize_lang  # noqa: E402

logger = logging.getLogger(__name__)

MAX_LINES = 16
_EVIDENCE = {"male", "female", "neutral"}

_SYSTEM_PROMPT = (
    "You infer a fictional speaker's own gender from their dialogue lines, in any "
    "language. You read the actual words — vocative address terms, kinship terms, "
    "honorifics, pronouns, self-references — rather than matching a fixed word list."
)


def _build_prompt(lines: list[tuple[int, str]], source_lang: str) -> str:
    fmt = "\n".join(f"[{idx}] {text}" for idx, text in lines)
    lang = (normalize_lang(source_lang) or "").strip() or "an unknown language"
    return (
        f"The numbered lines below are ALL spoken by ONE character, in {lang}. "
        "Decide, per line, whether its words carry evidence about the SPEAKER's own "
        "gender — for example kinship/address terms the speaker uses toward others "
        "(who says them reveals the speaker's gender), gendered pronouns or verb "
        "forms, self-references, or how the speaker describes themself.\n"
        '"male"/"female" only when the cue points at the speaker\'s own gender; '
        'otherwise "neutral".\n'
        'Return strict JSON only: {"lines": [{"index": <int>, "evidence": '
        '"male|female|neutral", "reason": "<short>"}]}\n'
        f"Lines:\n{fmt}"
    )


def _zero() -> dict:
    return {"male": 0, "female": 0, "neutral": 0}


def llm_text_gender_votes(speaker_lines: list[str], source_lang: str, adapter) -> dict:
    """Tally per-line LLM gender evidence for one speaker's lines."""
    if adapter is None:
        return _zero()
    lines = [(i, (t or "").strip()) for i, t in enumerate(speaker_lines)]
    lines = [(i, t) for i, t in lines if t][:MAX_LINES]
    if not lines:
        return _zero()
    try:
        payload = adapter.complete_json(
            _build_prompt(lines, source_lang),
            system=_SYSTEM_PROMPT,
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001 — optional voter must not stop dubbing
        logger.info("LLM gender text voter unavailable (%s)", exc)
        return _zero()
    entries = payload.get("lines") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return _zero()
    votes = _zero()
    wanted = {i for i, _t in lines}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry.get("index"))
        except (TypeError, ValueError):
            continue
        if idx not in wanted:
            continue
        evidence = str(entry.get("evidence") or "").strip().lower()
        if evidence in _EVIDENCE:
            votes[evidence] += 1
    return votes


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_104 import _StubAdapter  # noqa: E402

    lines = ["오빠, 나 배고파", "빨리 와", "형이 최고야", ""]
    stub = _StubAdapter([("Lines:", {"lines": [
        {"index": 0, "evidence": "female", "reason": "oppa → female speaker"},
        {"index": 1, "evidence": "neutral", "reason": "no cue"},
        {"index": 2, "evidence": "female", "reason": "hyung → male said by male"},
        {"index": 3, "evidence": "female", "reason": "out-of-range index ignored"},
    ]})])
    votes = llm_text_gender_votes(lines, "ko", stub)
    assert votes == {"male": 0, "female": 2, "neutral": 1}
    assert llm_text_gender_votes(lines, "ko", None) == {"male": 0, "female": 0, "neutral": 0}
    assert llm_text_gender_votes([], "ko", stub) == {"male": 0, "female": 0, "neutral": 0}
    print("speaker_gender_voter self-test OK")
