"""Per-line language identification + routing for mixed-language content — ISSUE-104 draft.

Replaces ``subtitles/language.py``'s removed ``detect_text_language``/``cue_matches_language``
script-regex + stop-word stack for the mixed-language-sentence case: given a batch
of dialogue lines and the job's ``(source_lang, target_lang)`` pair, the shared LLM
adapter labels each line's dominant language and this module routes it:

- ``in_scope=True`` — the line is in the job's source language (or undecidable):
  it needs translation/dubbing. This is the pipeline's standing default, so an
  undecidable line abstains *into* scope rather than silently skipping a dub.
- ``in_scope=False`` — the line is already in the target language (keep the
  original audio) or in a third, out-of-job language.

Contract and safety:

- ``(texts: list[str], job_langs: tuple[str, str], adapter) -> list[dict]`` with
  ``{"lang": <normalized code or "">, "in_scope": <bool>}`` per line, same order.
- ``adapter=None``, an adapter exception, or a malformed/absent entry abstains to
  the job default for that line (``lang=<source or "und">, in_scope=True``) —
  honest abstention matching ``detect_text_language -> ""``'s "unknown means
  accept" semantics.
- Empty lines are never sent: ``{"lang": "", "in_scope": False}``.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-104/line_lang_router.py``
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

MAX_LINES_PER_CALL = 24  # mirrors verify_cues_language's sample_limit

_SYSTEM_PROMPT = (
    "You identify the language of dialogue lines for a dubbing pipeline. You "
    "answer with ISO 639-1 codes only, for any language, never guessing from "
    "a fixed word list."
)


def _build_prompt(batch: list[tuple[int, str]], source_lang: str, target_lang: str) -> str:
    lines = "\n".join(f"[{idx}] {text}" for idx, text in batch)
    src = (source_lang or "").strip() or "an unknown source language"
    tgt = (target_lang or "").strip() or "the target language"
    return (
        f"Identify the dominant language of each numbered dialogue line. The dubbing "
        f"job translates from {src} into {tgt}.\n"
        'For each line return its ISO 639-1 code (e.g. "ko", "en", "ja", "zh", "es"). '
        'If a line mixes languages, return the dominant one. If it is not identifiable '
        '(noise, names only, punctuation), return "und".\n'
        'Return strict JSON only: {"lines": [{"index": <int>, "lang": "<code>"}]}\n'
        f"Lines:\n{lines}"
    )


def _job_default(source_lang: str) -> dict:
    """Honest abstention == the pipeline's standing assumption: source text to dub."""
    return {"lang": normalize_lang(source_lang) or "und", "in_scope": True}


def _in_scope(lang: str, source_lang: str, target_lang: str) -> bool:
    if not lang or lang == "und":
        return True  # abstain into scope, never silently skip a dub
    if target_lang and lang == target_lang:
        return False
    if source_lang and source_lang != "auto":
        return lang == source_lang
    return True  # source unknown/"auto": anything not already the target needs dubbing


def route_lines(
    texts: list[str], job_langs: tuple[str, str], adapter
) -> list[dict]:
    """Classify each line's language and flag whether it is in the job's scope.

    ``job_langs`` is ``(source_lang, target_lang)``; ``source_lang`` may be
    ``"auto"``/empty, in which case every non-target detected language is in scope.
    """
    source_lang = normalize_lang(job_langs[0] if job_langs else "")
    target_lang = normalize_lang(job_langs[1] if len(job_langs) > 1 else "")

    results = [_job_default(source_lang) for _text in texts]
    sendable: list[tuple[int, str]] = []
    for i, text in enumerate(texts):
        if (text or "").strip():
            sendable.append((i, text.strip()))
        else:
            results[i] = {"lang": "", "in_scope": False}
    if adapter is None or not sendable:
        return results

    for start in range(0, len(sendable), MAX_LINES_PER_CALL):
        batch = sendable[start : start + MAX_LINES_PER_CALL]
        try:
            payload = adapter.complete_json(
                _build_prompt(batch, source_lang, target_lang),
                system=_SYSTEM_PROMPT,
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001 — abstain to job default
            logger.info("LLM line-language routing unavailable (%s)", exc)
            continue
        lines = payload.get("lines") if isinstance(payload, dict) else None
        if not isinstance(lines, list):
            continue
        wanted = {i for i, _t in batch}
        for entry in lines:
            if not isinstance(entry, dict):
                continue
            try:
                idx = int(entry.get("index"))
            except (TypeError, ValueError):
                continue
            if idx not in wanted:
                continue
            lang = normalize_lang(str(entry.get("lang") or "").strip())
            if not lang:
                continue  # keep this line's job default
            results[idx] = {
                "lang": lang,
                "in_scope": _in_scope(lang, source_lang, target_lang),
            }
    return results


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_104 import _StubAdapter  # noqa: E402

    texts = [
        "엄마가 시장에 갔어",
        "Mom went to the market",
        "Bonjour le monde",
        "",
        "이 이름은 John 이야",
    ]
    stub = _StubAdapter([("Lines:", {"lines": [
        {"index": 0, "lang": "ko"},
        {"index": 1, "lang": "en"},
        {"index": 2, "lang": "fr"},
        {"index": 4, "lang": "ko"},
    ]})])
    routed = route_lines(texts, ("ko", "en"), stub)
    assert routed[0] == {"lang": "ko", "in_scope": True}
    assert routed[1] == {"lang": "en", "in_scope": False}
    assert routed[2] == {"lang": "fr", "in_scope": False}
    assert routed[3] == {"lang": "", "in_scope": False}
    assert routed[4] == {"lang": "ko", "in_scope": True}

    # With source="auto", a detected non-target language is in scope; the target
    # language is out of scope (the stub re-answers ko/en for this batch).
    auto = route_lines(["English line", "한국어 라인"], ("auto", "en"), stub)
    assert auto[0] == {"lang": "ko", "in_scope": True}
    assert auto[1] == {"lang": "en", "in_scope": False}
    abstained = route_lines(["anything"], ("ko", "en"), None)
    assert abstained == [{"lang": "ko", "in_scope": True}]
    print("line_lang_router self-test OK")
