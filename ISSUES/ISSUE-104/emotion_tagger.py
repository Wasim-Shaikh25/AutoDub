"""Line-level text-side emotion inference via LLM — ISSUE-104 draft (not wired in).

Replaces the deleted ``EMOTION_CUES`` ko/en lexical cue lists behind
``src/autodub/emotion.py``'s ``infer_emotion_offline``. This is the *text-side*
fallback path: the acoustic curve/fusion work is tracked separately — this module
covers what the cue lists covered, reading the translated line (in any language)
through the shared LLM adapter instead of matching a static word list.

Contract and safety:

- ``(text, context_window, adapter) -> {"label": <emotion>, "intensity": <0-1>}``.
- ``context_window`` is an optional iterable of neighbouring lines (prev/next) so
  the label reflects the scene, not just the isolated string.
- Labels are constrained to the pipeline's existing vocabulary
  (``autodub.emotion.EMOTIONS``): the LLM may return synonyms, normalized through
  ``normalize_emotion``; anything else becomes ``"neutral"``. Intensity is
  clamped through ``clamp_intensity``.
- ``adapter=None``, an adapter exception, or a malformed response falls back to
  the surviving ``infer_emotion_offline`` punctuation rules — the same honest
  degradation the pipeline has today.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-104/emotion_tagger.py``
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autodub.emotion import (  # noqa: E402
    EMOTION_LIST,
    clamp_intensity,
    infer_emotion_offline,
    normalize_emotion,
)

logger = logging.getLogger(__name__)

MAX_CONTEXT_LINES = 6

_SYSTEM_PROMPT = (
    "You label the emotional delivery of dubbed dialogue lines for TTS, in any "
    "language. You choose exactly one label from the allowed list."
)


def _build_prompt(text: str, context_window: Iterable[str] | None) -> str:
    context = [str(c).strip() for c in (context_window or []) if str(c or "").strip()]
    context = context[:MAX_CONTEXT_LINES]
    ctx = "\n".join(f"- {line}" for line in context) or "(none)"
    return (
        "Label the emotional tone this line should be delivered with.\n"
        f"Allowed labels: {EMOTION_LIST}.\n"
        "Surrounding dialogue for context:\n"
        f"{ctx}\n\n"
        f"Line: {text}\n"
        "Set intensity from 0.0 (flat) to 1.0 (extreme).\n"
        'Return strict JSON only: {"emotion": "<label>", "intensity": <0.0-1.0>}'
    )


def _offline(text: str) -> dict:
    tag = infer_emotion_offline(text or "")
    return {"label": tag.emotion, "intensity": tag.intensity}


def tag_emotion(text: str, context_window: Iterable[str] | None, adapter) -> dict:
    """Infer ``{"label", "intensity"}`` for one line via the shared LLM adapter."""
    if not (text or "").strip():
        return {"label": "neutral", "intensity": 0.0}
    if adapter is None:
        return _offline(text)
    try:
        payload = adapter.complete_json(
            _build_prompt(text, context_window),
            system=_SYSTEM_PROMPT,
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001 — optional tagger must never break a dub
        logger.info("LLM emotion tagging unavailable (%s)", exc)
        return _offline(text)
    if not isinstance(payload, dict) or not payload.get("emotion"):
        return _offline(text)
    return {
        "label": normalize_emotion(str(payload.get("emotion"))),
        "intensity": clamp_intensity(payload.get("intensity"), 0.4),
    }


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_104 import _StubAdapter  # noqa: E402

    stub = _StubAdapter([("Line:", {"emotion": "anger", "intensity": 1.4})])
    tag = tag_emotion("Get out of my house!", ["You never listen."], stub)
    assert tag == {"label": "angry", "intensity": 1.0}  # alias + clamp

    assert tag_emotion("Get out!", None, None) == {"label": "excited", "intensity": 0.7}
    assert tag_emotion("", None, stub) == {"label": "neutral", "intensity": 0.0}
    odd = _StubAdapter([("Line:", {"emotion": "melancholic", "intensity": 0.3})])
    assert tag_emotion("okay.", None, odd)["label"] == "neutral"
    print("emotion_tagger self-test OK")
