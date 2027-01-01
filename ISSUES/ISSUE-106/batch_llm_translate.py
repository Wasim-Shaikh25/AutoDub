"""Batched LLM translation: N lines per completion — ISSUE-106 draft.

Session-1 finding: the one-shot LLM path spends one ``complete_raw`` call per
dialogue line (175 calls for a 10-min window), and — combined with per-phase
unloads — pays prompt overhead + potential reload per call. ``LocalLLMAdapter``
already amortizes nothing across calls.

``translate_lines_batch`` packs up to ``batch_size`` lines into a single
strict-JSON completion (``{"lines": [{"index", "translation", "emotion",
"intensity"}]}`` — the same fields ``parse_translation_payload`` produces per
line). Contract and safety:

- Per-line honesty: a line absent or invalid in the response is marked
  ``None`` so the caller retries it via the existing single-line path — a bad
  batch never fabricates translations.
- Never mutates input; a failed/absent adapter returns all-``None``.
- ``emotion``/``intensity`` pass through ``normalize_emotion`` /
  ``clamp_intensity`` so labels stay in the pipeline's vocabulary.
- ``batch_size`` is a caller choice (VRAM/context dependent), not a content
  heuristic.

Intended port: ``stages/translate.py``'s one-shot loop — chunk the pending
list by ``batch_size``, call this once per chunk inside a
``ResidentTranslator.residency()`` window, then single-line-retry only the
``None`` entries.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-106/batch_llm_translate.py``

**Ported**: canonical implementation now lives at
``src/autodub/translate/batch_llm.py``; ``LocalLLMTranslator.translate_batch``
consumes it (this file is the development record).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autodub.emotion import clamp_intensity, normalize_emotion  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 8

_SYSTEM_PROMPT = (
    "You translate dub dialogue lines for a voice-over pipeline, in any "
    "language pair. You return strict JSON only — one entry per line."
)


def _build_prompt(
    batch: list[tuple[int, dict]], source_lang: str, target_lang: str
) -> str:
    lines = "\n".join(
        f"[{idx}] {item.get('text') or ''}"
        + (f" (speaker: {item['speaker']})" if item.get("speaker") else "")
        + (f" (window: {float(item.get('duration_s') or 0):.2f}s)" if item.get("duration_s") else "")
        for idx, item in batch
    )
    return (
        f"Translate each numbered dialogue line from {source_lang or 'the source language'} "
        f"to {target_lang or 'the target language'}.\n"
        "Each line must be speakable within its stated window — prefer short, natural "
        "spoken phrasing over literal completeness. Preserve names, numbers, negations.\n"
        'Return strict JSON only: {"lines": [{"index": <int>, "translation": "<text>", '
        '"emotion": "<label>", "intensity": <0.0-1.0>}]}\n'
        f"Lines:\n{lines}"
    )


def translate_lines_batch(
    items: list[dict],
    *,
    source_lang: str,
    target_lang: str,
    adapter,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict | None]:
    """Translate ``items`` (``{"text", "duration_s"?, "speaker"?}``) in batches.

    Returns a same-length list of ``{"translation", "emotion", "intensity"}``
    dicts; ``None`` entries are the caller's per-line retry set. Any adapter
    failure returns all-``None`` — the caller's existing single-line path is
    the fallback, so a bad batch is never fatal.
    """
    results: list[dict | None] = [None] * len(items)
    if adapter is None:
        return results

    indexed = [
        (i, item) for i, item in enumerate(items) if str(item.get("text") or "").strip()
    ]
    size = max(1, int(batch_size or DEFAULT_BATCH_SIZE))
    for start in range(0, len(indexed), size):
        batch = indexed[start : start + size]
        try:
            payload = adapter.complete_json(
                _build_prompt(batch, source_lang, target_lang),
                system=_SYSTEM_PROMPT,
                temperature=0.2,
            )
        except Exception as exc:  # noqa: BLE001 — batch failure never loses lines
            logger.info("Batched LLM translation unavailable (%s)", exc)
            continue
        lines = payload.get("lines") if isinstance(payload, dict) else None
        if not isinstance(lines, list):
            continue
        wanted = {i for i, _item in batch}
        seen: set[int] = set()
        for entry in lines:
            if not isinstance(entry, dict):
                continue
            try:
                idx = int(entry.get("index"))
            except (TypeError, ValueError):
                continue
            if idx not in wanted or idx in seen:
                continue
            text = str(entry.get("translation") or "").strip()
            if not text:
                continue
            seen.add(idx)
            results[idx] = {
                "translation": text,
                "emotion": normalize_emotion(str(entry.get("emotion") or "neutral")),
                "intensity": clamp_intensity(entry.get("intensity"), 0.4),
            }
    return results


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_106_speed import _StubAdapter  # noqa: E402

    items = [
        {"text": "엄마가 시장에 갔어", "duration_s": 2.0, "speaker": "S01"},
        {"text": "빨리 와!", "duration_s": 1.0},
        {"text": "응", "duration_s": 0.5},
        {"text": ""},
    ]
    stub = _StubAdapter([("Lines:", {"lines": [
        {"index": 0, "translation": "Mom went to the market", "emotion": "calm",
         "intensity": 0.2},
        {"index": 1, "translation": "Come quickly!", "emotion": "anger",
         "intensity": 1.4},
        {"index": 3, "translation": "out-of-range index ignored"},
    ]})])
    out = translate_lines_batch(items, source_lang="ko", target_lang="en", adapter=stub)
    assert out[0]["translation"] == "Mom went to the market"
    assert out[1]["emotion"] == "angry" and out[1]["intensity"] == 1.0  # alias+clamp
    assert out[2] is None  # missing entry → caller retries per-line
    assert out[3] is None  # empty text never sent
    assert stub.calls == 1
    assert translate_lines_batch(items, source_lang="ko", target_lang="en", adapter=None) \
        == [None] * 4
    print("batch_llm_translate self-test OK")
