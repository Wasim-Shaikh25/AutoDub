"""Batched local-LLM translation: several lines per completion.

The default ``Translator.translate_batch`` loops ``translate_line`` — one
``complete_raw`` per dialogue line (175 calls for a 10-minute window on the
session-1 pod). ``translate_lines_batch`` packs up to ``batch_size`` lines
into a single strict-JSON completion.

Per-line honesty: a line absent or invalid in the response is ``None`` in the
output — the caller retries it through the existing single-line path, so a
bad batch never fabricates translations and never loses a line.
"""

from __future__ import annotations

import logging

from autodub.emotion import clamp_intensity, normalize_emotion
from autodub.translate.llm_adapter import LLMAdapter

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
    adapter: LLMAdapter | None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict | None]:
    """Translate ``items`` (``{"text", "duration_s"?, "speaker"?}``) in batches.

    Returns a same-length list of ``{"translation", "emotion", "intensity"}``
    dicts; ``None`` entries are the caller's per-line retry set. Any adapter
    failure returns all-``None`` — the caller's single-line path is the
    fallback, so a failed batch is never fatal.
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
