"""LLM transcript-correction pass for ASR output — ISSUE-104 draft (not wired in).

Replaces the deleted static blocklists in ``src/autodub/asr/hallucination.py``
(``HALLUCINATION_PHRASES`` + ``_CREDIT_RE``, and the ``_is_nonsense_token``
ko/en filler set) and the deleted ``_looks_like_laugh_or_murmur`` en word set in
``src/autodub/audio/gating.py``: instead of matching phrases against a fixed
list, the shared LLM adapter reads each segment's text and either returns it
unchanged, fixes obvious ASR errors (misheard/garbled tokens, duplicated loop
text, wrong-script noise), flags it as a drop candidate (credit/subtitle spam
such as "thanks for watching"), or flags it as a non-lexical vocalization
(laugh / murmur / filler — the signal ``classify_vocal_layers`` used to gate
into ``ambient_bed``).

Contract and safety:

- ``(segments: list[dict], source_lang: str, adapter) -> list[dict]`` — same
  count, same order, same keys as the input; only ``text`` may change, plus an
  added ``correction`` audit dict per segment.
- Strict JSON contract: ``{"lines": [{"index": int, "text": str, "drop": bool,
  "vocalization": bool}]}``. Lines absent from the response keep their text.
- Never loses a line: adapter ``None``, an adapter exception, or a malformed
  response returns every segment's text untouched (``correction.checked``
  records what happened instead of guessing).
- Empty/short lines (``< MIN_LINE_CHARS`` non-space chars or no letters) are
  skipped, not sent — a one-character ASR fragment has no correctable content.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-104/transcript_corrector.py``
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

logger = logging.getLogger(__name__)

MIN_LINE_CHARS = 2
BATCH_SIZE = 24  # mirrors verify_cues_language's sample_limit
# A correction may legitimately lengthen a garbled line a little, never explode.
_MAX_GROWTH = 4.0
_MAX_GROWTH_CHARS = 240

_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)

_SYSTEM_PROMPT = (
    "You correct automatic speech recognition (ASR) output for a dubbing "
    "pipeline. You read dialogue lines in any language and fix only clear "
    "transcription errors — you never translate and never invent dialogue."
)


def _skipped(text: str) -> bool:
    stripped = (text or "").strip()
    if len(re.sub(r"\s+", "", stripped)) < MIN_LINE_CHARS:
        return True
    return not _LETTER_RE.search(stripped)


def _seg_hint(seg: dict) -> str:
    """Surface Whisper confidence hints the old phrase-list never saw."""
    hints: list[str] = []
    try:
        logprob = float(seg.get("avg_logprob") or 0.0)
        if logprob:
            hints.append(f"logprob={logprob:.2f}")
    except (TypeError, ValueError):
        pass
    try:
        no_speech = float(seg.get("no_speech_prob") or 0.0)
        if no_speech:
            hints.append(f"no_speech={no_speech:.2f}")
    except (TypeError, ValueError):
        pass
    try:
        ratio = float(seg.get("compression_ratio") or 0.0)
        if ratio:
            hints.append(f"compression={ratio:.1f}")
    except (TypeError, ValueError):
        pass
    return f" ({', '.join(hints)})" if hints else ""


def _build_prompt(batch: list[tuple[int, dict]], source_lang: str) -> str:
    lines = []
    for idx, seg in batch:
        text = str(seg.get("text") or "")
        lines.append(f"[{idx}]{_seg_hint(seg)} {text}")
    lang = (source_lang or "").strip() or "unknown"
    return (
        f"Each numbered line below is one ASR segment in {lang}. For EVERY line, decide:\n"
        "- it is plausible speech: return the text unchanged, or\n"
        "- it has clear ASR errors (misheard/garbled tokens, duplicated loop text, "
        "wrong-script noise): return corrected text in the SAME language, or\n"
        '- it is not real dialogue at all (credit/subtitle spam like "thanks for '
        'watching", channel promos, meaningless token loops): set "drop": true, or\n'
        '- it is a non-lexical vocalization (laugh, murmur, cough, filler like '
        '"uh"/"um"/"음"): set "vocalization": true and keep the text unchanged.\n'
        "Rules: never translate; keep names, numbers and meaning; when unsure keep "
        "the line unchanged. Confidence hints in parentheses are Whisper metrics — "
        "low logprob or high no_speech suggests hallucination.\n"
        'Return strict JSON only: {"lines": [{"index": <int>, "text": "<text>", '
        '"drop": <true|false>, "vocalization": <true|false>}]}\n'
        "Lines:\n" + "\n".join(lines)
    )


def _valid_correction(original: str, corrected: str) -> bool:
    if not corrected or not _LETTER_RE.search(corrected):
        return False
    if corrected == original:
        return False
    cap = max(_MAX_GROWTH * len(original), len(original) + _MAX_GROWTH_CHARS)
    return len(corrected) <= cap


def correct_transcript_segments(
    segments: list[dict], source_lang: str, adapter
) -> list[dict]:
    """LLM-correct garbled/hallucinated ASR text per segment.

    Replaces the removed ``HALLUCINATION_PHRASES``/``_CREDIT_RE``/``_is_nonsense_token``
    blocklists (``asr/hallucination.py``) and ``_looks_like_laugh_or_murmur``
    (``audio/gating.py``). Returns new dicts — input is never mutated. On any
    failure every line comes back with its original text (honest abstain).
    """
    out = [dict(seg) for seg in segments]
    for seg in out:
        seg["correction"] = {"checked": False, "changed": False,
                             "drop_candidate": False, "nonlexical": False, "reason": ""}
    if adapter is None:
        for seg in out:
            seg["correction"]["reason"] = "no_adapter"
        return out

    indexed = [(i, seg) for i, seg in enumerate(out)]
    for seg in out:
        if _skipped(str(seg.get("text") or "")):
            seg["correction"]["reason"] = "skipped_short"
    sendable = [(i, seg) for i, seg in indexed
                if out[i]["correction"]["reason"] != "skipped_short"]

    for start in range(0, len(sendable), BATCH_SIZE):
        batch = sendable[start : start + BATCH_SIZE]
        try:
            payload = adapter.complete_json(
                _build_prompt(batch, source_lang),
                system=_SYSTEM_PROMPT,
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001 — never lose a line
            logger.info("LLM transcript correction unavailable (%s)", exc)
            for i, _seg in batch:
                out[i]["correction"]["reason"] = "adapter_failure"
            continue
        lines = payload.get("lines") if isinstance(payload, dict) else None
        if not isinstance(lines, list):
            for i, _seg in batch:
                out[i]["correction"]["reason"] = "malformed_response"
            continue
        wanted = {i for i, _seg in batch}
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
            seen.add(idx)
            info = out[idx]["correction"]
            info["checked"] = True
            if entry.get("drop"):
                info["drop_candidate"] = True
                info["reason"] = "llm_drop_candidate"
                continue
            if entry.get("vocalization"):
                info["nonlexical"] = True
                info["reason"] = "nonlexical_vocalization"
                continue
            corrected = str(entry.get("text") or "").strip()
            original = str(out[idx].get("text") or "").strip()
            if _valid_correction(original, corrected):
                out[idx]["text"] = corrected
                info["changed"] = True
                info["reason"] = "corrected"
            else:
                info["reason"] = "unchanged"
        for i, _seg in batch:
            if i not in seen:
                out[i]["correction"]["checked"] = True
                out[i]["correction"]["reason"] = "no_response_entry"
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_104 import _StubAdapter  # noqa: E402

    segs = [
        {"id": "s0", "text": "땡큐 포 왓칭 thank you for watching", "avg_logprob": -2.1},
        {"id": "s1", "text": "그래그래그래그래그래", "avg_logprob": -1.9},
        {"id": "s2", "text": "엄마 나 학교 다녀올게", "avg_logprob": -0.2},
        {"id": "s3", "text": "...", "avg_logprob": -3.0},
        {"id": "s4", "text": "ㅋㅋㅋ", "avg_logprob": -1.4},
    ]
    stub = _StubAdapter([("Lines:", {"lines": [
        {"index": 0, "text": "", "drop": True},
        {"index": 1, "text": "그래", "drop": False},
        {"index": 2, "text": "엄마 나 학교 다녀올게", "drop": False},
        {"index": 4, "text": "", "vocalization": True},
    ]})])
    fixed = correct_transcript_segments(segs, "ko", stub)
    assert fixed[0]["correction"]["drop_candidate"] is True
    assert fixed[1]["text"] == "그래"
    assert fixed[2]["text"] == "엄마 나 학교 다녀올게"
    assert fixed[3]["correction"]["reason"] == "skipped_short"
    assert fixed[4]["correction"]["nonlexical"] is True
    assert len(fixed) == len(segs)
    none_run = correct_transcript_segments(segs, "ko", None)
    assert [s["text"] for s in none_run] == [s["text"] for s in segs]
    print("transcript_corrector self-test OK")
