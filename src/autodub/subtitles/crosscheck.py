"""Check that a subtitle track really belongs to the audio before trusting it.

Two independent checks:

* **Offset**: a track that is shifted by a second or two still passes the language
  check. We slide the cues over the ASR speech windows and, when a different shift
  covers clearly more speech, apply it.
* **Meaning**: when ``sentence-transformers`` is installed, compare each target cue
  with the source-language ASR line using a multilingual embedding. Low similarity
  marks the cue *untrusted*; Stage 4 then lets the LLM edit it instead of locking it.
"""

from __future__ import annotations

import bisect
import json
import logging
from pathlib import Path

from autodub.models import DialogueSegment
from autodub.subtitles.models import SubtitleCue

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, object] = {}


def _coverage(cues: list[SubtitleCue], starts: list[float], ends: list[float], shift: float) -> float:
    """Sum over cues of the fraction of the cue that overlaps ASR speech."""
    total = 0.0
    for cue in cues:
        a, b = cue.start + shift, cue.end + shift
        dur = max(0.04, b - a)
        i = max(0, bisect.bisect_left(ends, a))
        covered = 0.0
        while i < len(starts) and starts[i] < b:
            covered += max(0.0, min(b, ends[i]) - max(a, starts[i]))
            i += 1
        total += min(1.0, covered / dur)
    return total


def estimate_cue_offset(
    cues: list[SubtitleCue],
    asr_segments: list[DialogueSegment],
    *,
    max_shift_s: float = 8.0,
    step_s: float = 0.1,
) -> dict:
    """Best global shift (seconds) to add to cue times. ``applied`` only when clearly better."""
    speech = sorted(
        ((float(s.start), float(s.end)) for s in asr_segments if s.is_dubbed and s.end > s.start)
    )
    if len(cues) < 5 or len(speech) < 5:
        return {"offset": 0.0, "applied": False, "reason": "too few cues or speech windows"}
    # Merge overlapping windows so coverage cannot exceed 1 per cue.
    merged: list[list[float]] = []
    for a, b in speech:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    starts = [m[0] for m in merged]
    ends = [m[1] for m in merged]
    base = _coverage(cues, starts, ends, 0.0)
    best_shift, best = 0.0, base
    steps = int(max_shift_s / step_s)
    for k in range(-steps, steps + 1):
        shift = k * step_s
        score = _coverage(cues, starts, ends, shift)
        if score > best + 1e-9:
            best_shift, best = shift, score
    gain = (best - base) / max(1.0, float(len(cues)))
    applied = abs(best_shift) >= 0.3 and gain >= 0.10
    return {
        "offset": round(best_shift if applied else 0.0, 3),
        "applied": bool(applied),
        "coverage_before": round(base / len(cues), 3),
        "coverage_after": round(best / len(cues), 3),
        "candidate_offset": round(best_shift, 3),
    }


def shift_cues(cues: list[SubtitleCue], offset: float) -> list[SubtitleCue]:
    out = []
    for cue in cues:
        start = max(0.0, cue.start + offset)
        out.append(
            SubtitleCue(start=start, end=max(start + 0.04, cue.end + offset), text=cue.text,
                        raw_text=cue.raw_text, index=cue.index)
        )
    return out


def _load_model(name: str):
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(name)
    except Exception as exc:  # noqa: BLE001 - optional dependency
        logger.info("Subtitle meaning cross-check unavailable (%s); skipping", exc)
        model = None
    _MODEL_CACHE[name] = model
    return model


def similarity_scores(pairs: list[tuple[str, str]], model_name: str) -> list[float] | None:
    """Cosine similarity per (source, target) pair, or None when no embedder is installed."""
    model = _load_model(model_name)
    if model is None or not pairs:
        return None
    left = model.encode([a for a, _ in pairs], normalize_embeddings=True)
    right = model.encode([b for _, b in pairs], normalize_embeddings=True)
    return [float((x * y).sum()) for x, y in zip(left, right)]


def untrusted_cues(
    segments: list[DialogueSegment],
    *,
    model_name: str,
    min_similarity: float,
    scorer=similarity_scores,
) -> dict:
    """Compare ASR text with the human subtitle bound to each segment."""
    rows = [
        s for s in segments
        if s.is_dubbed and (s.original_translated or "").strip()
        and (s.text or "").strip() and (s.text or "").strip() != (s.original_translated or "").strip()
    ]
    if not rows:
        return {"checked": 0, "untrusted_ids": [], "similarities": {}}
    scores = scorer([(s.text, s.original_translated) for s in rows], model_name)
    if scores is None:
        return {"checked": 0, "untrusted_ids": [], "similarities": {}, "skipped": "no embedder"}
    sims = {s.id: round(v, 3) for s, v in zip(rows, scores)}
    bad = [sid for sid, v in sims.items() if v < float(min_similarity)]
    return {"checked": len(rows), "untrusted_ids": bad, "similarities": sims}


def write_report(path: Path, report: dict) -> None:
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
