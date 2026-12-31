"""Post-TTS intelligibility back-check against the target-language line.

The faster-whisper fallback path defaults to the English-only ``tiny.en``/``base.en``
models (``target_lang="en"``, the default below). For any other ``target_lang`` it uses
the multilingual ``tiny``/``base`` models with ``language=target_lang`` instead --
this is a straightforward case of a model-name choice, not a lexical heuristic, so it
generalizes directly rather than needing a per-language gate.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from autodub.audio.io import duration_seconds, load_wav, to_mono

logger = logging.getLogger(__name__)

WER_FAIL = 0.55
NEAR_ZERO_OVERLAP = 0.20
SHORT_LINE_WORDS = 4
BORDERLINE_RATIO_LOW = 0.55
BORDERLINE_RATIO_HIGH = 1.45
MAX_INTELLIGIBILITY_RETRIES = 2

# Any run of Unicode letters/digits (any script), with internal apostrophes kept so
# contractions ("don't") stay one token. Was Latin-only ([A-Za-zÀ-ÿ0-9']+), which made
# normalize_words() return [] for any non-Latin target -> ref=[]/hyp=[] -> this gate
# vacuously passed (WER=0.0, overlap=1.0) regardless of what the TTS actually said.
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)

TranscribeFn = Callable[[Path], str]


@dataclass
class IntelligibilityResult:
    ok: bool
    wer: float
    overlap: float
    transcript: str
    target: str
    method: str
    reason: str = ""
    score: float = 0.0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "wer": round(float(self.wer), 4),
            "overlap": round(float(self.overlap), 4),
            "transcript": self.transcript,
            "target": self.target,
            "method": self.method,
            "reason": self.reason,
            "score": round(float(self.score), 4),
        }


def normalize_words(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text or "")]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein WER on normalized word tokens. Empty reference → 0 if hyp empty else 1."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dist = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dist[i][0] = i
    for j in range(cols):
        dist[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dist[i][j] = min(
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
                dist[i - 1][j - 1] + cost,
            )
    return float(dist[-1][-1]) / float(len(ref))


def word_overlap_ratio(reference: str, hypothesis: str) -> float:
    ref = normalize_words(reference)
    hyp = set(normalize_words(hypothesis))
    if not ref:
        return 1.0 if not hyp else 0.0
    hits = sum(1 for tok in ref if tok in hyp)
    return float(hits) / float(len(ref))


def is_suspect_clip(
    text: str,
    duration_s: float,
    window_s: float,
    *,
    short_line_words: int = SHORT_LINE_WORDS,
) -> bool:
    """Short lines and borderline duration ratios are the usual blabber cases."""
    words = normalize_words(text)
    if len(words) <= int(short_line_words):
        return True
    window = max(0.04, float(window_s) or 0.04)
    ratio = float(duration_s) / window
    return ratio < BORDERLINE_RATIO_LOW or ratio > BORDERLINE_RATIO_HIGH


def should_verify_clip(
    mode: str,
    text: str,
    duration_s: float,
    window_s: float,
) -> bool:
    choice = (mode or "suspect").strip().lower()
    if choice in {"", "off", "none", "false", "0"}:
        return False
    if choice in {"all", "always", "on", "true", "1"}:
        return True
    return is_suspect_clip(text, duration_s, window_s)


def check_intelligibility(
    wav_path: Path | str,
    target_text: str,
    *,
    transcribe_fn: TranscribeFn | None = None,
    wer_fail: float = WER_FAIL,
    target_lang: str = "en",
) -> IntelligibilityResult:
    """Verify a synthesized clip against its target-language line.

    Prefers a caller-supplied transcriber (tests), then faster-whisper
    (English-only ``tiny.en``/``base.en`` when ``target_lang`` is English, the
    multilingual ``tiny``/``base`` otherwise) when installed, then a signal-level
    fallback that never downloads a model.
    """
    path = Path(wav_path)
    target = (target_text or "").strip()
    transcript = ""
    method = "signal"
    if transcribe_fn is not None:
        try:
            transcript = str(transcribe_fn(path) or "").strip()
            method = "injected"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Injected intelligibility transcriber failed (%s); using signal fallback", exc)
            transcript = ""
            method = "signal"
    elif _whisper_available():
        try:
            transcript = _whisper_transcribe(path, target_lang)
            method = "whisper"
        except Exception as exc:  # noqa: BLE001
            logger.info("faster-whisper intelligibility check unavailable (%s); using signal fallback", exc)
            transcript = ""
            method = "signal"
    if method == "signal" or (not transcript and transcribe_fn is None and method != "whisper"):
        signal = _signal_fallback(path, target)
        if method != "whisper":
            return signal
    return _score_transcript(target, transcript, method=method, wer_fail=wer_fail)


def pick_best_intelligibility(results: list[tuple[IntelligibilityResult, object]]) -> tuple[IntelligibilityResult, object]:
    if not results:
        raise ValueError("pick_best_intelligibility requires at least one take")
    return sorted(results, key=lambda item: (-float(item[0].score), float(item[0].wer)))[0]


def safer_retry_temperature(attempt: int, current: float | None = None) -> float:
    base = 0.70 if current is None else float(current)
    return max(0.35, base - 0.15 * max(1, int(attempt)))


def _score_transcript(
    target: str,
    transcript: str,
    *,
    method: str,
    wer_fail: float,
) -> IntelligibilityResult:
    wer = word_error_rate(target, transcript)
    overlap = word_overlap_ratio(target, transcript)
    words = normalize_words(target)
    reasons: list[str] = []
    if not (transcript or "").strip():
        reasons.append("empty_transcript")
    if wer > float(wer_fail):
        reasons.append("wer")
    if len(words) >= 2 and overlap <= NEAR_ZERO_OVERLAP:
        reasons.append("near_zero_overlap")
    ok = not reasons
    score = max(0.0, 1.0 - wer) * 0.7 + overlap * 0.3
    if not ok:
        score *= 0.35
    return IntelligibilityResult(
        ok=ok,
        wer=wer,
        overlap=overlap,
        transcript=transcript,
        target=target,
        method=method,
        reason=",".join(reasons),
        score=score,
    )


def _signal_fallback(wav_path: Path, target: str) -> IntelligibilityResult:
    """CPU/unit-test fallback: fail empty, silent, or wildly long blabber clips."""
    try:
        audio, sr = load_wav(wav_path)
        mono = to_mono(audio)
        duration = float(duration_seconds(audio, sr))
    except Exception:
        return IntelligibilityResult(
            ok=False,
            wer=1.0,
            overlap=0.0,
            transcript="",
            target=target,
            method="signal",
            reason="unreadable",
            score=0.0,
        )
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    words = max(1, len(normalize_words(target)))
    expected = max(0.28, words * 0.32)
    reasons: list[str] = []
    if rms < 0.012 or duration < 0.08:
        reasons.append("empty_or_silent")
    if duration > max(expected * 2.8, expected + 2.4) and words <= 8:
        reasons.append("blabber_duration")
    if duration < max(0.10, expected * 0.18) and words >= 2:
        reasons.append("too_short")
    ok = not reasons
    wer = 0.0 if ok else 1.0
    overlap = 1.0 if ok else 0.0
    transcript = target if ok else ""
    score = 0.85 if ok else 0.05
    return IntelligibilityResult(
        ok=ok,
        wer=wer,
        overlap=overlap,
        transcript=transcript,
        target=target,
        method="signal",
        reason=",".join(reasons),
        score=score,
        extra={"rms": rms, "duration": duration, "expected": expected},
    )


def _whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except Exception:
        return False


_WHISPER_MODEL = None
_WHISPER_MODEL_LANG = ""
_WHISPER_LOAD_COUNT = 0
_WHISPER_LOCK = threading.Lock()


def intelligibility_load_count() -> int:
    return int(_WHISPER_LOAD_COUNT)


def reset_intelligibility_load_count() -> None:
    global _WHISPER_LOAD_COUNT
    _WHISPER_LOAD_COUNT = 0


def intelligibility_whisper_device(requested: str = "auto") -> tuple[str, str]:
    """CUDA when available, otherwise CPU int8. Tiny models fit beside TTS workers."""
    from autodub.device import compute_type_for, resolve_device

    device = resolve_device(requested)
    return device, compute_type_for(device)


def _whisper_model_names(target_lang: str) -> tuple[str, ...]:
    """English keeps the English-only tiny/base models; any other target language
    uses the multilingual tiny/base models instead (still passed ``language=target_lang``
    at transcribe time below)."""
    if (target_lang or "en").lower()[:2] == "en":
        return ("tiny.en", "base.en")
    return ("tiny", "base")


def _load_whisper_model_locked(target_lang: str = "en") -> None:
    global _WHISPER_MODEL, _WHISPER_MODEL_LANG, _WHISPER_LOAD_COUNT
    if _WHISPER_MODEL is not None and _WHISPER_MODEL_LANG == target_lang:
        return
    from faster_whisper import WhisperModel

    last_error: Exception | None = None
    device, compute_type = intelligibility_whisper_device()
    for name in _whisper_model_names(target_lang):
        try:
            _WHISPER_MODEL = WhisperModel(name, device=device, compute_type=compute_type)
            _WHISPER_MODEL_LANG = target_lang
            _WHISPER_LOAD_COUNT += 1
            logger.info(
                "Loaded faster-whisper %s for TTS intelligibility checks on %s (%s)",
                name,
                device,
                compute_type,
            )
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            _WHISPER_MODEL = None
            if device == "cuda":
                logger.warning("CUDA intelligibility ASR failed (%s); falling back to CPU", exc)
                device, compute_type = "cpu", "int8"
                try:
                    _WHISPER_MODEL = WhisperModel(name, device=device, compute_type=compute_type)
                    _WHISPER_MODEL_LANG = target_lang
                    _WHISPER_LOAD_COUNT += 1
                    logger.info(
                        "Loaded faster-whisper %s for TTS intelligibility checks on %s (%s)",
                        name,
                        device,
                        compute_type,
                    )
                    return
                except Exception as cpu_exc:  # noqa: BLE001
                    last_error = cpu_exc
                    _WHISPER_MODEL = None
    names = "/".join(_whisper_model_names(target_lang))
    raise RuntimeError(f"could not load {names} ({last_error})")


def _whisper_transcribe(wav_path: Path, target_lang: str = "en") -> str:
    with _WHISPER_LOCK:
        _load_whisper_model_locked(target_lang)
        model = _WHISPER_MODEL
        segments, _info = model.transcribe(str(wav_path), language=target_lang or "en", vad_filter=False)
        parts = [str(getattr(seg, "text", "") or "").strip() for seg in segments]
        return " ".join(part for part in parts if part).strip()


def intelligibility_model_loaded() -> bool:
    return _WHISPER_MODEL is not None


def unload_intelligibility_model() -> None:
    global _WHISPER_MODEL, _WHISPER_MODEL_LANG
    with _WHISPER_LOCK:
        model = _WHISPER_MODEL
        _WHISPER_MODEL = None
        _WHISPER_MODEL_LANG = ""
    if model is None:
        return
    try:
        from autodub.vram import unload

        unload(model)
    except Exception:
        pass
