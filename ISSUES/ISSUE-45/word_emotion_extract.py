"""ISSUE-45 spec section 4a — per-word continuous emotion extraction.

Given an audio file plus word-level timestamps, produce a per-word
(arousal, valence, dominance) estimate — the first link in the affect-curve
transfer chain (see EMOTION_AFFECT_CURVE_RESEARCH.md). This is assembled from
pieces the pipeline already ships:

- word timestamps: ``DialogueSegment.words`` from WhisperX / faster-whisper
  (``src/autodub/stages/transcribe.py``, persisted in ``stage2/segments.json``);
- continuous dims extractor: ``src/autodub/audio/emotion_dims.py`` wrapping
  ``audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`` — the same model
  ``emotion_fusion`` uses for its dims vote, kept continuous instead of voted;
- acoustic fallback: ``src/autodub/audio/prosody.py`` features mapped through
  ``src/autodub/emotion.py::score_vocal_arousal`` — the repo's own RMS/F0
  heuristic, always CPU-runnable, no downloads.

Two honest-degradation rules (matching emotion_dims' own contract):

- the learned model returns a *neutral* 0.5/0.5/0.5 fallback whenever it is
  unavailable or a clip is too short — callers must check ``backend`` /
  ``model_loaded`` in the output, never read 0.5 as a confident prediction;
- the acoustic fallback can only estimate *arousal*. Valence/dominance come
  out ``null`` under it — and per ISSUE-13's documented cross-lingual bias of
  the audeering model (English-only MSP training data), even the learned
  valence should be treated as English-biased anyway.

Usage::

    PYTHONPATH=src python ISSUES/ISSUE-45/word_emotion_extract.py audio.wav words.json
    PYTHONPATH=src python ISSUES/ISSUE-45/word_emotion_extract.py audio.wav words.json \
        --backend acoustic --out out/word_dims.json
    PYTHONPATH=src python ISSUES/ISSUE-45/word_emotion_extract.py --self-test

``words.json`` accepts any of:

- a flat word list — ``[{"word": "안녕", "start": 0.1, "end": 0.4}, ...]``
  (the WhisperX ``words`` entry shape, also ``DialogueSegment.words``);
- a list of segment dicts with a ``words`` field — i.e. the exact
  ``stage2/segments.json`` payload ``stages/transcribe.py::save_segments``
  writes (``start``/``end``/``text``/``words`` per line);
- a dict wrapping either of the above under ``"segments"`` or ``"words"``.

No new dependencies beyond what ``src/autodub`` already uses (numpy, soundfile,
and — only for the ``model`` backend — torch/transformers/huggingface_hub).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MIN_MODEL_CLIP_S = 0.15  # emotion_dims.predict_emo_dim's own <150 ms neutral floor
DEFAULT_PAD_S = 0.06  # context pad so word edges aren't hard-clipped


@dataclass
class WordSpan:
    word: str
    start: float
    end: float
    segment_id: str = ""
    index: int = 0

    @property
    def mid(self) -> float:
        return 0.5 * (self.start + self.end)


@dataclass
class ExtractResult:
    words: list[dict] = field(default_factory=list)
    backend: str = "none"
    model_loaded: bool = False
    notes: list[str] = field(default_factory=list)


def _linear_resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """``resample_fn`` for ``predict_emo_dim`` — dependency-free linear interp."""
    if orig_sr == target_sr or wav.size < 2:
        return wav.astype(np.float32)
    duration = wav.size / float(orig_sr)
    n_out = max(1, int(round(duration * target_sr)))
    x_old = np.linspace(0.0, duration, wav.size, endpoint=False)
    x_new = np.linspace(0.0, duration, n_out, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def load_word_spans(path: Path | str) -> list[WordSpan]:
    """Read a words.json in any of the accepted shapes into flat ``WordSpan``s."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("segments") or data.get("words") or []
    if not isinstance(data, list):
        raise ValueError(f"words.json must be a list or wrap one; got {type(data).__name__}")

    spans: list[WordSpan] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("words"), list):
            # Segment-level entry (segments.json / DialogueSegment.to_dict shape).
            seg_id = str(item.get("id") or f"seg_{len(spans):04d}")
            for w in item["words"]:
                spans.append(_to_span(w, seg_id))
        else:
            spans.append(_to_span(item, str(item.get("segment_id") or item.get("id") or "")))
    spans = [s for s in spans if s is not None]
    spans.sort(key=lambda s: (s.start, s.end))
    for i, s in enumerate(spans):
        s.index = i
    return spans


def _to_span(raw: dict, segment_id: str) -> WordSpan | None:
    if not isinstance(raw, dict):
        return None
    text = str(raw.get("word") or raw.get("text") or "").strip()
    try:
        start = float(raw.get("start"))
        end = float(raw.get("end"))
    except (TypeError, ValueError):
        return None
    if not text or end <= start:
        return None
    return WordSpan(word=text, start=start, end=end, segment_id=segment_id)


def _clip_bounds(span: WordSpan, duration_s: float, *, min_clip_s: float, pad_s: float) -> tuple[float, float]:
    """Analysis window for one word: its span, padded, never shorter than the
    backend's minimum clip length (widened symmetrically around the midpoint)."""
    a = max(0.0, span.start - pad_s)
    b = min(duration_s, span.end + pad_s)
    if b - a < min_clip_s:
        mid = span.mid
        a = max(0.0, mid - min_clip_s / 2.0)
        b = min(duration_s, a + min_clip_s)
        a = max(0.0, b - min_clip_s)
    return a, b


def _slice(mono: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i = max(0, min(mono.size, int(round(a * sr))))
    j = max(i, min(mono.size, int(round(b * sr))))
    return mono[i:j]


def _acoustic_word_dims(clip: np.ndarray, sr: int, speaker_median_rms: float | None) -> dict:
    """CPU-only per-word dims estimate: real arousal, null valence/dominance."""
    from autodub.audio.prosody import extract_prosody
    from autodub.emotion import score_vocal_arousal

    feats = extract_prosody(clip, sr)
    arousal = score_vocal_arousal(
        intensity_mean=feats.intensity_mean,
        intensity_peak=feats.intensity_peak,
        intensity_std=feats.intensity_std,
        f0_std=feats.f0_std,
        f0_slope=feats.f0_slope,
        cadence=feats.cadence,
        speaker_median_rms=speaker_median_rms,
    )
    return {
        "arousal": round(float(arousal), 3),
        "valence": None,
        "dominance": None,
        "intensity_class": feats.intensity_class,
        "f0_median": round(float(feats.f0_median), 1),
    }


def extract_word_dims(
    mono: np.ndarray,
    sr: int,
    spans: list[WordSpan],
    *,
    backend: str = "auto",
    device: str = "cpu",
    pad_s: float = DEFAULT_PAD_S,
    min_clip_s: float = MIN_MODEL_CLIP_S,
) -> ExtractResult:
    """Run a continuous dims estimate over each word span. ``backend`` is
    ``model`` (audeering dims via emotion_dims), ``acoustic`` (repo heuristic),
    or ``auto`` (model if it loads, else acoustic — recorded in the result)."""
    from autodub.emotion import intensity_from_waveform

    result = ExtractResult()
    duration_s = mono.size / float(sr) if sr else 0.0
    emo_proc = emo_mod = None
    if backend in {"auto", "model"}:
        from autodub.audio.emotion_dims import load_emo_dim_model, predict_emo_dim

        emo_proc, emo_mod = load_emo_dim_model(device)
        result.model_loaded = emo_proc is not None and emo_mod is not None
        if backend == "model" and not result.model_loaded:
            result.notes.append(
                "audeering dims model unavailable (no weights / offline) — "
                "model backend requested; output will be all-neutral"
            )
        if result.model_loaded:
            result.backend = "model"
        elif backend == "auto":
            result.backend = "acoustic"
            result.notes.append("model backend unavailable; fell back to acoustic (arousal only)")
        else:
            result.backend = "model"
    if backend == "acoustic":
        result.backend = "acoustic"
        from autodub.audio.vad import frame_rms_envelope

        env, _ = frame_rms_envelope(mono, sr)
        speech_env = env[env > 0.01]
        speaker_median_rms = float(np.median(speech_env)) if speech_env.size else None
    else:
        speaker_median_rms = None

    for i, span in enumerate(spans):
        a, b = _clip_bounds(span, duration_s, min_clip_s=min_clip_s, pad_s=pad_s)
        clip = _slice(mono, sr, a, b)
        record = {
            "index": i,
            "word": span.word,
            "start": round(span.start, 3),
            "end": round(span.end, 3),
            "mid": round(span.mid, 3),
            "segment_id": span.segment_id,
            "analysis_window": [round(a, 3), round(b, 3)],
            "padded": (b - a) > (span.end - span.start) + 1e-6,
        }
        if result.backend == "model" and result.model_loaded:
            dims = predict_emo_dim(emo_proc, emo_mod, clip, sr, device, _linear_resample)
            record.update(
                {
                    "arousal": dims["arousal"],
                    "valence": dims["valence"],
                    "dominance": dims["dominance"],
                    "backend": "model",
                    # True when the clip was under the model's 150 ms floor even
                    # after padding — predict_emo_dim returns its neutral fallback.
                    "below_model_floor": clip.size < int(MIN_MODEL_CLIP_S * sr),
                }
            )
        elif result.backend == "model":
            record.update({"arousal": 0.5, "valence": 0.5, "dominance": 0.5, "backend": "model-unavailable"})
        else:
            dims = _acoustic_word_dims(clip, sr, speaker_median_rms)
            record.update(dims)
            record["backend"] = "acoustic"
        record["rms_intensity"] = round(intensity_from_waveform(clip, sr), 3) if clip.size else 0.0
        result.words.append(record)
    return result


def step_curve(words: list[dict], *, key: str = "arousal", duration_s: float | None = None) -> dict:
    """Piecewise-constant curve over the word midpoints — the *unsmoothed* anchor
    view of the same data ``curve_reconstruct.py`` turns continuous."""
    pts = [(w["mid"], w[key]) for w in words if w.get(key) is not None]
    if not pts:
        return {"t": [], key: []}
    pts.sort(key=lambda p: p[0])
    return {"t": [round(t, 3) for t, _ in pts], key: [round(float(v), 3) for _, v in pts]}


def run(wav_path: Path, words_path: Path, *, backend: str, device: str, pad_s: float) -> dict:
    from autodub.audio.io import load_wav, to_mono

    audio, sr = load_wav(wav_path)
    mono = to_mono(audio)
    spans = load_word_spans(words_path)
    result = extract_word_dims(mono, sr, spans, backend=backend, device=device, pad_s=pad_s)
    return {
        "audio": str(wav_path),
        "words_json": str(words_path),
        "sample_rate": sr,
        "duration_s": round(mono.size / float(sr), 3) if sr else 0.0,
        "backend": result.backend,
        "model_loaded": result.model_loaded,
        "notes": result.notes,
        "n_words": len(result.words),
        "arousal_anchors": step_curve(result.words, key="arousal"),
        "words": result.words,
    }


def _self_test() -> int:
    """Synthetic check, no GPU/model/audio files: a 4-"word" clip whose energy
    ramps up then drops — the acoustic backend must rank the loud word highest."""
    sr = 16000
    rng = np.random.default_rng(7)
    amplitudes = [0.02, 0.05, 0.14, 0.04]  # quiet, medium, LOUD, medium-low
    word_s = 0.35
    chunks = []
    spans: list[WordSpan] = []
    t = 0.0
    for i, amp in enumerate(amplitudes):
        n = int(word_s * sr)
        tone = 0.6 * np.sin(2 * np.pi * 180 * np.arange(n) / sr)  # voiced-ish 180 Hz hum
        noise = rng.standard_normal(n).astype(np.float32)
        chunks.append((amp * (tone + 0.5 * noise)).astype(np.float32))
        chunks.append(np.zeros(int(0.05 * sr), dtype=np.float32))
        spans.append(WordSpan(word=f"w{i}", start=t, end=t + word_s))
        t += word_s + 0.05
    mono = np.concatenate(chunks)

    result = extract_word_dims(mono, sr, spans, backend="acoustic", device="cpu")
    arousals = [w["arousal"] for w in result.words]
    loud_idx = int(np.argmax(arousals))
    print("[self-test] backend=acoustic per-word arousal:", arousals)
    ok = loud_idx == 2 and arousals[2] > arousals[0]
    print("[self-test]", "PASS — loud word ranks highest" if ok else "FAIL — arousal did not track energy")

    # The model backend: report availability honestly, don't fail on it.
    result_model = extract_word_dims(mono, sr, spans, backend="auto", device="cpu")
    print(f"[self-test] backend=auto resolved to {result_model.backend!r} "
          f"(model_loaded={result_model.model_loaded})")
    if result_model.model_loaded:
        print("[self-test] model arousal:", [w["arousal"] for w in result_model.words])
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav", nargs="?", help="input WAV (16 kHz mono ideal; stereo is mixed down)")
    parser.add_argument("words_json", nargs="?", help="word timestamps JSON (see module docstring)")
    parser.add_argument("--backend", choices=["auto", "model", "acoustic"], default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pad-s", type=float, default=DEFAULT_PAD_S, help="context pad per word (s)")
    parser.add_argument("--out", help="write full JSON result here (default: stdout)")
    parser.add_argument("--self-test", action="store_true", help="run the synthetic no-deps check")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.wav or not args.words_json:
        parser.error("wav and words_json are required unless --self-test")

    payload = run(
        Path(args.wav),
        Path(args.words_json),
        backend=args.backend,
        device=args.device,
        pad_s=args.pad_s,
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out} ({payload['n_words']} words, backend={payload['backend']})")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
