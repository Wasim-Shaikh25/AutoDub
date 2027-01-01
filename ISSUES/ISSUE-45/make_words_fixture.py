"""ISSUE-45 fixture builder — produce ``words.json`` inputs for
``word_emotion_extract.py`` when WhisperX word timestamps aren't available
locally (faster-whisper/whisperx are not installed on this box).

Two modes:

- ``--srt cue.srt``: parse SRT cues, then spread each cue's words *evenly*
  across its labelled time span. This is an APPROXIMATION of real ASR word
  times — fine for exercising the extractor on real audio, but the per-word
  timestamps are synthetic. Production input is ``stage2/segments.json``'s
  real ``words`` arrays; this fixture only stands in for them.

- ``--vad audio.wav``: run the repo's ``detect_speech_regions`` over the wav
  and emit one pseudo-"word" window per detected speech island. For source
  audio we have no transcript for at all (the dash clip's Korean lines were
  never written down in the kept artifacts), this still exercises the exact
  same extraction mechanics — the extractor does not care whether a window
  came from ASR or VAD.

Usage::

    PYTHONPATH=src python ISSUES/ISSUE-45/make_words_fixture.py --srt line.srt --out out/words.json
    PYTHONPATH=src python ISSUES/ISSUE-45/make_words_fixture.py --vad audio.wav --out out/vad_words.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _parse_srt_time(value: str) -> float:
    match = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", value.strip())
    if not match:
        return 0.0
    h, m, s, ms = (int(g) for g in match.groups())
    return h * 3600 + m * 60 + s + ms / 1000.0


def words_from_srt(srt_path: Path) -> list[dict]:
    text = srt_path.read_text(encoding="utf-8", errors="replace")
    cues: list[dict] = []
    blocks = re.split(r"\n\s*\n", text)
    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        timing_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing_idx is None:
            continue
        start_raw, end_raw = lines[timing_idx].split("-->", 1)
        start = _parse_srt_time(start_raw)
        end = _parse_srt_time(end_raw.split()[0])
        cue_text = " ".join(lines[timing_idx + 1 :])
        if end > start and cue_text:
            cues.append({"start": start, "end": end, "text": cue_text})
    out: list[dict] = []
    for ci, cue in enumerate(cues):
        tokens = [t for t in re.split(r"\s+", cue["text"]) if t]
        if not tokens:
            continue
        span = (cue["end"] - cue["start"]) / len(tokens)
        for wi, token in enumerate(tokens):
            out.append(
                {
                    "word": token,
                    "start": round(cue["start"] + wi * span, 3),
                    "end": round(cue["start"] + (wi + 1) * span, 3),
                    "segment_id": f"cue_{ci:03d}",
                    "timing": "evenly-distributed-approx",
                }
            )
    return out


def words_from_vad(wav_path: Path, *, min_region_s: float = 0.15) -> list[dict]:
    from autodub.audio.io import load_wav, to_mono
    from autodub.audio.vad import detect_speech_regions

    audio, sr = load_wav(wav_path)
    mono = to_mono(audio)
    regions = detect_speech_regions(mono, sr, min_speech_s=min_region_s)
    return [
        {
            "word": f"region_{i:03d}",
            "start": round(r.start, 3),
            "end": round(r.end, 3),
            "segment_id": "vad",
            "timing": "vad-region-pseudo-word",
        }
        for i, r in enumerate(regions)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--srt", type=Path, help="SRT cues -> evenly-distributed word windows")
    group.add_argument("--vad", type=Path, help="WAV -> VAD speech-island pseudo-words")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.srt:
        words = words_from_srt(args.srt)
    else:
        words = words_from_vad(args.vad)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}: {len(words)} word windows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
