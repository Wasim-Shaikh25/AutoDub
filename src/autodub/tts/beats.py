"""Split multi-beat target-language lines and reassemble them with original pause timing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.audio.prosody import MAX_INTERNAL_PAUSE_S, PauseBeat, split_target_text_on_pauses
from autodub.audio.roomtone import room_tone_pause
from autodub.tts.base import TTSBackend


def _usable_pauses(pauses: list[PauseBeat]) -> list[PauseBeat]:
    usable: list[PauseBeat] = []
    for pause in pauses:
        duration = min(MAX_INTERNAL_PAUSE_S, max(0.0, float(pause.duration)))
        if duration < 0.12:
            continue
        usable.append(PauseBeat(pause.start, pause.start + duration))
    return usable


def synthesize_with_pauses(
    tts: TTSBackend,
    text: str,
    output_wav: Path,
    *,
    pauses: list[PauseBeat],
    line_duration: float,
    language: str,
    speaker_ref: Path | None = None,
    exaggeration: float = 0.5,
    cfg_weight: float | None = None,
    emotion: str = "neutral",
    emotion_intensity: float = 0.4,
    emotion_ref: Path | None = None,
    target_duration: float | None = None,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize each target-language beat separately and insert capped room-tone pauses."""
    output_wav = Path(output_wav)
    pauses = _usable_pauses(list(pauses or []))
    beats = split_target_text_on_pauses(text, pauses, line_duration)
    if len(beats) <= 1 or not pauses:
        return tts.synthesize(
            text,
            output_wav,
            language=language,
            speaker_ref=speaker_ref,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            emotion_ref=emotion_ref,
            target_duration=target_duration,
        )

    work = output_wav.parent / f"{output_wav.stem}_beats"
    work.mkdir(parents=True, exist_ok=True)
    pieces: list[np.ndarray] = []
    sr = sample_rate
    usable_pauses = pauses[: max(0, len(beats) - 1)]
    for i, beat in enumerate(beats):
        beat_path = work / f"beat_{i:02d}.wav"
        beat_target = None
        if target_duration and line_duration > 0:
            speech = max(0.12, line_duration - sum(p.duration for p in usable_pauses))
            beat_target = max(0.12, speech * (len(beat.split()) / max(1, len(text.split()))))
        tts.synthesize(
            beat,
            beat_path,
            language=language,
            speaker_ref=speaker_ref,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            emotion_ref=emotion_ref,
            target_duration=beat_target,
        )
        audio, sr = load_wav(beat_path)
        pieces.append(to_mono(audio))
        if i < len(usable_pauses):
            silence_n = max(1, int(round(usable_pauses[i].duration * sr)))
            pieces.append(room_tone_pause(silence_n, sr, seed=i + 3, channels=1))
    joined = np.concatenate(pieces) if pieces else np.zeros(int(0.25 * sr), dtype=np.float32)
    save_wav(output_wav, joined, sr)
    return output_wav


def insert_pauses_into_take(
    wav_path: Path,
    pauses: list[PauseBeat],
    line_duration: float,
    output_path: Path | None = None,
) -> Path:
    """Fallback: cut a finished take at proportional pause points and insert room tone."""
    wav_path = Path(wav_path)
    output_path = Path(output_path) if output_path else wav_path
    audio, sr = load_wav(wav_path)
    mono = to_mono(audio)
    pauses = _usable_pauses(list(pauses or []))
    if not pauses or mono.size < 16 or line_duration <= 0:
        save_wav(output_path, audio, sr)
        return output_path
    pieces: list[np.ndarray] = []
    cursor = 0
    n = mono.size
    for i, pause in enumerate(pauses):
        ratio = min(0.95, max(0.05, ((pause.start + pause.end) * 0.5) / line_duration))
        cut = int(round(ratio * n))
        cut = min(n - 1, max(cursor + 1, cut))
        pieces.append(mono[cursor:cut])
        pieces.append(room_tone_pause(max(1, int(round(pause.duration * sr))), sr, seed=i + 11, channels=1))
        cursor = cut
    pieces.append(mono[cursor:])
    save_wav(output_path, np.concatenate(pieces), sr)
    return output_path
