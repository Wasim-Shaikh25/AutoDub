"""Stage 2 — WhisperX / faster-whisper timestamps and optional diarization."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from autodub.audio.gating import classify_vocal_layers
from autodub.audio.io import load_wav, to_mono
from autodub.config import Settings
from autodub.device import compute_type_for, resolve_device
from autodub.languages import whisper_code
from autodub.models import DialogueSegment
from autodub.sync.pauses import split_on_internal_pauses
from autodub.vram import unload

logger = logging.getLogger(__name__)


def run_transcribe(work_dir: Path, settings: Settings, source_lang: str) -> list[DialogueSegment]:
    vocals = Path(work_dir / "stage1" / "vocals.wav")
    stage_dir = work_dir / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)

    if settings.backend == "stub":
        segments = _stub_transcribe(vocals)
    else:
        segments = _whisper_transcribe(vocals, settings, source_lang)

    segments = split_on_internal_pauses(segments, pause_s=settings.pause_split_s)
    segments = classify_vocal_layers(
        segments,
        vocals,
        fg_snr_db=settings.fg_snr_db,
        bg_speech_snr_db=settings.bg_speech_snr_db,
        asr_min_logprob=settings.asr_min_logprob,
        asr_max_no_speech=settings.asr_max_no_speech,
    )

    payload = [s.to_dict() for s in segments]
    (stage_dir / "segments.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_srt(segments, stage_dir / "original.srt", field="text")
    return segments


def load_segments(work_dir: Path) -> list[DialogueSegment]:
    path = work_dir / "stage2" / "segments.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [DialogueSegment.from_dict(item) for item in data]


def _stub_transcribe(vocals: Path) -> list[DialogueSegment]:
    audio, sr = load_wav(vocals)
    mono = to_mono(audio)
    hop = int(0.02 * sr)
    if hop <= 0 or mono.size == 0:
        return []
    energies = []
    for i in range(0, len(mono), hop):
        frame = mono[i : i + hop]
        energies.append(float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0)
    threshold = max(0.02, float(np.median(energies) * 3 if energies else 0.02))
    voiced = [e > threshold for e in energies]
    segments: list[DialogueSegment] = []
    start_idx = None
    idx = 0
    for i, flag in enumerate(voiced + [False]):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            start = start_idx * hop / sr
            end = i * hop / sr
            if end - start >= 0.18:
                speaker = "SPEAKER_00" if idx % 2 == 0 else "SPEAKER_01"
                text = "안녕하세요" if idx % 2 == 0 else "가지 마"
                segments.append(
                    DialogueSegment(
                        id=f"seg_{idx:04d}",
                        start=round(start, 3),
                        end=round(end, 3),
                        text=text,
                        speaker=speaker,
                        avg_logprob=-0.2,
                        no_speech_prob=0.05,
                    )
                )
                idx += 1
            start_idx = None
    if not segments:
        duration = len(mono) / sr
        segments.append(
            DialogueSegment(
                id="seg_0000",
                start=0.2,
                end=min(duration, 1.4),
                text="안녕하세요",
                speaker="SPEAKER_00",
                avg_logprob=-0.2,
                no_speech_prob=0.05,
            )
        )
    return segments


def _whisper_transcribe(vocals: Path, settings: Settings, source_lang: str) -> list[DialogueSegment]:
    device = resolve_device(settings.device)
    language = whisper_code(source_lang)
    try:
        return _whisperx_transcribe(vocals, settings, device, language)
    except Exception as exc:
        logger.warning("WhisperX unavailable or failed (%s); trying faster-whisper", exc)
        return _faster_whisper_transcribe(vocals, settings, device, language)


def _whisperx_transcribe(
    vocals: Path, settings: Settings, device: str, language: str
) -> list[DialogueSegment]:
    import whisperx

    compute_type = compute_type_for(device)
    logger.info("Loading WhisperX %s on %s", settings.whisper_model, device)
    model = whisperx.load_model(settings.whisper_model, device, compute_type=compute_type, language=language)
    audio = whisperx.load_audio(str(vocals))
    result = model.transcribe(audio, batch_size=16 if device == "cuda" else 4, language=language)
    unload(model)

    align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
    result = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)
    unload(align_model)

    if settings.hf_token:
        try:
            diarize_model = whisperx.DiarizationPipeline(use_auth_token=settings.hf_token, device=device)
            diarize_segments = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            unload(diarize_model)
        except Exception as exc:
            logger.warning("pyannote diarization failed (%s); continuing without speaker labels", exc)
    else:
        logger.info("No HF_TOKEN provided; skipping pyannote diarization")

    return _segments_from_whisper(result.get("segments") or [])


def _faster_whisper_transcribe(
    vocals: Path, settings: Settings, device: str, language: str
) -> list[DialogueSegment]:
    from faster_whisper import WhisperModel

    model_name = settings.whisper_model.replace("large-v3-turbo", "large-v3")
    logger.info("Loading faster-whisper %s on %s", model_name, device)
    model = WhisperModel(model_name, device=device, compute_type=compute_type_for(device))
    raw_segments, _info = model.transcribe(
        str(vocals),
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )
    segments: list[DialogueSegment] = []
    for i, seg in enumerate(raw_segments):
        words = []
        if seg.words:
            words = [{"start": w.start, "end": w.end, "word": w.word} for w in seg.words]
        segments.append(
            DialogueSegment(
                id=f"seg_{i:04d}",
                start=float(seg.start),
                end=float(seg.end),
                text=(seg.text or "").strip(),
                speaker="SPEAKER_00",
                words=words,
                avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
            )
        )
    unload(model)
    return segments


def _segments_from_whisper(raw: list[dict]) -> list[DialogueSegment]:
    segments: list[DialogueSegment] = []
    for i, seg in enumerate(raw):
        speaker = str(seg.get("speaker") or "SPEAKER_00")
        segments.append(
            DialogueSegment(
                id=f"seg_{i:04d}",
                start=float(seg.get("start") or 0.0),
                end=float(seg.get("end") or 0.0),
                text=str(seg.get("text") or "").strip(),
                speaker=speaker,
                words=list(seg.get("words") or []),
                avg_logprob=float(seg.get("avg_logprob") or 0.0),
                no_speech_prob=float(seg.get("no_speech_prob") or 0.0),
            )
        )
    return segments


def _write_srt(segments: list[DialogueSegment], path: Path, field: str = "text") -> None:
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        text = getattr(seg, field) or seg.text
        lines.append(str(i))
        lines.append(f"{_ts(seg.start)} --> {_ts(seg.end)}")
        lines.append(text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"
