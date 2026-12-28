"""Stage 2 — WhisperX / faster-whisper timestamps and optional diarization."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from autodub.asr.cuda_runtime import (
    describe_cuda_asr_libs,
    is_cuda_shared_library_error,
    prepare_asr_cuda_runtime,
)
from autodub.asr.gap_recovery import recover_speech_gaps
from autodub.asr.hallucination import filter_hallucinated_segments, is_hallucinated_segment
from autodub.asr.uncovered import apply_uncovered_loudness, fill_uncovered_speech
from autodub.audio.align import align_segments_to_vocals, save_alignment_meta, speech_windows_for_bleed
from autodub.audio.vad import SpeechRegion
from autodub.audio.diarize import assign_speakers
from autodub.audio.speaker_evidence import build_optional_voters, temporary_voters
from autodub.audio.gating import classify_vocal_layers
from autodub.audio.io import load_wav, to_mono
from autodub.config import Settings
from autodub.device import compute_type_for, resolve_device
from autodub.gpu import auto_whisper_batch_size
from autodub.languages import whisper_code
from autodub.retry import retry_call, retry_settings
from autodub.models import LAYER_AMBIENT_BED, DialogueSegment
from autodub.subtitles.align import snap_cues_to_vocals
from autodub.subtitles.crosscheck import estimate_cue_offset, shift_cues, untrusted_cues, write_report
from autodub.subtitles.discover import discover_subtitles
from autodub.subtitles.meta import save_subtitle_meta
from autodub.sync.pauses import split_on_internal_pauses
from autodub.vram import unload

logger = logging.getLogger(__name__)


def run_transcribe(
    work_dir: Path,
    settings: Settings,
    source_lang: str,
    video: Path | None = None,
) -> list[DialogueSegment]:
    vocals = Path(work_dir / "stage1" / "vocals.wav")
    stage_dir = work_dir / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)

    if settings.backend == "stub":
        segments = _stub_transcribe(vocals)
    else:
        attempts, backoff = retry_settings(settings)
        segments = retry_call(
            lambda: _whisper_transcribe(vocals, settings, source_lang),
            attempts=attempts,
            backoff_s=backoff,
            label="whisper transcribe",
        )

    segments = split_on_internal_pauses(segments, pause_s=float(settings.pause_split_s))
    audio_wav = Path(work_dir / "stage1" / "audio.wav")
    before_recover = len(segments)
    if settings.recover_speech_gaps:
        gap_asr = None if settings.backend == "stub" else _GapAsr(settings, source_lang)
        try:
            transcribe_slice = _stub_gap_slice if gap_asr is None else gap_asr.transcribe
            segments = recover_speech_gaps(
                segments,
                vocals,
                audio_path=audio_wav if audio_wav.exists() else None,
                transcribe_slice=transcribe_slice,
            )
        finally:
            if gap_asr is not None:
                gap_asr.close()
    if len(segments) != before_recover:
        logger.info("Speech-gap recovery: %s -> %s segments", before_recover, len(segments))
        segments = split_on_internal_pauses(segments, pause_s=float(settings.pause_split_s))
    asr_before = len(segments)
    segments, dropped_hallucinations = filter_hallucinated_segments(
        segments,
        max_no_speech=settings.asr_max_no_speech,
        min_logprob=settings.asr_min_logprob,
        max_compression=settings.asr_max_compression,
    )
    telemetry = {
        "asr_segments_in": asr_before,
        "hallucinated_dropped": len(dropped_hallucinations),
        "asr_segments_kept": len(segments),
        "dropped_ids": [seg.id for seg in dropped_hallucinations],
        "max_no_speech": settings.asr_max_no_speech,
        "min_logprob": settings.asr_min_logprob,
        "max_compression": settings.asr_max_compression,
    }
    (stage_dir / "asr_telemetry.json").write_text(
        json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Dropped %s hallucinated ASR segments (%s kept of %s) "
        "[no_speech_prob > %.2f, avg_logprob < %.2f, compression_ratio > %.2f]",
        telemetry["hallucinated_dropped"],
        telemetry["asr_segments_kept"],
        telemetry["asr_segments_in"],
        settings.asr_max_no_speech,
        settings.asr_min_logprob,
        settings.asr_max_compression,
    )
    segments = classify_vocal_layers(
        segments,
        vocals,
        fg_snr_db=settings.fg_snr_db,
        bg_speech_snr_db=settings.bg_speech_snr_db,
        asr_min_logprob=settings.asr_min_logprob,
        asr_max_no_speech=settings.asr_max_no_speech,
    )

    discovery_meta = {"subtitle_mode": "none", "cue_count": 0}
    crosscheck_report: dict | None = None
    discovery = None
    video_path = Path(video) if video else _guess_video(work_dir)
    if video_path and settings.use_subtitles:
        discovery = discover_subtitles(
            video_path,
            source_lang=settings.source_lang or source_lang,
            target_lang=settings.target_lang,
            explicit=settings.subtitle_path,
            work_dir=stage_dir,
            enabled=True,
        )
        discovery_meta = discovery.to_dict()
        crosscheck_report = {"offset": {}, "untrusted_ids": []}
        if discovery.usable and settings.crosscheck_subtitles:
            shift = estimate_cue_offset(discovery.cues, segments)
            crosscheck_report["offset"] = shift
            if shift.get("applied"):
                logger.warning(
                    "Subtitle track looks shifted by %+.2fs (speech coverage %.0f%% -> %.0f%%); correcting",
                    shift["offset"], 100 * shift["coverage_before"], 100 * shift["coverage_after"],
                )
                discovery.cues = shift_cues(discovery.cues, float(shift["offset"]))
        if discovery.usable:
            subtitle_first = bool(settings.subtitle_first and discovery.is_target)
            vocals_mono = None
            vocals_sr = None
            try:
                vocals_audio, vocals_sr = load_wav(vocals)
                vocals_mono = to_mono(vocals_audio)
            except Exception as exc:  # noqa: BLE001 - splitting falls back to cue midpoints
                logger.warning("Could not load vocals for cue snapping (%s); using cue midpoints", exc)
            segments = snap_cues_to_vocals(
                discovery,
                segments,
                subtitle_first=subtitle_first,
                vocals_mono=vocals_mono,
                sample_rate=vocals_sr,
            )
            from autodub.subtitles.multispeaker import refine_multispeaker_segments

            segments = refine_multispeaker_segments(
                segments,
                mono=vocals_mono,
                sr=vocals_sr,
            )
            segments = classify_vocal_layers(
                segments,
                vocals,
                fg_snr_db=settings.fg_snr_db,
                bg_speech_snr_db=settings.bg_speech_snr_db,
                asr_min_logprob=settings.asr_min_logprob,
                asr_max_no_speech=settings.asr_max_no_speech,
            )
            # Target-language cues already carry the human translation.
            # Unmatched ASR lines keep translated="" so Stage 4 actually translates them.
            if discovery.is_target:
                for seg in segments:
                    if not seg.is_dubbed:
                        continue
                    if is_hallucinated_segment(
                        seg,
                        max_no_speech=settings.asr_max_no_speech,
                        min_logprob=settings.asr_min_logprob,
                        max_compression=settings.asr_max_compression,
                    ):
                        seg.layer = LAYER_AMBIENT_BED
                        seg.role = LAYER_AMBIENT_BED
                        seg.translated = ""
            discovery_meta["subtitle_offset_s"] = (crosscheck_report.get("offset") or {}).get("offset", 0.0)
            discovery_meta["cue_count"] = len(discovery.cues)
            discovery_meta["subtitle_first"] = subtitle_first
            fill_enabled = bool(getattr(settings, "fill_uncovered_speech", True))
            if fill_enabled:
                gap_asr = None if settings.backend == "stub" else _GapAsr(settings, source_lang)
                try:
                    transcribe_slice = _stub_gap_slice if gap_asr is None else gap_asr.transcribe
                    before_fill = len(segments)
                    segments = fill_uncovered_speech(
                        segments,
                        vocals,
                        transcribe_slice=transcribe_slice,
                        pad_s=float(getattr(settings, "uncovered_pad_s", 0.25) or 0.25),
                        work_dir=stage_dir,
                    )
                    if len(segments) != before_fill:
                        logger.info(
                            "Uncovered-speech fill: %s -> %s segments",
                            before_fill,
                            len(segments),
                        )
                        segments = classify_vocal_layers(
                            segments,
                            vocals,
                            fg_snr_db=settings.fg_snr_db,
                            bg_speech_snr_db=settings.bg_speech_snr_db,
                            asr_min_logprob=settings.asr_min_logprob,
                            asr_max_no_speech=settings.asr_max_no_speech,
                        )
                        segments = apply_uncovered_loudness(segments)
                    discovery_meta["uncovered_fill"] = True
                    discovery_meta["uncovered_segments"] = sum(
                        1 for s in segments if getattr(s, "origin", "") == "uncovered"
                    )
                finally:
                    if gap_asr is not None:
                        gap_asr.close()
            else:
                discovery_meta["uncovered_fill"] = False
            discovery_meta["language_check"] = dict(discovery.language_check or {})
            logger.info(
                "Using %s subtitles (%s cues) from %s; language check: %s",
                discovery.mode,
                discovery_meta["cue_count"],
                discovery.path,
                (discovery.language_check or {}).get("reason") or "n/a",
            )

    segments, speech_regions, unsubtitled = align_segments_to_vocals(
        segments,
        vocals,
        pad_s=settings.vad_pad_s,
        search_s=settings.vad_search_s,
    )
    segments = classify_vocal_layers(
        segments,
        vocals,
        fg_snr_db=settings.fg_snr_db,
        bg_speech_snr_db=settings.bg_speech_snr_db,
        asr_min_logprob=settings.asr_min_logprob,
        asr_max_no_speech=settings.asr_max_no_speech,
    )
    segments = apply_uncovered_loudness(segments)
    ambient_keep = [
        (float(seg.start), float(seg.end))
        for seg in segments
        if getattr(seg, "origin", "") == "uncovered" and seg.is_ambient_bed
    ]
    if ambient_keep:
        unsubtitled = _subtract_ambient_windows(unsubtitled, ambient_keep)
    if discovery_meta.get("subtitle_mode", "none") != "none" and crosscheck_report is not None:
        if discovery.is_target and settings.crosscheck_subtitles:
            meaning = untrusted_cues(
                segments,
                model_name=settings.crosscheck_model,
                min_similarity=settings.crosscheck_min_similarity,
            )
            crosscheck_report.update(meaning)
            low_ids = [str(x) for x in (meaning.get("untrusted_ids") or [])]
            crosscheck_report["low_similarity_ids"] = low_ids
            unlock = bool(getattr(settings, "crosscheck_unlock_subtitles", False))
            crosscheck_report["unlock_allowed"] = unlock
            if low_ids:
                logger.warning(
                    "%s subtitle cue(s) do not match the audio text (low similarity)",
                    len(low_ids),
                )
            if not unlock:
                # Keep verified target-language subtitles locked unless explicitly allowed.
                crosscheck_report["untrusted_ids"] = []
        write_report(stage_dir / "subtitle_crosscheck.json", crosscheck_report)
    bleed_windows = speech_windows_for_bleed(
        segments,
        unsubtitled,
        pad_s=settings.vad_pad_s,
    )
    save_alignment_meta(
        work_dir,
        pad_s=settings.vad_pad_s,
        regions=speech_regions,
        unsubtitled=unsubtitled,
        windows=bleed_windows,
    )
    discovery_meta["vad_pad_s"] = settings.vad_pad_s
    discovery_meta["unsubtitled_vocal_regions"] = len(unsubtitled)
    discovery_meta["bleed_windows"] = len(bleed_windows)
    logger.info(
        "VAD-aligned %s dialogue windows (pad=%.2fs); %s unsubtitled vocal regions",
        sum(1 for s in segments if s.is_dubbed),
        settings.vad_pad_s,
        len(unsubtitled),
    )
    save_subtitle_meta(work_dir, discovery_meta)

    unique_before = {s.speaker for s in segments if s.is_dubbed}
    # No HF_TOKEN, a pyannote failure, or a 1-speaker collapse all land here.
    collapsed = len(unique_before) <= 1
    evidence: dict = {}
    voters = build_optional_voters(settings, video)
    try:
        with temporary_voters(voters):
            segments = assign_speakers(segments, vocals, collapsed_hint=collapsed, evidence_out=evidence,
                                       estimate_age=bool(settings.age_estimation))
    finally:
        for voter in voters:
            close = getattr(voter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
    (stage_dir / "speaker_evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    unique_after = {s.speaker for s in segments if s.is_dubbed}
    logger.info(
        "Speaker assignment: %s unique speakers after acoustic/gender guard (was %s)",
        len(unique_after),
        len(unique_before) or 1,
    )
    try:
        from autodub.audio.io import load_wav, to_mono
        from autodub.subtitles.multispeaker import assign_multispeaker_voices

        vocals_audio, vocals_sr = load_wav(vocals)
        segments = assign_multispeaker_voices(segments, mono=to_mono(vocals_audio), sr=vocals_sr)
    except Exception as exc:  # noqa: BLE001
        logger.info("Multi-speaker voice assignment skipped (%s)", exc)

    save_segments(work_dir, segments)
    _write_srt(segments, stage_dir / "original.srt", field="text")
    return segments


def _guess_video(work_dir: Path) -> Path | None:
    ckpt = Path(work_dir) / "checkpoint.json"
    if ckpt.exists():
        try:
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            video = data.get("video")
            if video and Path(video).exists():
                return Path(video)
        except Exception:
            return None
    return None


def load_segments(work_dir: Path) -> list[DialogueSegment]:
    path = work_dir / "stage2" / "segments.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [DialogueSegment.from_dict(item) for item in data]


def save_segments(work_dir: Path, segments: list[DialogueSegment]) -> Path:
    stage_dir = Path(work_dir) / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / "segments.json"
    payload = [s.to_dict() for s in segments]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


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
    # Median*3 fails when speech occupies most of the clip; use a silence floor.
    floor = float(np.percentile(energies, 15)) if energies else 0.0
    threshold = max(0.02, floor * 4.0)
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


def _stub_gap_slice(wav_path: Path, offset_s: float) -> list[DialogueSegment]:
    shifted: list[DialogueSegment] = []
    for seg in _stub_transcribe(wav_path):
        cloned = DialogueSegment.from_dict(seg.to_dict())
        cloned.start = float(cloned.start) + float(offset_s)
        cloned.end = float(cloned.end) + float(offset_s)
        shifted.append(cloned)
    return shifted


class _GapAsr:
    """One faster-whisper model for every gap slice. VAD stays off."""

    def __init__(self, settings: Settings, source_lang: str) -> None:
        self.settings = settings
        self.language = whisper_code(source_lang)
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        device = resolve_device(self.settings.device)
        model_name = self.settings.whisper_model.replace("large-v3-turbo", "large-v3")
        prepare_asr_cuda_runtime()
        logger.info("Loading faster-whisper %s once for speech-gap recovery on %s", model_name, device)
        self._model = WhisperModel(model_name, device=device, compute_type=compute_type_for(device))
        return self._model

    def transcribe(self, wav_path: Path, offset_s: float) -> list[DialogueSegment]:
        model = self._load()
        raw_segments, _info = model.transcribe(
            str(wav_path),
            language=self.language,
            word_timestamps=True,
            vad_filter=False,
            no_speech_threshold=0.85,
        )
        shifted: list[DialogueSegment] = []
        for seg in raw_segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            words = []
            if seg.words:
                for word in seg.words:
                    item = {"word": word.word}
                    if word.start is not None:
                        item["start"] = float(word.start) + float(offset_s)
                    if word.end is not None:
                        item["end"] = float(word.end) + float(offset_s)
                    words.append(item)
            shifted.append(
                DialogueSegment(
                    id="gap",
                    start=float(seg.start) + float(offset_s),
                    end=float(seg.end) + float(offset_s),
                    text=text,
                    speaker="SPEAKER_00",
                    words=words,
                    avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    compression_ratio=float(getattr(seg, "compression_ratio", 0.0) or 0.0),
                )
            )
        return shifted

    def close(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            unload(model)


def _whisper_transcribe(
    vocals: Path,
    settings: Settings,
    source_lang: str,
    *,
    vad_filter: bool = True,
) -> list[DialogueSegment]:
    device = resolve_device(settings.device)
    language = whisper_code(source_lang)
    prepare_asr_cuda_runtime()
    try:
        return _whisperx_transcribe(vocals, settings, device, language, vad_filter=vad_filter)
    except Exception as exc:
        if is_cuda_shared_library_error(exc):
            logger.warning(
                "WhisperX CUDA/cuDNN library load failed (%s); %s. "
                "Retrying faster-whisper after NVIDIA library preload",
                exc,
                describe_cuda_asr_libs(),
            )
            prepare_asr_cuda_runtime(force=True)
        else:
            logger.warning("WhisperX unavailable or failed (%s); trying faster-whisper", exc)
        try:
            return _faster_whisper_transcribe(vocals, settings, device, language, vad_filter=vad_filter)
        except Exception as fallback_exc:
            if is_cuda_shared_library_error(fallback_exc):
                logger.error(
                    "faster-whisper could not load CUDA/cuDNN libraries (%s); %s. "
                    "This stack needs ctranslate2>=4.5 with cuDNN 9 "
                    "(libcudnn_ops.so.9) and libcublas.so.12 on the loader path.",
                    fallback_exc,
                    describe_cuda_asr_libs(),
                )
            raise


def _whisperx_transcribe(
    vocals: Path, settings: Settings, device: str, language: str, *, vad_filter: bool = True
) -> list[DialogueSegment]:
    prepare_asr_cuda_runtime()
    import whisperx

    compute_type = compute_type_for(device)
    logger.info("Loading WhisperX %s on %s", settings.whisper_model, device)
    model = whisperx.load_model(settings.whisper_model, device, compute_type=compute_type, language=language)
    audio = whisperx.load_audio(str(vocals))
    transcribe_kwargs = {"batch_size": auto_whisper_batch_size(device), "language": language}
    if not vad_filter:
        transcribe_kwargs["no_speech_threshold"] = 0.85
    try:
        result = model.transcribe(audio, **transcribe_kwargs)
    except TypeError:
        transcribe_kwargs.pop("no_speech_threshold", None)
        result = model.transcribe(audio, **transcribe_kwargs)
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
    vocals: Path, settings: Settings, device: str, language: str, *, vad_filter: bool = True
) -> list[DialogueSegment]:
    prepare_asr_cuda_runtime()
    from faster_whisper import WhisperModel

    model_name = settings.whisper_model.replace("large-v3-turbo", "large-v3")
    logger.info("Loading faster-whisper %s on %s", model_name, device)
    try:
        model = WhisperModel(model_name, device=device, compute_type=compute_type_for(device))
    except Exception as exc:
        if device == "cuda" and is_cuda_shared_library_error(exc):
            logger.warning(
                "faster-whisper CUDA load failed (%s); retrying after NVIDIA library preload",
                exc,
            )
            prepare_asr_cuda_runtime(force=True)
            model = WhisperModel(model_name, device=device, compute_type=compute_type_for(device))
        else:
            raise
    raw_segments, _info = model.transcribe(
        str(vocals),
        language=language,
        word_timestamps=True,
        vad_filter=vad_filter,
        no_speech_threshold=0.85 if not vad_filter else 0.6,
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
                compression_ratio=float(getattr(seg, "compression_ratio", 0.0) or 0.0),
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
                compression_ratio=float(seg.get("compression_ratio") or 0.0),
            )
        )
    return segments


def _subtract_ambient_windows(regions, windows: list[tuple[float, float]]):
    """Remove only the ambient intervals from unsubtitled bleed regions."""
    kept = []
    for region in regions:
        pieces = [(float(region.start), float(region.end))]
        for cut_start, cut_end in windows:
            next_pieces = []
            for start, end in pieces:
                if cut_end <= start or cut_start >= end:
                    next_pieces.append((start, end))
                    continue
                if start < cut_start:
                    next_pieces.append((start, cut_start))
                if cut_end < end:
                    next_pieces.append((cut_end, end))
            pieces = next_pieces
        for start, end in pieces:
            if end - start >= 0.05:
                kept.append(SpeechRegion(start, end))
    return kept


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
