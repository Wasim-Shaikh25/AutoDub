"""Stage 5 — per-line TTS, bidirectional rewrite loop, intensity match, and sync."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from autodub.asr.hallucination import looks_like_source_language
from autodub.audio.ffmpeg import probe_duration
from autodub.audio.intensity import dialogue_target_db, match_intensity
from autodub.audio.io import duration_seconds, load_wav, to_mono
from autodub.audio.stretch import time_stretch_to_duration
from autodub.config import Settings
from autodub.emotion import blend_emotion_intensity, intensity_from_waveform
from autodub.models import DialogueSegment
from autodub.stages.speakers import line_emotion_ref, load_refs
from autodub.stages.translate import load_translated
from autodub.subtitles.meta import load_subtitle_meta
from autodub.sync.engine import (
    SyncConfig,
    TimedClip,
    needs_rewrite,
    plan_placements,
    sanitize_segments,
)
from autodub.sync.rewrite import RewriteCandidate, pick_closest, rewrite_direction
from autodub.translate.base import Translator, target_word_budget
from autodub.translate.factory import build_translator
from autodub.tts.base import TTSBackend
from autodub.tts.factory import build_tts

logger = logging.getLogger(__name__)


def sync_config_from_settings(settings: Settings) -> SyncConfig:
    return SyncConfig(
        mode=settings.sync_mode,
        min_gap_ms=settings.min_gap_ms,
        same_speaker_gap_ms=settings.same_speaker_gap_ms,
        max_stretch_pct=settings.max_stretch_pct,
        allow_hard_stretch=settings.allow_hard_stretch,
        smooth_stretch_max=1.0 + settings.max_stretch_pct / 100.0,
        cautious_stretch_max=1.0 + settings.max_stretch_pct / 100.0,
        max_rewrite_attempts=settings.max_rewrite_attempts,
        max_borrow_ms=settings.max_borrow_ms,
    )


def run_synthesize(
    work_dir: Path,
    settings: Settings,
    tts: TTSBackend | None = None,
    translator: Translator | None = None,
    media_duration: float | None = None,
) -> dict:
    all_segments = sanitize_segments(load_translated(work_dir))
    segments = [s for s in all_segments if s.is_dubbed]
    refs = load_refs(work_dir)
    tts = tts or build_tts(settings)
    translator = translator or build_translator(settings)
    config = sync_config_from_settings(settings)
    stage_dir = work_dir / "stage5"
    raw_dir = stage_dir / "raw"
    fit_dir = stage_dir / "fitted"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fit_dir.mkdir(parents=True, exist_ok=True)

    if media_duration is None:
        media_duration = probe_duration(work_dir / "stage1" / "audio.wav")

    clips: list[TimedClip] = []
    texts: dict[str, str] = {}
    originals: dict[str, str] = {}
    emotions: dict[str, tuple[str, float]] = {}
    attempts_log: dict[str, list[dict]] = {}
    raw_durations: dict[str, float] = {}
    try:
        for seg in segments:
            text = (seg.translated or "").strip()
            if not text or looks_like_source_language(text, settings.source_lang, settings.target_lang):
                text = (seg.translated or seg.text or "").strip()
                if looks_like_source_language(text, settings.source_lang, settings.target_lang):
                    logger.warning("Skipping untranslated source-language line %s: %s", seg.id, text)
                    continue
            originals[seg.id] = text
            _boost_emotion_from_line(work_dir, seg)
            if not seg.original_translated:
                seg.original_translated = text
            budget = target_word_budget(seg.duration, settings.words_per_second)
            logger.info(
                "Line %s layer=%s window=%.2fs budget~%s words original_db=%.1f",
                seg.id,
                seg.layer,
                seg.duration,
                budget,
                seg.original_db,
            )
            raw_path = raw_dir / f"{seg.id}.wav"
            _speak(tts, settings, work_dir, refs, seg, text, raw_path, target_duration=seg.duration)
            tts_dur = _wav_duration(raw_path)
            candidates = [RewriteCandidate(text=text, duration=tts_dur, attempt=0, path=str(raw_path))]
            attempt_rows = [
                {
                    "attempt": 0,
                    "direction": "original",
                    "text": text,
                    "duration": tts_dur,
                    "ratio": tts_dur / max(seg.duration, 0.04),
                }
            ]
            attempts = 0
            while needs_rewrite(tts_dur, seg.duration, config) and attempts < config.max_rewrite_attempts:
                attempts += 1
                direction = rewrite_direction(tts_dur, seg.duration, config.max_stretch_pct)
                rewritten = _rewrite_line(
                    translator,
                    settings,
                    seg,
                    text,
                    direction=direction,
                    tts_duration=tts_dur,
                )
                if not rewritten or rewritten.strip() == text.strip():
                    rewritten = _rewrite_line(
                        translator,
                        settings,
                        seg,
                        text + " ",
                        direction=direction,
                        tts_duration=tts_dur,
                        tighter=True,
                    )
                text = (rewritten or text).strip()
                cand_path = raw_dir / f"{seg.id}_r{attempts}.wav"
                _speak(tts, settings, work_dir, refs, seg, text, cand_path, target_duration=seg.duration)
                tts_dur = _wav_duration(cand_path)
                candidates.append(RewriteCandidate(text=text, duration=tts_dur, attempt=attempts, path=str(cand_path)))
                attempt_rows.append(
                    {
                        "attempt": attempts,
                        "direction": direction,
                        "text": text,
                        "duration": tts_dur,
                        "ratio": tts_dur / max(seg.duration, 0.04),
                    }
                )
                logger.info(
                    "Rewrite %s attempt %s (%s) -> %.2fs (window %.2fs): %s",
                    seg.id,
                    attempts,
                    direction,
                    tts_dur,
                    seg.duration,
                    text,
                )
            chosen = pick_closest(candidates, seg.duration)
            chosen_path = Path(chosen.path)
            if chosen_path.resolve() != raw_path.resolve():
                shutil.copy2(chosen_path, raw_path)
            text = chosen.text
            tts_dur = chosen.duration
            clip = TimedClip(seg.id, seg.speaker, seg.start, seg.end, tts_dur, chosen.attempt, seg.layer)
            clips.append(clip)
            texts[seg.id] = text
            emotions[seg.id] = (seg.emotion, seg.emotion_intensity)
            attempts_log[seg.id] = attempt_rows
            raw_durations[seg.id] = candidates[0].duration
            seg.translated = text
            seg.rewrite_count = chosen.attempt
    finally:
        tts.unload()
        translator.unload()

    decisions = plan_placements(clips, media_duration=media_duration, config=config)
    by_id = {s.id: s for s in segments}
    fitted: list[dict] = []
    report_segments = []
    for decision in decisions:
        seg = by_id[decision.segment_id]
        emotion, intensity = emotions.get(decision.segment_id, ("neutral", 0.4))
        decision.emotion = emotion
        decision.emotion_intensity = intensity
        decision.original_text = originals.get(decision.segment_id, "")
        decision.rewritten_text = texts.get(decision.segment_id, "")
        decision.raw_duration = raw_durations.get(decision.segment_id, decision.tts_duration)
        decision.layer = seg.layer
        decision.role = seg.layer
        decision.original_db = seg.original_db
        decision.target_db = seg.target_db or seg.original_db
        decision.rewrite_attempts = attempts_log.get(decision.segment_id, [])
        raw_path = raw_dir / f"{decision.segment_id}.wav"
        stretched = fit_dir / f"{decision.segment_id}_stretch.wav"
        fit_path = fit_dir / f"{decision.segment_id}.wav"
        time_stretch_to_duration(raw_path, stretched, decision.target_duration)
        target_db = dialogue_target_db(
            seg.layer,
            seg.original_db if seg.original_db else (seg.target_db or -22.0),
            fg_floor_db=settings.fg_intelligibility_floor_db,
            bg_floor_db=settings.bg_intelligibility_floor_db,
            fg_smr_db=settings.fg_smr_db,
            bg_smr_db=settings.bg_smr_db,
        )
        _rms, matched_db = match_intensity(
            stretched,
            fit_path,
            target_db=target_db,
        )
        decision.target_db = matched_db
        fitted.append(
            {
                "segment_id": decision.segment_id,
                "path": str(fit_path),
                "start": decision.placed_start,
                "text": texts[decision.segment_id],
                "emotion": emotion,
                "emotion_intensity": intensity,
                "layer": seg.layer,
                "original_db": seg.original_db,
                "target_db": matched_db,
                "speaker": seg.speaker,
            }
        )
        report_segments.append(decision.to_dict())

    ambient = [s.to_dict() for s in all_segments if s.is_ambient_bed]
    subtitle_meta = load_subtitle_meta(work_dir)
    report = {
        "sync_mode": config.mode,
        "tts": settings.tts,
        "max_stretch_pct": config.max_stretch_pct,
        "subtitle_mode": subtitle_meta.get("subtitle_mode") or "none",
        "subtitle_cue_count": int(subtitle_meta.get("cue_count") or 0),
        "segments": report_segments,
        "ambient_bed": ambient,
        "translations": {s.id: s.translated for s in all_segments},
        "layers": {s.id: s.layer for s in all_segments},
        "emotions": {sid: {"emotion": emo, "emotion_intensity": inten} for sid, (emo, inten) in emotions.items()},
    }
    (stage_dir / "sync_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage_dir / "fitted.json").write_text(json.dumps(fitted, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage_dir / "translated_final.json").write_text(
        json.dumps([s.to_dict() for s in all_segments], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def _rewrite_line(
    translator: Translator,
    settings: Settings,
    seg: DialogueSegment,
    text: str,
    *,
    direction: str,
    tts_duration: float,
    tighter: bool = False,
) -> str:
    window = seg.duration * (0.85 if tighter and direction == "shorter" else 1.0)
    if direction == "fuller":
        window = seg.duration * (1.1 if tighter else 1.0)
        return translator.rewrite_fuller(
            seg.text,
            text,
            source_lang=settings.source_lang,
            target_lang=settings.target_lang,
            duration_s=window,
            tts_duration_s=tts_duration,
        )
    return translator.rewrite_concise(
        seg.text,
        text,
        source_lang=settings.source_lang,
        target_lang=settings.target_lang,
        duration_s=max(0.4, window),
        tts_duration_s=tts_duration,
    )


def _speak(
    tts: TTSBackend,
    settings: Settings,
    work_dir: Path,
    refs: dict[str, str],
    seg: DialogueSegment,
    text: str,
    raw_path: Path,
    target_duration: float,
) -> None:
    ref = _speaker_ref(work_dir, refs, seg)
    use_emo_ref = settings.use_line_emotion_ref or settings.tts == "indextts2"
    emotion_ref = line_emotion_ref(work_dir, seg.id) if use_emo_ref else None
    tts.synthesize(
        text,
        raw_path,
        language=settings.target_lang,
        speaker_ref=ref,
        exaggeration=settings.chatterbox_exaggeration,
        cfg_weight=settings.chatterbox_cfg,
        emotion=seg.emotion,
        emotion_intensity=seg.emotion_intensity,
        emotion_ref=emotion_ref,
        target_duration=target_duration,
    )


def _boost_emotion_from_line(work_dir: Path, seg: DialogueSegment) -> None:
    ref = line_emotion_ref(work_dir, seg.id)
    if not ref:
        return
    try:
        audio, sr = load_wav(ref)
        audio_intensity = intensity_from_waveform(to_mono(audio), sr)
        seg.emotion_intensity = blend_emotion_intensity(seg.emotion_intensity, audio_intensity)
    except Exception:
        return


def _speaker_ref(work_dir: Path, refs: dict[str, str], seg: DialogueSegment) -> Path | None:
    if seg.speaker in refs:
        return Path(refs[seg.speaker])
    line_ref = line_emotion_ref(work_dir, seg.id)
    if line_ref:
        return line_ref
    secondary = work_dir / "stage3" / "secondary.wav"
    if secondary.exists():
        return secondary
    return None


def load_fitted(work_dir: Path) -> list[dict]:
    return json.loads((work_dir / "stage5" / "fitted.json").read_text(encoding="utf-8"))


def load_sync_report(work_dir: Path) -> dict:
    return json.loads((work_dir / "stage5" / "sync_report.json").read_text(encoding="utf-8"))


def _wav_duration(path: Path) -> float:
    audio, sr = load_wav(path)
    return duration_seconds(audio, sr)
