"""Stage 5 — per-line TTS, natural-timing rewrite, disk cache, and sync."""

from __future__ import annotations

import json
import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from autodub.asr.hallucination import looks_like_source_language
from autodub.audio.diarize import (
    GENDER_UNKNOWN,
    estimate_wav_gender,
    genders_conflict,
    same_gender_ref_ok,
)
from autodub.audio.envelope import transfer_line_envelope
from autodub.audio.ffmpeg import probe_duration
from autodub.audio.intelligibility import (
    MAX_INTELLIGIBILITY_RETRIES,
    check_intelligibility,
    pick_best_intelligibility,
    safer_retry_temperature,
    should_verify_clip,
    unload_intelligibility_model,
)
from autodub.audio.intensity import active_speech_rms, dialogue_target_db, match_intensity
from autodub.audio.io import duration_seconds, load_wav, save_wav, to_mono
from autodub.audio.prosody import extract_line_prosody, map_prosody_to_tts_params
from autodub.audio.stretch import time_stretch_to_duration
from autodub.audio.trim import trim_tts_wav
from autodub.config import Settings
from autodub.device import resolve_device
from autodub.emotion import (
    EmotionTag,
    blend_emotion_intensity,
    classify_line_emotion,
    intensity_from_waveform,
    is_high_emotion,
)
from autodub.gpu import (
    clamp_worker_count,
    cpu_prep_workers,
    effective_tts_workers_with_llm,
    log_worker_plan,
    plan_tts_workers,
    primary_gpu,
    probe_gpus,
    resolve_worker_count,
)
from autodub.vram import release_cuda_memory
from autodub.translate.llm_budget import apply_llm_vram_guard, local_llm_requested
from autodub.models import DialogueSegment
from autodub.tts.beats import synthesize_with_pauses
from autodub.retry import retry_call, retry_settings
from autodub.stages.speakers import line_emotion_ref, load_refs
from autodub.stages.translate import load_translated
from autodub.subtitles.meta import load_subtitle_meta
from autodub.sync.engine import (
    SyncConfig,
    TimedClip,
    available_window,
    compute_slacks,
    line_fits_window,
    plan_placements,
    sanitize_segments,
)
from autodub.sync.turns import expand_turn_window, merge_speaker_turns
from autodub.sync.rewrite import RewriteCandidate, pick_closest, rewrite_direction
from autodub.translate.base import Translator, compress_english, condense_to_window, expand_english, target_word_budget
from autodub.translate.factory import build_translator
from autodub.translate.fallback import FallbackTranslator
from autodub.translate.local_llm import LocalLLMTranslator
from autodub.tts.base import TTSBackend
from autodub.tts.cache import load_cached_segment, save_cached_segment, segment_fingerprint, wav_duration
from autodub.tts.factory import build_tts
from autodub.tts.guard import (
    MAX_GUARD_RETRIES,
    clean_tts_punctuation,
    is_runaway_clip,
    pick_best_take,
    score_take,
    tighter_tts_params,
)
from autodub.tts.parallel import synthesize_jobs_parallel

logger = logging.getLogger(__name__)

_STAGE5_TTS = None
_STAGE5_FALLBACK_TTS = None
_STAGE5_TTS_LOADS = 0
_STAGE5_FALLBACK_LOADS = 0
_STAGE5_TTS_LOCK = threading.Lock()


def stage5_model_load_counts() -> dict[str, int]:
    return {"tts": int(_STAGE5_TTS_LOADS), "fallback": int(_STAGE5_FALLBACK_LOADS)}


def reset_stage5_model_load_counts() -> None:
    global _STAGE5_TTS_LOADS, _STAGE5_FALLBACK_LOADS
    _STAGE5_TTS_LOADS = 0
    _STAGE5_FALLBACK_LOADS = 0


def _cached_stage5_tts(settings: Settings):
    global _STAGE5_TTS, _STAGE5_TTS_LOADS
    with _STAGE5_TTS_LOCK:
        if _STAGE5_TTS is None:
            _STAGE5_TTS = build_tts(settings)
            _STAGE5_TTS_LOADS += 1
            logger.info("Loaded Stage 5 TTS once for retries, rewrites, and pause alignment")
        return _STAGE5_TTS


def _cached_fallback_tts(settings: Settings):
    global _STAGE5_FALLBACK_TTS, _STAGE5_FALLBACK_LOADS
    with _STAGE5_TTS_LOCK:
        if _STAGE5_FALLBACK_TTS is None:
            fallback_settings = settings.model_copy(update={"tts": "chatterbox"})
            _STAGE5_FALLBACK_TTS = build_tts(fallback_settings)
            _STAGE5_FALLBACK_LOADS += 1
            logger.info("Loading standard Chatterbox once for the intelligibility retry loop")
        return _STAGE5_FALLBACK_TTS


def release_stage5_models() -> None:
    global _STAGE5_TTS, _STAGE5_FALLBACK_TTS
    with _STAGE5_TTS_LOCK:
        for attr in ("_STAGE5_TTS", "_STAGE5_FALLBACK_TTS"):
            model = globals()[attr]
            globals()[attr] = None
            if model is None:
                continue
            try:
                model.unload()
            except Exception:
                pass


def _verified_target_subtitles(work_dir: Path) -> bool:
    meta = load_subtitle_meta(work_dir)
    return str(meta.get("subtitle_mode") or "none") in {"external_target", "embedded_target"}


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
        max_borrow_before_ms=getattr(settings, "max_borrow_before_ms", 250),
        max_borrow_after_ms=getattr(settings, "max_borrow_after_ms", 350),
    )


def _prepare_native_anchors(work_dir: Path, settings: Settings) -> None:
    from autodub.tts.routing import uses_native_target_anchors

    if settings.backend == "stub" or not bool(getattr(settings, "use_native_anchors", True)):
        return
    if not uses_native_target_anchors(settings.source_lang, settings.target_lang):
        return
    try:
        from autodub.tts.anchors import ensure_native_anchors

        ensure_native_anchors(work_dir, settings.target_lang, sample_rate=settings.sample_rate)
    except Exception as exc:  # noqa: BLE001
        logger.info("Native target-language anchors skipped (%s)", exc)


def _maybe_native_anchor(
    work_dir: Path,
    seg: DialogueSegment,
    settings: Settings,
    speaker_ref: Path | None,
) -> Path | None:
    from autodub.tts.routing import uses_native_target_anchors

    if settings.backend == "stub" or not bool(getattr(settings, "use_native_anchors", True)):
        return speaker_ref
    if not uses_native_target_anchors(settings.source_lang, settings.target_lang):
        return speaker_ref
    try:
        from autodub.tts.anchors import load_anchor_index, pick_native_anchor

        anchors = load_anchor_index(work_dir, settings.target_lang)
        picked = pick_native_anchor(
            anchors,
            gender=str(seg.gender or "unknown"),
            age_group=str(seg.age_group or "unknown"),
            orig_f0_hz=float(seg.median_f0_hz or 0.0),
        )
        if picked is not None and Path(picked).exists():
            return Path(picked)
    except Exception as exc:  # noqa: BLE001
        logger.info("Native anchor fallback to speaker ref (%s)", exc)
    return speaker_ref


def _maybe_distance_eq(path: Path, seg: DialogueSegment, segments: list[DialogueSegment]) -> None:
    """Gentle presence cut when uncovered speech is much quieter than foreground."""
    fg_dbs = [
        float(item.original_db)
        for item in segments
        if item.is_foreground and item.original_db
    ]
    if not fg_dbs or not seg.original_db:
        return
    median_fg = sorted(fg_dbs)[len(fg_dbs) // 2]
    if float(seg.original_db) > median_fg - 8.0:
        return
    try:
        from autodub.audio.ffmpeg import run_ffmpeg

        tmp = Path(path).with_suffix(".distance.wav")
        run_ffmpeg(
            [
                "-i",
                str(path),
                "-af",
                "highpass=f=120,lowpass=f=6500,equalizer=f=3000:t=q:w=1.0:g=-1.5",
                str(tmp),
            ]
        )
        if tmp.exists():
            tmp.replace(path)
    except Exception as exc:  # noqa: BLE001
        logger.info("Distance EQ skipped for %s (%s)", seg.id, exc)


def _chunk_workers_int(settings: Settings) -> int:
    raw = getattr(settings, "chunk_workers", 1)
    text = str(raw or "1").strip().lower()
    if text in {"", "auto"}:
        return 1
    try:
        return max(1, int(text))
    except (TypeError, ValueError):
        return 1


def resolve_tts_workers(settings: Settings, pending: int | None = None) -> int:
    device = resolve_device(settings.device)
    backend = "stub" if settings.backend == "stub" else settings.tts
    plan = plan_tts_workers(
        backend=backend,
        device=device,
        chunk_workers=_chunk_workers_int(settings),
        pending=pending,
    )
    log_worker_plan(plan, stage="Stage 5 TTS")
    auto = plan.clamped
    requested = resolve_worker_count(settings.tts_workers, auto)
    if str(settings.tts_workers).strip().lower() in {"", "auto"}:
        return clamp_worker_count(requested, pending=pending)
    if pending is not None:
        return max(1, min(requested, int(pending)))
    return requested


def run_synthesize(
    work_dir: Path,
    settings: Settings,
    tts: TTSBackend | None = None,
    translator: Translator | None = None,
    media_duration: float | None = None,
    fps: float = 0.0,
    scene_cuts: list[float] | None = None,
    start_time: float = 0.0,
) -> dict:
    apply_llm_vram_guard(settings)
    _prepare_native_anchors(work_dir, settings)
    all_segments = sanitize_segments(load_translated(work_dir))
    from autodub.stages.qa import repair_translations_before_tts

    all_segments, translation_flags = repair_translations_before_tts(
        work_dir, all_segments, settings, translator=translator
    )
    cue_segments = [s for s in all_segments if s.is_dubbed]
    turns, cue_to_turn = merge_speaker_turns(all_segments)
    if turns:
        segments = [turn.to_segment() for turn in turns]
        logger.info(
            "Stage 5 merged %s subtitle cues into %s spoken turns",
            len(cue_segments),
            len(segments),
        )
    else:
        segments = list(cue_segments)
        turns = []
        cue_to_turn = {seg.id: seg.id for seg in cue_segments}
    (work_dir / "stage5").mkdir(parents=True, exist_ok=True)
    (work_dir / "stage5" / "turns.json").write_text(
        json.dumps(
            [
                {
                    "id": turn.id,
                    "cue_ids": turn.cue_ids,
                    "speaker": turn.speaker,
                    "start": turn.start,
                    "end": turn.end,
                    "text": turn.translated or turn.text,
                }
                for turn in turns
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    refs = load_refs(work_dir)
    config = sync_config_from_settings(settings)
    stage_dir = work_dir / "stage5"
    raw_dir = stage_dir / "raw"
    fit_dir = stage_dir / "fitted"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fit_dir.mkdir(parents=True, exist_ok=True)

    if media_duration is None:
        media_duration = probe_duration(work_dir / "stage1" / "audio.wav")

    unload_intelligibility_model()
    release_stage5_models()
    reset_stage5_model_load_counts()
    release_cuda_memory("before Stage 5 TTS workers")
    verified_target = _verified_target_subtitles(work_dir)

    prepared, faults = prepare_stage5_lines(work_dir, segments, refs, settings, raw_dir)
    vocals_path = work_dir / "stage1" / "vocals.wav"
    vocals_mono = None
    vocals_sr = None
    if vocals_path.exists():
        _vocals_audio, vocals_sr = load_wav(vocals_path)
        vocals_mono = to_mono(_vocals_audio)

    clips_for_slack = [
        TimedClip(item["seg"].id, item["seg"].speaker, item["seg"].start, item["seg"].end, item["seg"].duration, 0, item["seg"].layer)
        for item in prepared
    ]
    slacks = compute_slacks(clips_for_slack, media_duration, config) if clips_for_slack else []
    slack_by_id = {clip.segment_id: slacks[i] for i, clip in enumerate(clips_for_slack)}
    window_by_id = {
        clip.segment_id: available_window(clip, slacks[i][0], slacks[i][1], config)
        for i, clip in enumerate(clips_for_slack)
    }

    pending_jobs: list[dict] = []
    cached_ids: set[str] = set()
    raw_ready_ids: set[str] = set()
    for item in prepared:
        cached = load_cached_segment(stage_dir, item["seg"].id, item["fingerprint"], require_finalized=True)
        if cached:
            shutil.copy2(cached["path"], item["raw_path"])
            item["cached"] = cached
            cached_ids.add(item["seg"].id)
            logger.info("Stage 5 resume: skipping cached %s (%.2fs)", item["seg"].id, cached["duration"])
            continue
        raw_cached = load_cached_segment(
            stage_dir, item["seg"].id, item["fingerprint"], require_finalized=False
        )
        if raw_cached:
            shutil.copy2(raw_cached["path"], item["raw_path"])
            raw_ready_ids.add(item["seg"].id)
            logger.info("Stage 5 resume: reusing raw take %s; rewrite still pending", item["seg"].id)
            continue
        pending_jobs.append(_tts_job(item, item["text"], item["raw_path"], settings))

    workers = resolve_tts_workers(settings, pending=max(1, len(pending_jobs) or 1))
    if pending_jobs:
        workers = min(workers, len(pending_jobs))
    logger.info("Stage 5 TTS workers=%s (requested %s, pending %s)", workers, settings.tts_workers, len(pending_jobs))

    tts_owned = tts
    try:
        if pending_jobs:
            try:
                synthesize_jobs_parallel(
                    pending_jobs,
                    settings,
                    workers=workers,
                    tts=tts_owned,
                    on_complete=lambda row: _cache_raw_job(stage_dir, prepared, row),
                )
            except Exception as exc:  # noqa: BLE001 — isolate leftover lines below
                logger.warning("Stage 5 TTS pool failed (%s); retrying remaining lines one by one", exc)
                _synthesize_remaining_serial(pending_jobs, settings, tts_owned)
                _cache_finished_raw_lines(stage_dir, prepared, cached_ids)

        _trim_prepared_takes(prepared, settings, cached_ids)
        tts_owned = _guard_runaway_takes(
            prepared,
            settings,
            cached_ids,
            window_by_id,
            tts_owned,
            workers=workers,
            faults=faults,
        )
        tts_owned = _guard_unintelligible_takes(
            prepared,
            settings,
            cached_ids,
            window_by_id,
            tts_owned,
            workers=workers,
            faults=faults,
        )
        _retry_gender_mismatches(prepared, settings, tts_owned, cached_ids)
        _cache_finished_raw_lines(stage_dir, prepared, cached_ids)

        rewrite_items: list[dict] = []
        for item in prepared:
            if item["seg"].id in cached_ids:
                continue
            raw_path = item["raw_path"]
            if not raw_path.exists() or raw_path.stat().st_size <= 0:
                _fallback_line_audio(item, settings, faults, reason="tts_missing_output")
                continue
            try:
                tts_dur = wav_duration(raw_path)
            except Exception as exc:  # noqa: BLE001
                _fallback_line_audio(item, settings, faults, reason=f"tts_unreadable: {exc}")
                continue
            item["raw_duration"] = tts_dur
            item["tts_dur"] = tts_dur
            item["candidates"] = [RewriteCandidate(text=item["text"], duration=tts_dur, attempt=0, path=str(raw_path))]
            item["attempt_rows"] = [
                {
                    "attempt": 0,
                    "direction": "original",
                    "text": item["text"],
                    "duration": tts_dur,
                    "ratio": tts_dur / max(item["seg"].duration, 0.04),
                }
            ]
            window = window_by_id.get(item["seg"].id, item["seg"].duration)
            if not line_fits_window(tts_dur, window, config) and config.max_rewrite_attempts > 0:
                rewrite_items.append(item)

        if rewrite_items and bool(getattr(settings, "dialogue_variants", True)):
            tts_owned = _synthesize_dialogue_variants(
                rewrite_items,
                settings,
                window_by_id,
                raw_dir,
                tts_owned,
                translator=translator,
                verified_target=verified_target,
                workers=workers,
            )
            rewrite_items = [
                item
                for item in rewrite_items
                if not line_fits_window(
                    float((item.get("candidates") or [RewriteCandidate(item["text"], item.get("tts_dur") or 0.25, 0)])[-1].duration),
                    window_by_id.get(item["seg"].id, item["seg"].duration),
                    config,
                )
            ]

        if rewrite_items:
            if not verified_target:
                translator = translator or build_translator(settings)
            local_llm_rewrite = (not verified_target) and _translator_uses_local_llm(translator, settings)
            if local_llm_rewrite:
                tts_owned = _pause_tts_for_llm(tts_owned, workers=workers, settings=settings)
            active = list(rewrite_items)
            for attempt in range(1, config.max_rewrite_attempts + 1):
                rewrite_jobs: list[dict] = []
                if translator is None and not verified_target:
                    translator = build_translator(settings)
                    if local_llm_rewrite:
                        tts_owned = _pause_tts_for_llm(tts_owned, workers=workers, settings=settings)
                for item in active:
                    window = window_by_id.get(item["seg"].id, item["seg"].duration)
                    tts_dur = item["candidates"][-1].duration
                    text = item["candidates"][-1].text
                    if line_fits_window(tts_dur, window, config):
                        continue
                    direction = rewrite_direction(tts_dur, window, config.max_stretch_pct)
                    too_early = (float(window) - float(tts_dur)) >= 1.5
                    if config.mode == "natural" and direction != "shorter" and not too_early:
                        continue
                    if too_early:
                        direction = "fuller"
                    rewritten = _rewrite_line(
                        translator,
                        settings,
                        item["seg"],
                        text,
                        direction=direction,
                        tts_duration=tts_dur,
                        window=window,
                        verified_target=verified_target,
                    )
                    if not rewritten or rewritten.strip() == text.strip():
                        rewritten = _rewrite_line(
                            translator,
                            settings,
                            item["seg"],
                            text + " ",
                            direction=direction,
                            tts_duration=tts_dur,
                            window=window,
                            tighter=True,
                            verified_target=verified_target,
                        )
                    text = (rewritten or text).strip()
                    cand_path = raw_dir / f"{item['seg'].id}_r{attempt}.wav"
                    item["rewrite_text"] = text
                    item["rewrite_attempt"] = attempt
                    item["rewrite_direction"] = direction
                    item["rewrite_path"] = cand_path
                    rewrite_jobs.append(_tts_job(item, text, cand_path, settings, job_id=f"{item['seg'].id}_r{attempt}"))
                if not rewrite_jobs:
                    break
                if local_llm_rewrite and translator is not None:
                    translator.unload()
                    translator = None
                    release_cuda_memory("Stage 5 unload LLM before rewrite TTS")
                    logger.info("Stage 5 paused TTS workers during LLM rewrite; resuming full-parallel TTS")
                rewrite_workers = workers
                try:
                    rewrite_tts = tts_owned or _cached_stage5_tts(settings)
                    synthesize_jobs_parallel(
                        rewrite_jobs,
                        settings,
                        workers=1 if rewrite_tts is not None else rewrite_workers,
                        tts=rewrite_tts,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Rewrite TTS failed (%s); keeping previous takes", exc)
                    _synthesize_remaining_serial(rewrite_jobs, settings, None)
                still_open: list[dict] = []
                for item in active:
                    cand_path = item.get("rewrite_path")
                    if not cand_path or not Path(cand_path).exists():
                        continue
                    try:
                        _trim_wav_path(Path(cand_path), item, settings)
                        new_dur = wav_duration(Path(cand_path))
                    except Exception:
                        continue
                    text = item.get("rewrite_text") or item["text"]
                    item["candidates"].append(
                        RewriteCandidate(
                            text=text,
                            duration=new_dur,
                            attempt=int(item.get("rewrite_attempt") or attempt),
                            path=str(cand_path),
                        )
                    )
                    item["attempt_rows"].append(
                        {
                            "attempt": int(item.get("rewrite_attempt") or attempt),
                            "direction": item.get("rewrite_direction") or "shorter",
                            "text": text,
                            "duration": new_dur,
                            "ratio": new_dur / max(item["seg"].duration, 0.04),
                        }
                    )
                    logger.info(
                        "Rewrite %s attempt %s (%s) -> %.2fs (window %.2fs): %s",
                        item["seg"].id,
                        item.get("rewrite_attempt"),
                        item.get("rewrite_direction"),
                        new_dur,
                        window_by_id.get(item["seg"].id, item["seg"].duration),
                        text,
                    )
                    window = window_by_id.get(item["seg"].id, item["seg"].duration)
                    if not line_fits_window(new_dur, window, config):
                        still_open.append(item)
                active = still_open
                if still_open and local_llm_rewrite and translator is None:
                    translator = build_translator(settings)
                    tts_owned = _pause_tts_for_llm(tts_owned, workers=workers, settings=settings)

        clips: list[TimedClip] = []
        texts: dict[str, str] = {}
        originals: dict[str, str] = {}
        emotions: dict[str, tuple[str, float]] = {}
        attempts_log: dict[str, list[dict]] = {}
        raw_durations: dict[str, float] = {}
        pending_finalize: list[dict] = []
        for item in prepared:
            seg = item["seg"]
            originals[seg.id] = item["original"]
            if item.get("cached"):
                cached = item["cached"]
                text = str(cached.get("text") or item["text"])
                tts_dur = float(cached["duration"])
                rewrite_count = int(cached.get("rewrite_count") or 0)
                raw_durations[seg.id] = float(cached.get("raw_duration") or tts_dur)
                attempts_log[seg.id] = list(cached.get("attempts") or [])
                item["final_text"] = text
                item["final_duration"] = tts_dur
                item["final_rewrite_count"] = rewrite_count
            else:
                window = window_by_id.get(seg.id, seg.duration)
                chosen = pick_closest(item.get("candidates") or [RewriteCandidate(item["text"], item.get("tts_dur") or 0.25, 0, str(item["raw_path"]))], window)
                chosen_path = Path(chosen.path)
                if chosen_path.resolve() != item["raw_path"].resolve() and chosen_path.exists():
                    shutil.copy2(chosen_path, item["raw_path"])
                    item["needs_intel_recheck"] = True
                if (chosen.text or "").strip() != (item.get("text") or "").strip():
                    item["needs_intel_recheck"] = True
                text = chosen.text
                tts_dur = chosen.duration
                rewrite_count = chosen.attempt
                raw_durations[seg.id] = float(item.get("raw_duration") or tts_dur)
                attempts_log[seg.id] = list(item.get("attempt_rows") or [])
                item["final_text"] = text
                item["final_duration"] = tts_dur
                item["final_rewrite_count"] = rewrite_count
                pending_finalize.append(item)
            texts[seg.id] = item["final_text"]

        _resynthesize_paused_lines(
            pending_finalize,
            texts,
            settings,
            tts=tts_owned or (_cached_stage5_tts(settings) if pending_finalize else None),
        )
        for item in pending_finalize:
            tts_dur = float(item.get("final_duration") or 0.25)
            if item["raw_path"].exists():
                try:
                    _trim_wav_path(item["raw_path"], item, settings)
                    tts_dur = wav_duration(item["raw_path"])
                except Exception:
                    pass
                _guard_single_take(item, settings, window_by_id, faults)
            item["final_duration"] = tts_dur
        recheck = [
            item
            for item in pending_finalize
            if item.get("needs_intel_recheck") or not (item.get("tts_intelligibility") or {}).get("checked")
        ]
        if recheck:
            _guard_unintelligible_takes(
                recheck,
                settings,
                set(),
                window_by_id,
                tts_owned or _cached_stage5_tts(settings),
                workers=1,
                faults=faults,
            )
        for item in pending_finalize:
            seg = item["seg"]
            tts_dur = float(item.get("final_duration") or 0.25)
            if item["raw_path"].exists():
                try:
                    tts_dur = wav_duration(item["raw_path"])
                except Exception:
                    pass
            item["final_duration"] = tts_dur
            try:
                save_cached_segment(
                    stage_dir,
                    seg.id,
                    wav_src=item["raw_path"],
                    fingerprint=item["fingerprint"],
                    text=item["final_text"],
                    speaker=seg.speaker,
                    duration=tts_dur,
                    rewrite_count=int(item.get("final_rewrite_count") or 0),
                    attempts=attempts_log[seg.id],
                    raw_duration=raw_durations[seg.id],
                    emotion=seg.emotion,
                    emotion_intensity=seg.emotion_intensity,
                    finalized=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not persist Stage 5 cache for %s: %s", seg.id, exc)

        for item in prepared:
            seg = item["seg"]
            text = str(item.get("final_text") or item["text"])
            tts_dur = float(item.get("final_duration") or 0.25)
            rewrite_count = int(item.get("final_rewrite_count") or 0)
            clip = TimedClip(seg.id, seg.speaker, seg.start, seg.end, tts_dur, rewrite_count, seg.layer)
            clips.append(clip)
            texts[seg.id] = text
            emotions[seg.id] = (seg.emotion, seg.emotion_intensity)
            seg.translated = text
            seg.rewrite_count = rewrite_count
    finally:
        from autodub.model_pool import keep_models

        keep = bool(getattr(settings, "keep_models_loaded", True)) and keep_models()
        if not keep:
            if tts_owned is not None:
                tts_owned.unload()
            release_stage5_models()
            if translator is not None:
                translator.unload()
            # Keep tiny.en cached for Stage 6 QA; only TTS/LLM leave VRAM here.
            release_cuda_memory("after Stage 5 TTS")
        else:
            logger.info("Keeping Stage 5 TTS and back-ASR loaded for the next chunk")
            if translator is not None:
                translator.unload()

    decisions = plan_placements(clips, media_duration=media_duration, config=config)
    # Snap to frames first so scene-cut avoidance is the last timing edit and
    # cannot be undone by a later snap that walks an end back across a cut.
    if settings.frame_snap and fps and fps > 0:
        from autodub.sync.frames import snap_decisions_to_frames

        snapped = snap_decisions_to_frames(
            decisions,
            fps,
            min_speed=config.min_speed,
            max_speed=config.max_speed,
            gap_s=config.min_gap_s,
            media_duration=media_duration,
            start_time=start_time,
        )
        logger.info("Frame snap at %.3f fps: adjusted %s of %s lines", fps, snapped, len(decisions))
    if settings.scene_cut_avoid and scene_cuts:
        from autodub.sync.frames import snap_cut_safe_frames
        from autodub.sync.scenes import avoid_cut_straddle

        moved = avoid_cut_straddle(
            decisions, scene_cuts, min_speed=config.min_speed, max_speed=config.max_speed, fps=fps
        )
        logger.info("Scene cuts: %s cuts, adjusted %s lines that crossed a cut", len(scene_cuts), moved)
        if settings.frame_snap and fps and fps > 0:
            snap_cut_safe_frames(
                decisions,
                scene_cuts,
                fps,
                start_time=start_time,
                min_speed=config.min_speed,
                max_speed=config.max_speed,
            )
    by_id = {s.id: s for s in segments}
    prepared_by_id = {item["seg"].id: item for item in prepared}
    fitted: list[dict] = []
    report_segments = []
    attempts_retry, backoff = retry_settings(settings)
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
        try:
            stretch_target = _cap_stretch_target(
                raw_path,
                decision.target_duration,
                max_stretch_pct=config.max_stretch_pct,
            )
            retry_call(
                lambda rp=raw_path, st=stretched, td=stretch_target: time_stretch_to_duration(rp, st, td),
                attempts=attempts_retry,
                backoff_s=backoff,
                label=f"stretch {decision.segment_id}",
            )
            if getattr(seg, "origin", "") == "uncovered" and seg.original_db:
                # Uncovered speech keeps its own measured RMS: a loud side
                # character stays foreground-strong, a quiet talker stays quiet.
                target_db = float(seg.original_db)
            else:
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
            if getattr(seg, "origin", "") == "uncovered":
                _maybe_distance_eq(fit_path, seg, segments)
            if settings.envelope_transfer and vocals_path.exists():
                try:
                    if vocals_mono is not None and vocals_sr:
                        from autodub.audio.envelope import transfer_intensity_envelope

                        a = max(0, int(float(seg.start) * vocals_sr))
                        b = min(len(vocals_mono), int(float(seg.end) * vocals_sr))
                        transfer_intensity_envelope(fit_path, vocals_mono[a:b], vocals_sr, fit_path)
                    else:
                        transfer_line_envelope(
                            fit_path,
                            vocals_path,
                            float(seg.start),
                            float(seg.end),
                            fit_path,
                        )
                    matched_db = float(seg.target_db or matched_db)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Envelope transfer skipped for %s: %s", decision.segment_id, exc)
            pitch_st = float(getattr(settings, "dialogue_pitch_semitones", 0.8) or 0.0)
            if abs(pitch_st) >= 0.04 or float(seg.median_f0_hz or 0.0) > 0.0:
                try:
                    from autodub.audio.pitch import apply_dialogue_pitch

                    pitched = fit_dir / f"{decision.segment_id}_pitch.wav"
                    apply_dialogue_pitch(
                        fit_path,
                        pitched,
                        global_semitones=pitch_st,
                        original_f0_hz=float(seg.median_f0_hz or 0.0),
                        gender=str(seg.gender or ""),
                    )
                    if pitched.exists():
                        pitched.replace(fit_path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Dialogue pitch skipped for %s: %s", decision.segment_id, exc)
        except Exception as exc:  # noqa: BLE001 — keep the episode going with the raw take
            logger.warning("Fit/intensity failed for %s (%s); using raw TTS audio", decision.segment_id, exc)
            faults.append({"segment_id": decision.segment_id, "stage": 5, "error": str(exc), "fallback": "raw_tts"})
            if raw_path.exists():
                shutil.copy2(raw_path, fit_path)
            else:
                _write_silence(fit_path, max(0.25, decision.target_duration), settings.sample_rate)
            matched_db = float(seg.original_db or -22.0)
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
                "duration": float(decision.target_duration),
                "tts_intelligibility": (prepared_by_id.get(decision.segment_id) or {}).get("tts_intelligibility"),
            }
        )
        report_segments.append(decision.to_dict())

    turn_by_id = {turn.id: turn for turn in turns}
    expanded_segments: list[dict] = []
    for row in report_segments:
        turn = turn_by_id.get(row.get("segment_id"))
        if turn is None or len(turn.cues) <= 1:
            expanded_segments.append(row)
            continue
        for cue_row in expand_turn_window(turn, float(row["placed_start"]), float(row["placed_end"])):
            expanded = dict(row)
            expanded.update(cue_row)
            expanded["original_duration"] = max(0.04, cue_row["original_end"] - cue_row["original_start"])
            cue = next((c for c in turn.cues if c.id == cue_row["segment_id"]), None)
            if cue is not None:
                expanded["split_group"] = cue.split_group
            expanded_segments.append(expanded)
    if expanded_segments:
        report_segments = expanded_segments
    from autodub.subtitles.multispeaker import remerge_speaker_turns

    for row in report_segments:
        seg = by_id.get(row.get("segment_id"))
        if seg is not None and getattr(seg, "split_group", ""):
            row["split_group"] = seg.split_group
            row.setdefault("original_start", seg.start)
            row.setdefault("original_end", seg.end)
    report_segments = remerge_speaker_turns(report_segments)
    placed_by_id = {row.get("segment_id"): row for row in report_segments}
    for item in fitted:
        row = placed_by_id.get(item.get("segment_id"))
        if not row:
            continue
        if not (row.get("split_group") or row.get("remerge_trimmed")):
            continue
        placed_start = float(row.get("placed_start", item.get("start") or 0.0))
        placed_end = float(row.get("placed_end", placed_start + float(item.get("duration") or 0.04)))
        placed_dur = max(0.04, placed_end - placed_start)
        head_s = max(0.0, placed_start - float(item.get("start") or 0.0))
        item["start"] = placed_start
        item["duration"] = placed_dur
        _trim_fitted_clip(
            Path(item["path"]),
            placed_dur,
            head_s=head_s,
            max_stretch_pct=float(settings.max_stretch_pct),
        )

    ambient = [s.to_dict() for s in all_segments if s.is_ambient_bed]
    subtitle_meta = load_subtitle_meta(work_dir)
    report = {
        "sync_mode": config.mode,
        "tts": settings.tts,
        "tts_workers": workers,
        "max_stretch_pct": config.max_stretch_pct,
        "max_rewrite_attempts": config.max_rewrite_attempts,
        "cached_segments": sorted(cached_ids),
        "faults": faults,
        "translation_flags": translation_flags,
        "tts_guard": [item.get("tts_guard") for item in prepared if item.get("tts_guard")],
        "tts_intelligibility": [item.get("tts_intelligibility") for item in prepared if item.get("tts_intelligibility")],
        "verify_tts_intelligibility": settings.verify_tts_intelligibility,
        "subtitle_mode": subtitle_meta.get("subtitle_mode") or "none",
        "subtitle_cue_count": int(subtitle_meta.get("cue_count") or 0),
        "segments": report_segments,
        "ambient_bed": ambient,
        "translations": {s.id: s.translated for s in all_segments},
        "turn_map": cue_to_turn,
        "turns": [
            {"id": turn.id, "cue_ids": turn.cue_ids, "speaker": turn.speaker, "text": turn.translated or turn.text}
            for turn in turns
        ],
        "layers": {s.id: s.layer for s in all_segments},
        "emotions": {sid: {"emotion": emo, "emotion_intensity": inten} for sid, (emo, inten) in emotions.items()},
        "available_windows": window_by_id,
        "slacks": {sid: {"before": pair[0], "after": pair[1]} for sid, pair in slack_by_id.items()},
    }
    (stage_dir / "sync_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage_dir / "fitted.json").write_text(json.dumps(fitted, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage_dir / "translated_final.json").write_text(
        json.dumps([s.to_dict() for s in all_segments], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def prepare_stage5_lines(
    work_dir: Path,
    segments: list[DialogueSegment],
    refs: dict,
    settings: Settings,
    raw_dir: Path,
) -> tuple[list[dict], list[dict]]:
    """Extract prosody / speaker refs for every dubbed line, in parallel on CPU."""
    faults: list[dict] = []
    if not segments:
        return [], faults
    workers = cpu_prep_workers(pending=len(segments))
    logger.info("Stage 5 preparing %s lines with %s CPU threads", len(segments), workers)

    vocals_mono = None
    vocals_sr = None
    vocals_path = work_dir / "stage1" / "vocals.wav"
    if vocals_path.exists():
        audio, vocals_sr = load_wav(vocals_path)
        vocals_mono = to_mono(audio)

    cache = _Stage5PrepCache()
    cache.prewarm(work_dir, refs, segments)
    speaker_medians = _speaker_median_rms(segments, vocals_mono, vocals_sr)

    def _one(seg: DialogueSegment) -> dict | None:
        return _prepare_stage5_line(
            work_dir,
            seg,
            refs,
            settings,
            raw_dir,
            vocals_mono=vocals_mono,
            vocals_sr=vocals_sr,
            cache=cache,
            speaker_median_rms=speaker_medians.get(seg.speaker or "SPEAKER_00"),
        )

    prepared: list[dict] = []
    if workers == 1 or len(segments) == 1:
        rows = [_one(seg) for seg in segments]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage5-prep") as pool:
            rows = list(pool.map(_one, segments))
    for row in rows:
        if row is not None:
            prepared.append(row)
    return prepared, faults


class _Stage5PrepCache:
    """Per-run cache so each unique speaker/line WAV is analysed once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.gender: dict[str, str] = {}
        self.clean: dict[str, bool] = {}
        self.duration: dict[str, float] = {}
        self.prosody: dict[str, object] = {}

    def prewarm(self, work_dir: Path, refs: dict, segments: list[DialogueSegment]) -> None:
        from autodub.audio.diarize import warm_wav_analysis_cache

        paths: list[Path] = []
        for ref in (refs or {}).values():
            if ref:
                paths.append(Path(ref))
        secondary = work_dir / "stage3" / "secondary.wav"
        if secondary.exists():
            paths.append(secondary)
        lines_dir = work_dir / "stage3" / "lines"
        if lines_dir.exists():
            paths.extend(sorted(lines_dir.glob("*.wav")))
        for seg in segments:
            line_ref = line_emotion_ref(work_dir, seg.id)
            if line_ref:
                paths.append(line_ref)
        warm_wav_analysis_cache(paths)
        for path in paths:
            self.gender_of(path)
            self.is_clean(path)
            self.duration_of(path)
            self.prosody_of(path)

    def _key(self, path: Path | str) -> str:
        try:
            return str(Path(path).resolve())
        except OSError:
            return str(path)

    def gender_of(self, path: Path | None) -> str:
        if path is None or not Path(path).exists():
            return GENDER_UNKNOWN
        key = self._key(path)
        with self._lock:
            cached = self.gender.get(key)
        if cached is not None:
            return cached
        gender, _f0 = estimate_wav_gender(path)
        with self._lock:
            self.gender[key] = gender
        return gender

    def is_clean(self, path: Path | None) -> bool:
        if path is None or not Path(path).exists():
            return False
        key = self._key(path)
        with self._lock:
            cached = self.clean.get(key)
        if cached is not None:
            return cached
        value = _ref_is_clean_uncached(Path(path))
        with self._lock:
            self.clean[key] = value
        return value

    def duration_of(self, path: Path | None) -> float:
        if path is None or not Path(path).exists():
            return 0.0
        key = self._key(path)
        with self._lock:
            cached = self.duration.get(key)
        if cached is not None:
            return cached
        try:
            value = float(wav_duration(path))
        except Exception:
            value = 0.0
        with self._lock:
            self.duration[key] = value
        return value

    def prosody_of(self, path: Path | None):
        if path is None or not Path(path).exists():
            return None
        key = self._key(path)
        with self._lock:
            cached = self.prosody.get(key)
        if cached is not None:
            return cached
        try:
            value = extract_line_prosody(Path(path), 0.0, 1e9, pause_s=0.25)
        except Exception:
            value = None
        with self._lock:
            self.prosody[key] = value
        return value


def _prepare_stage5_line(
    work_dir: Path,
    seg: DialogueSegment,
    refs: dict,
    settings: Settings,
    raw_dir: Path,
    vocals_mono=None,
    vocals_sr: int | None = None,
    cache: _Stage5PrepCache | None = None,
    speaker_median_rms: float | None = None,
) -> dict | None:
    text = (seg.translated or "").strip()
    if not text or looks_like_source_language(text, settings.source_lang, settings.target_lang):
        text = (seg.translated or seg.text or "").strip()
        if looks_like_source_language(text, settings.source_lang, settings.target_lang):
            logger.warning("Skipping untranslated source-language line %s: %s", seg.id, text)
            return None
    originals_text = text
    _boost_emotion_from_line(work_dir, seg, speaker_median_rms=speaker_median_rms)
    prosody = _apply_acoustic_prosody(
        work_dir,
        seg,
        settings,
        vocals_mono=vocals_mono,
        vocals_sr=vocals_sr,
        speaker_median_rms=speaker_median_rms,
    )
    if not seg.original_translated:
        seg.original_translated = text
    pause_s = 0.0
    for pause in list(getattr(prosody, "pauses", None) or []):
        pause_s += float(getattr(pause, "duration", 0.0) or 0.0)
    from autodub.sync.length import original_rate
    from autodub.translate.base import spoken_budget_seconds

    pace = settings.words_per_second
    measured = original_rate(seg)
    if measured > 0:
        pace = max(2.0, min(3.4, measured if measured < 8 else settings.words_per_second))
    budget = target_word_budget(spoken_budget_seconds(seg.duration, pause_s), pace)
    logger.info(
        "Line %s layer=%s window=%.2fs budget~%s words original_db=%.1f",
        seg.id,
        seg.layer,
        seg.duration,
        budget,
        seg.original_db,
    )
    speaker_ref, emotion_ref = _select_line_refs(work_dir, refs, seg, prosody, settings, cache=cache)
    speaker_ref = _maybe_native_anchor(work_dir, seg, settings, speaker_ref)
    mapped = map_prosody_to_tts_params(
        prosody,
        seg.emotion,
        seg.emotion_intensity,
        base_exaggeration=settings.chatterbox_exaggeration,
        base_cfg=settings.chatterbox_cfg,
    )
    fingerprint = segment_fingerprint(
        text=text,
        speaker=seg.speaker,
        emotion=str(mapped["emotion"]),
        emotion_intensity=float(mapped["emotion_intensity"]),
        tts=settings.tts if settings.backend != "stub" else "stub",
        target_lang=settings.target_lang,
        sample_rate=settings.sample_rate,
        exaggeration=float(mapped["exaggeration"]),
        cfg_weight=float(mapped["cfg_weight"]),
        speaker_ref=str(speaker_ref) if speaker_ref else "",
        emotion_ref=str(emotion_ref) if emotion_ref else "",
        sync_mode=settings.sync_mode,
        max_rewrite_attempts=settings.max_rewrite_attempts,
    )
    return {
        "seg": seg,
        "text": text,
        "original": originals_text,
        "speaker_ref": speaker_ref,
        "emotion_ref": emotion_ref,
        "fingerprint": fingerprint,
        "raw_path": raw_dir / f"{seg.id}.wav",
        "prosody": prosody,
        "mapped": mapped,
    }


def _cache_raw_job(stage_dir: Path, prepared: list[dict], row: dict) -> None:
    job_id = str(row.get("id") or "")
    item = next((entry for entry in prepared if entry["seg"].id == job_id), None)
    if item is None:
        return
    _cache_one_raw_line(stage_dir, item)


def _cache_one_raw_line(stage_dir: Path, item: dict) -> None:
    raw_path = Path(item["raw_path"])
    if not raw_path.exists() or raw_path.stat().st_size <= 0:
        return
    try:
        duration = wav_duration(raw_path)
        save_cached_segment(
            stage_dir,
            item["seg"].id,
            wav_src=raw_path,
            fingerprint=item["fingerprint"],
            text=item["text"],
            speaker=item["seg"].speaker,
            duration=duration,
            rewrite_count=0,
            raw_duration=duration,
            emotion=item["seg"].emotion,
            emotion_intensity=item["seg"].emotion_intensity,
            finalized=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not persist Stage 5 raw cache for %s: %s", item["seg"].id, exc)


def _cache_finished_raw_lines(stage_dir: Path, prepared: list[dict], cached_ids: set[str]) -> None:
    """Persist completed per-line WAVs immediately so an OOM retry never drops finished work."""
    for item in prepared:
        if item["seg"].id in cached_ids:
            continue
        _cache_one_raw_line(stage_dir, item)


def _tts_job(item: dict, text: str, output: Path, settings: Settings, job_id: str | None = None) -> dict:
    from autodub.tts.names import normalize_tts_names

    spoken = normalize_tts_names(text)
    return {
        "id": job_id or item["seg"].id,
        "text": spoken,
        "output": str(output),
        "language": settings.target_lang,
        "speaker_ref": str(item["speaker_ref"]) if item.get("speaker_ref") else "",
        "emotion_ref": str(item["emotion_ref"]) if item.get("emotion_ref") else "",
        "exaggeration": float((item.get("mapped") or {}).get("exaggeration") or settings.chatterbox_exaggeration),
        "cfg_weight": float((item.get("mapped") or {}).get("cfg_weight") or settings.chatterbox_cfg),
        "emotion": str((item.get("mapped") or {}).get("emotion") or item["seg"].emotion),
        "emotion_intensity": float((item.get("mapped") or {}).get("emotion_intensity") or item["seg"].emotion_intensity),
        "target_duration": item["seg"].duration,
        "temperature": item.get("temperature"),
    }


def _synthesize_remaining_serial(jobs: list[dict], settings: Settings, tts: TTSBackend | None) -> None:
    owned = tts or build_tts(settings)
    attempts, backoff = retry_settings(settings)
    try:
        from autodub.tts.parallel import _group_jobs_by_route

        for job in _group_jobs_by_route(jobs, owned):
            output = Path(job["output"])
            if output.exists() and output.stat().st_size > 0:
                continue
            try:
                retry_call(
                    lambda j=job, dest=output: owned.synthesize(
                        j["text"],
                        dest,
                        language=j["language"],
                        speaker_ref=Path(j["speaker_ref"]) if j.get("speaker_ref") else None,
                        exaggeration=float(j.get("exaggeration") or 0.5),
                        cfg_weight=j.get("cfg_weight"),
                        emotion=j.get("emotion") or "neutral",
                        emotion_intensity=float(j.get("emotion_intensity") or 0.4),
                        emotion_ref=Path(j["emotion_ref"]) if j.get("emotion_ref") else None,
                        target_duration=j.get("target_duration"),
                        temperature=j.get("temperature"),
                    ),
                    attempts=max(attempts, int(settings.tts_retry_attempts or 4)),
                    backoff_s=backoff,
                    label=f"tts {job['id']}",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("TTS line %s failed after retries: %s", job["id"], exc)
    finally:
        if tts is None:
            owned.unload()


def _fallback_line_audio(item: dict, settings: Settings, faults: list[dict], *, reason: str) -> None:
    duration = max(0.25, float(item["seg"].duration) * 0.6)
    _write_silence(item["raw_path"], duration, settings.sample_rate)
    item["raw_duration"] = duration
    item["tts_dur"] = duration
    item["candidates"] = [RewriteCandidate(text=item["text"], duration=duration, attempt=0, path=str(item["raw_path"]))]
    item["attempt_rows"] = [{"attempt": 0, "direction": "fallback", "text": item["text"], "duration": duration, "ratio": duration / max(item["seg"].duration, 0.04)}]
    faults.append({"segment_id": item["seg"].id, "stage": 5, "error": reason, "fallback": "silence"})
    logger.warning("Stage 5 fallback silence for %s (%s)", item["seg"].id, reason)


def _write_silence(path: Path, duration: float, sample_rate: int) -> None:
    n = max(1, int(float(duration) * sample_rate))
    save_wav(path, np.zeros(n, dtype=np.float32), sample_rate)


def _synthesize_dialogue_variants(
    items: list[dict],
    settings: Settings,
    window_by_id: dict,
    raw_dir: Path,
    tts_owned,
    *,
    translator=None,
    verified_target: bool = False,
    workers: int = 1,
):
    """Generate tight/standard/expanded variants and synthesize at most the top 2."""
    from autodub.sync.variants import (
        generate_rule_variants,
        pick_best_fitted_variant,
        rank_variants,
        request_llm_variants,
        speaker_syllable_rate,
        top_variants_for_tts,
    )

    use_llm = (not verified_target) and _translator_uses_local_llm(translator, settings)
    if use_llm and translator is None:
        try:
            translator = build_translator(settings)
        except Exception:
            translator = None
            use_llm = False
    jobs: list[dict] = []
    for item in items:
        window = float(window_by_id.get(item["seg"].id, item["seg"].duration) or item["seg"].duration)
        text = str(item.get("text") or "")
        rate = speaker_syllable_rate([(text, float(item.get("tts_dur") or 0.0))])
        if use_llm and translator is not None:
            variants = request_llm_variants(
                translator,
                text,
                window_s=window,
                speaker=str(item["seg"].speaker or ""),
            )
            variants = rank_variants(variants, window_s=window, speaker_rate=rate)
        else:
            variants = generate_rule_variants(text, window_s=window, speaker_rate=rate)
        chosen = top_variants_for_tts(variants, limit=int(getattr(settings, "max_variant_synths", 2) or 2))
        item["variant_rows"] = []
        for idx, variant in enumerate(chosen):
            if variant.text.strip() == text.strip() and item["raw_path"].exists():
                item["variant_rows"].append(
                    {"kind": variant.kind, "text": variant.text, "duration": float(item.get("tts_dur") or 0.0), "path": str(item["raw_path"])}
                )
                continue
            path = raw_dir / f"{item['seg'].id}_v{idx}.wav"
            jobs.append(_tts_job(item, variant.text, path, settings, job_id=f"{item['seg'].id}_v{idx}"))
            item.setdefault("variant_jobs", []).append({"kind": variant.kind, "text": variant.text, "path": path})
    if jobs:
        try:
            rewrite_tts = tts_owned or _cached_stage5_tts(settings)
            synthesize_jobs_parallel(
                jobs,
                settings,
                workers=1 if rewrite_tts is not None else max(1, workers),
                tts=rewrite_tts,
            )
            tts_owned = rewrite_tts
        except Exception as exc:  # noqa: BLE001
            logger.warning("Variant TTS failed (%s); keeping original takes", exc)
            _synthesize_remaining_serial(jobs, settings, tts_owned)
    for item in items:
        window = float(window_by_id.get(item["seg"].id, item["seg"].duration) or item["seg"].duration)
        rows = list(item.get("variant_rows") or [])
        for job in item.get("variant_jobs") or []:
            path = Path(job["path"])
            if not path.exists():
                continue
            try:
                _trim_wav_path(path, item, settings)
                dur = wav_duration(path)
            except Exception:
                continue
            rows.append({"kind": job["kind"], "text": job["text"], "duration": dur, "path": str(path)})
            item["candidates"].append(RewriteCandidate(text=job["text"], duration=dur, attempt=1, path=str(path)))
            item["attempt_rows"].append(
                {
                    "attempt": 1,
                    "direction": job["kind"],
                    "text": job["text"],
                    "duration": dur,
                    "ratio": dur / max(item["seg"].duration, 0.04),
                }
            )
        if not rows:
            continue
        best = pick_best_fitted_variant(rows, window=window, original_text=str(item.get("text") or ""))
        best_path = Path(best["path"])
        if best_path.exists() and best_path.resolve() != Path(item["raw_path"]).resolve():
            shutil.copy2(best_path, item["raw_path"])
        item["text"] = best["text"]
        item["tts_dur"] = float(best["duration"])
        item["final_text"] = best["text"]
        logger.info(
            "Variant fit %s -> %s (%.2fs / window %.2fs): %s",
            item["seg"].id,
            best.get("kind"),
            float(best["duration"]),
            window,
            best["text"],
        )
    return tts_owned


def _rewrite_line(
    translator: Translator,
    settings: Settings,
    seg: DialogueSegment,
    text: str,
    *,
    direction: str,
    tts_duration: float,
    window: float | None = None,
    tighter: bool = False,
    verified_target: bool = False,
) -> str:
    base = float(window if window is not None else seg.duration)
    target = base * (0.85 if tighter and direction == "shorter" else 1.0)
    current = (text or "").strip()
    if verified_target:
        # Verified target-language subtitles stay in the target language.
        # Never send them back through NLLB source-language re-translation.
        if direction == "fuller":
            fuller_target = base * (1.1 if tighter else 1.0)
            return expand_english(current, fuller_target, target_lang=settings.target_lang) or current
        tightened = condense_to_window(
            current,
            max(0.4, target),
            target_lang=settings.target_lang,
        )
        return compress_english(tightened or current, max(0.4, target)) or current
    attempts, backoff = retry_settings(settings)
    if direction == "fuller":
        target = base * (1.1 if tighter else 1.0)
        return retry_call(
            lambda: translator.rewrite_fuller(
                seg.text,
                text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=target,
                tts_duration_s=tts_duration,
            ),
            attempts=attempts,
            backoff_s=backoff,
            label=f"rewrite fuller {seg.id}",
        )
    return retry_call(
        lambda: translator.rewrite_concise(
            seg.text,
            text,
            source_lang=settings.source_lang,
            target_lang=settings.target_lang,
            duration_s=max(0.4, target),
            tts_duration_s=tts_duration,
        ),
        attempts=attempts,
        backoff_s=backoff,
        label=f"rewrite concise {seg.id}",
    )


def _speaker_median_rms(segments: list[DialogueSegment], vocals_mono, vocals_sr: int | None) -> dict[str, float]:
    if vocals_mono is None or not vocals_sr:
        return {}
    buckets: dict[str, list[float]] = {}
    for seg in segments:
        a = max(0, int(round(float(seg.start) * vocals_sr)))
        b = min(len(vocals_mono), int(round(float(seg.end) * vocals_sr)))
        if b <= a:
            continue
        clip = vocals_mono[a:b]
        rms = float(np.sqrt(np.mean(np.square(clip)))) if clip.size else 0.0
        buckets.setdefault(seg.speaker or "SPEAKER_00", []).append(rms)
    medians: dict[str, float] = {}
    for speaker, values in buckets.items():
        if values:
            medians[speaker] = float(np.median(np.asarray(values, dtype=np.float32)))
    return medians


def _boost_emotion_from_line(
    work_dir: Path,
    seg: DialogueSegment,
    speaker_median_rms: float | None = None,
) -> None:
    ref = line_emotion_ref(work_dir, seg.id)
    if not ref:
        return
    try:
        audio, sr = load_wav(ref)
        mono = to_mono(audio)
        audio_intensity = intensity_from_waveform(mono, sr)
        tag = classify_line_emotion(
            f"{seg.text or ''} {seg.translated or ''}",
            intensity_mean=float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0,
            intensity_peak=float(np.max(np.abs(mono))) if mono.size else 0.0,
            intensity_std=float(np.std(mono)) if mono.size else 0.0,
            speaker_median_rms=speaker_median_rms,
            tagged=EmotionTag(seg.emotion, blend_emotion_intensity(seg.emotion_intensity, audio_intensity)),
        )
        if tag.emotion != "neutral" and (
            is_high_emotion(tag.emotion, tag.intensity) or tag.intensity > seg.emotion_intensity
        ):
            seg.emotion = tag.emotion
        # Do not lift a calm documentary line to 0.8+ just because the trailer mix is loud.
        blended = max(float(seg.emotion_intensity), float(tag.intensity))
        if tag.emotion in {"neutral", "sad", "tender", "whisper"}:
            blended = min(blended, 0.52)
        seg.emotion_intensity = min(1.0, blended)
    except Exception:
        return


# Gender retry only needs a handful of this speaker's own clips.
MAX_GENDER_REF_CANDIDATES = 8


def _work_dir_from_raw(raw_path: Path) -> Path:
    raw = Path(raw_path)
    return raw.parent.parent.parent if raw.parent.name == "raw" else raw.parent


def _speaker_segment_ids(work: Path) -> dict[str, list[str]]:
    """Map each speaker to their segment ids. Loaded once per Stage 5 retry pass."""
    manifest = work / "stage2" / "segments.json"
    if not manifest.is_file():
        return {}
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, list[str]] = {}
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        speaker = str(row.get("speaker") or "")
        sid = str(row.get("id") or "")
        if speaker and sid:
            out.setdefault(speaker, []).append(sid)
    return out


def _retry_gender_mismatches(
    prepared: list[dict],
    settings: Settings,
    tts,
    cached_ids: set[str],
) -> None:
    if settings.backend == "stub":
        return
    engine = tts
    cache = _Stage5PrepCache()
    speaker_ids: dict[str, list[str]] | None = None
    for item in prepared:
        if item["seg"].id in cached_ids:
            continue
        if speaker_ids is None:
            speaker_ids = _speaker_segment_ids(_work_dir_from_raw(Path(item["raw_path"])))
        if _retry_if_gender_mismatch(item, settings, engine, cache=cache, speaker_ids=speaker_ids):
            engine = engine or _cached_stage5_tts(settings)


def _synthesize_kwargs(engine, **kwargs):
    import inspect

    try:
        params = inspect.signature(engine.synthesize).parameters
    except (TypeError, ValueError):
        params = {}
    if params:
        kwargs = {key: value for key, value in kwargs.items() if key in params}
    return kwargs


def _gender_matching_ref(
    item: dict,
    expected: str,
    cache: _Stage5PrepCache | None = None,
    speaker_ids: dict[str, list[str]] | None = None,
) -> Path | None:
    """Only this speaker's own refs. Line clips are ``stage3/lines/{segment_id}.wav``."""
    seg = item.get("seg")
    speaker = str(getattr(seg, "speaker", "") or "")
    work = _work_dir_from_raw(Path(item["raw_path"]))
    candidates: list[Path] = []
    if item.get("speaker_ref"):
        candidates.append(Path(item["speaker_ref"]))
    if speaker:
        candidates.append(work / "stage3" / f"{speaker}.wav")
    own = line_emotion_ref(work, str(getattr(seg, "id", "") or ""))
    if own is not None:
        candidates.append(own)
    if speaker:
        ids = speaker_ids if speaker_ids is not None else _speaker_segment_ids(work)
        current = str(getattr(seg, "id", "") or "")
        for sid in ids.get(speaker, []):
            if not sid or sid == current:
                continue
            clip = line_emotion_ref(work, sid)
            if clip is not None:
                candidates.append(clip)
    seen: set[str] = set()
    checked = 0
    for candidate in candidates:
        key = str(candidate)
        if key in seen or not candidate.is_file():
            continue
        seen.add(key)
        if checked >= MAX_GENDER_REF_CANDIDATES:
            break
        checked += 1
        if same_gender_ref_ok(expected, _ref_gender(candidate, cache)):
            return candidate
    return None


def _retry_if_gender_mismatch(
    item: dict,
    settings: Settings,
    tts,
    cache: _Stage5PrepCache | None = None,
    speaker_ids: dict[str, list[str]] | None = None,
) -> bool:
    """Re-synthesize into a temp file when the take's pitch gender conflicts.

    Returns True when a model was needed so the caller can keep that instance.
    """
    seg = item["seg"]
    expected = str(getattr(seg, "gender", "") or "").strip().lower()
    raw_path = Path(item["raw_path"])
    if expected not in {"male", "female"} or not raw_path.exists():
        return tts is not None
    try:
        dubbed, _f0 = estimate_wav_gender(raw_path)
    except Exception:
        return tts is not None
    if not genders_conflict(expected, dubbed):
        return tts is not None
    ref = _gender_matching_ref(item, expected, cache=cache, speaker_ids=speaker_ids)
    if ref is None:
        logger.warning(
            "Stage 5 gender mismatch on %s: speaker=%s dubbed=%s; no same-speaker ref matches, keeping the first take",
            seg.id,
            expected,
            dubbed,
        )
        return tts is not None
    engine = tts or _cached_stage5_tts(settings)
    logger.warning(
        "Stage 5 gender mismatch on %s: speaker=%s dubbed=%s; retrying with ref %s",
        seg.id,
        expected,
        dubbed,
        ref.name if ref else "none",
    )
    alt = raw_path.with_name(f"{raw_path.stem}.gender.wav")
    try:
        engine.synthesize(
            item["text"],
            alt,
            **_synthesize_kwargs(
                engine,
                language=settings.target_lang,
                speaker_ref=ref,
                exaggeration=min(0.45, float(settings.chatterbox_exaggeration or 0.5)),
                emotion="neutral",
                emotion_intensity=0.35,
                temperature=0.55,
            ),
        )
        retry_gender, _retry_f0 = estimate_wav_gender(alt)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gender-mismatch retry failed for %s (%s)", seg.id, exc)
        alt.unlink(missing_ok=True)
        return True
    if genders_conflict(expected, retry_gender):
        logger.warning("Gender retry for %s still %s; keeping the first take", seg.id, retry_gender)
        alt.unlink(missing_ok=True)
        return True
    alt.replace(raw_path)
    return True


def _line_gender(seg: DialogueSegment, line_ref: Path | None = None, cache: _Stage5PrepCache | None = None) -> str:
    gender = str(getattr(seg, "gender", "") or GENDER_UNKNOWN).strip().lower()
    if gender in {"male", "female", "child"}:
        return gender
    if line_ref and Path(line_ref).exists():
        if cache is not None:
            return cache.gender_of(line_ref)
        detected, _f0 = estimate_wav_gender(line_ref)
        return detected
    return GENDER_UNKNOWN


def _ref_gender(path: Path | None, cache: _Stage5PrepCache | None = None) -> str:
    if path is None or not Path(path).exists():
        return GENDER_UNKNOWN
    if cache is not None:
        return cache.gender_of(path)
    gender, _f0 = estimate_wav_gender(path)
    return gender


def _gender_safe_ref(path: Path | None, line_gender: str, cache: _Stage5PrepCache | None = None) -> Path | None:
    if path is None:
        return None
    ref_path = Path(path)
    if not ref_path.exists():
        return None
    ref_gender = _ref_gender(ref_path, cache)
    if same_gender_ref_ok(line_gender, ref_gender):
        return ref_path
    logger.warning(
        "Rejecting opposite-gender speaker ref %s (ref=%s, line=%s)",
        ref_path,
        ref_gender,
        line_gender,
    )
    return None


def _same_gender_cluster_ref(
    work_dir: Path,
    refs: dict[str, str],
    seg: DialogueSegment,
    line_gender: str,
    cache: _Stage5PrepCache | None = None,
) -> Path | None:
    preferred = _gender_safe_ref(
        Path(refs[seg.speaker]) if seg.speaker in refs else None, line_gender, cache
    )
    if preferred is not None:
        return preferred
    for speaker, ref in refs.items():
        if speaker == seg.speaker:
            continue
        safe = _gender_safe_ref(Path(ref), line_gender, cache)
        if safe is not None and line_gender != GENDER_UNKNOWN:
            return safe
    line_ref = line_emotion_ref(work_dir, seg.id)
    if line_ref:
        return line_ref
    secondary = work_dir / "stage3" / "secondary.wav"
    return _gender_safe_ref(secondary if secondary.exists() else None, line_gender, cache)


def _speaker_ref(
    work_dir: Path,
    refs: dict[str, str],
    seg: DialogueSegment,
    cache: _Stage5PrepCache | None = None,
) -> Path | None:
    line_ref = line_emotion_ref(work_dir, seg.id)
    line_gender = _line_gender(seg, line_ref, cache)
    if seg.speaker in refs:
        safe = _gender_safe_ref(Path(refs[seg.speaker]), line_gender, cache)
        if safe is not None:
            return safe
    return _same_gender_cluster_ref(work_dir, refs, seg, line_gender, cache)


def _apply_acoustic_prosody(
    work_dir: Path,
    seg: DialogueSegment,
    settings: Settings,
    vocals_mono=None,
    vocals_sr: int | None = None,
    speaker_median_rms: float | None = None,
):
    vocals = work_dir / "stage1" / "vocals.wav"
    try:
        features = extract_line_prosody(
            vocals,
            seg.start,
            seg.end,
            pause_s=settings.internal_pause_s,
            mono=vocals_mono,
            sr=vocals_sr,
        )
    except Exception:
        from autodub.audio.prosody import ProsodyFeatures

        return ProsodyFeatures(duration=seg.duration)
    mapped = map_prosody_to_tts_params(
        features,
        seg.emotion,
        seg.emotion_intensity,
        base_exaggeration=settings.chatterbox_exaggeration,
        base_cfg=settings.chatterbox_cfg,
    )
    tag = classify_line_emotion(
        f"{seg.text or ''} {seg.translated or ''}",
        intensity_mean=features.intensity_mean,
        intensity_peak=features.intensity_peak,
        intensity_std=features.intensity_std,
        intensity_class=features.intensity_class,
        f0_std=features.f0_std,
        f0_slope=features.f0_slope,
        cadence=features.cadence,
        tone=features.tone,
        speaker_median_rms=speaker_median_rms,
        tagged=EmotionTag(str(mapped["emotion"]), float(mapped["emotion_intensity"])),
    )
    seg.emotion = tag.emotion
    seg.emotion_intensity = tag.intensity
    return features


def _ref_is_clean_uncached(path: Path) -> bool:
    try:
        audio, sr = load_wav(path)
        mono = to_mono(audio)
        if duration_seconds(audio, sr) < 0.45:
            return False
        return active_speech_rms(mono, sr) >= 0.02
    except Exception:
        return False


def _ref_is_clean(path: Path, cache: _Stage5PrepCache | None = None) -> bool:
    if cache is not None:
        return cache.is_clean(path)
    return _ref_is_clean_uncached(path)


def _cached_duration(path: Path, cache: _Stage5PrepCache | None = None) -> float:
    if cache is not None:
        return cache.duration_of(path)
    try:
        return float(wav_duration(path))
    except Exception:
        return 0.0


def _intensity_matched_line_ref(
    work_dir: Path,
    seg: DialogueSegment,
    features,
    line_gender: str = GENDER_UNKNOWN,
    cache: _Stage5PrepCache | None = None,
) -> Path | None:
    lines_dir = work_dir / "stage3" / "lines"
    if not lines_dir.exists():
        return None
    target = getattr(features, "intensity_class", "normal")
    best = None
    best_score = 1e9
    for path in sorted(lines_dir.glob("*.wav")):
        if not _ref_is_clean(path, cache):
            continue
        if genders_conflict(line_gender, _ref_gender(path, cache)):
            continue
        other = cache.prosody_of(path) if cache is not None else None
        if other is None:
            try:
                other = extract_line_prosody(path, 0.0, 1e9, pause_s=0.25)
            except Exception:
                continue
        score = abs(other.intensity_mean - float(getattr(features, "intensity_mean", 0.0)))
        if other.intensity_class == target:
            score -= 0.05
        # Prefer the same speaker's other lines when Stage 3 stored them.
        if path.stem == seg.id:
            score -= 0.2
        if score < best_score:
            best_score = score
            best = path
    return best


def _select_line_refs(
    work_dir: Path,
    refs: dict[str, str],
    seg: DialogueSegment,
    features,
    settings: Settings,
    cache: _Stage5PrepCache | None = None,
):
    line_ref = line_emotion_ref(work_dir, seg.id)
    line_gender = _line_gender(seg, line_ref, cache)
    speaker_ref = _speaker_ref(work_dir, refs, seg, cache)
    use_emo_ref = settings.use_line_emotion_ref or settings.tts == "indextts2"
    emotion_ref = line_ref if use_emo_ref else None
    own_clean = bool(line_ref and _ref_is_clean(line_ref, cache))
    own_dur = 0.0
    emotional = is_high_emotion(seg.emotion, seg.emotion_intensity) or str(
        getattr(features, "intensity_class", "") or ""
    ) in {"loud", "shout"}
    indextts = settings.tts == "indextts2"
    if (
        not indextts
        and settings.tts == "chatterbox-turbo"
        and bool(getattr(settings, "hybrid_expressive", True))
        and emotional
    ):
        try:
            from autodub.tts.hybrid import indextts_checkpoints_available

            indextts = indextts_checkpoints_available(settings)
        except Exception:
            indextts = False
    if own_clean and line_ref is not None:
        own_dur = _cached_duration(line_ref, cache)
        emotion_ref = line_ref
        # IndexTTS keeps the cluster clip for identity and the line clip for emotion.
        if indextts:
            if speaker_ref is None:
                speaker_ref = line_ref
        elif emotional or own_dur >= 1.2:
            speaker_ref = line_ref
    else:
        matched = _intensity_matched_line_ref(work_dir, seg, features, line_gender=line_gender, cache=cache)
        if matched is not None:
            emotion_ref = matched
            matched_dur = _cached_duration(matched, cache)
            if matched_dur >= 1.2 and not genders_conflict(line_gender, _ref_gender(matched, cache)):
                if speaker_ref is None or genders_conflict(line_gender, _ref_gender(speaker_ref, cache)):
                    speaker_ref = matched
                elif emotional and not indextts:
                    speaker_ref = matched
    if speaker_ref is not None and genders_conflict(line_gender, _ref_gender(speaker_ref, cache)):
        logger.warning(
            "Stage 5 gender guard: refusing %s ref for %s line %s",
            _ref_gender(speaker_ref, cache),
            line_gender,
            seg.id,
        )
        speaker_ref = line_ref if own_clean else _same_gender_cluster_ref(work_dir, refs, seg, line_gender, cache)
        if speaker_ref is not None and genders_conflict(line_gender, _ref_gender(speaker_ref, cache)):
            speaker_ref = line_ref if line_ref and Path(line_ref).exists() else None
    if settings.tts == "chatterbox-turbo" and not emotional:
        speaker_ref = _turbo_safe_speaker_ref(work_dir, refs, seg, speaker_ref, line_gender, cache)
    elif settings.tts == "chatterbox-turbo" and emotional and speaker_ref is not None:
        logger.info(
            "Stage 5 keeping emotional line ref %s for %s (%s, intensity=%.2f)",
            Path(speaker_ref).name,
            seg.id,
            seg.emotion,
            float(seg.emotion_intensity or 0.0),
        )
    return speaker_ref, emotion_ref


def _turbo_safe_speaker_ref(
    work_dir: Path,
    refs: dict[str, str],
    seg: DialogueSegment,
    speaker_ref: Path | None,
    line_gender: str,
    cache: _Stage5PrepCache | None = None,
) -> Path | None:
    """Turbo rejects prompts of 5.0s or less; pad later, cluster only for calm lines."""
    from autodub.tts.chatterbox_turbo import TURBO_MIN_PROMPT_S

    if speaker_ref is not None and Path(speaker_ref).exists():
        if _cached_duration(Path(speaker_ref), cache) > TURBO_MIN_PROMPT_S:
            return speaker_ref
    cluster = _speaker_ref(work_dir, refs, seg, cache)
    if cluster is None:
        cluster = _same_gender_cluster_ref(work_dir, refs, seg, line_gender, cache)
    if cluster is not None and Path(cluster).exists() and not genders_conflict(line_gender, _ref_gender(cluster, cache)):
        cluster_dur = _cached_duration(Path(cluster), cache)
        if cluster_dur > TURBO_MIN_PROMPT_S:
            logger.info(
                "Stage 5 Turbo ref: using cluster clip %s (%.2fs) instead of short line ref",
                Path(cluster).name,
                cluster_dur,
            )
            return Path(cluster)
    return speaker_ref


def _paused_line_needed(item: dict, text: str) -> bool:
    features = item.get("prosody")
    pauses = list(getattr(features, "pauses", None) or [])
    if len(pauses) < 1:
        return False
    words = [w for w in (text or "").split() if w]
    return len(words) >= 2


def _resynthesize_paused_lines(
    items: list[dict],
    texts: dict[str, str],
    settings: Settings,
    tts=None,
) -> None:
    pending = [item for item in items if _paused_line_needed(item, texts.get(item["seg"].id, item.get("text") or ""))]
    if not pending:
        return
    owned = tts or _cached_stage5_tts(settings)
    try:
        for item in pending:
            text = texts.get(item["seg"].id, item.get("text") or "")
            features = item.get("prosody")
            pauses = list(getattr(features, "pauses", None) or [])
            mapped = item.get("mapped") or {}
            try:
                synthesize_with_pauses(
                    owned,
                    text,
                    item["raw_path"],
                    pauses=pauses,
                    line_duration=float(item["seg"].duration),
                    language=settings.target_lang,
                    speaker_ref=item.get("speaker_ref"),
                    exaggeration=float(mapped.get("exaggeration") or settings.chatterbox_exaggeration),
                    cfg_weight=mapped.get("cfg_weight"),
                    emotion=str(mapped.get("emotion") or item["seg"].emotion),
                    emotion_intensity=float(mapped.get("emotion_intensity") or item["seg"].emotion_intensity),
                    emotion_ref=item.get("emotion_ref"),
                    target_duration=item["seg"].duration,
                    sample_rate=settings.sample_rate,
                )
                item["tts_dur"] = wav_duration(item["raw_path"])
                item["needs_intel_recheck"] = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pause-aligned resynthesis skipped for %s: %s", item["seg"].id, exc)
    finally:
        if tts is None:
            # Keep the Stage 5 cached backend loaded for later rewrite/QA retries.
            pass


def _resynthesize_paused_line(item: dict, text: str, settings: Settings, tts) -> None:
    _ = tts
    _resynthesize_paused_lines([item], {item["seg"].id: text}, settings)


def _original_pause_seconds(item: dict) -> list[float]:
    features = item.get("prosody")
    pauses = list(getattr(features, "pauses", None) or [])
    out: list[float] = []
    for pause in pauses:
        duration = getattr(pause, "duration", None)
        if duration is None and isinstance(pause, dict):
            duration = pause.get("duration")
        try:
            if duration is not None:
                out.append(float(duration))
        except (TypeError, ValueError):
            continue
    return out


def _trim_wav_path(path: Path, item: dict, settings: Settings) -> dict:
    if not path.exists() or path.stat().st_size <= 0:
        return {}
    try:
        return trim_tts_wav(
            path,
            path,
            fade_ms=float(getattr(settings, "tts_silence_fade_ms", 20.0) or 20.0),
            original_pause_s=_original_pause_seconds(item),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Silence trim skipped for %s: %s", path.name, exc)
        return {}


def _trim_prepared_takes(prepared: list[dict], settings: Settings, cached_ids: set[str]) -> None:
    for item in prepared:
        info = _trim_wav_path(Path(item["raw_path"]), item, settings)
        if info:
            item["trim"] = info
            if item["seg"].id in cached_ids and item.get("cached") and item["raw_path"].exists():
                try:
                    item["cached"]["duration"] = wav_duration(item["raw_path"])
                except Exception:
                    pass


def _guard_runaway_takes(
    prepared: list[dict],
    settings: Settings,
    cached_ids: set[str],
    window_by_id: dict,
    tts: TTSBackend | None,
    *,
    workers: int,
    faults: list[dict],
) -> TTSBackend | None:
    retries = max(0, min(MAX_GUARD_RETRIES, int(getattr(settings, "tts_guard_retries", MAX_GUARD_RETRIES) or 0)))
    owned = tts
    try:
        for item in prepared:
            raw_path = Path(item["raw_path"])
            if not raw_path.exists():
                continue
            try:
                duration = wav_duration(raw_path)
            except Exception:
                continue
            window = float(item["seg"].duration)
            text = item["text"]
            takes = [score_take(path=str(raw_path), duration=duration, text=text, window=window, attempt=0)]
            runaway = takes[0].runaway
            item["tts_guard"] = {
                "segment_id": item["seg"].id,
                "raw_duration": duration,
                "window": window,
                "expected": takes[0].expected,
                "runaway": runaway,
                "retries": 0,
                "chosen_attempt": 0,
            }
            if not runaway or retries <= 0:
                continue
            logger.warning(
                "Runaway TTS clip %s: %.2fs for %.2fs window / %r; retrying with tighter params",
                item["seg"].id,
                duration,
                window,
                text,
            )
            mapped = item.get("mapped") or {}
            for attempt in range(1, retries + 1):
                params = tighter_tts_params(
                    exaggeration=float(mapped.get("exaggeration") or settings.chatterbox_exaggeration),
                    cfg_weight=float(mapped.get("cfg_weight") or settings.chatterbox_cfg),
                    attempt=attempt,
                )
                retry_text = clean_tts_punctuation(text)
                retry_path = raw_path.with_name(f"{item['seg'].id}_guard{attempt}.wav")
                job = _tts_job(item, retry_text, retry_path, settings, job_id=f"{item['seg'].id}_guard{attempt}")
                job["exaggeration"] = params["exaggeration"]
                job["cfg_weight"] = params["cfg_weight"]
                job["temperature"] = params["temperature"]
                try:
                    # Use a caller-supplied backend when present (tests); otherwise
                    # keep retries off the main-process model so later rewrites stay parallel.
                    retry_tts = tts or _cached_stage5_tts(settings)
                    synthesize_jobs_parallel(
                        [job],
                        settings,
                        workers=1,
                        tts=retry_tts,
                    )
                    _trim_wav_path(retry_path, item, settings)
                    new_dur = wav_duration(retry_path)
                    takes.append(
                        score_take(
                            path=str(retry_path),
                            duration=new_dur,
                            text=retry_text,
                            window=window,
                            attempt=attempt,
                        )
                    )
                    item["tts_guard"]["retries"] = attempt
                    if not takes[-1].runaway:
                        break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TTS guard retry %s for %s failed: %s", attempt, item["seg"].id, exc)
                    faults.append(
                        {
                            "segment_id": item["seg"].id,
                            "stage": 5,
                            "error": f"tts_guard_retry: {exc}",
                            "fallback": "previous_take",
                        }
                    )
            chosen = pick_best_take(takes)
            chosen_path = Path(chosen.path)
            if chosen_path.exists() and chosen_path.resolve() != raw_path.resolve():
                shutil.copy2(chosen_path, raw_path)
                item["text"] = chosen.text or item["text"]
            item["tts_guard"]["chosen_attempt"] = chosen.attempt
            item["tts_guard"]["chosen_duration"] = chosen.duration
            item["tts_guard"]["runaway"] = chosen.runaway
            if item["seg"].id in cached_ids:
                cached_ids.discard(item["seg"].id)
                item.pop("cached", None)
            logger.info(
                "TTS guard chose attempt %s for %s (%.2fs, runaway=%s)",
                chosen.attempt,
                item["seg"].id,
                chosen.duration,
                chosen.runaway,
            )
    finally:
        pass
    # Never hand a newly built main-process TTS instance to later rewrite work.
    return tts


def _translator_uses_local_llm(translator: Translator | None, settings: Settings) -> bool:
    if translator is None:
        return bool(local_llm_requested(settings) and (settings.one_shot_llm or settings.translator == "llm"))
    if isinstance(translator, LocalLLMTranslator):
        return True
    if isinstance(translator, FallbackTranslator) and isinstance(translator.primary, LocalLLMTranslator):
        return True
    return False


def _pause_tts_for_llm(tts: TTSBackend | None, *, workers: int, settings: Settings) -> TTSBackend | None:
    """Free TTS VRAM so a Stage 5 LLM rewrite batch cannot fight the worker pool."""
    if tts is not None:
        try:
            tts.unload()
        except Exception:
            pass
    release_stage5_models()
    release_cuda_memory("Stage 5 pause TTS workers for LLM rewrite")
    gpu = primary_gpu(probe_gpus() if resolve_device(settings.device) == "cuda" else [])
    total = float(gpu.total_gb) if gpu is not None else 0.0
    scaled = effective_tts_workers_with_llm(
        total,
        backend="stub" if settings.backend == "stub" else settings.tts,
        llm_loaded=True,
    )
    logger.info(
        "Stage 5 LLM rewrite: paused %s TTS workers (VRAM-scaled coexistence would allow %s)",
        workers,
        scaled,
    )
    return None


def _guard_unintelligible_takes(
    prepared: list[dict],
    settings: Settings,
    cached_ids: set[str],
    window_by_id: dict,
    tts: TTSBackend | None,
    *,
    workers: int,
    faults: list[dict],
    transcribe_fn=None,
) -> TTSBackend | None:
    mode = str(getattr(settings, "verify_tts_intelligibility", "suspect") or "suspect")
    if mode == "off":
        _apply_pitch_fidelity_pass(prepared, settings)
        return tts
    retries = MAX_INTELLIGIBILITY_RETRIES
    fallback_tts = None
    turbo_retry_tts = tts
    if turbo_retry_tts is None:
        turbo_retry_tts = _cached_stage5_tts(settings)
        logger.info("Loaded Stage 5 TTS once for the intelligibility retry loop")
    try:
        for item in prepared:
            raw_path = Path(item["raw_path"])
            if not raw_path.exists():
                continue
            try:
                duration = wav_duration(raw_path)
            except Exception:
                continue
            window = float(window_by_id.get(item["seg"].id, item["seg"].duration) or item["seg"].duration)
            text = item.get("text") or ""
            if item["seg"].id in cached_ids and mode != "all":
                continue
            if not should_verify_clip(mode, text, duration, window):
                continue
            first = check_intelligibility(
                raw_path, text, transcribe_fn=transcribe_fn, language=settings.target_lang
            )
            first = _gate_with_pitch(first, raw_path, item["seg"])
            takes: list[tuple] = [(first, str(raw_path), text, 0)]
            item["tts_intelligibility"] = {
                "segment_id": item["seg"].id,
                "mode": mode,
                "checked": True,
                "ok": first.ok,
                "wer": first.wer,
                "overlap": first.overlap,
                "method": first.method,
                "retries": 0,
                "chosen_attempt": 0,
            }
            if first.ok:
                continue
            logger.warning(
                "Unintelligible TTS clip %s (WER=%.2f overlap=%.2f method=%s): %r vs %r",
                item["seg"].id,
                first.wer,
                first.overlap,
                first.method,
                first.transcript,
                text,
            )
            for attempt in range(1, retries + 1):
                retry_path = raw_path.with_name(f"{item['seg'].id}_intel{attempt}.wav")
                job = _tts_job(item, text, retry_path, settings, job_id=f"{item['seg'].id}_intel{attempt}")
                job["temperature"] = safer_retry_temperature(attempt, item.get("temperature"))
                retry_settings_obj = settings
                retry_tts = turbo_retry_tts
                # Keep Turbo for the first retry so a scene does not change engines
                # unless Turbo already failed. Load standard Chatterbox once and
                # reuse it across the rest of the loop.
                if settings.tts == "chatterbox-turbo" and attempt >= retries:
                    retry_settings_obj = settings.model_copy(update={"tts": "chatterbox"})
                    if fallback_tts is None:
                        fallback_tts = _cached_fallback_tts(settings)
                    retry_tts = fallback_tts
                    logger.info(
                        "Intelligibility retry %s for %s using cached standard Chatterbox",
                        attempt,
                        item["seg"].id,
                    )
                try:
                    synthesize_jobs_parallel(
                        [job],
                        retry_settings_obj,
                        workers=1,
                        tts=retry_tts,
                    )
                    _trim_wav_path(retry_path, item, settings)
                    scored = check_intelligibility(
                        retry_path, text, transcribe_fn=transcribe_fn, language=settings.target_lang
                    )
                    scored = _gate_with_pitch(scored, retry_path, item["seg"])
                    takes.append((scored, str(retry_path), text, attempt))
                    item["tts_intelligibility"]["retries"] = attempt
                    if scored.ok:
                        break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Intelligibility retry %s for %s failed: %s", attempt, item["seg"].id, exc)
                    faults.append(
                        {
                            "segment_id": item["seg"].id,
                            "stage": 5,
                            "error": f"tts_intelligibility_retry: {exc}",
                            "fallback": "previous_take",
                        }
                    )
            chosen_score, chosen_payload = pick_best_intelligibility(
                [(score, (path, text, attempt)) for score, path, text, attempt in takes]
            )
            chosen_path, _chosen_text, chosen_attempt = chosen_payload
            chosen_file = Path(chosen_path)
            if chosen_file.exists() and chosen_file.resolve() != raw_path.resolve():
                shutil.copy2(chosen_file, raw_path)
            item["tts_intelligibility"]["chosen_attempt"] = chosen_attempt
            item["tts_intelligibility"]["ok"] = chosen_score.ok
            item["tts_intelligibility"]["wer"] = chosen_score.wer
            item["tts_intelligibility"]["overlap"] = chosen_score.overlap
            if item["seg"].id in cached_ids:
                cached_ids.discard(item["seg"].id)
                item.pop("cached", None)
            logger.info(
                "Intelligibility guard chose attempt %s for %s (ok=%s WER=%.2f)",
                chosen_attempt,
                item["seg"].id,
                chosen_score.ok,
                chosen_score.wer,
            )
            item["needs_intel_recheck"] = False
        _apply_pitch_fidelity_pass(prepared, settings)
    finally:
        # Keep tiny.en and fallback TTS loaded for the rest of Stage 5.
        pass
    return tts


def _gate_with_pitch(result, wav_path: Path, seg) -> object:
    from autodub.audio.io import load_wav
    from autodub.audio.pitch import median_voiced_f0
    from autodub.audio.pitch_fidelity import detect_pitch_drift

    try:
        audio, sr = load_wav(wav_path)
        dub_f0 = median_voiced_f0(audio, sr)
        drift = detect_pitch_drift(
            dub_f0,
            float(getattr(seg, "median_f0_hz", 0.0) or 0.0),
            gender=str(getattr(seg, "gender", "") or ""),
            age_group=str(getattr(seg, "age_group", "") or ""),
        )
        result.extra = dict(getattr(result, "extra", None) or {})
        result.extra["pitch_drift"] = drift
        if drift.get("drifted"):
            result.ok = False
            reason = result.reason or ""
            result.reason = ",".join([part for part in (reason, "pitch_drift") if part])
    except Exception:
        return result
    return result


def _trim_fitted_clip(
    path: Path,
    duration_s: float,
    *,
    head_s: float = 0.0,
    max_stretch_pct: float = 8.0,
) -> None:
    if not path.exists() or duration_s <= 0.04:
        return
    try:
        from autodub.audio.io import duration_seconds, load_wav, save_wav

        audio, sr = load_wav(path)
        if audio.size == 0:
            logger.warning("Remeshed clip %s is empty; leaving it unchanged", path.name)
            return
        head_s = max(0.0, float(head_s))
        current = duration_seconds(audio, sr)
        max_speed = 1.0 + max(0.0, float(max_stretch_pct)) / 100.0
        ratio = current / duration_s if duration_s > 0 else 99.0
        stretched = False
        if head_s > 0.04 and ratio <= max_speed + 1e-6:
            # Fit the whole line only when the extra speed-up stays inside the Stage 5 cap.
            fitted = path.with_name(path.stem + ".remerge.wav")
            try:
                time_stretch_to_duration(path, fitted, duration_s)
                fitted.replace(path)
                audio, sr = load_wav(path)
                stretched = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Remeshed clip %s could not be time-fitted (%s); trimming the head instead", path.name, exc)
                fitted.unlink(missing_ok=True)
        elif head_s > 0.04:
            logger.warning(
                "Remeshed clip %s would need %.2fx speed to fit %.3fs; trimming the head instead",
                path.name,
                ratio,
                duration_s,
            )
        if not stretched and head_s > 0.0:
            head = max(0, int(round(head_s * sr)))
            if head >= len(audio):
                logger.warning("Remeshed clip %s would be empty after a %.3fs head trim", path.name, head_s)
                return
            audio = audio[head:]
        if duration_seconds(audio, sr) <= duration_s + 0.01 and head_s <= 0.0:
            return
        n = max(1, int(round(duration_s * sr)))
        clipped = np.array(audio[:n], copy=True)
        if clipped.size == 0:
            logger.warning("Remeshed clip %s became empty; leaving the fitted audio", path.name)
            return
        fade = min(len(clipped), max(1, int(round(0.015 * sr))))
        fade_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        fade_out = fade_in[::-1]
        if clipped.ndim == 1:
            clipped[:fade] *= fade_in
            clipped[-fade:] *= fade_out
        else:
            clipped[:fade] *= fade_in[:, None]
            clipped[-fade:] *= fade_out[:, None]
        save_wav(path, clipped, sr)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not trim remeshed clip %s (%s)", path.name, exc)


def _apply_pitch_fidelity_pass(prepared: list[dict], settings: Settings) -> None:
    from autodub.audio.pitch_fidelity import apply_pitch_fidelity

    for item in prepared:
        raw_path = Path(item.get("raw_path") or "")
        if not raw_path.exists():
            continue
        seg = item.get("seg")
        if seg is None:
            continue
        try:
            report = apply_pitch_fidelity(
                raw_path,
                orig_f0_hz=float(getattr(seg, "median_f0_hz", 0.0) or 0.0),
                gender=str(getattr(seg, "gender", "") or ""),
                age_group=str(getattr(seg, "age_group", "") or ""),
            )
            item["pitch_fidelity"] = report
        except Exception as exc:  # noqa: BLE001
            logger.info("Pitch fidelity skipped for %s (%s)", getattr(seg, "id", "?"), exc)


def _guard_single_intelligibility(item: dict, settings: Settings, window_by_id: dict, faults: list[dict]) -> None:
    _guard_unintelligible_takes(
        [item],
        settings,
        set(),
        window_by_id,
        None,
        workers=1,
        faults=faults,
    )


def _guard_single_take(item: dict, settings: Settings, window_by_id: dict, faults: list[dict]) -> None:
    raw_path = Path(item["raw_path"])
    if not raw_path.exists():
        return
    try:
        duration = wav_duration(raw_path)
    except Exception:
        return
    window = float(item["seg"].duration)
    take = score_take(path=str(raw_path), duration=duration, text=item.get("text") or "", window=window, attempt=0)
    if not take.runaway:
        return
    _guard_runaway_takes(
        [item],
        settings,
        set(),
        window_by_id,
        None,
        workers=1,
        faults=faults,
    )


def _cap_stretch_target(raw_path: Path, target_duration: float, *, max_stretch_pct: float) -> float:
    """Never speed up or slow down speech past the natural ±8% (or configured) bound."""
    try:
        current = wav_duration(raw_path)
    except Exception:
        return float(target_duration)
    if current <= 0 or target_duration <= 0:
        return float(target_duration)
    pct = max(0.0, float(max_stretch_pct)) / 100.0
    min_speed = 1.0 - pct
    max_speed = 1.0 + pct
    min_target = current / max_speed
    max_target = current / max(min_speed, 1e-6)
    return float(min(max(float(target_duration), min_target), max_target))


def load_fitted(work_dir: Path) -> list[dict]:
    return json.loads((work_dir / "stage5" / "fitted.json").read_text(encoding="utf-8"))


def load_sync_report(work_dir: Path) -> dict:
    return json.loads((work_dir / "stage5" / "sync_report.json").read_text(encoding="utf-8"))


def _wav_duration(path: Path) -> float:
    audio, sr = load_wav(path)
    return duration_seconds(audio, sr)
