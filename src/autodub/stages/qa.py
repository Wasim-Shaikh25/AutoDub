"""Stage 6.5 — original-vs-dubbed QA audit and targeted auto-repair."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from autodub.audio.ffmpeg import probe_duration
from autodub.audio.io import duration_seconds, load_wav, save_wav, to_mono, to_stereo
from autodub.audio.qa import (
    CLARITY_REPAIR_DB,
    CLARITY_TARGET_DB,
    DURATION_TOLERANCE_S,
    MAX_QA_RESYNTH,
    SPEECH_OUTLIER_DB,
    apply_intensity_repair_gain,
    audit_segment_sync,
    compare_intensity,
    compare_vocal_layers,
    intensity_features,
    load_aligned,
    match_audio_duration,
    measure_clarity,
    pearson,
    repair_segment_mix,
    safe_median,
    slice_audio,
    translation_sanity,
)
from autodub.audio.intelligibility import unload_intelligibility_model
from autodub.tts.factory import build_tts
from autodub.tts.hybrid import build_expressive_tts
from autodub.vram import release_cuda_memory
from autodub.config import Settings
from autodub.gpu import cpu_prep_workers
from autodub.models import LAYER_FOREGROUND
from autodub.asr.hallucination import looks_like_source_language
from autodub.stages.synthesize import load_fitted, load_sync_report
from autodub.stages.transcribe import load_segments
from autodub.subtitles.meta import load_subtitle_meta
from autodub.translate.factory import build_translator
from autodub.translate.verify import verify_translation_line

logger = logging.getLogger(__name__)


def run_qa_repair(
    video: Path,
    work_dir: Path,
    output_dir: Path,
    settings: Settings,
    *,
    mixed_path: Path,
    fg_stem_path: Path,
    bg_stem_path: Path | None = None,
    bgm_path: Path | None = None,
    vocals_path: Path | None = None,
    media_duration: float | None = None,
) -> dict:
    """Audit the dubbed mix against the original and repair local faults."""
    stage_dir = work_dir / "stage6"
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    mixed_path = Path(mixed_path)
    mixed, sr = load_wav(mixed_path)
    mixed = to_stereo(mixed)
    if media_duration is None:
        try:
            media_duration = probe_duration(video)
        except Exception:
            media_duration = duration_seconds(mixed, sr)

    report = load_sync_report(work_dir)
    fitted = load_fitted(work_dir)
    original_segments = load_segments(work_dir)
    originals = {seg.id: seg for seg in original_segments}

    duration_audio, duration_info = match_audio_duration(mixed, sr, float(media_duration))
    repairs: list[dict] = []
    if duration_info.get("repaired"):
        repairs.append({"type": "duration", **duration_info})
        mixed = duration_audio
        save_wav(mixed_path, mixed, sr)

    total_frames = mixed.shape[0]
    fg = load_aligned(fg_stem_path, total_frames, sr)
    bg = load_aligned(bg_stem_path, total_frames, sr) if bg_stem_path else np.zeros_like(mixed)
    bgm_src = Path(bgm_path) if bgm_path else work_dir / "stage1" / "bgm.wav"
    bgm = load_aligned(bgm_src, total_frames, sr)
    vocals_src = Path(vocals_path) if vocals_path else work_dir / "stage1" / "vocals.wav"
    vocals = load_aligned(vocals_src, total_frames, sr) if vocals_src.exists() else np.zeros_like(mixed)

    sync_segments = list(report.get("segments") or [])
    if not sync_segments:
        sync_segments = [
            {
                "segment_id": item.get("segment_id"),
                "placed_start": item.get("start"),
                "placed_end": float(item.get("start") or 0.0) + 0.4,
                "original_start": item.get("start"),
                "original_end": float(item.get("start") or 0.0) + 0.4,
                "speaker": item.get("speaker"),
                "layer": item.get("layer") or LAYER_FOREGROUND,
                "rewritten_text": item.get("text") or "",
            }
            for item in fitted
        ]
    sync_audit = audit_segment_sync(sync_segments, media_duration=float(media_duration or 0.0))
    from autodub.audio.qa import audit_rendered_overlaps

    rendered_overlaps = audit_rendered_overlaps(fitted)

    speech_levels: list[float] = []
    clarity_rows: list[dict] = []
    intensity_rows: list[dict] = []
    translation_rows: list[dict] = []
    orig_intensity: list[float] = []
    dub_intensity: list[float] = []

    fitted_by_id = {item.get("segment_id"): item for item in fitted}
    mixed_mono = to_mono(mixed)
    fg_mono = to_mono(fg)
    bgm_mono = to_mono(bgm)
    vocals_mono = to_mono(vocals)

    def _measure(item: dict) -> dict:
        seg_id = str(item.get("segment_id") or "")
        start = float(item.get("placed_start") or 0.0)
        end = float(item.get("placed_end") or start)
        layer = str(item.get("layer") or LAYER_FOREGROUND)
        original = originals.get(seg_id)
        orig_start = float(item.get("original_start") or (original.start if original else start))
        orig_end = float(item.get("original_end") or (original.end if original else end))
        clarity = measure_clarity(
            mixed,
            fg,
            bgm,
            sr,
            start,
            end,
            mixed_mono=mixed_mono,
            fg_mono=fg_mono,
            bgm_mono=bgm_mono,
        )
        a = max(0, int(round(orig_start * sr)))
        b = min(vocals_mono.shape[0], int(round(orig_end * sr)))
        orig_feat = intensity_features(vocals_mono[a:b], sr) if b > a else intensity_features(np.zeros(1), sr)
        da = max(0, int(round(start * sr)))
        db = min(fg_mono.shape[0], int(round(end * sr)))
        dub_feat = intensity_features(fg_mono[da:db], sr) if db > da else intensity_features(np.zeros(1), sr)
        comparison = compare_intensity(orig_feat, dub_feat)
        source_text = original.text if original else str(item.get("original_text") or "")
        translated = str(
            item.get("rewritten_text")
            or (fitted_by_id.get(seg_id) or {}).get("text")
            or (original.translated if original else "")
            or ""
        )
        sanity = translation_sanity(
            translated,
            source_text=source_text,
            source_lang=settings.source_lang,
            target_lang=settings.target_lang,
            duration_s=max(0.2, orig_end - orig_start),
        )
        return {
            "seg_id": seg_id,
            "layer": layer,
            "clarity": clarity,
            "orig_feat": orig_feat,
            "dub_feat": dub_feat,
            "comparison": comparison,
            "translated": translated,
            "sanity": sanity,
        }

    workers = cpu_prep_workers(pending=len(sync_segments) or 1)
    logger.info("Stage 6 QA measuring %s segments with %s CPU threads", len(sync_segments), workers)
    if workers == 1 or len(sync_segments) <= 1:
        measured = [_measure(item) for item in sync_segments]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage6-qa") as pool:
            measured = list(pool.map(_measure, sync_segments))
    for row in measured:
        clarity = row["clarity"]
        if row["layer"] == LAYER_FOREGROUND:
            speech_levels.append(float(clarity["speech_db"]))
        clarity_rows.append({"segment_id": row["seg_id"], "layer": row["layer"], **clarity})
        orig_feat = row["orig_feat"]
        dub_feat = row["dub_feat"]
        intensity_rows.append(
            {
                "segment_id": row["seg_id"],
                "original": orig_feat,
                "dubbed": dub_feat,
                **row["comparison"],
            }
        )
        orig_intensity.append(float(orig_feat.get("active_db") or orig_feat.get("rms_db") or -120.0))
        dub_intensity.append(float(dub_feat.get("active_db") or dub_feat.get("rms_db") or -120.0))
        translation_rows.append({"segment_id": row["seg_id"], "text": row["translated"], **row["sanity"]})

    sync_by_id = {row.get("segment_id"): row for row in (sync_audit.get("segments") or [])}
    turn_map = dict(report.get("turn_map") or {})
    intel_by_id = {
        str(row.get("segment_id")): row
        for row in (report.get("tts_intelligibility") or [])
        if isinstance(row, dict) and row.get("segment_id")
    }

    def _fitted_for(seg_id: str) -> dict:
        if seg_id in fitted_by_id:
            return fitted_by_id[seg_id]
        turn_id = turn_map.get(seg_id)
        if turn_id and turn_id in fitted_by_id:
            return fitted_by_id[turn_id]
        return {}

    def _layer_compare(item: dict) -> dict:
        seg_id = str(item.get("segment_id") or "")
        original = originals.get(seg_id)
        start = float(item.get("placed_start") or 0.0)
        end = float(item.get("placed_end") or start)
        orig_start = float(item.get("original_start") or (original.start if original else start))
        orig_end = float(item.get("original_end") or (original.end if original else end))
        fitted_item = _fitted_for(seg_id)
        dubbed_wav = Path(fitted_item["path"]) if fitted_item.get("path") else None
        target_text = str(
            item.get("rewritten_text")
            or fitted_item.get("text")
            or (original.translated if original else "")
            or ""
        )
        sync_row = sync_by_id.get(seg_id) or {}
        cached_intel = fitted_item.get("tts_intelligibility") or intel_by_id.get(seg_id) or intel_by_id.get(
            str(turn_map.get(seg_id) or "")
        )
        if isinstance(cached_intel, dict) and "text" not in cached_intel:
            cached_intel = {**cached_intel, "text": fitted_item.get("text") or target_text}
        comparison = compare_vocal_layers(
            slice_audio(vocals, sr, orig_start, orig_end),
            slice_audio(fg, sr, start, end),
            sr,
            target_text=target_text,
            original_duration=max(0.04, orig_end - orig_start),
            dubbed_duration=max(0.04, end - start),
            start_drift_s=float(sync_row.get("start_drift_s") or 0.0),
            end_overrun_s=float(sync_row.get("end_overrun_s") or 0.0),
            dubbed_wav=dubbed_wav if dubbed_wav and dubbed_wav.exists() else None,
            cached_intelligibility=cached_intel if isinstance(cached_intel, dict) else None,
            target_lang=settings.target_lang,
        )
        if str(fitted_item.get("tts_gender_gate") or "") == "FLAG":
            reasons = list(comparison.get("reasons") or [])
            if "gender_mismatch" not in reasons:
                reasons.append("gender_mismatch")
            comparison["reasons"] = reasons
            comparison["gender_mismatch"] = True
            comparison["ok"] = False
            comparison["needs_resynth"] = True
            comparison["tts_gender_gate"] = "FLAG"
        return {"segment_id": seg_id, "speaker": item.get("speaker"), **comparison}

    layer_items = [
        item for item in sync_segments if str(item.get("layer") or LAYER_FOREGROUND) == LAYER_FOREGROUND
    ]
    layer_workers = cpu_prep_workers(pending=len(layer_items) or 1)
    logger.info("Stage 6 QA layer compare %s segments with %s CPU threads", len(layer_items), layer_workers)
    if layer_workers == 1 or len(layer_items) <= 1:
        layer_rows = [_layer_compare(item) for item in layer_items]
    else:
        with ThreadPoolExecutor(max_workers=layer_workers, thread_name_prefix="stage6-layer") as pool:
            layer_rows = list(pool.map(_layer_compare, layer_items))

    median_speech = safe_median(speech_levels, default=-22.0)
    clarity_fail = 0
    intensity_fail = 0
    for clarity, intensity, item in zip(clarity_rows, intensity_rows, sync_segments):
        if str(item.get("layer") or LAYER_FOREGROUND) != LAYER_FOREGROUND:
            continue
        start = float(item.get("placed_start") or 0.0)
        end = float(item.get("placed_end") or start)
        speech_db = float(clarity["speech_db"])
        margin = float(clarity["margin_db"])
        speech_gain = 0.0
        extra_duck = 0.0
        reasons: list[str] = []
        if margin < CLARITY_REPAIR_DB:
            extra_duck = min(12.0, max(3.0, CLARITY_TARGET_DB - margin))
            if speech_db < median_speech - 1.0:
                speech_gain += min(6.0, median_speech - speech_db)
            reasons.append("bgm_too_loud")
            clarity_fail += 1
        delta = speech_db - median_speech
        orig_delta = float(intensity.get("rms_delta_db") or 0.0)
        # Keep natural emotion, but pull extreme outliers back toward the episode median.
        if delta > SPEECH_OUTLIER_DB and orig_delta < 3.0:
            speech_gain -= min(6.0, delta - 3.0)
            reasons.append("speech_too_loud")
        elif delta < -SPEECH_OUTLIER_DB:
            speech_gain += min(6.0, abs(delta) - 3.0)
            reasons.append("speech_too_quiet")
        if intensity.get("mismatch"):
            speech_gain += apply_intensity_repair_gain(intensity, current_margin_db=margin + speech_gain)
            reasons.append("intensity_mismatch")
            intensity_fail += 1
        if abs(speech_gain) < 0.35 and extra_duck < 0.35:
            continue
        mixed = repair_segment_mix(
            mixed,
            fg,
            bgm,
            sr,
            start,
            end,
            speech_gain_db=speech_gain,
            extra_duck_db=extra_duck,
        )
        # Keep the isolated foreground stem consistent with the repaired mix.
        if abs(speech_gain) >= 0.35:
            gain = 10 ** (speech_gain / 20.0)
            a = max(0, int(round(start * sr)))
            b = min(fg.shape[0], int(round(end * sr)))
            if b > a:
                fg[a:b] *= gain
        repairs.append(
            {
                "type": "segment_balance",
                "segment_id": item.get("segment_id"),
                "reasons": reasons,
                "speech_gain_db": speech_gain,
                "extra_duck_db": extra_duck,
                "margin_before_db": margin,
                "speech_db": speech_db,
            }
        )

    if repairs:
        save_wav(mixed_path, mixed, sr)
        save_wav(fg_stem_path, fg, sr)

    resynth_repairs = _resynthesize_failed_qa_segments(
        work_dir,
        settings,
        layer_rows,
        fitted_by_id,
        originals,
        fg,
        mixed,
        sr,
    )
    if resynth_repairs:
        repairs.extend(resynth_repairs)
        save_wav(mixed_path, mixed, sr)
        save_wav(fg_stem_path, fg, sr)
        # Re-check repaired turns against the updated dubbed vocal layer.
        refreshed: list[dict] = []
        for row in layer_rows:
            if not row.get("repaired"):
                refreshed.append(row)
                continue
            item = next((seg for seg in sync_segments if seg.get("segment_id") == row["segment_id"]), None)
            if item is None:
                refreshed.append(row)
                continue
            original = originals.get(row["segment_id"])
            start = float(item.get("placed_start") or 0.0)
            end = float(item.get("placed_end") or start)
            orig_start = float(item.get("original_start") or (original.start if original else start))
            orig_end = float(item.get("original_end") or (original.end if original else end))
            fitted_item = _fitted_for(row["segment_id"])
            dubbed_wav = Path(fitted_item["path"]) if fitted_item.get("path") else None
            comparison = compare_vocal_layers(
                slice_audio(vocals, sr, orig_start, orig_end),
                slice_audio(fg, sr, start, end),
                sr,
                target_text=str(row.get("transcript") or item.get("rewritten_text") or ""),
                original_duration=max(0.04, orig_end - orig_start),
                dubbed_duration=max(0.04, end - start),
                start_drift_s=float(row.get("start_drift_s") or 0.0),
                end_overrun_s=float(row.get("end_overrun_s") or 0.0),
                dubbed_wav=dubbed_wav if dubbed_wav and dubbed_wav.exists() else None,
                target_lang=settings.target_lang,
            )
            refreshed.append(
                {
                    **row,
                    **comparison,
                    "repaired": True,
                    "repair_ok": comparison.get("ok"),
                    "before": {
                        "reasons": list(row.get("reasons") or []),
                        "wer": row.get("wer"),
                        "prosody_correlation": row.get("prosody_correlation"),
                        "intensity_mismatch": row.get("intensity_mismatch"),
                    },
                    "after": {
                        "reasons": list(comparison.get("reasons") or []),
                        "wer": comparison.get("wer"),
                        "prosody_correlation": comparison.get("prosody_correlation"),
                        "intensity_mismatch": comparison.get("intensity_mismatch"),
                    },
                }
            )
        layer_rows = refreshed

    # Re-measure clarity after repair for the pass-rate summary.
    repaired_margins = []
    for item in sync_segments:
        if str(item.get("layer") or LAYER_FOREGROUND) != LAYER_FOREGROUND:
            continue
        start = float(item.get("placed_start") or 0.0)
        end = float(item.get("placed_end") or start)
        repaired_margins.append(
            measure_clarity(
                mixed,
                fg,
                bgm,
                sr,
                start,
                end,
                mixed_mono=to_mono(mixed),
                fg_mono=to_mono(fg),
                bgm_mono=bgm_mono,
            )["margin_db"]
        )
    clarity_pass = sum(1 for margin in repaired_margins if margin >= CLARITY_REPAIR_DB)
    clarity_total = max(1, len(repaired_margins))
    translation_flags = [row for row in translation_rows if not row.get("ok")]
    intensity_corr = pearson(orig_intensity, dub_intensity)
    duration_after = duration_seconds(mixed, sr)
    summary = {
        "duration_match": abs(duration_after - float(media_duration or duration_after)) <= DURATION_TOLERANCE_S + 1e-3,
        "original_duration": float(media_duration or 0.0),
        "dubbed_duration": duration_after,
        "max_start_drift_s": sync_audit["max_start_drift_s"],
        "max_end_overrun_s": sync_audit["max_end_overrun_s"],
        "overlap_count": len(sync_audit["overlaps"]) + len(rendered_overlaps),
        "clarity_pass_rate": clarity_pass / float(clarity_total),
        "clarity_pass": clarity_pass,
        "clarity_total": len(repaired_margins),
        "auto_repairs": len(repairs),
        "intensity_correlation": intensity_corr,
        "translation_flags": len(translation_flags),
        "median_speech_db": median_speech,
        "layer_fail": sum(1 for row in layer_rows if not row.get("ok")),
        "layer_total": len(layer_rows),
        "resynth_repairs": sum(1 for row in repairs if row.get("type") == "resynth"),
        "gender_mismatches": sum(1 for row in layer_rows if row.get("gender_mismatch")),
        "intelligibility_fails": sum(1 for row in layer_rows if not row.get("intelligibility_ok", True)),
        "intensity_fails": sum(1 for row in layer_rows if row.get("intensity_mismatch")),
        "prosody_fails": sum(1 for row in layer_rows if "prosody_mismatch" in (row.get("reasons") or [])),
        "timing_fails": sum(
            1
            for row in layer_rows
            if "start_drift" in (row.get("reasons") or []) or "end_overrun" in (row.get("reasons") or [])
        ),
        "layer_overlap_fails": len(sync_audit.get("overlaps") or []) + len(rendered_overlaps),
        "rendered_overlaps": rendered_overlaps,
    }
    qa_report = {
        "summary": summary,
        "duration": duration_info,
        "sync": sync_audit,
        "clarity": clarity_rows,
        "intensity": intensity_rows,
        "layers": layer_rows,
        "translation": translation_rows,
        "repairs": repairs,
        "flagged_translations": translation_flags,
    }
    qa_path = output_dir / f"{Path(video).stem}.qa_report.json"
    qa_path.write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage_dir / "qa_report.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")
    log_qa_summary(summary)
    return {"qa_report": qa_report, "qa_report_path": str(qa_path), "mixed_path": str(mixed_path)}


def _resynthesize_failed_qa_segments(
    work_dir: Path,
    settings: Settings,
    layer_rows: list[dict],
    fitted_by_id: dict,
    originals: dict,
    fg: np.ndarray,
    mixed: np.ndarray,
    sr: int,
) -> list[dict]:
    """Bounded re-synthesis for QA failures that volume gain cannot fix."""
    failed = [row for row in layer_rows if row.get("needs_resynth")]
    if not failed:
        return []
    refs = {}
    try:
        from autodub.stages.speakers import load_refs

        refs = load_refs(work_dir)
    except Exception:
        refs = {}
    repairs: list[dict] = []
    tts = None
    try:
        release_cuda_memory("before Stage 6 QA re-synthesis")
        tts = build_expressive_tts(settings)
        logger.info("Stage 6 QA repairs using expressive backend %s", getattr(tts, "name", type(tts).__name__))
        for row in failed[:MAX_QA_RESYNTH]:
            seg_id = str(row.get("segment_id") or "")
            fitted_item = fitted_by_id.get(seg_id) or {}
            dest_raw = str(fitted_item.get("path") or "").strip()
            dest = Path(dest_raw) if dest_raw else None
            original = originals.get(seg_id)
            text = str(
                fitted_item.get("text")
                or (original.translated if original else "")
                or ""
            ).strip()
            if not text or dest is None:
                row["repair"] = "skipped_missing_clip"
                continue
            speaker = str(fitted_item.get("speaker") or (original.speaker if original else "") or "")
            speaker_ref = Path(refs[speaker]) if speaker in refs else None
            expected_gender = str(row.get("original_gender") or (original.gender if original else "") or "")
            if "gender_mismatch" in set(row.get("reasons") or []) and speaker_ref and speaker_ref.exists():
                from autodub.audio.diarize import estimate_wav_gender, genders_conflict

                ref_gender, _ref_f0 = estimate_wav_gender(speaker_ref)
                if genders_conflict(expected_gender, ref_gender):
                    logger.warning(
                        "QA gender repair for %s dropped a %s reference for a %s line",
                        seg_id,
                        ref_gender,
                        expected_gender,
                    )
                    speaker_ref = None
            from autodub.stages.speakers import line_emotion_ref

            line_ref = line_emotion_ref(work_dir, seg_id)
            emotion = str(fitted_item.get("emotion") or (original.emotion if original else "") or "neutral")
            intensity = float(fitted_item.get("emotion_intensity") or (original.emotion_intensity if original else 0.4) or 0.4)
            reasons = set(row.get("reasons") or [])
            if reasons & {"prosody_mismatch", "intensity_mismatch", "intelligibility"}:
                intensity = max(intensity, 0.70)
                if emotion in {"", "neutral"}:
                    emotion = "angry" if "intensity_mismatch" in reasons or "prosody_mismatch" in reasons else emotion
            tmp = dest.with_name(dest.stem + "_qa_repair.wav")
            before = {
                "reasons": list(row.get("reasons") or []),
                "wer": row.get("wer"),
                "start_drift_s": row.get("start_drift_s"),
                "end_overrun_s": row.get("end_overrun_s"),
                "prosody_correlation": row.get("prosody_correlation"),
                "intensity_mismatch": row.get("intensity_mismatch"),
            }
            try:
                tts.synthesize(
                    text,
                    tmp,
                    language=settings.target_lang,
                    speaker_ref=speaker_ref if speaker_ref and speaker_ref.exists() else (line_ref if line_ref else None),
                    emotion=emotion,
                    emotion_intensity=intensity,
                    emotion_ref=line_ref if line_ref and Path(line_ref).exists() else None,
                    target_duration=float((original.duration if original else 0.0) or 0.0) or None,
                    exaggeration=0.78,
                    cfg_weight=0.38,
                )
                if tmp.exists() and tmp.stat().st_size > 0:
                    tmp.replace(dest)
                    processed = _prepare_repaired_take(
                        dest,
                        work_dir,
                        settings,
                        fitted_item,
                        original,
                        sr,
                    )
                    next_start = _next_line_start(fitted_by_id, seg_id, float(fitted_item.get("start") or 0.0))
                    splice_info = _splice_repaired_clip(
                        fg,
                        mixed,
                        processed,
                        float(fitted_item.get("start") or 0.0),
                        sr,
                        original_end=float(
                            fitted_item.get("start") or 0.0
                        )
                        + float(fitted_item.get("duration") or ((original.duration if original else 0.4) or 0.4)),
                        next_start=next_start,
                    )
                    if splice_info.get("rejected_overlap"):
                        row["repair"] = "rejected_overlap"
                        logger.warning("QA repair for %s rejected: would overlap the next line", seg_id)
                        continue
                    row["repaired"] = True
                    row["repair"] = "resynth"
                    repairs.append(
                        {
                            "type": "resynth",
                            "segment_id": seg_id,
                            "reasons": list(row.get("reasons") or []),
                            "speaker": speaker,
                            "backend": getattr(tts, "name", "expressive"),
                            "before": before,
                        }
                    )
                    logger.info("QA re-synthesized %s after %s", seg_id, row.get("reasons"))
            except Exception as exc:  # noqa: BLE001
                row["repair"] = f"resynth_failed: {exc}"
                logger.warning("QA re-synthesis failed for %s: %s", seg_id, exc)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
    finally:
        if tts is not None:
            try:
                tts.unload()
            except Exception:
                pass
        unload_intelligibility_model()
        release_cuda_memory("after Stage 6 QA re-synthesis")
    return repairs


def _next_line_start(fitted_by_id: dict, seg_id: str, start: float) -> float | None:
    later = []
    for other_id, item in fitted_by_id.items():
        if str(other_id) == str(seg_id):
            continue
        other_start = float(item.get("start") or 0.0)
        if other_start > start + 1e-4:
            later.append(other_start)
    return min(later) if later else None


def _prepare_repaired_take(
    dest: Path,
    work_dir: Path,
    settings: Settings,
    fitted_item: dict,
    original,
    sr: int,
) -> Path:
    """Run a repaired take through trim, level-match, pitch, and cinema blend."""
    from autodub.audio.cinema import blend_clip_for_cinema
    from autodub.audio.intensity import match_intensity
    from autodub.audio.pitch import apply_dialogue_pitch
    from autodub.audio.trim import trim_tts_wav

    work = dest.parent / "_qa_repair_proc"
    work.mkdir(parents=True, exist_ok=True)
    trimmed = work / f"{dest.stem}_trim.wav"
    leveled = work / f"{dest.stem}_level.wav"
    pitched = work / f"{dest.stem}_pitch.wav"
    blended = work / f"{dest.stem}_cinema.wav"
    try:
        trim_tts_wav(dest, trimmed, fade_ms=settings.tts_silence_fade_ms)
    except Exception:
        trimmed = dest
    target_db = float(fitted_item.get("target_db") or fitted_item.get("original_db") or -22.0)
    try:
        match_intensity(trimmed, leveled, target_db=target_db)
    except Exception:
        leveled = trimmed
    try:
        apply_dialogue_pitch(
            leveled,
            pitched,
            global_semitones=float(getattr(settings, "dialogue_pitch_semitones", 0.8) or 0.0),
            original_f0_hz=float(getattr(original, "median_f0_hz", 0.0) or 0.0) if original is not None else 0.0,
            gender=str(getattr(original, "gender", "") or fitted_item.get("gender") or ""),
        )
    except Exception:
        pitched = leveled
    if settings.cinema_blend:
        vocals = work_dir / "stage1" / "vocals.wav"
        try:
            blend_clip_for_cinema(
                pitched,
                blended,
                reference_wav=vocals if vocals.exists() else None,
                start=float(fitted_item.get("start") or 0.0),
                layer=str(fitted_item.get("layer") or "foreground"),
                sample_rate=sr,
                fade_ms=settings.cinema_fade_ms,
            )
            return blended
        except Exception:
            return pitched
    return pitched


def _splice_repaired_clip(
    fg: np.ndarray,
    mixed: np.ndarray,
    clip_path: Path,
    start: float,
    sr: int,
    *,
    original_end: float | None = None,
    next_start: float | None = None,
) -> dict:
    from autodub.audio.splice import splice_repaired_clip

    clip, clip_sr = load_wav(clip_path)
    clip = to_stereo(clip)
    if clip_sr != sr and clip_sr > 0:
        duration = clip.shape[0] / float(clip_sr)
        target_n = max(1, int(round(duration * sr)))
        idx = np.linspace(0.0, clip.shape[0] - 1, target_n)
        left = np.interp(idx, np.arange(clip.shape[0]), clip[:, 0])
        right = np.interp(idx, np.arange(clip.shape[0]), clip[:, 1])
        clip = np.stack([left, right], axis=1).astype(np.float32)
    old_end = float(original_end) if original_end is not None else float(start) + (clip.shape[0] / float(sr))
    return splice_repaired_clip(
        fg,
        mixed,
        clip,
        start=start,
        original_end=old_end,
        sr=sr,
        next_start=next_start,
        room_source=mixed,
    )


def repair_translations_before_tts(
    work_dir: Path,
    segments: list,
    settings: Settings,
    translator=None,
) -> tuple[list, list[dict]]:
    """Re-translate or fall back when a Stage 4 line fails sanity before TTS."""
    flagged: list[dict] = []
    owned = None
    repaired = []
    changed = False
    meta = load_subtitle_meta(work_dir)
    verified_target = str(meta.get("subtitle_mode") or "none") in {"external_target", "embedded_target"}
    try:
        for seg in segments:
            updated = seg
            if not getattr(seg, "is_dubbed", True):
                repaired.append(updated)
                continue
            text = (getattr(seg, "translated", "") or "").strip()
            # Verified English (or other target) subtitles are authoritative.
            # v6 overwrote "Ma'am!" with NLLB "Grandma, grandma." after a
            # duration/word-count heuristic fired on a clean cue.
            if (
                verified_target
                and text
                and not looks_like_source_language(text, settings.source_lang, settings.target_lang)
            ):
                repaired.append(updated)
                continue
            sanity = translation_sanity(
                text,
                source_text=getattr(seg, "text", "") or "",
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=float(getattr(seg, "duration", 1.0) or 1.0),
            )
            if sanity["ok"]:
                repaired.append(updated)
                continue
            flagged.append({"segment_id": seg.id, "reasons": sanity["reasons"], "text": text, "action": "flagged"})
            if translator is None and owned is None:
                try:
                    owned = build_translator(settings)
                    translator = owned
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not rebuild translator for QA fallback: %s", exc)
                    translator = None
            replacement = ""
            if translator is not None:
                try:
                    result = translator.translate_line(
                        seg.text,
                        source_lang=settings.source_lang,
                        target_lang=settings.target_lang,
                        duration_s=seg.duration,
                        speaker=seg.speaker,
                    ).normalized()
                    candidate = (result.text or "").strip()
                    checked = verify_translation_line(
                        candidate,
                        source_text=seg.text,
                        source_lang=settings.source_lang,
                        target_lang=settings.target_lang,
                        duration_s=seg.duration,
                    )
                    if checked.ok:
                        replacement = checked.text
                except Exception as exc:  # noqa: BLE001
                    logger.warning("QA re-translate failed for %s: %s", seg.id, exc)
            if replacement:
                updated.translated = replacement
                changed = True
                flagged[-1]["action"] = "retranslated"
                flagged[-1]["repaired_text"] = replacement
                logger.info("QA re-translated %s after sanity failure %s", seg.id, sanity["reasons"])
            else:
                logger.warning("QA flagged translation %s (%s): %s", seg.id, sanity["reasons"], text)
            repaired.append(updated)
    finally:
        if owned is not None:
            owned.unload()
    if changed:
        payload = [s.to_dict() for s in repaired]
        (work_dir / "stage4" / "translated.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return repaired, flagged


def log_qa_summary(summary: dict) -> None:
    logger.info(
        "QA summary: duration_match=%s (orig %.2fs / dub %.2fs) max_drift=%.3fs "
        "clarity_pass=%.0f%% (%s/%s) repairs=%s intensity_corr=%.2f translation_flags=%s",
        summary.get("duration_match"),
        float(summary.get("original_duration") or 0.0),
        float(summary.get("dubbed_duration") or 0.0),
        float(summary.get("max_start_drift_s") or 0.0),
        100.0 * float(summary.get("clarity_pass_rate") or 0.0),
        summary.get("clarity_pass"),
        summary.get("clarity_total"),
        summary.get("auto_repairs"),
        float(summary.get("intensity_correlation") or 0.0),
        summary.get("translation_flags"),
    )


def format_qa_summary(summary: dict) -> str:
    return (
        f"QA: duration {'match' if summary.get('duration_match') else 'MISMATCH'} "
        f"({float(summary.get('original_duration') or 0.0):.2f}s vs "
        f"{float(summary.get('dubbed_duration') or 0.0):.2f}s), "
        f"max drift {float(summary.get('max_start_drift_s') or 0.0):.3f}s, "
        f"clarity {100.0 * float(summary.get('clarity_pass_rate') or 0.0):.0f}% "
        f"({summary.get('clarity_pass')}/{summary.get('clarity_total')}), "
        f"repairs {summary.get('auto_repairs')}, "
        f"intensity corr {float(summary.get('intensity_correlation') or 0.0):.2f}, "
        f"translation flags {summary.get('translation_flags')}"
    )
