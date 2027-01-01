"""Stage 6 — 3-layer mix, loudness match, subtitle export, and video mux."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from autodub.audio.align import load_bleed_windows
from autodub.audio.bleed import suppress_vocal_bleed
from autodub.audio.cinema import blend_clip_for_cinema
from autodub.audio.ffmpeg import encode_audio, mux_video, probe_duration
from autodub.audio.io import load_wav, to_mono
from autodub.audio.loudness import resolve_target_lufs
from autodub.audio.mix import mix_timeline, render_dialogue_stem
from concurrent.futures import ThreadPoolExecutor

from autodub.config import Settings
from autodub.gpu import cpu_prep_workers
from autodub.models import LAYER_BACKGROUND_SPEECH, LAYER_FOREGROUND, DialogueSegment
from autodub.stages.qa import format_qa_summary, run_qa_repair
from autodub.stages.synthesize import load_fitted, load_sync_report
from autodub.stages.transcribe import _write_srt, load_segments
from autodub.subtitles.export import dubbed_export_segments
from autodub.subtitles.meta import load_subtitle_meta

logger = logging.getLogger(__name__)


def run_assemble(
    video: Path,
    work_dir: Path,
    output_dir: Path,
    settings: Settings,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = work_dir / "stage6"
    stage_dir.mkdir(parents=True, exist_ok=True)

    fitted = load_fitted(work_dir)
    report = load_sync_report(work_dir)
    bgm = work_dir / "stage1" / "bgm.wav"
    vocals = work_dir / "stage1" / "vocals.wav"
    duration = probe_duration(video)
    logger.info("Stage 6 assemble start for %s (%.2fs)", video.name, duration)
    mixed = stage_dir / "mixed.wav"
    speech_windows = load_bleed_windows(work_dir)
    if not speech_windows:
        speech_windows = [
            (float(seg.start), float(seg.end))
            for seg in load_segments(work_dir)
            if seg.is_dubbed
        ]
    # Widen each window so onset and tail bleed stay inside the gate.
    speech_windows = [
        (max(0.0, float(start) - 0.15), float(end) + 0.15)
        for start, end in speech_windows
    ]
    other_stem = work_dir / "stage1" / "other.wav"
    if settings.bleed_suppress and bgm.exists() and vocals.exists() and speech_windows:
        raw_bgm = work_dir / "stage1" / "bgm_raw.wav"
        if not raw_bgm.exists():
            shutil.copy2(bgm, raw_bgm)
        clean_bgm = stage_dir / "bgm_clean.wav"
        suppress_vocal_bleed(raw_bgm, vocals, speech_windows, clean_bgm)
        bgm = clean_bgm
        # mix_timeline builds the bed from the split stems, not bgm.wav — unless
        # the "other" stem is cleaned too, the htdemucs vocal ghost plays at full
        # volume under every dubbed line (ISSUE-106: echo + source bleed).
        if other_stem.exists():
            raw_other = work_dir / "stage1" / "other_raw.wav"
            if not raw_other.exists():
                shutil.copy2(other_stem, raw_other)
            clean_other = stage_dir / "other_clean.wav"
            # The demucs "other" stem carries most of the original voice's
            # harmonics: inside dubbed windows it is the source-language leak.
            # Gate it much harder than the music bed (floor ~-26 dB, looser
            # dominance test, stronger subtraction) — v3.2 achieved zero leak
            # by mixing on a no_vocals stem; this is the closest equivalent
            # while keeping the 4-stem bed.
            suppress_vocal_bleed(
                raw_other,
                vocals,
                speech_windows,
                clean_other,
                subtract_gain=0.75,
                band_duck=0.05,
                dominate_ratio=0.6,
                blend_weight=0.72,
            )
            other_stem = clean_other

    if settings.cinema_blend:
        cinema_dir = stage_dir / "cinema"
        cinema_dir.mkdir(parents=True, exist_ok=True)
        vocals_mono = None
        vocals_sr = None
        if vocals.exists():
            vocals_audio, vocals_sr = load_wav(vocals)
            vocals_mono = to_mono(vocals_audio)

        def _blend(item: dict) -> dict:
            src = Path(item["path"])
            dst = cinema_dir / src.name
            start = float(item["start"])
            ref_slice = None
            if vocals_mono is not None and vocals_sr:
                a = max(0, int(round(start * vocals_sr)))
                clip_dur = float(item.get("duration") or item.get("target_duration") or 0.0)
                if clip_dur <= 0.04:
                    try:
                        from autodub.audio.io import duration_seconds

                        clip_audio, clip_sr = load_wav(src)
                        clip_dur = duration_seconds(clip_audio, clip_sr)
                    except Exception:
                        clip_dur = 0.4
                b = min(len(vocals_mono), int(round((start + clip_dur + 0.05) * vocals_sr)))
                ref_slice = vocals_mono[a:b] if b > a else None
            blend_clip_for_cinema(
                src,
                dst,
                reference_wav=None,
                start=start,
                layer=str(item.get("layer") or LAYER_FOREGROUND),
                sample_rate=settings.sample_rate,
                fade_ms=settings.cinema_fade_ms,
                reference_audio=ref_slice,
                reference_sr=vocals_sr,
            )
            updated = dict(item)
            updated["path"] = str(dst)
            return updated

        workers = cpu_prep_workers(pending=len(fitted) or 1)
        logger.info("Stage 6 cinema blend %s clips with %s CPU threads", len(fitted), workers)
        if workers == 1 or len(fitted) <= 1:
            fitted = [_blend(item) for item in fitted]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage6-cinema") as pool:
                fitted = list(pool.map(_blend, fitted))

    # Clips carry their own end bound: a line stops at its placed_end, never
    # late and never into the next line's gap (v3.2 rule 2).
    fg_clips = [
        (float(item["start"]), Path(item["path"]), float(item.get("end") or 0.0) or None)
        for item in fitted
        if (item.get("layer") or LAYER_FOREGROUND) == LAYER_FOREGROUND
    ]
    bg_clips = [
        (float(item["start"]), Path(item["path"]), float(item.get("end") or 0.0) or None)
        for item in fitted
        if item.get("layer") == LAYER_BACKGROUND_SPEECH
    ]

    loudness_src = work_dir / "stage1" / "audio.wav"
    target_lufs = resolve_target_lufs(
        loudness_src if loudness_src.exists() else video,
        mode=settings.loudness_mode,
        fallback_lufs=settings.loudness_lufs,
        explicit_lufs=settings.loudness_lufs if settings.loudness_mode == "fixed" else None,
    )
    mix_timeline(
        bgm,
        fg_clips,
        mixed,
        sample_rate=settings.sample_rate,
        duck_db=settings.duck_db,
        loudness_lufs=target_lufs,
        media_duration=duration,
        vocals_path=vocals,
        preserve_bg_vocals=settings.preserve_bg_vocals,
        preserve_ambient_bed=settings.preserve_ambient_bed,
        vocal_fade_ms=settings.vocal_fade_ms,
        foreground_clips=fg_clips,
        background_clips=bg_clips,
        clip_fade_ms=settings.cinema_fade_ms if settings.cinema_blend else 12,
        fg_floor_db=settings.fg_intelligibility_floor_db,
        bg_floor_db=settings.bg_intelligibility_floor_db,
        fg_smr_db=settings.fg_smr_db,
        bg_smr_db=settings.bg_smr_db,
        speech_windows=speech_windows,
        duck_attack_ms=settings.duck_attack_ms,
        duck_release_ms=settings.duck_release_ms,
        duck_hold_ms=getattr(settings, "duck_hold_ms", 90.0),
        bg_below_fg_db=settings.bg_below_fg_db,
        compress_foreground=True,
        max_duck_db=settings.max_duck_db,
        dialogue_anchor_db=settings.dialogue_anchor_db if settings.dialogue_anchor else None,
        dialogue_anchor_max_lift_db=settings.dialogue_anchor_max_lift_db,
        drums_path=work_dir / "stage1" / "drums.wav",
        bass_path=work_dir / "stage1" / "bass.wav",
        other_path=other_stem,
    )

    fg_stem = stage_dir / "dubbed_fg_vocals.wav"
    bg_stem = stage_dir / "dubbed_bg_vocals.wav"
    render_dialogue_stem(fg_clips, fg_stem, sample_rate=settings.sample_rate, media_duration=duration)
    render_dialogue_stem(bg_clips, bg_stem, sample_rate=settings.sample_rate, media_duration=duration)

    qa_result = None
    if settings.qa_repair:
        qa_result = run_qa_repair(
            video,
            work_dir,
            output_dir,
            settings,
            mixed_path=mixed,
            fg_stem_path=fg_stem,
            bg_stem_path=bg_stem,
            bgm_path=bgm,
            vocals_path=vocals,
            media_duration=duration,
        )
        mixed = Path(qa_result.get("mixed_path") or mixed)

    stem = video.stem
    dubbed_video = output_dir / f"{stem}.dubbed{video.suffix or '.mp4'}"
    if settings.audio_only:
        logger.info("Audio-only mode: skipping video mux and encoding; writing dubbed audio only")
    else:
        mux_video(video, mixed, dubbed_video)

    original_segments = load_segments(work_dir)
    dubbed_segments = _dubbed_segments(original_segments, report)
    dubbed_segments = dubbed_export_segments(
        dubbed_segments,
        source_lang=settings.source_lang,
        target_lang=settings.target_lang,
    )
    original_srt = output_dir / f"{stem}.original.srt"
    dubbed_srt = output_dir / f"{stem}.dubbed.srt"
    _write_srt(original_segments, original_srt, field="text")
    _write_srt(dubbed_segments, dubbed_srt, field="translated")

    report["loudness_lufs"] = target_lufs
    report["loudness_mode"] = settings.loudness_mode
    try:
        from autodub.audio.flow import build_flow_report

        flow = build_flow_report(mixed, fg_stem, bgm, [r for r in (report.get("segments") or []) if isinstance(r, dict)])
        (stage_dir / "flow_report.json").write_text(json.dumps(flow, indent=2, ensure_ascii=False), encoding="utf-8")
        report["flow"] = {k: flow[k] for k in ("dialogue_level_spread_db", "quiet_dialogue_minutes", "music_competes_minutes", "clicks", "ok")}
        logger.info(
            "Flow: dialogue spread %.1f dB, %s quiet min, %s music-heavy min, %s clicks, voice switches %s",
            flow["dialogue_level_spread_db"], len(flow["quiet_dialogue_minutes"]), len(flow["music_competes_minutes"]),
            len(flow["clicks"]), flow["voice"]["switches"],
        )
    except Exception as exc:  # noqa: BLE001 - a report must never fail the dub
        logger.warning("Flow report skipped: %s", exc)
    if qa_result:
        report["qa"] = (qa_result.get("qa_report") or {}).get("summary") or {}
        report["qa_report"] = qa_result.get("qa_report_path")
    subtitle_meta = load_subtitle_meta(work_dir)
    report["subtitle_mode"] = subtitle_meta.get("subtitle_mode") or report.get("subtitle_mode") or "none"
    report["subtitle_cue_count"] = int(subtitle_meta.get("cue_count") or report.get("subtitle_cue_count") or 0)
    report["subtitle_language_check"] = subtitle_meta.get("language_check") or report.get("subtitle_language_check") or {}
    from autodub.stages.speakers import speakers_needing_review

    report["speakers_needing_review"] = speakers_needing_review(
        work_dir, only={seg.speaker for seg in original_segments if seg.is_dubbed}
    )
    report_path = output_dir / f"{stem}.sync_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    mixed_out = output_dir / f"{stem}.dubbed.wav"
    shutil.copy2(mixed, mixed_out)
    fg_out = output_dir / f"{stem}.dubbed_fg_vocals.wav"
    shutil.copy2(fg_stem, fg_out)

    outputs = {
        "original_srt": str(original_srt),
        "dubbed_srt": str(dubbed_srt),
        "sync_report": str(report_path),
        "mixed_wav": str(mixed_out),
        "dubbed_fg_vocals": str(fg_out),
        "loudness_lufs": str(target_lufs),
    }
    if qa_result and qa_result.get("qa_report_path"):
        outputs["qa_report"] = str(qa_result["qa_report_path"])
        summary = ((qa_result.get("qa_report") or {}).get("summary") or {})
        if summary:
            logger.info(format_qa_summary(summary))
    if settings.audio_only:
        m4a_out = output_dir / f"{stem}.dubbed.m4a"
        try:
            encode_audio(mixed_out, m4a_out)
            primary_audio = m4a_out
            mixed_m4a = str(m4a_out)
        except Exception as exc:  # noqa: BLE001 — WAV remains a valid primary output
            logger.warning("AAC encode skipped (%s); using dubbed WAV as the primary audio output", exc)
            primary_audio = mixed_out
            mixed_m4a = ""
        report["audio_only"] = True
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs = {
            "dubbed_audio": str(primary_audio),
            "mixed_m4a": mixed_m4a,
            **outputs,
        }
    else:
        outputs = {"video": str(dubbed_video), **outputs}
    (stage_dir / "outputs.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    (stage_dir / "stems.json").write_text(
        json.dumps({"dubbed_fg_vocals": str(fg_stem), "dubbed_bg_vocals": str(bg_stem)}, indent=2),
        encoding="utf-8",
    )
    return outputs


def _dubbed_segments(original: list[DialogueSegment], report: dict) -> list[DialogueSegment]:
    by_id = {item["segment_id"]: item for item in report.get("segments") or []}
    translations = report.get("translations") or {}
    out: list[DialogueSegment] = []
    for seg in original:
        decision = by_id.get(seg.id)
        updated = DialogueSegment.from_dict(seg.to_dict())
        updated.translated = translations.get(seg.id) or seg.translated or ""
        if decision:
            updated.start = float(decision["placed_start"])
            updated.end = float(decision["placed_end"])
            updated.rewrite_count = int(decision.get("rewrite_count") or 0)
        out.append(updated)
    return out
