"""Stage 4 — timing-aware translation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from autodub.asr.hallucination import looks_like_source_language
from autodub.config import Settings
from autodub.models import DialogueSegment
from autodub.emotion import infer_emotion_offline
from autodub.retry import retry_call, retry_settings
from autodub.stages.transcribe import _write_srt, load_segments
from autodub.subtitles.meta import load_subtitle_meta
from autodub.translate.base import Translator, condense_to_window
from autodub.translate.factory import build_translator
from autodub.translate.result import TranslationResult

logger = logging.getLogger(__name__)


def run_translate(
    work_dir: Path,
    settings: Settings,
    translator: Translator | None = None,
) -> list[DialogueSegment]:
    segments = load_segments(work_dir)
    meta = load_subtitle_meta(work_dir)
    target_subs = str(meta.get("subtitle_mode") or "none") in {"external_target", "embedded_target"}
    needs_translator = any(
        seg.is_dubbed
        and not (
            target_subs
            and (seg.translated or "").strip()
            and not looks_like_source_language(seg.translated, settings.source_lang, settings.target_lang)
        )
        for seg in segments
    )
    if needs_translator:
        translator = translator or build_translator(settings)
    else:
        translator = None
    stage_dir = work_dir / "stage4"
    stage_dir.mkdir(parents=True, exist_ok=True)

    translated: list[DialogueSegment] = []
    faults: list[dict] = []
    attempts, backoff = retry_settings(settings)
    cache_dir = stage_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        for seg in segments:
            if not seg.is_dubbed:
                updated = DialogueSegment.from_dict(seg.to_dict())
                updated.translated = ""
                translated.append(updated)
                logger.info("Skipping ambient bed %s (layer=%s)", seg.id, seg.layer)
                continue
            existing = (seg.translated or "").strip()
            if existing and looks_like_source_language(existing, settings.source_lang, settings.target_lang):
                existing = ""
            if target_subs and existing:
                updated = DialogueSegment.from_dict(seg.to_dict())
                updated.translated = existing
                tag = infer_emotion_offline(updated.translated)
                updated.emotion = tag.emotion
                updated.emotion_intensity = tag.intensity
                translated.append(updated)
                logger.info("Using target subtitle for %s: %s", seg.id, updated.translated)
                continue
            if translator is None:
                translator = build_translator(settings)
            cached = _load_translate_cache(cache_dir, seg)
            result = None
            if cached is not None:
                from autodub.translate.verify import verify_translation_line

                checked = verify_translation_line(
                    cached.text,
                    source_text=seg.text,
                    source_lang=settings.source_lang,
                    target_lang=settings.target_lang,
                    duration_s=seg.duration,
                )
                if checked.ok:
                    result = cached
                    result.text = checked.text
                    logger.info("Stage 4 resume: cached translation for %s", seg.id)
                else:
                    logger.warning("Discarding cached translation for %s (%s)", seg.id, checked.reason)
            if result is None:
                try:
                    result = retry_call(
                        lambda s=seg: translator.translate_line(
                            s.text,
                            source_lang=settings.source_lang,
                            target_lang=settings.target_lang,
                            duration_s=s.duration,
                            speaker=s.speaker,
                        ).normalized(),
                        attempts=attempts,
                        backoff_s=backoff,
                        label=f"translate {seg.id}",
                    )
                    _save_translate_cache(cache_dir, seg, result)
                except Exception as exc:  # noqa: BLE001 — isolate a single line
                    logger.warning("Translation failed for %s after retries: %s", seg.id, exc)
                    faults.append({"segment_id": seg.id, "stage": 4, "error": str(exc), "fallback": "empty"})
                    result = TranslationResult.from_text("", source_text=seg.text).normalized()
            updated = DialogueSegment.from_dict(seg.to_dict())
            candidate = (result.text or "").strip()
            if looks_like_source_language(candidate, settings.source_lang, settings.target_lang):
                candidate = ""
            if candidate and (settings.target_lang or "en").lower().startswith("en"):
                condensed = condense_to_window(
                    candidate,
                    seg.duration,
                    words_per_second=settings.words_per_second,
                    target_lang=settings.target_lang,
                )
                if condensed != candidate:
                    logger.info(
                        "Stage 4 condensed %s from %s to %s words for a %.2fs window",
                        seg.id,
                        len(candidate.split()),
                        len(condensed.split()),
                        seg.duration,
                    )
                candidate = condensed
            updated.translated = candidate
            updated.emotion = result.emotion
            updated.emotion_intensity = result.emotion_intensity
            translated.append(updated)
            logger.info(
                "Translated %s [%s %.2f]: %s",
                seg.id,
                updated.emotion,
                updated.emotion_intensity,
                updated.translated,
            )
    finally:
        if translator is not None:
            translator.unload()

    payload = [s.to_dict() for s in translated]
    (stage_dir / "translated.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if faults:
        (stage_dir / "faults.json").write_text(json.dumps(faults, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_srt(translated, stage_dir / "dubbed_draft.srt", field="translated")
    return translated


def _translate_cache_path(cache_dir: Path, seg: DialogueSegment) -> Path:
    return cache_dir / f"{seg.id}.json"


def _load_translate_cache(cache_dir: Path, seg: DialogueSegment) -> TranslationResult | None:
    path = _translate_cache_path(cache_dir, seg)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (data.get("source") or "") != (seg.text or ""):
        return None
    text = str(data.get("text") or "").strip()
    if not text:
        return None
    return TranslationResult(
        text=text,
        emotion=str(data.get("emotion") or "neutral"),
        emotion_intensity=float(data.get("emotion_intensity") or 0.4),
    ).normalized()


def _save_translate_cache(cache_dir: Path, seg: DialogueSegment, result: TranslationResult) -> None:
    path = _translate_cache_path(cache_dir, seg)
    payload = {
        "source": seg.text,
        "text": result.text,
        "emotion": result.emotion,
        "emotion_intensity": result.emotion_intensity,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_translated(work_dir: Path) -> list[DialogueSegment]:
    path = work_dir / "stage4" / "translated.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [DialogueSegment.from_dict(item) for item in data]
