"""Stage 4 — timing-aware translation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from autodub.asr.hallucination import looks_like_source_language
from autodub.config import Settings
from autodub.models import DialogueSegment
from autodub.emotion import infer_emotion_offline
from autodub.stages.transcribe import _write_srt, load_segments
from autodub.subtitles.meta import load_subtitle_meta
from autodub.translate.base import Translator
from autodub.translate.factory import build_translator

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
            result = translator.translate_line(
                seg.text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=seg.duration,
                speaker=seg.speaker,
            ).normalized()
            updated = DialogueSegment.from_dict(seg.to_dict())
            candidate = (result.text or "").strip()
            if looks_like_source_language(candidate, settings.source_lang, settings.target_lang):
                candidate = ""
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
    _write_srt(translated, stage_dir / "dubbed_draft.srt", field="translated")
    return translated


def load_translated(work_dir: Path) -> list[DialogueSegment]:
    path = work_dir / "stage4" / "translated.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [DialogueSegment.from_dict(item) for item in data]
