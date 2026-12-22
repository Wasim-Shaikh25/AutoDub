"""Stage 4 — timing-aware translation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from autodub.config import Settings
from autodub.models import DialogueSegment
from autodub.stages.transcribe import _write_srt, load_segments
from autodub.translate.base import Translator
from autodub.translate.factory import build_translator

logger = logging.getLogger(__name__)


def run_translate(
    work_dir: Path,
    settings: Settings,
    translator: Translator | None = None,
) -> list[DialogueSegment]:
    segments = load_segments(work_dir)
    translator = translator or build_translator(settings)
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
            result = translator.translate_line(
                seg.text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=seg.duration,
                speaker=seg.speaker,
            ).normalized()
            updated = DialogueSegment.from_dict(seg.to_dict())
            updated.translated = result.text or seg.text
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
