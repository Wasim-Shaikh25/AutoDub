"""Try the primary translator, then fall back to the offline default."""

from __future__ import annotations

import logging

from autodub.translate.base import Translator
from autodub.translate.result import TranslationResult

logger = logging.getLogger(__name__)


class FallbackTranslator(Translator):
    name = "fallback"

    def __init__(self, primary: Translator, fallback: Translator) -> None:
        self.primary = primary
        self.fallback = fallback

    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> str:
        return self.translate_line(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
            speaker=speaker,
        ).text

    def translate_line(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> TranslationResult:
        try:
            result = self.primary.translate_line(
                text,
                source_lang=source_lang,
                target_lang=target_lang,
                duration_s=duration_s,
                speaker=speaker,
            ).normalized()
            if (result.text or "").strip():
                from autodub.translate.verify import verify_translation_line

                checked = verify_translation_line(
                    result.text,
                    source_text=text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    duration_s=duration_s,
                )
                if checked.ok:
                    result.text = checked.text
                    return result
                raise RuntimeError(f"primary translation failed verification ({checked.reason})")
            raise RuntimeError("primary translator returned empty text")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary translator failed (%s); falling back to %s", exc, self.fallback.name)
            return self.fallback.translate_line(
                text,
                source_lang=source_lang,
                target_lang=target_lang,
                duration_s=duration_s,
                speaker=speaker,
            ).normalized()

    def translate_batch(
        self,
        items: list[dict],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list[TranslationResult]:
        try:
            results = self.primary.translate_batch(
                items,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            if len(results) == len(items):
                # Same per-line verification translate_line applies to single
                # calls — a batch of unverified primary output was silently
                # skipping that check.
                from autodub.translate.verify import verify_translation_line

                out: list[TranslationResult] = []
                for item, row in zip(items, results):
                    row = row.normalized()
                    if (row.text or "").strip():
                        checked = verify_translation_line(
                            row.text,
                            source_text=str(item.get("text") or ""),
                            source_lang=source_lang,
                            target_lang=target_lang,
                            duration_s=float(item.get("duration_s") or 1.0),
                        )
                        if checked.ok:
                            row.text = checked.text
                            out.append(row)
                            continue
                    out.append(
                        self.translate_line(
                            str(item.get("text") or ""),
                            source_lang=source_lang,
                            target_lang=target_lang,
                            duration_s=float(item.get("duration_s") or 1.0),
                            speaker=str(item.get("speaker") or ""),
                        )
                    )
                return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary batch translation failed (%s); falling back per line", exc)
        return [
            self.translate_line(
                str(item.get("text") or ""),
                source_lang=source_lang,
                target_lang=target_lang,
                duration_s=float(item.get("duration_s") or 1.0),
                speaker=str(item.get("speaker") or ""),
            )
            for item in items
        ]

    def rewrite_concise(self, source_text: str, current_translation: str, **kwargs) -> str:
        try:
            rewritten = self.primary.rewrite_concise(source_text, current_translation, **kwargs)
            if rewritten and rewritten.strip():
                return rewritten
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary concise rewrite failed (%s); using fallback", exc)
        return self.fallback.rewrite_concise(source_text, current_translation, **kwargs)

    def rewrite_fuller(self, source_text: str, current_translation: str, **kwargs) -> str:
        try:
            rewritten = self.primary.rewrite_fuller(source_text, current_translation, **kwargs)
            if rewritten and rewritten.strip():
                return rewritten
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary fuller rewrite failed (%s); using fallback", exc)
        return self.fallback.rewrite_fuller(source_text, current_translation, **kwargs)

    def repair_translation(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
    ) -> str:
        try:
            repaired = self.primary.repair_translation(
                source_text,
                current_translation,
                source_lang=source_lang,
                target_lang=target_lang,
                duration_s=duration_s,
            )
            if repaired and repaired.strip():
                return repaired
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary translation repair failed (%s); keeping current line", exc)
        return current_translation

    def unload(self) -> None:
        self.primary.unload()
        self.fallback.unload()
