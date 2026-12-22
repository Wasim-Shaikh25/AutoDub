from __future__ import annotations

import logging

from autodub.config import Settings
from autodub.device import resolve_device
from autodub.translate.base import Translator
from autodub.translate.llm import LLMTranslator
from autodub.translate.stub import StubTranslator

logger = logging.getLogger(__name__)


def build_translator(settings: Settings) -> Translator:
    if settings.backend == "stub" or settings.translator == "stub":
        return StubTranslator()
    if settings.translator == "nllb":
        try:
            from autodub.translate.nllb import NLLBTranslator

            return NLLBTranslator(
                settings.nllb_model,
                resolve_device(settings.device),
                cache_dir=str(settings.models_dir / "hf"),
            )
        except Exception as exc:
            logger.warning("NLLB unavailable (%s); using stub translator", exc)
            if settings.backend == "stub":
                return StubTranslator()
            raise
    return LLMTranslator(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout_s=settings.llm_timeout_s,
    )
