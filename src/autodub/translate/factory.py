from __future__ import annotations

import logging

from autodub.config import Settings
from autodub.device import resolve_device
from autodub.translate.base import Translator
from autodub.translate.fallback import FallbackTranslator
from autodub.translate.llm import LLMTranslator
from autodub.translate.local_llm import LocalLLMTranslator
from autodub.translate.stub import StubTranslator

logger = logging.getLogger(__name__)


def build_translator(settings: Settings) -> Translator:
    if settings.backend == "stub" or settings.translator == "stub":
        return StubTranslator()
    use_llm = bool(settings.one_shot_llm or settings.translator == "llm")
    nllb = _build_nllb(settings)
    if not use_llm:
        return nllb
    remote_url = (settings.llm_base_url or "").strip()
    if remote_url:
        primary: Translator = LLMTranslator(
            base_url=remote_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
        )
    else:
        try:
            primary = LocalLLMTranslator(
                settings.llm_model,
                device=resolve_device(settings.device),
                cache_dir=str(settings.models_dir / "hf"),
            )
        except Exception as exc:
            logger.warning("Local 4-bit LLM unavailable (%s); falling back to NLLB", exc)
            return nllb
    return FallbackTranslator(primary, nllb)


def _build_nllb(settings: Settings) -> Translator:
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
