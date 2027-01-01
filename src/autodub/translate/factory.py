from __future__ import annotations

import logging

from autodub.config import Settings
from autodub.device import resolve_device
from autodub.translate.base import Translator
from autodub.translate.fallback import FallbackTranslator
from autodub.translate.llm import LLMTranslator
from autodub.translate.llm_budget import apply_llm_vram_guard, local_llm_allowed, remote_llm_configured
from autodub.translate.local_llm import LocalLLMTranslator
from autodub.translate.stub import StubTranslator

logger = logging.getLogger(__name__)


def build_translator(settings: Settings) -> Translator:
    if settings.backend == "stub" or settings.translator == "stub":
        return StubTranslator()
    apply_llm_vram_guard(settings)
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
        allowed, reason = local_llm_allowed(settings)
        if not allowed:
            logger.warning("Local 4-bit LLM unavailable (%s); falling back to NLLB", reason)
            return nllb
        try:
            primary = LocalLLMTranslator(
                settings.llm_model,
                device=resolve_device(settings.device),
                cache_dir=str(settings.models_dir / "hf"),
                load_in_4bit=bool(getattr(settings, "llm_4bit", True)),
            )
        except Exception as exc:
            logger.warning("Local 4-bit LLM unavailable (%s); falling back to NLLB", exc)
            return nllb
    return FallbackTranslator(primary, nllb)


def build_llm_verifier(settings: Settings) -> Translator | None:
    """Local/remote LLM used only to repair suspicious NLLB/subtitle lines."""
    if settings.backend == "stub" or settings.translator == "stub":
        return None
    apply_llm_vram_guard(settings)
    if settings.llm_verify is not True:
        return None
    if remote_llm_configured(settings):
        return LLMTranslator(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
        )
    allowed, reason = local_llm_allowed(settings)
    if not allowed:
        logger.warning("Skipping --llm-verify: %s", reason)
        return None
    try:
        return LocalLLMTranslator(
            settings.llm_model,
            device=resolve_device(settings.device),
            cache_dir=str(settings.models_dir / "hf"),
            load_in_4bit=bool(getattr(settings, "llm_4bit", True)),
        )
    except Exception as exc:
        logger.warning("LLM verifier unavailable (%s); keeping NLLB/subtitle lines", exc)
        return None


def build_context_llm(settings: Settings) -> Translator | None:
    """LLM for the whole-episode context pass when a local or remote LLM is available."""
    if settings.backend == "stub" or settings.translator == "stub" or not settings.context_translate:
        return None
    if remote_llm_configured(settings):
        return LLMTranslator(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
        )
    allowed, reason = local_llm_allowed(settings)
    if not allowed:
        logger.warning("Skipping context translation pass: %s", reason)
        return None
    try:
        return LocalLLMTranslator(
            settings.llm_model,
            device=resolve_device(settings.device),
            cache_dir=str(settings.models_dir / "hf"),
            load_in_4bit=bool(getattr(settings, "llm_4bit", True)),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Context LLM unavailable (%s); keeping per-line translations", exc)
        return None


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
