"""VRAM-aware gating for optional local 4-bit LLM flags."""

from __future__ import annotations

import logging
from typing import Sequence

from autodub.config import Settings
from autodub.device import resolve_device
from autodub.gpu import (
    GpuInfo,
    can_run_local_llm,
    gpu_vram_pair,
    local_llm_vram_reason,
    probe_gpus,
)

logger = logging.getLogger(__name__)


def remote_llm_configured(settings: Settings) -> bool:
    return bool((settings.llm_base_url or "").strip())


def llm_verify_enabled(settings: Settings) -> bool:
    """True only when Stage 4 verification has been resolved on."""
    return settings.llm_verify is True


def local_llm_requested(settings: Settings) -> bool:
    if settings.backend == "stub":
        return False
    if remote_llm_configured(settings):
        return False
    return bool(settings.one_shot_llm or llm_verify_enabled(settings) or settings.translator == "llm")


def local_llm_allowed(
    settings: Settings,
    *,
    gpus: Sequence[GpuInfo] | None = None,
    total_vram_gib: float | None = None,
    free_vram_gib: float | None = None,
) -> tuple[bool, str]:
    """Return (allowed, reason). Remote OpenAI-compatible servers skip the VRAM floor."""
    if settings.backend == "stub":
        return True, ""
    if remote_llm_configured(settings):
        return True, ""
    device = resolve_device(settings.device)
    if total_vram_gib is None or free_vram_gib is None:
        devices = list(gpus) if gpus is not None else (probe_gpus() if device == "cuda" else [])
        total_vram_gib, free_vram_gib = gpu_vram_pair(devices)
        if device != "cuda" or not devices:
            total_vram_gib, free_vram_gib = 0.0, 0.0
            device = "cpu"
    if can_run_local_llm(float(total_vram_gib), float(free_vram_gib)) and device == "cuda":
        return True, ""
    reason = local_llm_vram_reason(float(total_vram_gib), float(free_vram_gib), device=device)
    return False, reason or "local 4-bit LLM is not safe on this host"


def apply_llm_vram_guard(
    settings: Settings,
    *,
    gpus: Sequence[GpuInfo] | None = None,
    total_vram_gib: float | None = None,
    free_vram_gib: float | None = None,
) -> Settings:
    """Ignore `--one-shot-llm` / `--llm-verify` when the local GPU cannot hold the model."""
    if not local_llm_requested(settings):
        return settings
    allowed, reason = local_llm_allowed(
        settings,
        gpus=gpus,
        total_vram_gib=total_vram_gib,
        free_vram_gib=free_vram_gib,
    )
    if allowed:
        return settings
    flags = []
    if settings.one_shot_llm or settings.translator == "llm":
        flags.append("--one-shot-llm")
    if llm_verify_enabled(settings):
        flags.append("--llm-verify")
    logger.warning(
        "Ignoring %s: %s. Falling back to NLLB so the pipeline never OOMs.",
        " and ".join(flags) or "local LLM flags",
        reason,
    )
    settings.one_shot_llm = False
    if llm_verify_enabled(settings) or settings.llm_verify is True:
        settings.llm_verify = False
    if settings.translator == "llm":
        settings.translator = "nllb"
    return settings
