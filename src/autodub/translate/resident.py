"""Deferred-unload wrapper keeping a local LLM resident across a phase.

Call sites that drop ``translator`` around every GPU phase boundary
(``translator.unload()`` + ``translator = None`` → ``build_translator`` on the
next round) pay a full HF weight load per rebuild — ~228 loads in a single
175-line job on a 16 GB card (ISSUE-106). ``ResidentTranslator`` wraps any
``Translator`` and turns ``unload()`` into a no-op while a ``residency()``
window is open; the outermost exit unloads once::

    translator = ResidentTranslator(build_translator(settings))
    with translator.residency():
        ... every LLM call for the phase ...   # one model load total
    # exactly one real unload here

``vram_ok_for_residency`` is the gate: residency is only safe when the card
can hold the model *alongside* whatever the next phase loads — launch-time
free VRAM alone is not enough (the stage-5 resident set is ~7 GiB).
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from autodub.translate.base import Translator

logger = logging.getLogger(__name__)


class ResidentTranslator(Translator):
    """``Translator`` whose ``unload()`` is deferred inside a residency window."""

    name = "resident-llm"

    def __init__(self, inner: Translator) -> None:
        self._inner = inner
        self._holds = 0
        self._pending_unload = False

    @property
    def inner(self) -> Translator:
        """The wrapped translator — for ``isinstance`` checks that must see through."""
        return self._inner

    def __getattr__(self, name: str):
        if name == "_inner":  # attribute probed before __init__ completes
            raise AttributeError(name)
        return getattr(self._inner, name)

    def hold_residency(self) -> None:
        """Open a residency window without a ``with`` block (loops, long phases).

        Pair with :meth:`release_residency`; nested holds are counted.
        """
        self._holds += 1

    def release_residency(self) -> None:
        """Close one residency window; the outermost close unloads once."""
        if self._holds > 0:
            self._holds -= 1
        if self._holds == 0 and self._pending_unload:
            self._pending_unload = False
            logger.info("Residency closed; releasing local LLM")
            self._inner.unload()

    @contextmanager
    def residency(self) -> Iterator["ResidentTranslator"]:
        """Keep the model loaded for the duration of the ``with`` block."""
        self.hold_residency()
        try:
            yield self
        finally:
            self.release_residency()

    def unload(self) -> None:
        """Deferred inside ``residency()``; immediate otherwise."""
        if self._holds > 0:
            self._pending_unload = True
            return
        self._inner.unload()

    def force_unload(self) -> None:
        """Escape hatch: real unload regardless of open windows (error paths)."""
        self._pending_unload = False
        self._inner.unload()

    def translate(self, text, **kw):
        return self._inner.translate(text, **kw)

    def translate_line(self, text, **kw):
        return self._inner.translate_line(text, **kw)

    def translate_batch(self, items, **kw):
        return self._inner.translate_batch(items, **kw)

    def rewrite_concise(self, source_text, current_translation, **kw):
        return self._inner.rewrite_concise(source_text, current_translation, **kw)

    def rewrite_fuller(self, source_text, current_translation, **kw):
        return self._inner.rewrite_fuller(source_text, current_translation, **kw)

    def repair_translation(self, source_text, current_translation, **kw):
        return self._inner.repair_translation(source_text, current_translation, **kw)


def vram_ok_for_residency(model_vram_gib: float) -> tuple[bool, str]:
    """Room to keep ``model_vram_gib`` resident through the next phase?

    Uses the host's real free-VRAM probe. Residency is allowed only when the
    card can keep the model and still satisfy ``can_run_local_llm`` afterwards.
    A CPU host abstains to ``False``.
    """
    from autodub.device import resolve_device
    from autodub.gpu import can_run_local_llm, gpu_vram_pair, probe_gpus

    device = resolve_device("auto")
    if device != "cuda":
        return False, "no cuda device — residency meaningless on CPU"
    total, free = gpu_vram_pair(probe_gpus())
    after = free - float(model_vram_gib or 0.0)
    if after <= 0:
        return False, f"model footprint {model_vram_gib:.1f}GiB exceeds free VRAM {free:.1f}GiB"
    if not can_run_local_llm(total, after):
        return False, (
            f"keeping {model_vram_gib:.1f}GiB resident leaves {after:.1f}GiB "
            f"of {total:.1f}GiB — below the local-LLM floor for the next phase"
        )
    return True, ""
