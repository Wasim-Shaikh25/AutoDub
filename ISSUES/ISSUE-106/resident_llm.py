"""Deferred-unload wrapper keeping an LLM resident across a batch — ISSUE-106 draft.

Session-1 finding: ``stages/translate.py`` and ``stages/synthesize.py`` call
``translator.unload()`` and ``translator = None`` around every GPU phase
boundary (e.g. ``synthesize.py``'s rewrite loop drops the translator before
each TTS burst, then ``build_translator`` builds a fresh
``LocalLLMTranslator`` → new ``LocalLLMAdapter`` → full HF weight load). On the
A4000 pod that produced ~228 ``Loading local`` cycles in one 175-line job —
each load paying remote cache-check + quantize time.

``ResidentTranslator`` wraps any ``Translator`` and turns ``unload()`` into a
no-op while a ``residency()`` window is open; the first exit unloads once.
Call-site changes needed on port: open one residency window around each
LLM-heavy phase (translate loop, verify loop, rewrite-attempt rounds) instead
of unload-then-rebuild between them::

    translator = ResidentTranslator(build_translator(settings))
    with translator.residency():
        ... all LLM calls for the phase ...
    # exactly one real unload here

Safety: ``residency()`` only suppresses the unload — the model still lazily
loads on first use. ``vram_ok_for_residency`` is the gate a port should check
before opening a window: residency is only safe when the card can hold the
resident model alongside whatever runs next (the 3B-on-16GB session profile
proved ~7GB headroom; a 7B on the same card does not have it).

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-106/resident_llm.py``

**Ported**: canonical implementation now lives at
``src/autodub/translate/resident.py`` (this file is the development record;
``hold_residency``/``release_residency`` were added for the
``stages/synthesize.py`` rewrite-loop port).
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autodub.translate.base import Translator  # noqa: E402

logger = logging.getLogger(__name__)


class ResidentTranslator(Translator):
    """``Translator`` whose ``unload()`` is deferred inside a residency window.

    Delegates every real method to the wrapped translator; only ``unload()``
    changes behavior. Nested residency windows are counted — the real unload
    fires exactly once, when the outermost window closes and a deferred unload
    is pending.
    """

    name = "resident-llm"

    def __init__(self, inner: Translator) -> None:
        self._inner = inner
        self._holds = 0
        self._pending_unload = False

    # -- delegation ----------------------------------------------------------
    # __getattr__ covers every Translator method we do not explicitly override,
    # so rewrite/repair/translate_batch signatures stay identical to `inner`.
    def __getattr__(self, name: str):
        if name == "_inner":  # attribute probed before __init__ completes
            raise AttributeError(name)
        return getattr(self._inner, name)

    # -- residency -----------------------------------------------------------
    @contextmanager
    def residency(self) -> Iterator["ResidentTranslator"]:
        """Keep the model loaded for the duration of the ``with`` block."""
        self._holds += 1
        try:
            yield self
        finally:
            self._holds -= 1
            if self._holds == 0 and self._pending_unload:
                self._pending_unload = False
                logger.info("Residency closed; releasing local LLM")
                self._inner.unload()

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

    # -- explicit Translator surface (so abstract methods resolve) ------------
    def translate(self, text, **kw):  # noqa: D401 - thin delegate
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
    """Is there room to keep ``model_vram_gib`` resident through the next phase?

    Uses the pod's real free-VRAM probe — no fixed thresholds. Residency is
    only allowed when the card can keep the model *and* still satisfy
    ``can_run_local_llm`` afterwards (i.e. another LLM-sized job could still
    fit). Returns ``(allowed, reason)``; a CPU host abstains to ``False``.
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


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tests_106_speed import _StubTranslator  # noqa: E402

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    with res.residency():
        res.translate_line("x")
        res.unload()  # deferred
        res.translate_line("y")
        with res.residency():  # nested — still held
            res.unload()
        res.unload()
    assert stub.unloads == 1 and stub.loads == 1
    res.unload()
    assert stub.unloads == 2
    res.force_unload()
    assert stub.unloads == 3
    print("resident_llm self-test OK")
