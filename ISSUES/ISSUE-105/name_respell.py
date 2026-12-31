"""LLM name/pronunciation respell — ISSUE-105 replacement for the deleted
name-map machinery (Um/Ume Hye-rin class of fixes, item 30).

The problem (unchanged): TTS slurs foreign proper nouns, then the back-ASR
check fails a perfectly fine take. Old fix was a hardcoded respell map; the
feature returns as an LLM TTS-prep pass: for each proper noun in the target
line, produce a *pronunciation respelling* in the target script — the display
text stays untouched; only the TTS input is rewritten.

Contract::

    respell_for_tts(text, target_lang, adapter)
        -> {"tts_text": str, "respelled": {name: respelling, ...}}

- ``adapter=None`` or any failure → ``tts_text == text`` (never corrupts input).
- **No glossary, no name map — everything from the model** (owner directive):
  the LLM reads the name and produces the respelling; there is no hand-set
  pronunciation table to defer to.
- Names with no respelling needed are omitted from ``respelled``.

Self-test: ``python ISSUES/ISSUE-105/name_respell.py``
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You prepare dub lines for text-to-speech. Foreign proper nouns often get "
    "mispronounced; rewrite ONLY the problematic proper nouns as a phonetic "
    "respelling in the target language's own script (e.g. 'Ume Hye-rin' might "
    "become 'Oom Hay-rin' for English TTS). Keep every other word unchanged. "
    "Answer strict JSON only."
)


def respell_for_tts(text: str, target_lang: str, adapter) -> dict:
    result = {"tts_text": text or "", "respelled": {}}
    stripped = (text or "").strip()
    if not stripped or adapter is None:
        return result
    prompt = (
        f"Target language: {target_lang or 'the target language'}.\n"
        "Respell only proper nouns the TTS would likely mispronounce.\n"
        f'Line: "{stripped}"\n'
        'Return strict JSON only: {"tts_text": "<line with respelled names>", '
        '"respelled": {"<original name>": "<respelling>", ...}}'
    )
    try:
        payload = adapter.complete_json(prompt, system=_SYSTEM_PROMPT, temperature=0.0)
    except Exception as exc:  # noqa: BLE001 — TTS prep must never break synthesis
        logger.info("name respell unavailable (%s)", exc)
        return result
    if not isinstance(payload, dict):
        return result
    tts_text = str(payload.get("tts_text") or stripped).strip()
    respelled = payload.get("respelled")
    # Safety floors: the model may only return the same-or-respelled line; an
    # empty string or a rewrite that dropped content is rejected wholesale.
    if not tts_text or len(tts_text) < len(stripped) * 0.5:
        return result
    result["tts_text"] = tts_text
    if isinstance(respelled, dict):
        result["respelled"] = {str(k): str(v) for k, v in respelled.items()}
    return result


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ISSUE-104"))
    from tests_104 import _StubAdapter  # noqa: E402

    adapter = _StubAdapter(
        [("respell", {"tts_text": "Oom Hay-rin left.", "respelled": {"Ume Hye-rin": "Oom Hay-rin"}})]
    )
    out = respell_for_tts("Ume Hye-rin left.", "en", adapter)
    assert out["tts_text"] == "Oom Hay-rin left."
    assert out["respelled"] == {"Ume Hye-rin": "Oom Hay-rin"}

    passthrough = respell_for_tts("Ume Hye-rin left.", "en", None)
    assert passthrough["tts_text"] == "Ume Hye-rin left." and passthrough["respelled"] == {}

    broken = _StubAdapter([("x", {"tts_text": "", "respelled": {}})])
    assert respell_for_tts("Ume Hye-rin left.", "en", broken)["tts_text"] == "Ume Hye-rin left."
    print("name_respell self-test OK")
