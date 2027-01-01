"""Post-TTS voice-identity retry loop.

Ported from the deleted ``layer_pipeline`` tree's ``v3.x/_shared/voice_fingerprint_gate.py``
(``tts_identity_gate``, ISSUES.md items 5/41/42): the missing piece Phase A's
``audio/voice_identity.py`` deliberately left out -- re-embed a rendered TTS clip, cosine-compare
it against its own character's fingerprint and every other registered character's fingerprint,
and rerender (bounded retries) if the clip is closer to someone else's voice than its own.

This is built on Phase A's ``audio.voice_identity`` module (``line_identity_check``, the
WavLM-SV embedding space, ``MATCH_COS_THRESHOLD``) -- NOT on layer_pipeline's own fingerprint
representation, since Phase A already did that migration.

Every rerender this loop accepts is routed through ``tts.timing_guard.fits_available_window``
before being accepted (the mandatory wrapper described in that module's docstring): a naive
port of the fingerprint gate alone, without this check, reintroduces the exact late-line
regression layer_pipeline items 48/50/51 already fixed once upstream.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from autodub.audio.voice_identity import MATCH_COS_THRESHOLD, line_identity_check
from autodub.tts.timing_guard import TimingRule, fits_available_window

logger = logging.getLogger(__name__)

# Shares guard.py's MAX_GUARD_RETRIES budget by convention (both are "how many extra TTS calls
# may this one line cost"); kept as a separate constant so the identity gate's retry budget can
# be tuned independently if the two guards are ever found to need different limits.
MAX_IDENTITY_RETRIES = 2


@dataclass
class IdentityGateResult:
    wav: np.ndarray
    status: str  # "PASS" | "not_measured" | "FLAG"
    attempts: list[dict] = field(default_factory=list)
    replaced: bool = False
    ledger: dict = field(default_factory=dict)


def tts_identity_gate(
    embed_fn: Callable[[np.ndarray, int], np.ndarray],
    dub_wav: np.ndarray,
    sr: int,
    own_fp: Optional[np.ndarray],
    other_fps: dict[str, np.ndarray],
    *,
    available_window_s: float,
    own_source_duration_s: float,
    rerender: Optional[Callable[[int], Optional[np.ndarray]]] = None,
    max_retries: int = MAX_IDENTITY_RETRIES,
    threshold: float = MATCH_COS_THRESHOLD,
    timing_rule: TimingRule = "strict",
) -> IdentityGateResult:
    """GPU-time gate, run after TTS synthesis and before a line's take is finalized.

    ``rerender(attempt)`` is called with the 1-based attempt number and must return a new mono
    waveform (or ``None``/empty on failure); it is the caller's job to actually re-synthesize the
    line (e.g. with tighter TTS params), this function only decides whether to ask for one and
    whether to accept what comes back.

    A rerender is accepted only if BOTH:
      1. its re-embedded voice still passes the identity check (not a mismatch), AND
      2. it fits within ``available_window_s`` / the late-tolerance rule (see timing_guard.py) --
         a rerender that fixes identity but blows the line's timing is rejected and the loop
         keeps the previous (identity-mismatched) take rather than accepting a late one.
    """
    attempts: list[dict] = []
    wav = np.asarray(dub_wav, dtype=np.float32).reshape(-1)
    replaced = False
    for k in range(max_retries + 1):
        chk = line_identity_check(embed_fn(wav, sr), own_fp, other_fps, threshold)
        attempts.append({"attempt": k, "source": "original_tts" if k == 0 else f"rerender_{k}", **chk})
        if chk["verdict"] != "MISMATCH":
            status = "PASS" if chk["verdict"] == "PASS" else "not_measured"
            return IdentityGateResult(
                wav=wav,
                status=status,
                attempts=attempts,
                replaced=replaced,
                ledger={
                    "voice_identity_gate": status,
                    "attempts": len(attempts),
                    "rerenders": k,
                    "history": attempts,
                    **chk,
                },
            )
        if rerender is None or k == max_retries:
            break
        candidate = rerender(k + 1)
        candidate_arr = np.asarray(candidate, dtype=np.float32).reshape(-1) if candidate is not None else np.zeros(0, dtype=np.float32)
        if candidate_arr.size == 0:
            attempts.append({"attempt": k + 1, "source": f"rerender_{k + 1}", "verdict": "rerender_failed"})
            break
        if not fits_available_window(
            candidate_arr.size,
            sr,
            available_window_s,
            own_source_duration_s,
            timing_rule=timing_rule,
        ):
            logger.warning(
                "Identity rerender %s rejected: fails late-line timing guard (window=%.3fs, own_duration=%.3fs)",
                k + 1,
                available_window_s,
                own_source_duration_s,
            )
            attempts.append({"attempt": k + 1, "source": f"rerender_{k + 1}", "verdict": "rerender_rejected_timing"})
            break
        wav = candidate_arr
        replaced = True
    return IdentityGateResult(
        wav=wav,
        status="FLAG",
        attempts=attempts,
        replaced=replaced,
        ledger={
            "voice_identity_gate": "FLAG",
            "attempts": len(attempts),
            "rerenders": sum(1 for a in attempts if a["attempt"] > 0),
            "history": attempts,
            **{k_: v for k_, v in attempts[-1].items() if k_ not in ("attempt", "source")},
        },
    )
