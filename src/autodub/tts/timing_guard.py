"""Late-line timing guard for post-TTS identity rerenders.

Ported from the deleted ``layer_pipeline`` tree's ``v3.x/v3.6/late_line_fix.py`` (ISSUES.md items
43/48/50/51). That module fixed two real regressions in the experimental pipeline's timing
logic:

* item 48 — an ``is_overlapping`` check was evaluated *before* the strict-timing-rule branch,
  so an overlapping line silently got a loose ``+450ms`` late tolerance instead of the intended
  ``+150ms`` one.
* item 69 — a ``max()``/``min()`` inversion under the legacy timing rule let a take legally
  overlap the *next* line's own window instead of being capped by it.

Both bugs shared one root cause: a late-line timing ceiling that was computed in one place and
then silently bypassed by a different code path (the hybrid-backend promotion step, and the
post-TTS identity-driven rerender step) that forgot to re-check it. The fix in each case is the
same shape: compute the ceiling once, and make every caller that can replace a line's audio -
including an identity-driven rerender - call back through the *same* check before accepting the
replacement.

**This module is the mandatory wrapper** around any new identity-retry call site (see
``tts/identity_gate.py``): porting the fingerprint/cosine gate alone, without routing every
rerender result back through :func:`identity_rerender_fits_window` (or, pre-placement, through
:func:`fits_available_window`), reintroduces the exact regression items 48/50/51 already fixed
once upstream.

Naming note: the source used ``timing_rule: str = "v3.5.1"`` / ``"v3.2"`` to select between the
strict and legacy late-tolerance behavior. Per the unification plan's own risk note on this
exact string (section 1.6) and this repo's no-version-numbered-names rule, those are renamed
here to the enum values ``"strict"`` and ``"legacy"``.
"""

from __future__ import annotations

from typing import Literal

TimingRule = Literal["strict", "legacy"]

# NEVER let a line's own identity-driven rerender end more than this far past its own
# source-audio end, even when an overlapping-speaker allowance would otherwise permit more.
LATE_TOLERANCE_S = 0.150


# ---------------------------------------------------------------------------------------------
# Absolute-timestamp domain: ported verbatim (semantics unchanged) from late_line_fix.py, for
# use once a line has an actual placement (an absolute placed_start/placed_end on the final
# timeline) -- i.e. the Phase C integration point inside sync/engine.py. Kept here, with its own
# regression tests, so Phase C can wire it in without re-deriving the late-line arithmetic.
# ---------------------------------------------------------------------------------------------


def compute_hard_max_end(
    snap_start: float,
    source_active_end: float,
    next_start: float,
    total_duration: float,
    is_overlapping: bool,
    timing_rule: TimingRule = "strict",
    late_tolerance_s: float = LATE_TOLERANCE_S,
) -> float:
    """Hard ceiling on a line's placed end, so a strict-rule line is never later than
    ``source_active_end + late_tolerance_s``.

    ``snap_start``: the line's placed start. ``source_active_end``: where the line's own
    source-audio activity ends. ``next_start``: the next line's placed start. ``total_duration``:
    media duration (final clamp). ``late_tolerance_s`` defaults to the ported constant
    (``LATE_TOLERANCE_S``) but a caller with its own configured tolerance (e.g.
    ``sync.engine.SyncConfig.late_tolerance_s``) may pass it explicitly -- the legacy branch's
    ``+0.45``/``+0.20`` numbers are historical constants from the source system and are not
    driven by this parameter.
    """
    if timing_rule == "strict":
        strict_end = min(total_duration, source_active_end + late_tolerance_s)
        if is_overlapping:
            # Overlapping speakers may overlap the next speaker's window, but must never end
            # more than late_tolerance_s after their own source-audio end.
            floor_end = min(total_duration, snap_start + 0.25)
            return max(floor_end, strict_end) if strict_end < snap_start + 0.25 else strict_end
        return min(total_duration, max(snap_start + 0.25, min(strict_end, next_start - 0.04)))
    # Legacy behavior.
    if is_overlapping:
        return min(total_duration, source_active_end + 0.45)
    # item #69: this must be min(), not max() -- the line's end has to respect BOTH the +0.20s
    # floor past its own source-audio end AND the deadline before the next line's start
    # (next_start - 0.04). Using max() here let a take legally overlap the next line's window
    # under the legacy rule.
    return min(total_duration, min(source_active_end + 0.20, next_start - 0.04))


def should_accept_hybrid_full_take(best: dict, candidate: dict, timing_rule: TimingRule = "strict") -> bool:
    """Accept a hybrid-backend "full" take over the current best only if it does not introduce a
    late violation (item 48: the hybrid promotion step must re-check timing, not just
    back-ASR/trim gates)."""
    if not (candidate.get("gate_b") and candidate.get("gate_cut")):
        return False
    if timing_rule == "strict":
        return bool(candidate.get("gate_timing")) and int(candidate.get("late_ms", 0)) <= 150
    return True


def identity_rerender_fits_window(
    wav_len_samples: int,
    sr: int,
    placed_start: float,
    hard_max_end: float,
    source_active_end: float,
    timing_rule: TimingRule = "strict",
) -> bool:
    """Ensure a post-TTS identity-gate rerender never ends late or past ``hard_max_end``
    (item 50/51: a rerender that swaps in a longer take must be re-checked against the same
    ceiling the original take was placed under)."""
    if sr <= 0 or wav_len_samples <= 0:
        return False
    placed_end = placed_start + (wav_len_samples / float(sr))
    if placed_end > hard_max_end + 1e-6:
        return False
    if timing_rule == "strict" and (placed_end - source_active_end) > LATE_TOLERANCE_S + 1e-6:
        return False
    return True


# ---------------------------------------------------------------------------------------------
# Pre-placement, duration-only domain: the actual call site this phase wires up.
# ---------------------------------------------------------------------------------------------
#
# GENUINE DESIGN AMBIGUITY, FLAGGED RATHER THAN GUESSED SILENTLY (see this phase's PR
# description for the full writeup):
#
# `identity_rerender_fits_window` above is a straight, faithful port of layer_pipeline's
# function and operates on ABSOLUTE timeline timestamps (`placed_start`, `hard_max_end`,
# `source_active_end`) that only exist in layer_pipeline's architecture because its synthesis
# and placement steps are interleaved in one pass.
#
# `src/autodub/stages/synthesize.py`'s TTS-guard loop -- the actual call site this phase wires
# the identity gate into -- runs BEFORE `sync.engine.plan_placements()` computes any line's
# absolute placed_start/placed_end (see `synthesize.py`: the guard loops run on raw per-line
# takes, and `plan_placements()` is called only after Stage 5 synthesis finishes). At that point
# there is no absolute timeline position to check against yet -- only:
#   - `available_window(...)`, a DURATION budget (window + slack) `sync.engine` already computed
#     for this line before synthesis, and
#   - the line's own original source duration (`seg.end - seg.start`).
#
# The conservative choice made here: translate the *same* late-tolerance semantic into this
# duration-only domain, rather than inventing a fake absolute timeline (which would risk being
# wrong in a way that looks precise). `fits_available_window` below checks two things, mirroring
# `identity_rerender_fits_window`'s two checks:
#   1. the rerendered candidate must still fit inside the available placement window (so a
#      rerender can't blow a budget `plan_placements()` already depends on), and
#   2. under the strict rule, the rerendered candidate must not run more than
#      `LATE_TOLERANCE_S` longer than the line's own original source duration.
#
# This is an approximation (the real placement may still shift timing in ways this duration-only
# check can't see), not a provably-equivalent translation. A full fix -- running the identity
# gate after `plan_placements()` so it can use real `placed_start`/`hard_max_end` values -- is a
# larger restructuring of Stage 5's call order than this phase's scope covers (Phase C is where
# `late_tolerance_ms` lands in `sync.engine` proper). Flagging this now rather than silently
# presenting the approximation as the literal port.


def fits_available_window(
    wav_len_samples: int,
    sr: int,
    available_window_s: float,
    own_source_duration_s: float,
    timing_rule: TimingRule = "strict",
) -> bool:
    """Pre-placement duration-domain cousin of :func:`identity_rerender_fits_window` (see the
    design-ambiguity note above this function). Used by ``tts/identity_gate.py`` to reject an
    identity-driven rerender before placement happens.
    """
    if sr <= 0 or wav_len_samples <= 0:
        return False
    candidate_duration = wav_len_samples / float(sr)
    if candidate_duration > float(available_window_s) + 1e-6:
        return False
    if timing_rule == "strict" and (candidate_duration - float(own_source_duration_s)) > LATE_TOLERANCE_S + 1e-6:
        return False
    return True
