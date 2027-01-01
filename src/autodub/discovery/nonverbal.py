"""Non-verbal vocalization classification -- interface only, pending ISSUES.md item 56.

the deleted ``layer_pipeline`` tree had TWO independently-maintained implementations of exactly this
question ("is this line real dialogue or a zero-word burst like a sigh/scream/laugh that should
keep its original audio instead of being translated and re-synthesized"):

- ``v3.x/v3.5.3/nonverbal_gate.py`` (the "M" line, wired into the still-used ``phases/`` pipeline
  via ``phase6_scene_emotion_voice_lock.py``'s ``it["nonverbal_gate"] = _nv_gate``).
- ``v3.x/v3.5.3-dev/code/nonverbal_gate.py`` (the "D" line, wired into the separate
  ``v3.5.3-dev/code/layer_dub_pipeline.py`` monolith).

``ISSUES.md`` item 56 (M1) investigated this directly (PR #75) and *deliberately* left it open:
"genuine behavioral-risk ambiguity (different input shapes, existing regression tests depend on
each classifier's current behavior)". That investigation is not re-litigated here. See
``ISSUES/ISSUE-56/README.md`` (this repo) for the side-by-side comparison of both copies, ported
verbatim for reference, plus the reasoning for why neither was picked as the port target.

Per ``docs/UNIFICATION_PLAN.md`` section 1.1's own risk note: "Porting either one into src/autodub
risks silently picking a winner layer_pipeline's own team declined to pick -- flag for human
review, don't resolve it silently during the port." This module is that flag: a stable interface
other code (``discovery/background_speech.py``, ``stages/translate.py``) can already call, but
whose real decision logic is a TODO. It always returns a safe, inert "not nonverbal, unchecked"
answer, so wiring this interface in now changes no behavior -- flipping ``checked`` to carry real
signal is exactly the follow-up ISSUE-56 should resolve before classify() does real work.

**Do not implement the real classifier here without first resolving ISSUE-56.** A human reviewer
needs to pick (or explicitly merge) M's or D's copy; this module's docstring and the ISSUE-56
write-up are the two inputs that decision needs.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["NonverbalDecision", "classify"]


@dataclass
class NonverbalDecision:
    """Result of a (currently inert) non-verbal-vocalization check.

    ``checked`` is False until ISSUE-56 is resolved and a real classifier is wired in here --
    callers must treat ``nonverbal=False`` as "unknown", not as a confirmed negative, and must
    not use this module alone to drop a line's dialogue.
    """

    nonverbal: bool
    reason: str = "unresolved_pending_ISSUE-56"
    checked: bool = False


def classify(text: str, *, acoustic_hint: bool | None = None) -> NonverbalDecision:
    """TODO(ISSUE-56): wire in a real classifier once M's vs D's ``nonverbal_gate.py`` (or an
    explicit, reviewed merge of both) is chosen. Always a safe pass-through today: never claims a
    line is non-verbal, so callers that gate on this function's answer are unaffected until this
    is resolved.
    """
    del text, acoustic_hint  # unused until ISSUE-56 lands a real classifier
    return NonverbalDecision(nonverbal=False, reason="unresolved_pending_ISSUE-56", checked=False)
