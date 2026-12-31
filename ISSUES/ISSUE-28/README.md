# ISSUE-28 — Gender/pitch decided from each character's own track

**Status**: blocked
**Source**: `ISSUES.md` item 28 (Grok Bot's original handoff, section 6)

## What this is

Gender and pitch decisions should be made from each character's own isolated audio
track, not a shared/mixed track, for better accuracy when multiple characters talk at
similar times.

## Why it's blocked

Depends on item 24 (per-character source stems), which is now **done on `main`'s M
line** (`pipeline/layer_pipeline/v3.x/v3.5.3/` on `feature/clean-versioning`,
`experiments/layer_pipeline/.../v3.5.3/` on `main`) but has not been ported to the D
line (`v3.5.3-dev/code/`). This item needs that port, plus its own
re-verification against the now-reordered char-stems step (char-stems now runs after
voice-lock, not before — see `ISSUES.md` item 24's notes), before it can be picked up.

## Status history

- Opened by Grok Bot's original handoff.
- Still blocked as of this registry's creation (2026-12-31) — no work done yet beyond
  the item-24 dependency landing on the M line.

## Next step

Port item 24 to the D line (tracked as part of `ISSUES.md` item 98's remaining gap),
then re-derive the gender/pitch-from-own-track decision against D's per-character
stems.
