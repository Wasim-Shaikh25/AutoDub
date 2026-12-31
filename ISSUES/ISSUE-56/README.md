# ISSUE-56 — two independent, non-unified non-verbal classifiers

Status: **open, deliberately parked** (same status ISSUES.md item 56 / "M1" gave it). This
folder exists so Phase D of the unification plan (`pipeline/layer_pipeline/UNIFICATION_PLAN.md`,
section 1.1) has somewhere concrete to point at, instead of silently picking a winner.
`src/autodub/discovery/nonverbal.py` is the thin, inert interface in the real tree; this folder
is reference material for the human reviewer who eventually resolves this, not live code.

## What the two files are

Both are `pipeline/layer_pipeline`'s `nonverbal_gate.py` — one function module with `classify()`
and `split_mixed()` — but maintained independently in two different pipeline lines:

- `nonverbal_gate_M.py` — copied from `pipeline/layer_pipeline/v3.x/v3.5.3/nonverbal_gate.py`.
  This is the line actually wired into the still-current `phases/` split pipeline
  (`phase6_scene_emotion_voice_lock.py`), called once per line after scene/voice-lock resolves
  each character's fingerprint.
- `nonverbal_gate_D.py` — copied from `pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/nonverbal_gate.py`.
  This is the line wired into the separate, monolithic `v3.5.3-dev/code/layer_dub_pipeline.py`
  pipeline (not phase-split), called from several points across that single large function.

## What is actually different between them (verified by diff, not assumed)

Both files carry their own, mutually-referencing divergence comments (added when this was
investigated for ISSUES.md item 56 / PR #75) stating plainly which fixes are missing from which
copy:

1. **Issue #53** (ISSUES.md: "nonverbal gate can drop real dialogue on ASR failure"). M's copy
   requires `info["strong"]` — the source-text "strong" non-verbal signal — *in addition to* a
   co-occurring SenseVoice non-verbal event and a failed source ASR, before it will drop a line
   that still has real subtitle words as non-verbal:

   ```python
   # M (nonverbal_gate_M.py)
   elif sub_words and ev_nv and lex == 0 and not src and info["strong"]:
   ```

   D's copy drops the line on the event + failed-ASR combination alone, with no `info["strong"]`
   check — the exact shape of the bug #53 was filed against:

   ```python
   # D (nonverbal_gate_D.py)
   elif sub_words and ev_nv and lex == 0 and not src:
   ```

2. **Issue #64** (hardcoded single-episode override, `RECHECK_OVERRIDES['bg_0004']`). M's copy
   fingerprints the override against the actual re-ASR source text (`src_contains`) before
   applying it, so a different show/episode that happens to reuse the `bg_0004` dialogue-id
   numbering cannot silently inherit someone else's override:

   ```python
   # M (nonverbal_gate_M.py)
   fingerprints = ov.get("src_contains")
   if fingerprints:
       src = (decision.get("source_asr") or "").strip()
       if not any(fp in src for fp in fingerprints):
           return decision
   ```

   D's copy applies the override on the bare dialogue-id match, with no content check at all.

On these two specific, documented points, M's copy is **strictly more correct** than D's — it is
not a case of each copy being right for a different situation.

## Why this is still not simply "port M" (why ISSUES.md left it open)

ISSUES.md's own investigation (PR #75) found more than just the #53/#64 gap: it is a genuine
**behavioral-risk ambiguity from different call-site input shapes**, not only a staleness gap:

- M's call site (`phase6_scene_emotion_voice_lock.py`) calls `classify()` *after* per-character
  scene/voice-lock has resolved a fingerprint, passing `sv_events`, `prior_nonverbal` /
  `prior_reason` already seeded from a *separate* classifier
  (`multi_character_fixes.classify_nonverbal_v353`) run earlier in the same phase, plus a
  `policy` argument read from `args.nonverbal_policy`.
- D's call site (`layer_dub_pipeline.py`, three separate call sites across one monolithic
  function) seeds `prior_nonverbal`/`prior_reason` from a *different* prior stage's dict shape
  (`_prior` keyed off `filter_nonverbal_lines_v353`'s decisions at one call site,
  `v353_bg_decisions`' `nonverbal_burst`/`reason` keys at another), and both classifiers'
  regression tests (`test_nonverbal_classifier.py`, `test_nonverbal_gate_wiring_v36.py`, present
  in *both* the `v3.5.3/` and `v3.5.3-dev/code/` directories, each asserting against its own
  copy's current behavior) would need reconciling, not just one file's logic.

In short: it is not only "D is behind M by two fixes" (that part is unambiguous and shown above)
— it is also "M and D are fed by two different upstream pipelines whose own prior-decision shapes
differ," and nobody has verified that forcing D's call sites onto M's logic (or vice versa) is
safe for D's monolithic pipeline without a real run. That second part is the genuine, still-open
question; porting M's two fixes into D's copy would not by itself resolve it.

## What Phase D did instead

Per `UNIFICATION_PLAN.md` section 1.1's explicit risk note ("flag for human review, don't resolve
it silently during the port"): neither copy was ported as the live classifier.
`src/autodub/discovery/nonverbal.py` is a stable interface (`classify(text) -> NonverbalDecision`)
that `discovery/background_speech.py` and `stages/translate.py` already call, but it always
returns `checked=False` — a safe, inert pass-through. When a human reviewer resolves this issue
(either "port M's copy, D's call-site-shape concern doesn't apply to src/autodub" or "merge both
behaviors with explicit tests for both input shapes"), that decision slots into
`discovery/nonverbal.py::classify()` without needing to change either of this module's two real
callers.
