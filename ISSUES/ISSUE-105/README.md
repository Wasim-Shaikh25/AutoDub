# ISSUE-105 — Feature-parity rebuilds: mechanisms lost with the layer_pipeline tree

**Status:** open — coverage mapped, implementation deferred to the model-driven passes (ISSUE-104/ISSUE-45) + one new small feature (decision ledger).

## Why this issue exists

`FEATURES.md` (built 2026-12-31) confirmed that deleting `pipeline/layer_pipeline/` removed
not just heuristic code — which was intentional — but several *capabilities* whose problems
remain real today. Owner directive: **we want the features, not the old code** — every item
below gets a new-architecture replacement (LLM/model-driven), never a port of the old module.

**Binding rule:** no hardcode, no glossary, no fixed lists — everything comes from the AI
model. Where a normal tool can't determine something, record the gap, don't hand-wire it.

## Coverage map

| Lost feature (old mechanism) | Problem it solved | New-architecture home | Status |
|---|---|---|---|
| Death/violence-topic → never-happy override (item 43; the only real-GPU-A/B-verified fix) | Somber/death lines rendered `happy` | `ISSUE-104/emotion_tagger.py` (LLM reads context — semantic, not keyword) + ISSUE-45 affect curve (copies source's actual somber prosody) | covered by design — validate at GPU |
| Fact gate (death→relationship fact swaps) | "Cause of death" translated as "relationship" passed meaning checks | `check_fact_preservation` in `ISSUE-104/llm_verify_checks.py` (entity/number/fact diff source↔target, semantic — no fact-groups list) | **built — stub-tested** |
| Name pronunciation respell (Um/Ume Hye-rin) | Foreign names slurred by TTS, failed back-ASR | `ISSUES/ISSUE-105/name_respell.py` — pure-LLM TTS-prep respell; display text untouched, **no glossary, no name map** | **built — stub-tested** |
| **Frozen per-line decision ledger** | Later stages silently overwrote earlier decisions ("changes always override existing" — owner's own complaint) | `ISSUES/ISSUE-105/decision_ledger.py` — per-line frozen decisions + conflict register, JSON-serializable | **built — self-test green** |
| Full-column scorecard + UTMOS gate | Judge quality without listening (per-line MEANING/BACK_ASR/GENDER/TIMING/EMOTION columns) | extend `qa_report`/`sync_report` to a scorecard view over existing metrics; UTMOS optional model gate | medium — reporting feature |
| `drop_bg_same_character` | One character's bg chatter clobbered own fg line | `ISSUES/ISSUE-105/drop_bg_same_character.py` — pure filter (speaker match + window overlap), port point = `filter_bg_candidates` | **built — self-test green** |
| Segment nonverbal gate (laughs/screams→words; keep-original) | Wordless vocalizations got dubbed into words | SenseVoice audio-event detection + `line_lang_router` non-lexical flag → keep-original policy; unblocks ISSUE-56's parked inert path | covered by design — validate at GPU |
| Voice-order 3-branch (fingerprint → wordless keep-original → clone own) | Synthetic voices broke identity; wordless lines need no clone | same nonverbal gate + existing voice registry match | covered — depends on nonverbal gate |
| **Subtitle-only / no-audio mode** (new gap, owner-flagged) | Video has subtitles but no usable audio track — cues bind to vocal windows only, so nothing is produced | dedicated mode: cues drive timing directly (no vocal snapping), TTS fills windows, no source-performance transfer | **real gap — new feature, design needed** |

## What stays intentionally removed

The old *implementations*: keyword death lists, regex fact patterns, hardcoded name maps,
phrase lists. Those were the language-locked approximations the cleanup removed on purpose.
Only the features return — via models.

## Validation

- `drop_bg_same_character`, fact-preservation check, name respell: unit-testable now.
- Decision ledger: unit-testable now (pure Python).
- Death-override, nonverbal gate, voice-order: join the batched GPU run (AGENTS.md
  RunPod rules — one session, video artifact required).
