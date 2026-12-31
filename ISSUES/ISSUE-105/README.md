# ISSUE-105 — Feature-parity rebuilds: mechanisms lost with the layer_pipeline tree

**Status:** open — coverage mapped; four items built in-folder (decision ledger, drop_bg_same_character, name respell, scorecard) + subtitle-only mode designed/skeletoned; model-driven rows deferred to the ISSUE-104/ISSUE-45 passes.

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
| Full-column scorecard + UTMOS gate | Judge quality without listening (per-line MEANING/BACK_ASR/GENDER/TIMING/EMOTION columns) | `ISSUES/ISSUE-105/scorecard.py` — view over `qa_report`/`sync_report`/`fitted`/`speaker_evidence`; all 13 old columns + red UNFILLED mark; honest `n/a` where unmeasured (UTMOS/AGE/INTERNAL_SILENCE → recorded gaps) | **built — self-test green** |
| `drop_bg_same_character` | One character's bg chatter clobbered own fg line | `ISSUES/ISSUE-105/drop_bg_same_character.py` — pure filter (speaker match + window overlap), port point = `filter_bg_candidates` | **built — self-test green** |
| Segment nonverbal gate (laughs/screams→words; keep-original) | Wordless vocalizations got dubbed into words | SenseVoice audio-event detection + `line_lang_router` non-lexical flag → keep-original policy; unblocks ISSUE-56's parked inert path | covered by design — validate at GPU |
| Voice-order 3-branch (fingerprint → wordless keep-original → clone own) | Synthetic voices broke identity; wordless lines need no clone | same nonverbal gate + existing voice registry match | covered — depends on nonverbal gate |
| **Subtitle-only / no-audio mode** (new gap, owner-flagged) | Video has subtitles but no usable audio track — cues bind to vocal windows only, so nothing is produced | `subtitle_only_mode.md` (design + port points) + `subtitle_only_plan.py` (per-cue fixed-window synth plan, self-test green); kill point identified: `classify_vocal_layers` SNR floor demotes cue-pinned segments to ambient on silence | **designed — skeleton built; needs GPU/real-media validation before porting** |

## What stays intentionally removed

The old *implementations*: keyword death lists, regex fact patterns, hardcoded name maps,
phrase lists. Those were the language-locked approximations the cleanup removed on purpose.
Only the features return — via models.

## Validation

- `drop_bg_same_character`, fact-preservation check, name respell: unit-testable now.
- Decision ledger: unit-testable now (pure Python).
- Scorecard: unit-testable now (pure report parsing); needs a real finished run's
  `qa_report`/`sync_report` to confirm the column coverage holds on live data —
  UTMOS, AGE, and INTERNAL_SILENCE stay `n/a` until something measures them.
- Subtitle-only mode: skeleton unit-testable now; needs a muted-video + fan-sub
  GPU/real-media run before porting (see `subtitle_only_mode.md` §Validation).
- Death-override, nonverbal gate, voice-order: join the batched GPU run (AGENTS.md
  RunPod rules — one session, video artifact required).
