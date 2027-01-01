# ISSUE-106 — Session-1 dubbed-video defects

**Status:** session-1 mix fixes ported. Session-2 fixes are in `src/` on this branch: finished lines stay on their own timestamps, mux keeps the aligned mix and the full video duration, the in-window bleed floor is lower, gender takes are rerendered, a mistagged subtitle track is translated instead of dropped, repeated short cues are skipped, crushed placements keep their own window, and rewrite/pitch/emotion/LLM env defaults follow the standing rules. GPU listen is still open.

**Status before session 2:** fixes **ported to `src/`** and validated by `tests_106_fixes.py` (10/10):

| Symptom | Port |
|---|---|
| Echo + Korean bleed | `stages/assemble.py` cleans `other.wav` → `other_clean.wav` alongside `bgm_clean.wav`; `mix_timeline(other_path=other_stem)` — the previously-dead `bleed_suppress` now reaches the bed |
| Slapback echo | `cinema_blend` default → `False` in config + both CLI commands + web-API form |
| "gggrgrgrrg" | `audio/roomtone.py` rotates ≤6 quietest grains with equal-power crossfades (periodicity test passes) |
| Korean text leak | `translate/nllb.py` empty decode → `""` (single + batch paths) |
| Pitch lift | `audio/pitch.py` `DEFAULT_DIALOGUE_PITCH_SEMITONES` 0.8 → 0.0 |
| Overlap evidence | `audio/align.py` `_separate_overlaps` returns contested spans → `vad_alignment.json:contested_windows` |
| 228 model loads | `translate/resident.py` `ResidentTranslator` wired into `stages/synthesize.py` rewrite loop (VRAM-gated); `translate/batch_llm.py` wired into `LocalLLMTranslator.translate_batch` |

Earlier audit reports below remain the reference record.

## Owner listen notes (`dense.dubbed.mkv`, 10-min K2 window, 2026-12-31 pod run)

- Echo / dialogue plays twice
- Korean/original audio leaking through
- Timestamp layer-check suspicion (target-vs-original frame matching)
- Gender recognition wrong on some lines
- Grinding background artifact ("gggrgrgrrg")
- Character pitch off
- Emotion test wavs (`kt_*`, IndexTTS-2.5 `emo_text`) — **confirmed good**

## Reports

| File | Scope | Headline |
|---|---|---|
| `audio_defects.md` | echo, Korean leak, grinding noise, timestamp audio side | **`bleed_suppress` is a dead code path** — `bgm_clean.wav` is produced by `stages/assemble.py` then never mixed — `mix.py` builds the bed from raw split stems (`other.wav` carries the htdemucs vocal ghost at full amplitude under every line). Review-verified at `stages/assemble.py` + `audio/mix.py` `mix_timeline`. Explains both echo and Korean leak. `cinema_blend` adds literal slapback. Grinding = tiled 0.35s grain from `splice_repaired_clip`/`_fill_silent_runs` looping Demucs residual. |
| `verify_gender_pitch.md` | layer check, gender, pitch | Placement enforcement is wired but the audit checks *decision timestamps*, not rendered audio; bounds too loose to fire; no onset/internal-silence gates. Gender voters mostly abstain (text votes dead, neural needs weights, InsightFace absent → f0+formant only) and main's per-take dubbed-gender gate is lost. Pitch correction is wired (stronger than main — main never shifted) but the ≤4st PITCH_DISTANCE gate is lost. |
| `speed_plan.md` | <2min-for-2min | **Not reachable on 16GB** — honest floor ~5–8min optimistic / ~10–12min realistic; ~2–3min only on 24GB + vLLM + batched TTS + full residency. `--chunks` is wired but sequential for real backends; ISSUE-36 runner carries the K-instance path. 14 ranked levers listed. |
| `feature_audit_text_timing.md` | FEATURES.md §ASR + Translation + Sync + Subtitles (51 rows) | 38 wired, 2 unfed, 6 abstains+draft, 3 lost, 2 changed-tool. Top: `_separate_overlaps` destroys overlap evidence before `engine.allow_overlap` fires; bg-speech flag unreachable; `detect_text_language`→`""` vacuums leak checks; text-fit no-ops. |
| `feature_audit_voice_emotion.md` | FEATURES.md §Speakers + Emotion + TTS (43 rows) | 21 wired, 5 unfed, 3 changed-tool, 9 lost, 5 abstains. Top: item-43 death-override lost; exag/cfg caps weakened (1.25/0.18 vs 0.75/0.30); voice-order branch-2 dead; no `--char-stems` flag exists at all; half of `voice_reference.py` dead. |
| `feature_audit_mix_ops.md` | FEATURES.md §Mix/QA + Chunking/perf + Deploy/ops + Docs + LOST (~54 rows) | 37 wired, 2 unfed, 3 changed-tool, 7 lost, 5 abstains; LOST section: 6 staged, 7 still-lost. Top: `bleed_suppress` dead path, `cinema_blend` slapback, `AUTODUB_LLM_4BIT` second dead env var, QA-resynth model-rebuild churn, `huggingface-cli` removed binary in install script, 3 FEATURES.md factual errors. |

## Speed-lever draft modules (staged, stub-tested — `tests_106_speed.py`, 12/12 green)

| Module | Lever | Port target |
|---|---|---|
| `resident_llm.py` | `ResidentTranslator` — defers `unload()` inside a `residency()` window so a phase pays **one** model load, not one per rebuild; `vram_ok_for_residency` gates it on the real probe | `stages/translate.py` + `stages/synthesize.py`'s rewrite loop (which currently does `translator=None` → `build_translator` → full reload per attempt round) |
| `batch_llm_translate.py` | N lines per `complete_json` (strict-JSON contract, `None` per line = caller retries single-line) | stage-4 one-shot loop |
| `speed_profile.py` | Composes `gpu.py`'s probes into a concrete flag set — 16GB → `3B + resident + --tts-workers N`, 24GB → `7B`; subtracts the ~7GiB pipeline-resident footprint before deciding (launch-time free VRAM is a lie — session-1's exact mistake) | `gpu_batch.sh` launch step |

## Next

Fix modules get built *here* first (staged), validated against the preserved session data in `.qa-temp/gpu_session1/` (video + stages.tgz + qa_report.json), then ported per the ISSUES/ workflow. Priority by impact:

1. Wire `bgm_clean.wav` into the mix (or exclude `other.wav` vocal ghost) — kills echo + most of the Korean leak at once.
2. Gate `cinema_blend` / repair-splice grain behind measured-need flags.
3. Rebuild per-take gender + pitch-distance checks (ISSUE-105 scorecard columns exist).
4. Speed-profile run A→E per `speed_plan.md` on next pod session.
