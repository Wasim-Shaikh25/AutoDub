# ISSUE-106 — Session-1 dubbed-video defects

**Status:** audit complete — three reports written, fixes staged next (no `src/` ports yet, per repo rule).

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
| `audio_defects.md` | echo, Korean leak, grinding noise, timestamp audio side | **`bleed_suppress` is a dead code path** — `bgm_clean.wav` is produced then never mixed; `mix.py` builds the bed from raw split stems (`other.wav` carries the htdemucs vocal ghost at full amplitude under every line). Explains both echo and Korean leak. `cinema_blend` adds literal slapback. Grinding = tiled 0.35s grain from `splice_repaired_clip`/`_fill_silent_runs` looping Demucs residual. |
| `verify_gender_pitch.md` | layer check, gender, pitch | Placement enforcement is wired but the audit checks *decision timestamps*, not rendered audio; bounds too loose to fire; no onset/internal-silence gates. Gender voters mostly abstain (text votes dead, neural needs weights, InsightFace absent → f0+formant only) and main's per-take dubbed-gender gate is lost. Pitch correction is wired (stronger than main — main never shifted) but the ≤4st PITCH_DISTANCE gate is lost. |
| `speed_plan.md` | <2min-for-2min | **Not reachable on 16GB** — honest floor ~5–8min optimistic / ~10–12min realistic; ~2–3min only on 24GB + vLLM + batched TTS + full residency. `--chunks` is wired but sequential for real backends; ISSUE-36 runner carries the K-instance path. 14 ranked levers listed. |

## Next

Fix modules get built *here* first (staged), validated against the preserved session data in `.qa-temp/gpu_session1/` (video + stages.tgz + qa_report.json), then ported per the ISSUES/ workflow. Priority by impact:

1. Wire `bgm_clean.wav` into the mix (or exclude `other.wav` vocal ghost) — kills echo + most of the Korean leak at once.
2. Gate `cinema_blend` / repair-splice grain behind measured-need flags.
3. Rebuild per-take gender + pitch-distance checks (ISSUE-105 scorecard columns exist).
4. Speed-profile run A→E per `speed_plan.md` on next pod session.
