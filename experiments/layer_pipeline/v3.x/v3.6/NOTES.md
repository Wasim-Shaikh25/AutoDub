# AutoDub v3.6 — Root-Cause Analysis (v3.5.3 GPU) & IndexTTS-2.5 Expressive Backend Plan

Date: 2026-12-30 (IST)  
Scope: CPU root-cause of v3.5.3 GPU regressions on `dash` and `party`, surgical late-line fix (`late_line_fix.py`), and v3.6 `--tts-backend indextts25` implementation plan for handoff. No RunPod GPU session was launched for this milestone (RunPod balance remains **$10.00**, 0 pods).

---

## 1. Root-Cause Analysis (with Evidence from `out/v353_gpu/j1/`)

### 1.1 TIMING_LATE on `dash_0001_s2` (+330 ms) and `dash_0002_s1` (+321 ms)
- **Observed**: Both lines are marked `is_overlapping: true`:
  - `dash_0001_s2`: `ko_active_end=11.271s`, `placed_start=9.131s`, `placed_end=11.601s`, `end_delta_ms=+330ms`, `trunc_s=0`, `gate_cut=True`, `tts_calls=5`, `rewrite_reason="needed shorter by 2935ms (init=+450ms)"`.
  - `dash_0002_s1`: `ko_active_end=12.962s`, `placed_start=11.563s`, `placed_end=13.283s`, `end_delta_ms=+321ms`, `trunc_s=0`, `gate_cut=True`, `tts_calls=5`, `rewrite_reason="needed shorter by 576ms (init=+450ms)"`.
- **Identity gate ruled out**: In `ledger_v353_dash.json`, `step_8b_voice_identity_gate` had `replaced=false, rerenders=0` for all 3 dash lines.
- **Primary bug (`layer_dub_v35.py:1560-1565`)**:
  ```python
  if item.get("is_overlapping", False):
      hard_max_end = min(total_dur, ko_en + 0.45)
  elif cfg.timing_rule == "v3.5.1":
      hard_max_end = min(total_dur, max(item["snap_start"] + 0.25, min(ko_en + 0.15, next_s0 - 0.04)))
  ```
  Checking `is_overlapping` **before** `cfg.timing_rule == "v3.5.1"` gave every overlapping line a **+450 ms** `hard_max_end` instead of **+150 ms**. As a result, `simulate_placement_with_natural_pause` did not cap/truncate audio up to +450 ms (`trunc_s=0, gate_cut=True`), and once `max_tts_calls=5` was hit, the pipeline placed the +330 ms / +321 ms late take verbatim.
- **Secondary holes found**:
  1. `layer_dub_v35.py:1749` (hybrid TTS full Chatterbox promotion): checks `full_c["gate_b"] and full_c["gate_cut"]` without checking `full_c["gate_timing"]` / `late_ms <= 150`.
  2. `layer_dub_v35.py:1991` (`step_8b_voice_identity_gate` `_rerender`): swaps in a newly synthesized WAV without checking that `placed_start + len(wav)/sr <= hard_max_end` and `<= ko_active_end + 0.15`.
- **Fix (implemented & CPU-tested in `v3.6/late_line_fix.py`)**:
  - Check `cfg.timing_rule == "v3.5.1"` **first**; set `hard_max_end = min(total_dur, ko_en + 0.15)` even when `is_overlapping=True`.
  - Gate hybrid `full_c` promotion on `gate_timing and late_ms <= 150`.
  - Gate `step_8b` identity rerenders with `identity_rerender_fits_window()`.
  - Optional next step on GPU: add a 2-call emergency concise-rewrite fallback when `best["late_ms"] > 150` or `best["trunc_s"] > 0.05` after `max_tts_calls`.

### 1.2 BACK_ASR failures on `dash_0001_s2` and `dash_0002_s1`
- **Observed**:
  - `dash_0001_s2`: `tts_text="Who is she to Ume Hye-rin?"` → `heard="Who is she to Amély Hyren?"` (`word_overlap=0.714 < 0.85`, `noun_ok=False`).
  - `dash_0002_s1`: `tts_text="Did Ume Hye-rin pass away?"` → `heard="Did you hear me? Here, ring, pass away."` (`word_overlap=1.0`, but `check_proper_nouns_heard` failed because none of `["ume", "hye", "rin"]` appeared in `heard`).
- **Root causes**:
  1. **Short/noisy separated clone reference**: `show_char_006_F.wav` is only **2.41 s** (Demucs-separated Korean stem); `show_char_005_F.wav` is 4.46 s. Combined with high Chatterbox `exag` (0.71–0.95) and low `cfg_w` (0.25–0.45), Chatterbox severely slurs out-of-distribution Korean names.
  2. **Name respelling / OOV proper noun**: `"Ume Hye-rin"` (6 words total) causes both Chatterbox mispronunciation and Whisper back-ASR phonetic drift (`"Amély Hyren"`, `"you hear me? Here, ring"`), failing the strict `check_proper_nouns_heard` token check in `layer_dub_v34.py:929`.
- **Recommended fix**:
  - Verify `name_pronunciation_map` (use phonetic English respelling for TTS input only, e.g. `"Um Hye-rin"` / `"Uhm Hyeh-rin"`, while allowing fuzzy phonetic match in `check_proper_nouns_heard` for known glossary names).
  - Lower Chatterbox `exag` cap when using short (<6 s) provisional clone references, or switch to IndexTTS-2.5 (which scored higher speaker similarity `0.758` vs `0.699` on the 10-line emotion benchmark).

### 1.3 ROBOTIC (UTMOS < 3.4) on 4/4 `party` lines and 3/3 `dash` lines
- **Observed**:
  - v3.5.3 GPU `party`: UTMOS **2.033, 2.311, 1.589, 1.453** (0/4 pass), **even though both party characters used 7.10 s and 7.42 s dataset voice references** (`show_char_001_F.wav`, `show_char_002_F.wav`).
  - v3.5.3 GPU `dash`: UTMOS **2.608, 2.696, 1.449** (0/3 pass).
  - **Control comparison (`v352_det` CPU scorecard)**: v3.5.2 used clean studio English precached anchors and achieved UTMOS **4.384, 4.433, 4.321, 4.326** on `dash` (4/5 pass) and **4.021, 4.357, 4.354, 4.332** on `party` (4/7 pass).
- **Root causes**:
  1. **Primary cause — Demucs-separated Korean stems as Chatterbox prompts**: Switching from clean studio anchors (v3.5.2) to Demucs-separated Korean vocal stems (v3.5.3) carries separation artifacts, crowd/music bleed, and reverb into Chatterbox's conditioning, dropping UTMOS by **~1.7–2.5 points** even on 7.4 s references.
  2. **Amplifying cause — Aggressive `exaggeration` / low `cfg_weight`**: `emotion_to_tts_controls_v35` sets female `exag` up to **1.03–1.15** and `cfg_w` down to **0.25–0.29** (e.g. `bg_0004` `exag=1.03, cfg_w=0.27` → UTMOS **1.589**). Short provisional refs (2.41 s) compound this (`dash_0002_s1` → UTMOS **1.449**).
- **Recommended fix**:
  - Lightly denoise/de-reverb (e.g., spectral gate / DeepFilterNet or VoiceFixer pre-clean on voice_refs only, never on the original mix) when registering cloned character references.
  - Cap Chatterbox `exag <= 0.75` (or replace Chatterbox with IndexTTS-2.5 dual-prompt, which decouples speaker identity from emotion intensity).

#### 1.3.1 Implemented CPU fix (item 25, branch `fix/robotic-voice-item25`)

No GPU session was run for this change (no GPU access for this task; CPU-only investigation per the
handoff). Everything below is reasoned from the root-cause evidence above and verified with
unit tests on synthetic audio, not with a real listen -- **flagging this explicitly: GPU UTMOS
re-scoring of `party`/`dash` is still needed to confirm the actual improvement.**

1. **Exaggeration/cfg_weight cap (amplifying cause, fix #2 above)** -- `emotion_to_tts_controls_v35`
   in both `M/v35_emotion_and_chunking.py` and `D/code/v35_emotion_and_chunking.py` now clamps every
   emotion/gender branch to `MAX_EXAG_ROBUST = 0.75` / `MIN_CFG_W_ROBUST = 0.30` (previously up to
   1.22 / down to 0.20). The two call sites in `layer_dub_v35.py` that built their own, higher caps
   (`ex2 = min(0.88/1.15, ...)` and the post-gate `m_cap = 0.90/1.20` boost) were updated to reuse the
   same constants.
   - **Also fixed a real bug, not just a cap**: the "mandatory pre-stacking verification gate"
     (`layer_dub_v35.py`, around the `gate_nat`/`gate_emo` check) treated "naturalness failed" and
     "emotion failed" the same way -- both triggered a retry that *raised* exaggeration and *lowered*
     cfg_weight. For a line that already failed the UTMOS gate (robotic), pushing exaggeration higher
     can only make it more robotic; there was no path that tried a calmer retry. The gate now branches:
     `gate_nat` failing alone pulls exaggeration down and cfg_weight up (calmer, closer to the
     reference) instead of boosting them.
2. **Reference noise floor, independent of duration (primary cause, fix #1 above)** -- the 7.10 s and
   7.42 s party references that still scored 0/4 ROBOTIC prove duration (`REF_MIN_S = 6.0`) alone
   does not catch Demucs separation noise riding along in an otherwise long-enough stem. Added to
   `D/code/v353_voice_refs.py` (the dev line is where per-character clone references live; `M/` does
   not have `v353_voice_refs.py` yet):
   - `estimate_snr_db(x, sr)`: a frame-RMS estimate of active-speech level minus the noise floor from
     the quietest non-silent frames (`MIN_REF_SNR_DB = 18.0`).
   - `select_reference()` now penalizes low-SNR candidates in its scoring (on top of the existing
     music-bleed and duration checks), so a shorter-but-cleaner segment is preferred over a
     longer-but-noisier one when both exist.
   - `build_reference_audio()` re-runs `denoise()` with a higher `strength` when the first pass still
     leaves the segment below `MIN_REF_SNR_DB`.
   - The registry entry written by `resolve_voice_references()` now records `reference_snr_db` and
     sets `reference_status` to `noisy_reference` / `short_and_noisy_reference` (new, in addition to
     the existing `short_reference`) when the final built reference is still below the SNR bar, and a
     stored reference flagged this way is now retried against a fresh `select_reference()` call the
     same way a `short_reference` already was (previously only duration triggered a retry).
3. **Tests**: `D/code/test_v353_robotic_fix.py` (exaggeration/cfg_weight bounds across every
   emotion/gender/intensity/arousal combination, `estimate_snr_db` on a synthetic clean-vs-noisy
   speech-like signal, `denoise` strength comparison, and a `build_reference_audio` end-to-end SNR
   check) and `M/test_v353_robotic_fix.py` (the exaggeration/cfg_weight bound check only, since `M/`
   does not have the voice-ref module). Both pass on CPU with no model downloads.
4. **What this does not fix / still open**: IndexTTS-2.5 integration (item 26/45/49, still the
   stronger long-term fix per the comparison below) is unchanged. The SNR gate is a cheap broadband
   proxy -- it will not catch every kind of separation artifact (e.g. musical noise/reverb smear that
   doesn't show up as a simple noise floor), so **a GPU re-render of `party` and `dash` with UTMOS
   scoring is the next required step** to confirm this actually moves UTMOS up, before relying on it.

---

## 2. v3.6 Expressive Backend Plan (`--tts-backend {chatterbox,indextts25}`)

Based on the completed 10-line GPU emotion comparison (`out/emotion_research/gpu_poc/emotion_poc/j2_emotion_report.json`):
- **IndexTTS-2.5 (`emo_alpha=0.65`)**: avg expression **54.19** (raw 58.77), timing 8/10, FP 7/10 (`avg_spk_cos=0.758`), ASR 6/10, all gates **4/10**.
- **IndexTTS-2.5 (`emo_alpha=0.85`)**: avg expression **50.14** (raw 55.13), timing 9/10, FP 8/10 (`avg_spk_cos=0.778`), ASR 5/10, all gates **4/10**.
- **Chatterbox v3.5.3**: avg expression **37.77** (raw 43.99), timing 6/10, FP 3/10 (`avg_spk_cos=0.699`), ASR 9/10, all gates **2/10**.

### Architecture to wire into `layer_dub_v35.py` (in `v3.6/`)
1. **CLI flags**:
   - `--tts-backend {chatterbox,indextts25}` (default: `chatterbox` so v3.5.3 is 100% reproducible).
   - `--indextts-emo-alpha <float>` (default: `0.65`).
   - `--rerank-n <int>` (default: `3`).
   - `--energy-transfer` / `--energy-transfer-strength <float>` (default: off / `0.65`, duration-preserving RMS envelope transfer from `run_j2_emotion_gpu.py:transfer_energy_envelope`).
2. **Dual-prompt synthesis (IndexTTS-2.5)**:
   - `spk_audio_prompt`: character's voice-order reference WAV (dataset fingerprint voice → else cloned clean lines; wordless stays original).
   - `emo_audio_prompt`: the character's **own Korean line** sliced from their separated character stem (`char_stems[char_id][snap_start:ko_active_end]`).
   - `emo_alpha`: configurable (default `0.65`).
   - CPU dry-run mode: stub backend returning deterministic silence/sine WAV of expected duration when CUDA/IndexTTS-2.5 is unavailable, so preflight runs on CPU without GPU.
3. **Generate-N Rerank (4 gates in strict order)**:
   For each candidate `k in 0..N-1` (distinct deterministic seeds):
   - **Gate 1 — Timing (hard)**: `late_ms <= 150`, `not crosses_next`, `trunc_s <= 0.05` (enforced by `compute_hard_max_end`; early end allowed & red-marked).
   - **Gate 2 — Back-ASR**: faster-whisper word overlap `>= 0.85` (or `>= 0.75` with fuzzy glossary-name allowance), no repetition.
   - **Gate 3 — Voice identity (WavLM-SV)**: `spk_cos_to_ref >= 0.72` (and not closer to another character by `>= 0.10`).
   - **Gate 4 — Expression rank**: among takes passing Gates 1–3, pick **max `expression_metric.py` score** (0–100); if none pass all 3, fall back to best Gate 1+2 take, or Chatterbox fallback if IndexTTS-2.5 fails ASR on all N takes.
4. **Optional duration-preserving energy transfer**:
   - Apply 32-frame RMS envelope matching from the Korean stem slice onto the winning English take (strength `0.65`, zero time-stretch, zero pitch-shift).
5. **Next GPU Session Plan (when budget allows, ≤$1.25 on 1x RTX 3090 / RTX 4000 Ada Community, serial execution)**:
   - Run `2m09s` and `clip3` serially with v3.5.3 + `late_line_fix.py` (fixes the previous CUDA OOM from concurrent J1+J2).
   - Re-render `dash` with `late_line_fix.py` to confirm `0` late lines.
   - Render `party` and `dash` with `--tts-backend indextts25 --rerank-n 3 --energy-transfer` and compare full scorecards + expression scores + UTMOS against v3.5.2 and v3.5.3.
   - Optional separate venv for CosyVoice3 (NumPy >=2 + pyarrow) if a second comparison is wanted.

---

## 3. Wiring status (Claude, 2026-12-30)

The fix described in section 1.1 has been applied directly (same text as `late_line_fix.py`'s patcher, applied in place rather than by running the script) to both pipeline copies:

- `v3.x/v3.5.3/layer_dub_v35.py` (the tagged incremental line, `M/`): `hard_max_end` now checks `cfg.timing_rule == "v3.5.1"` first, so an overlapping line gets `ko_en + 0.15` instead of `ko_en + 0.45`; the hybrid-TTS full-Chatterbox promotion now also requires `gate_timing and late_ms <= 150`.
- `v3.x/v3.5.3-dev/code/layer_dub_v35.py` (`D/`): same two fixes, plus the third hole from section 1.1 (`step_8b_voice_identity_gate`'s `_rerender`): the rerender closure now rejects (returns `None`, which `tts_identity_gate` treats as a failed attempt) any candidate whose `placed_start + len(wav)/sr` would exceed `hard_max_end`, or exceed `ko_active_end + 150ms` under `timing_rule == "v3.5.1"`. `M/` does not have the identity gate feature yet, so only the first two sites apply there.

Covered by `test_late_line_fix.py::test_fix_is_wired_into_pipeline_copies` (pure-Python, no TTS/audio deps).

**Not done in this change, and still needed before this can be marked resolved on item 48:**
- **Re-score `dash` with real ChatterboxTTS on CPU.** This machine has no `chatterbox-tts`/`demucs`/`whisperx` installed and none of the test clips (`B/bg_search/dash_22s.wav` etc. are "box only, not in git" per `HANDOFF.md` section 8.5). The fix cannot be scored from here; it needs to run on the box (or wherever the CPU scorecard was run before) with:
  ```bash
  bash experiments/layer_pipeline/v3.x/tools/cpu_scorecard.sh \
    --code-dir experiments/layer_pipeline/v3.x/v3.5.3 \
    --out-dir /tmp/autodub_v36_dash --label v36_late_fix \
    --scenes dash --recorded-bg --max-tts-calls 6 \
    --frozen-text-cache /tmp/autodub_frozen_text.json
  ```
  and compared against the `exp-v3.5.3.5` dash numbers in `VERSIONS.md` with the same frozen text/seed.
- The remaining dash failures named in `HANDOFF.md` section 10 priority 3 (back-ASR, early onset, missing fourth line, robotic audio, name mismatch, the suspicious party background line) are separate from this fix and are not addressed here.

## 4. Real GPU re-score (Claude, 2026-12-30, RunPod L4 Secure, $0.23 of $1.50 cap)

Ran `v3.5.3/layer_dub_v35.py` end-to-end with real ChatterboxTTS/Demucs/WhisperX/Qwen2.5-7B on a fresh RunPod L4 (23GB), no-subtitle auto-segment mode (`--wav` only, no `--dialogues` — the box's `dialogues_*.json` files aren't in git), against two newly re-cut test clips the user supplied (`dash_22s.wav`, `bg_party_32s.wav`; same durations/names as `HANDOFF.md` section 8.5, cut from a different source episode than Grok's original GPU run, so exact line content differs — this run verifies the fix mechanics, not a byte-for-byte rescore of the documented `dash_0001_s2`/`dash_0002_s1` failures).

**dash** (`layered_sync_report_v35.json`): `global_overlap_count=0`, `global_late_count=0`, `unfilled_gap_count=0`, `within_150ms_count=2/2`, `ledger_conflict_count=0`, `no_time_stretch_verified=true`, `no_pitch_shift_verified=true`. `name_pronunciation_map` populated and applied without error (`{"Omnis":"Omnimca", ...}`) — confirms the item-30 wiring runs end-to-end on real ASR/LLM output, though this clip's actual dialogue didn't contain the documented "Ume Hye-rin" name, so it doesn't reproduce that exact case (covered instead by `test_name_fix_v36.py`'s exact-string regression tests).

**party** (`layered_sync_report_v35.json`): `global_overlap_count=0`, `global_late_count=0`, `unfilled_gap_count=2/4` (early-end, correctly red-marked per rule 2, not a late-line violation), `within_150ms_count=2/4`, `ledger_conflict_count=0`.

**Caveat**: neither re-cut clip's Silero-VAD speech spans actually overlap in time (both have cleanly separated spans), so neither real run exercises the `is_overlapping=True` branch of the fix live — that exact branch is exercised and asserted by the pure-Python unit tests (`test_late_line_fix.py`), which remain the authoritative check for the overlapping-line case. The real runs' value is confirming no crashes/regressions end-to-end with real models and that the global late/overlap counters are clean.

**Unrelated infra issue hit and fixed on the pod** (not a v3.6 code bug): the first RunPod host assigned (RTX 4090 Community) had a broken GPU passthrough — `nvidia-smi` saw the card but `torch.cuda.is_available()` / raw `cuInit()` returned `CUDA_ERROR_UNKNOWN`. Terminated and relaunched on an L4 (Secure cloud), which worked. Also hit a CUDA OOM on `party` because `discover_bg_speech` auto-selects Whisper `large-v3` + `beam_size=5` when `vram_gb>=15`, too big for a 23GB L4 alongside Qwen2.5-7B; worked around with a pod-local-only threshold tweak (not committed) to force `medium`. Not a pipeline bug worth fixing in this PR, but worth noting if `discover_bg_speech` is ever run on a card under ~30GB.

Tag `exp-v3.5.3.6` once this is reviewed; items 48 and 30 can be marked "real-run verified, not byte-for-byte rescored against the original documented failures" rather than "not yet re-scored."

## 5. Item 43 — Emotion Fusion: "Sad or Death Lines Never Sound Happy" (Claude, 2026-12-31)

**Found on investigation**: `wip/emotion-fusion` was more complete than the original handoff summary suggested. Its `experiments/wip_backup/` held:
- `v352_detectors.py` / `v352_emotion_fusion.py` patches (blocks the dims-polarity override from turning `angry`/`fearful`/`disgusted` or any high-intensity negative line into `happy`), and
- a self-contained `v353_emotion.py` module (`decide()` / `apply_text_override()` / `pipeline_emotion()`) that adds a **text-polarity and death/violence/accusation-topic override**: if the line's (or a translated/source) text is about death, suicide, murder, or carries clear negative sentiment, the final emotion category can never be `happy`, regardless of what the acoustic classifiers (SenseVoice / dims) say. It also catches the Korean death-keyword case (`자살|사망|죽었|죽은|죽음|살해`) when the English translation is vague, and a scene-context rule: a neutral-sounding line next to a death-topic line with negative local audio valence is pulled to `sad`.
- **`D` (`v3.5.3-dev`) already had all of this applied**, but only inside the `v353_character_emotion` step, which is gated on `clone_voices and v353_char is not None` — i.e. it only ran when per-character stems (item 24) are available. Item 24 is still blocked by the voice-detection bug, so in practice this safety net was **not actually active** on a normal run. `M` (`v3.5.3`) had none of it.

**What was wired (this change)**:
1. Copied `v353_emotion.py`, the patched `v352_detectors.py`, and the patched `v352_emotion_fusion.py` from `D` into `M` (now byte-identical across both copies).
2. Added a **new, unconditional** `em353.pipeline_emotion` override pass in both `M` and `D`'s `layer_dub_v35.py`, directly after the existing batch-level `fuse_emotion` loop in "GLOBAL PHASE 6" (sibling of the `model_sel.get("emotion_fusion") == "auto"` block, not nested inside it, and not gated on char-stems) — so the "never happy for sad/death text" guarantee applies to every run, not just ones with per-character stems. The existing char-stem-gated `v353_character_emotion` step in `D` still runs afterward and can refine the decision further once stems are available; it no longer carries sole responsibility for the safety net.
3. `M` passes a stub SenseVoice vote (`{"cat_raw": "unknown", "cat": "unknown"}`) since `M` has no SenseVoice wiring at all (that's a separate, larger addition from the same wip diff that this change does not port — out of scope for item 43, since the text-override safety net works from `dims` + text alone, per `v353_emotion.py`'s own docstring). `D` uses its already-collected `v353_sv_votes` for a more precise vote where available.

**Verified (pure Python, no GPU)**: `test_emotion_fix_v36.py`, 8/8 pass — covers: a death-topic line with misleadingly positive acoustic dims resolving to `sad` not `happy`; SenseVoice itself answering `happy` on a death line still getting overridden; the Korean-source-only death-keyword case; a genuinely happy toast line staying `happy` (the override is one-directional, not a blanket suppression); the neighbor/scene-context flip; and a non-regression check that an angry shout isn't mis-read as happy from noisy positive dims. `test_late_line_fix.py` and `test_name_fix_v36.py` still pass (no regressions from this change).

**Verified (real A/B GPU run, RunPod A40 Secure EU-SE-1, 2026-12-31, ~$0.19 of this pod's cost)**: neither re-cut test clip's natural dialogue contains death/sad-themed speech, so a synthetic `--dialogues` cue was engineered — a death-themed English text (`"My brother died in the accident. I can't believe he's gone."`) placed over a real 2.78–5.13s Korean speech window in `bg_party_32s.wav` (the first window tried, 8.15–12.07s, had `has_speech=False` in `--dialogues` mode and was skipped entirely before reaching any emotion logic — a test-design pitfall worth remembering: `--dialogues` mode's speech-presence check can disagree with the no-sub auto-VAD pass on the same window). Two full repo checkouts ran on one pod against the identical input: `repo_pre` @ `a8ceed7` (no item-43 fix) and `repo_post` @ `dba8e12` (with it, plus `AUTODUB_LLM_4BIT=1` to also exercise item 30-adjacent 4-bit loading).

**Honest finding — read this before claiming the fix "proves" anything about this specific line**: the pipeline was *not* naively outputting `happy` on this death line even in the pre-fix run. A separate, pre-existing mechanism (`dims_polarity_override`, based on wavlm-large-dim arousal/dominance/valence voting against the legacy `hap` classifier result) already flipped it to `fearful` — a different final category, via a different and more general code path than the new `v353_emotion` override, with no awareness of "this is about death" specifically.

**What the live run proves the new fix actually adds**: `grep -c EMO-v353` is `0` in `pre_run.log` and `2` in `post_run.log`. In `post`, `[EMO-v353] d0001 happy -> sad` fired exactly as designed: `topic_death_violence_accusation` correctly read `True`, `text_polarity` read `neg`, and the category was forced from the acoustic vote's `happy` to the semantically correct `sad` (not the pre-fix run's topic-blind `fearful`). The second firing, on an unrelated ordinary line (`bg_0004`, "Clean it up!"), is the useful false-positive check: `topic_death_violence_accusation` correctly read `False` there, and the override only nudged `sad -> neutral` based on moderate dims — it did not force a death-adjacent category onto a non-death line. `global_overlap_count`/`global_late_count`/`ledger_conflict_count` all stayed `0` in both pre and post (also re-confirming items 48/30 didn't regress), and the overlapping-speaker branch (`is_overlapping=True`) was exercised live on real lines in both runs via a second synthetic dash-prefixed cue. The 4-bit Qwen load on `post` worked cleanly (13.5s). Full JSON reports and ledgers from both runs are saved under `v3.6/gpu_run_outputs/` (`pre_layered_sync_report_v35.json`, `pre_ledger_v35.json`, `post_layered_sync_report_v35.json`, `post_ledger_v35.json`); the actual dubbed `.wav`/`.srt` audio (~5.6MB each) could **not** be retrieved this round — no file-transfer tool was available in-session for files that size over the exec-pod text channel. Next time: serve the output directory with `python -m http.server` on the pod's exposed HTTP proxy port and fetch via the browser pane, rather than attempting base64 through `exec-pod`.

**Decision**: **code fix wired and real-GPU-A/B-verified.** Not a byte-for-byte rescore against a naturally-occurring death line in the original source footage (none exists in the re-cut test clips, hence the synthetic test); the pre-existing `dims_polarity_override` mechanism means this specific test case was already partially protected before the fix, but the fix adds topic-aware, text-driven coverage independent of char-stems gating and demonstrably changes the resolved category (and its correctness) on the test line. Tagged together with items 48/30.

## 9. Item 49 implementation status (2026-12-31, Claude, CPU-only, no GPU)

**What was built** (`v3.6/tts_backends.py`, `v3.6/test_tts_backends.py`, plus the
wiring in `v3.5.3/layer_dub_v35.py`):

- A `TTSBackend` interface. `ChatterboxBackend` wraps the existing
  `synth_tts_v35` call with **zero behaviour change** -- this is the "clean
  abstraction instead of if/else everywhere" refactor; Chatterbox now goes
  through the same interface a future engine would.
- `IndexTTS25Backend`: the real dual-prompt (`spk_audio_prompt` /
  `emo_audio_prompt` / `emo_alpha`) call shape from section 2.2 above, calling
  `indextts.infer.IndexTTS`. **Not run here.** The `index-tts` package is not
  on PyPI (`scripts/install_indextts2.sh` clones
  https://github.com/index-tts/index-tts and downloads multi-GB weights from
  `IndexTeam/IndexTTS-2` on the HF Hub); this box is CPU-only with no GPU and
  was told not to request one for this task. `is_available()` honestly
  returns `False` here, so every line falls back to Chatterbox with a single
  logged reason per run, never silently.
- `select_best_of_n`: the real 4-gate ranking algorithm from section 2 item 3
  (timing -> back-ASR -> identity -> expression), as pure logic over metric
  dicts. This is what `--rerank-n` drives once a backend other than the
  unavailable real IndexTTS-2.5 exists.
- `energy_envelope_transfer`: the real, runnable-on-CPU duration-preserving
  RMS envelope match from section 2 item 4, behind `--energy-transfer`.
- New CLI flags on `layer_dub_v35.py`: `--tts-backend {chatterbox,indextts25}`
  (default `chatterbox`, unchanged), `--indextts-emo-alpha`, `--rerank-n`,
  `--energy-transfer`, `--energy-transfer-strength`.
- 22 unit tests, all passing on CPU, all either mocking the model call layer
  (backend dispatch, dual-prompt call shape, fallback) or exercising real
  numeric logic with no mocks (best-of-N gate ranking, energy transfer on
  synthetic sine waves).

**What was NOT done, and is still open for a GPU-equipped follow-up:**

- IndexTTS-2.5 was never imported, loaded, or run. No audio was generated or
  heard. The 54.19/100 expression score from the 2026-12-30 GPU comparison
  (section 2 above) has **not** been reproduced or re-verified with this
  integration -- that still needs a real GPU session: run
  `scripts/install_indextts2.sh`, then
  `--tts-backend indextts25 --rerank-n 3 --energy-transfer` on `party`/`dash`,
  compare full scorecards against Chatterbox v3.5.3 and v3.5.2.
  Do not claim this item delivers better dubs until that GPU run exists.
- The per-candidate timing check inside `_synth_with_indextts25_or_fallback`
  (`layer_dub_v35.py`) is a cheap duration-vs-window proxy for ranking *among
  candidates only* -- the real, authoritative timing/placement gate
  (`simulate_placement_with_natural_pause`) still runs once, afterwards, on
  the chosen winner, unchanged from v3.5.3. This was a deliberate scope
  choice to avoid re-deriving the full placement pipeline per candidate.
- No real `spk_cos_to_ref` / `other_char_cos` / `expr_score` values are wired
  into the per-line call yet (the WavLM fingerprint and
  `expression_metric.py` models exist but were not plugged into
  `_synth_with_indextts25_or_fallback`), so on a real GPU run Gate 3 and
  Gate 4 will currently fall back to the back-ASR + fallback-ranking path
  (`CandidateMetrics.spk_cos_to_ref`/`expr_score` left `None`). Wiring those
  two in is the next concrete step before a GPU listen.
- CosyVoice3's separate-venv plan (section 2 item 5, last line) is untouched.

## 6. Item 31 -- Overlapping Speakers Split Apart (Claude, 2026-12-31)

**Task framing, and what was actually found on investigation**: the handoff this task started from said a prior search "could not find separate code for this anywhere in `main` or the `wip/char-stems`/`wip/emotion-fusion` branches." That search was incomplete. `wip/char-stems`'s `v3.x/v3.5.3-dev/code/v353_char_stems.py` (also present on `main` at the same path, since `v3.5.3-dev` was merged read-only as reference code) contains a real, working SepFormer (`speechbrain/sepformer-libri2mix`, CPU) overlap-separation implementation inside `build_character_stems()` -- diarization clustering, overlap-region detection, SepFormer separation, stream-to-character assignment by WavLM-SV cosine, acceptance/rejection by stream distinctness. It is real code, not a stub. It was just bundled inside the much larger item-24 (per-character stems) feature, which is blocked by its own VAD regression bug (a dropped background line, a swapped voice on the party clip) -- so it was never exercised on its own, and HANDOFF.md's one-line summary for item 31 ("v3.5.2 splits mixed cues; fuller dev split not yet merged incrementally") undersold how complete the "fuller dev split" actually was.

**What "split apart" already meant, before this change**: `split_and_tag_overlaps()` (merged since v3.5.2/`exp-v3.5.2`) splits a dash-prefixed two-speaker subtitle cue into separate dialogue items at their own estimated onset times, tags `is_overlapping=True`, and the main pipeline (`layer_dub_v35.py` GLOBAL PHASE 11) already synthesizes each one independently and mixes them **additively** (`dubbed_fg[i0:i1] += seg` per placement, not a concatenation). So two overlapping dubbed lines were never clobbering each other or being serialized at the final-mix stage -- that part of the feature request was already done, and this change does not touch it.

**What was still missing, and what this change adds**: every per-line *analysis* step upstream of synthesis (GLOBAL PHASE 5: gender/age, SER emotion, WavLM-dim arousal/dominance/valence, speaker embedding, and the ASR fallback) read `seg_an` from the raw mixed-vocals track for an overlapping line -- i.e. both speakers' voices still bled into each other's feature measurements, the exact problem item 24's SepFormer branch exists to fix, but which never shipped because item 24 is blocked as a whole.

**New module**: `experiments/layer_pipeline/v3.x/v3.6/overlap_speaker_split.py` -- a standalone extraction of just the separation step (SepFormer load/run, least-squares channel-gain correction, stream-distinctness acceptance/rejection by cosine + F0 semitone check, near-silent-stream rejection), explicitly WITHOUT `v353_char_stems.py`'s windowed-embedding speaker clustering / VAD pipeline (the part with the open bug). Public API:
- `split_overlap_group(vocals_mono, sr, group_items, ...)`: given the sibling dialogue items sharing one `overlap_scene_group` (or any list of >=2 overlapping items), separates their shared mixed-audio window and assigns one stream per item by onset-energy ordering (refined by WavLM-SV cosine to each item's own `spk_emb` when supplied).
- `split_all_overlap_groups(dialogues, vocals_mono, sr, ...)`: groups all `is_overlapping=True` items by `overlap_scene_group`, plus a fallback grouping by raw timestamp overlap for any overlapping items that didn't come from a dash cue, and runs the above on every group.
- Both always return a per-`dialogue_id` `{"audio": np.ndarray|None, "accepted": bool, "reason": str}`; `accepted=False` means "use the existing raw-mixture slice" -- the original, pre-v3.6 behaviour -- so a missing SpeechBrain install or a rejected separation is a silent no-op, not a crash or a regression.

**Wiring** (`v3.5.3/layer_dub_v35.py`): imports `overlap_speaker_split` from the sibling `v3.6/` directory (optional -- wrapped in `try/except`, `ovsplit=None` if unimportable). Right before GLOBAL PHASE 5, if any dialogue is `is_overlapping` and the feature is on, calls `split_all_overlap_groups()` once for the whole clip. Inside the per-line loop, when a line is overlapping and its result is `accepted`, the separated stream replaces `seg_an` -- and *only* `seg_an`, the slice used for gender/age/emotion/speaker-embedding -- never `seg_v`/`seg_m`/`s0`/`s1`/`ko_active_start`/`ko_active_end`, which stay on the raw mixture exactly as before, per the standing rule that timing is never adjusted for this feature. New flag `--overlap-speaker-split` / `--no-overlap-speaker-split` (default: on except under `--baseline v3.2`, so the v3.2 golden reproduction test is untouched). `snapped` rows now also carry `overlap_speaker_split_accepted` / `overlap_speaker_split_reason` for the ledger/report and for debugging a future rescore.

**Verified (pure Python, CPU, no SpeechBrain installed in this session)**: `test_overlap_speaker_split.py`, 7/7 pass -- `load_sepformer`/`separate_region` never raise and return `None` when the dependency is missing; `split_overlap_group` falls back cleanly (accepted=False) in that case; a single-item "group" is a no-op; `split_all_overlap_groups` correctly groups dash-tagged items by `overlap_scene_group`, groups two untagged-but-genuinely-overlapping lines by raw timestamp overlap, and ignores non-overlapping lines entirely; the pipeline file still compiles and visibly contains the new wiring (regression guard, mirrors `test_late_line_fix.py`'s style). One test (`test_split_overlap_group_accepts_and_assigns_when_backend_mocked`) exercises the accept-and-assign path with a mocked SepFormer model returning two distinguishable synthetic tones, confirming onset-based stream assignment gives each sibling item a distinct separated stream -- but it short-circuits (returns without asserting) when `speechbrain`/`torch`/`librosa` aren't all importable, which is the case on this CPU dev box, so that specific path has **not** been exercised with the real SepFormer model in this session.

**Explicitly still open / not done here**:
- **No real-SepFormer run at all in this session** -- this machine has neither `speechbrain` installed nor the test clips (`dash_22s.wav` etc. are "box only, not in git" per `HANDOFF.md` section 8.5). The fallback path (feature on, dependency missing -> raw mixture, zero behaviour change) is the only path actually exercised here.
- **No GPU/CPU-scorecard rescore of `dash`** with this flag on, to measure whether it actually improves BACK_ASR/ROBOTIC/emotion on the two documented overlapping lines (`dash_0001_s2`, `dash_0002_s1`). That is the natural next step once SpeechBrain is installed in the run environment (`pip install speechbrain`) -- run the existing CPU scorecard (`experiments/layer_pipeline/v3.x/tools/cpu_scorecard.sh`) with `--scenes dash` on and off this flag and diff `scorecard_*.txt`.
- **Streams-vs-items count mismatch is not handled beyond "assign what you can"**: if there are more overlapping dialogue items in a group than separable speech streams (e.g. 3 dash sub-cues but SepFormer only finds 2 streams carrying speech), the extra item(s) get `accepted=False` and keep the raw mixture. Expected to be rare (SepFormer-libri2mix is a 2-speaker model) but not specifically tested.
- **The embedding-refinement branch** (`embed_fn` + each item's own `spk_emb`) is wired but not exercised by any test with real embeddings, since `layer_dub_v35.py` calls `split_all_overlap_groups()` before per-line `spk_emb` has been computed for these items (chicken-and-egg: embeddings are themselves computed from `seg_an`, which this feature is trying to improve). The simpler onset-ordering assignment is what actually runs in the wired pipeline today; embedding refinement is available for a future caller that has independent fingerprints (e.g. the per-show voice dataset) to pass in, but is not yet connected to one.
- Item 24 (full per-character stems) remains blocked by its own VAD regression and is untouched by this change -- this is a narrower, independent fix, not a port of item 24.

## 7. Item 31 rebase fix-up (Claude, 2026-12-31, PR review follow-up)

Rebased `feature/overlapping-speaker-split-item31` onto `main` after PR #49 (late-line fix / name-pronunciation / emotion-fusion / 4-bit Qwen) merged. `layer_dub_v35.py` itself merged with **no textual conflict** (the two PRs touch disjoint insertion points: late-line fix is inside the per-item placement loop further down; item 31's import/GLOBAL-PHASE-5 wiring is earlier and additive) -- the only conflicts were in `HANDOFF.md`, `VERSIONS.md`, and this file, all resolved by keeping both sides' entries.

A follow-up review of the PR (`v3.6/REVIEW_open_fix_prs.md`, finding 3) flagged a real gap: `split_overlap_group` only ever assigns SepFormer's 2 output streams by onset-energy ordering, with no check that the group actually has 2 speakers. SepFormer-libri2mix is a fixed 2-source model; when a dash cue has 3+ simultaneous speakers (the pipeline's own `split_and_tag_overlaps` can group 3 items into one `overlap_scene_group`), the 2 strongest-onset items get a 2-way split that can pass the stream-distinctness check "by coincidence" and be silently `accepted=True`, even though it is an undefined decomposition of 3 real voices -- the third item is left on the raw 3-way mixture with no signal in the ledger that its sibling items' "accepted" split doesn't actually cover it correctly either.

**Fix applied**: `split_overlap_group` now requires `len(group_items) == len(kept_streams)` (exact 1:1 speaker:stream correspondence) before accepting *any* assignment in the group. When a group has more items than SepFormer can separate (3+ speakers vs. 2 streams), every item in that group is explicitly rejected with `reason="3plus_speakers_unsupported"` and `accepted=False` -- visible in the ledger/report via the existing `overlap_speaker_split_accepted`/`overlap_speaker_split_reason` fields -- rather than letting 2 of the 3 items coincidentally pass the old 2-stream distinctness check. This is a visible, explicit "unreliable, skipped" outcome instead of a silent wrong-but-confident one.

**Test fix**: `test_split_overlap_group_accepts_and_assigns_when_backend_mocked` previously `return`ed immediately (no assertions, counted as a pass) when `speechbrain`/`torch`/`librosa` weren't importable. Changed to `pytest.skip("speechbrain/torch/librosa not installed; cannot exercise the real SepFormer backend")` so the gap is visible in test output (`9 passed, 1 skipped` instead of a silent `9 passed`) rather than disclosed only in prose here.

**Dead-code cleanup**: the embedding-refinement branch (`embed_fn` + per-item `spk_emb`) in `split_overlap_group` could, in its original form, assign the same separated stream to two different items if two items' embeddings both matched the same stream best (greedy-with-replacement, no mutual exclusion) -- harmless today since `layer_dub_v35.py` never passes `embed_fn` (chicken-and-egg: embeddings are computed from `seg_an`, which this feature modifies), but a latent double-assignment bug for any future caller that does wire it up. Fixed to assign streams by descending best-match score with mutual exclusion (each stream used at most once, falling back to the unused stream for any leftover item) rather than removing the branch, since item 31's own NOTES (section 6) flag it as intended for a future caller with independent fingerprints.

**New/changed tests** (`test_overlap_speaker_split.py`, now 9/9 pass + 1 skip under this CPU environment): added `test_split_overlap_group_rejects_3plus_speakers_as_unsupported` (3 synthetic group items against a mocked 2-stream SepFormer backend -- asserts every item comes back `accepted=False, reason="3plus_speakers_unsupported"`) and `test_split_overlap_group_embedding_refinement_no_double_assignment` (two items whose supplied `spk_emb` both score closest to the same stream -- asserts the two items are assigned to different streams, not both to the same one).

## 8. Per-Character Stems (Item 24) — Additive-Only Fix (Claude, 2026-12-31, revised on rebase to also cover voice-lock)

**Task**: `wip/char-stems` (`cb28906`, based on `exp-v3.5.3.5`) added `--char-stems 1` to `v3.5.3/layer_dub_v35.py` / `v353_char_stems.py`. CPU-tested on the party scene, it regressed: `bg_0001` got dropped as `no_speech_in_vad` and `party_0002` switched voice from `show_char_003_F` to `show_char_002_F`, even though building per-character stems should only ADD files, never change the main dub's existing speech detection / voice assignment (`HANDOFF.md` item 24, `HANDOFF_WIP.md`).

**Investigation (CPU-only; no GPU, no `chatterbox-tts`/`demucs`/`whisperx` installed here, party/dash clips are box-only per `HANDOFF.md` section 8.5 -- so this is a static code audit, not a live rescore)**: traced every function `v353_char_stems.build_character_stems`/`prune_fragment_stems` calls into, specifically looking for the three mechanisms `HANDOFF_WIP.md` names as suspects (in-place mutation of a shared audio buffer, global/model state change, RNG order):

- `build_character_stems` itself: every write (`stems[c] = np.zeros_like(voc)`, `stems[t["char"]][i0:i1] = voc[i0:i1]`) writes into a newly-allocated array, never into the caller's `voc`. Verified directly with a synthetic buffer and deterministic stand-in `embed_fn`/`gender_fn` (no torch) -- byte-identical before/after (`v3.6/test_char_stems_additive_v36.py::test_build_character_stems_does_not_mutate_input_buffer`).
- `v34.extract_speaker_embedding` / `v34.predict_age_gender`: both resample via `resample_audio`, whose `copy=False` branch (`layer_dub_v34.py:140`) only fires when `orig_sr == target_sr` (16000) -- `vocals_mono` is never 16 kHz in this pipeline (it's resampled explicitly elsewhere precisely because it isn't), so that branch is dead code for this call path. Every other `.astype(np.float32)` call site in the chain uses numpy's default `copy=True`. No aliasing found.
- Model state: WavLM-SV / wav2vec2 age-gender are both feedforward (no recurrent hidden state carried across `forward()` calls) and loaded with `.eval()`; extra inference calls before the main per-line analysis cannot leave residual state that changes a later call's output for the same input.
- RNG: the project's own convention (`UnifiedRngGuard` / `_apply_seed` in `layer_dub_v35.py`) already explicitly reseeds `random`/`numpy`/`torch` immediately before every generation call that needs determinism. `v353_char_stems.py` itself makes zero `np.random`/`random` calls. No RNG-order path found either.
- `prof.track()` (the context manager wrapping the step) is a pure wall-clock timer, no side effects.

**Conclusion**: no actual mutation/state/RNG bug was found in the code paths this environment could inspect. Given the CPU scorecard pipeline is independently documented as noisy run-to-run even without `--char-stems` (`HANDOFF.md` section 4.3: ".3 and .4 were recorded as merged with zero regressions, but the recorded numbers changed" between runs), the originally observed regression may be partly or wholly that same noise. Either way, the fix applied does not depend on pinning down one exact mechanism.

**Fix applied (`v3.5.3/layer_dub_v35.py`, CPU-verified, no GPU)**: moved the whole per-character-stems step from running BEFORE "GLOBAL PHASE 3: Dialogue Discovery / Overlap Split / Unsubtitled BG Speech" to running strictly AFTER "GLOBAL PHASE 6: Batched Scene-Context Emotion + WavLM Voice Lock + Show Dataset" (right before "GLOBAL PHASE 7: Load TTS Model(s) ONCE"). Concretely:
- Overlap hints for `build_character_stems` are now derived directly from the already-split `dialogues` list (grouping by `overlap_scene_group` for items with `split_from_dash=True`) instead of re-reading `args.dialogues` from disk and re-running `split_and_tag_overlaps` on a 1-item list a second time.
- `line_spans` now uses the finalized `dialogues` list (which includes any auto-discovered background lines by this point), not just the original subtitle cues.
- The vocals buffer passed in is `vocals_mono.copy()`, a defensive copy, so even a future change to this step (or a third-party model call this review can't fully audit, e.g. inside SpeechBrain SepFormer) cannot alias and mutate the buffer the rest of the pipeline uses.
- The whole block runs under an explicit RNG snapshot (`random`, `numpy.random`, `torch`, `torch.cuda`) taken before it and restored in a `finally`, so even a stray RNG draw inside it can never change what any later generation step in the same run draws.

**Correction made on rebase (2026-12-31) — the original version of this fix overclaimed its own guarantee**: the first draft only moved the step to run after GLOBAL PHASE 3 (dialogue discovery) and asserted that this alone made "building stems only adds files, never changes existing speech detection **or voice assignment**" true by construction. That assertion about voice assignment was false as written: `step_3_voice_lock` (the WavLM voice-lock decision) runs in GLOBAL PHASE 6, which is strictly *after* GLOBAL PHASE 3 regardless of where the char-stems step sits relative to Phase 3 alone — so a Phase-3-only reordering could not have constrained voice-lock either way, and the claim was never actually established by the code as it stood. The char-stems step has no dependency on anything computed in Phases 4–6 (it only needs `dialogues`, `vocals_mono`, the speaker-embedding/age-gender models, and the show dataset's character registry, all already available after Phase 3), so moving it to run after Phase 6 instead costs nothing and genuinely extends the by-construction, temporal-causality argument to cover voice assignment too, not just speech detection. Both the code and `HANDOFF.md` item 24's text were updated together so the written claim now matches what the code actually guarantees.

**Verified (CPU, pure Python/numpy, no GPU)**: `v3.6/test_char_stems_additive_v36.py`, 3/3 pass -- non-mutation of the stems module itself (with a synthetic buffer + deterministic stand-in embed/gender functions), the new step's source position (textually after Phase 6, before Phase 7, using `dialogues` not raw JSON, copying `vocals_mono`), and that the RNG snapshot/restore mechanism genuinely round-trips python/numpy/torch global state even when code inside the guarded block consumes draws from all three.

**Not done / still needed before item 24 can be marked fully resolved**:
- A real re-run of the party/dash CPU (or GPU) scorecard with `--char-stems 0` vs `1` to confirm `bg_0001` is kept and `party_0002` keeps its original voice. Needs a machine with `chatterbox-tts`/`demucs`/`whisperx` and the box-only party/dash clips (`B/bg_search/...`), which this environment does not have.
- `D/code/layer_dub_v35.py` (the `v3.5.3-dev` line) has the identical before-Phase-3 ordering for its own, more complete char-stems integration (it also feeds emotion/voice-fingerprint steps later in the file). It was deliberately left untouched here: `wip/char-stems` only ever modified `M/` (`v3.5.3/`), and this fix's scope is the branch it came from. The same reordering fix (to after Phase 6, not just after Phase 3) should be considered for `D/` in a follow-up before item 24 is called done for the dev line too.
- `experiments/wip_backup/v353_char_stems.py` on `wip/emotion-fusion` was checked read-only (`git show origin/wip/emotion-fusion:experiments/wip_backup/v353_char_stems.py`): it is **byte-identical** (modulo CRLF/LF) to `v3.5.3/v353_char_stems.py` -- same file, not a different/fixed variant, so it does not change or supersede the analysis above. `patch_stems.py` / `stems_wip.diff` in that same backup directory were not reviewed in this change (out of scope: they relate to wiring char-stems into the emotion-fusion branch's own integration, not to this module's internal correctness).
