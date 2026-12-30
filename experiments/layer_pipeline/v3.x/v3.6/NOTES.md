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
