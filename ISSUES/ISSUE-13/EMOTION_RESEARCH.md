# AutoDub v3.5.1 — Cross-Lingual Speech Emotion Recognition (SER) Research

**Date:** 2026-12-29  
**Goal:** Replace or augment the English-trained MSP-Dim (`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`) and SUPERB SER (`superb/hubert-large-superb-er`) detectors with a language-agnostic / cross-lingual SER stack that reliably compares **Korean source vocals** against **English dubbed vocals** on both **emotion category** and **intensity**.

---

## 1. Why Current Detectors Struggle (Root Cause)

1. **audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (Arousal / Valence / Dominance)**
   - Fine-tuned exclusively on **English** MSP-Podcast speech.
   - Exhibits a systematic **cross-lingual valence bias of ~+0.16 to +0.18 on Korean** speech relative to English dubs of the same lines (Korean prosody/phonotactics read as artificially higher valence).
   - Raw `|src_arousal - dub_arousal| <= 0.20` is tighter than the model's own cross-lingual measurement noise (~0.15–0.22 MAE across languages), causing marginal false failures even when a human hears matching intensity.
2. **superb/hubert-large-superb-er (4-class: neu, hap, ang, sad)**
   - Fine-tuned only on **English IEMOCAP** (acted studio speech, 4 classes, no fear/surprise/disgust).
   - Weak zero-shot transfer to naturalistic Korean K-drama dialogue (only 13/24 category matches on 2m09s).

---

## 2. Candidate Cross-Lingual SER Models Comparison

| Model / Family | Hub / Framework | Languages & Training Data | Label Set & Intensity | Speed (GPU, 3s utt) | VRAM (FP16) | License | Cross-Lingual Ko↔En Verdict |
|---|---|---|---|---|---|---|---|
| **emotion2vec+ large** (`emotion2vec/emotion2vec_plus_large`) | FunASR (`hub="hf"`) | Multilingual foundation model (~42,526 hrs across ZH, EN, KO, JA, DE, FR, etc.) | **9 classes** (angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown) + **1024-d utterance emotion embedding** + softmax confidence (intensity proxy) | ~35–55 ms | ~1.2 GB | MIT (FunASR) | **Top #1 Candidate.** Universal speech-emotion space; both 9-class probabilities AND language-agnostic utterance embeddings. |
| **SenseVoiceSmall** (`FunAudioLLM/SenseVoiceSmall`) | FunASR (`hub="hf"`) | **400,000+ hrs** explicitly trained on **5 core languages: KO, EN, ZH, YUE, JA** | **7 emotion tags** (HAPPY, SAD, ANGRY, NEUTRAL, FEARFUL, DISGUSTED, SURPRISED) + **audio event tags** (Laughter, Cry, Sigh, Applause) | ~15–25 ms (non-AR, 15x faster than Whisper) | ~0.9 GB | FunASR Model License v1.1 (commercial OK) | **Top #2 Candidate.** Native Korean + English training eliminates language shift; ultra-fast; bonus non-verbal event detection. |
| **WavLM-Large MSP-Dim (SAILER / Vox-Profile)** (`tiantiaf/wavlm-large-msp-podcast-emotion-dim`) | HuggingFace / `vox-profile` | INTERSPEECH 2025 SER Challenge **#1 winning recipe** (WavLM-Large on MSP-Podcast, speech-only) | **Continuous 0–1 Arousal (intensity), Valence, Dominance** | ~40–60 ms | ~1.3 GB | Apache-2.0 / Research | **Top #3 Candidate.** Best-in-class continuous intensity (Arousal/Dominance); requires per-language z-score/quantile calibration for Ko↔En. |
| **WavLM-Large Odyssey Multi-Attr** (`3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes`) | HuggingFace | Odyssey 2024 SER Challenge baseline on MSP-Podcast | Continuous Arousal, Valence, Dominance | ~40–60 ms | ~1.3 GB | MIT/Apache | Strong dimensional baseline, superseded by IS2025 SAILER (`tiantiaf`). |
| **Whisper-Large-v3 SER** (`firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3`) | HuggingFace `transformers` | Fine-tuned on RAVDESS, SAVEE, TESS, URDU (mostly acted English/Urdu) | 7–8 acted categories (no intensity) | ~90–140 ms | ~3.1 GB | Apache-2.0 | **Not recommended for primary.** Small acted corpus overfits to studio English/Urdu; heavier VRAM than emotion2vec+. |
| **Qwen2-Audio-7B-Instruct / Qwen2.5-Omni-7B** | HuggingFace / vLLM | Large multimodal audio-LLM (multilingual, incl. KO & EN) | Free-form emotion + intensity (1–5) + tone description | ~400–900 ms | ~15–16 GB (FP16) / ~6 GB (AWQ) | Apache-2.0 | **Offline judge only.** Too heavy to co-reside alongside Chatterbox + Qwen2.5-7B-AWQ on 24 GB GPUs; useful only as an optional 2nd-pass audit on 48 GB GPUs. |

---

## 3. Better Cross-Lingual Emotion Comparison Metric

Raw feature deltas between Korean and English fail because different languages have different baseline pitch, cadence, and valence priors. Instead, we define a **Shared-Space Calibrated Emotion Metric**:

1. **Shared Categorical Distribution Match (`emo_cat_sim`)** — using `emotion2vec+ large` (9-class softmax) + `SenseVoiceSmall` (tag):
   - Compute cosine similarity between the 9-class probability vectors `p_ko` and `p_en` (excluding `unknown`), plus **Top-1 / Top-2 agreement** and **polarity-group agreement** (`negative_high={angry, fearful, disgusted}`, `negative_low={sad}`, `positive={happy, surprised}`, `neutral={neutral, other}`).
2. **Shared Emotion-Embedding Similarity (`e2v_emb_cos`)**:
   - Extract L2-normalized utterance-level embeddings from `emotion2vec+ large` (`granularity="utterance"`).
   - Apply **per-language mean-centering (CORAL / center-alignment)** across the episode's Korean lines and English lines:
     `e_ko' = norm(e_ko - mu_ko)`, `e_en' = norm(e_en - mu_en)`.
   - This removes the constant Korean-vs-English domain shift vector while preserving line-to-line emotional contrast!
3. **Per-Language / Per-Speaker Calibrated Intensity Match (`intensity_delta`)**:
   - Compute continuous intensity `I = 0.65 * arousal + 0.35 * rms_energy_z` (using `WavLM-Large MSP-Dim` or `audeering` arousal + local vocal energy).
   - Standardize within each language across the episode (z-score or percentile rank: `z_ko = (I_ko - mu_ko) / std_ko`, `z_en = (I_en - mu_en) / std_en`).
   - A line passes intensity if `|z_ko - z_en| <= 0.85` (or raw directional-debiased arousal delta `<= 0.22`), directly answering: *"Is this English line as intense relative to the speaker's normal voice as the Korean line was?"*
4. **Combined Pass Criterion ("Same Emotion & Similar Intensity")**:
   - `PASS` if **Intensity Matches** AND (**emotion2vec+/SenseVoice category or polarity group matches** OR **centered emotion-embedding cosine >= 0.65**).

---

## 4. Top 3 Selected for Phase C GPU POC

1. **`emotion2vec/emotion2vec_plus_large`** (FunASR, `hub="hf"`) — primary categorical + shared embedding space.
2. **`FunAudioLLM/SenseVoiceSmall`** (FunASR, `hub="hf"`) — native Ko+En 5-language emotion & audio event tagger.
3. **`tiantiaf/wavlm-large-msp-podcast-emotion-dim`** (or `audeering` baseline side-by-side) — continuous dimensional intensity (Arousal/Valence/Dominance) with per-language z-score calibration.

All three fit easily in <3.5 GB combined VRAM and run in <150 ms/line total, making them viable for both **online take selection** and **final scorecard evaluation** on RTX 4090 / A40.
