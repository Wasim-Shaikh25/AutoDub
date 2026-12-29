# AutoDub Speed & Single-GPU Threading Deep Research

**Date:** December 29, 2026  
**Scope:** Code audit of `runpod_layer_v35/` + external benchmarks & architecture research (zero GPU spend).  
**Target:** Full 64-min Korean→English episode in **< 30 min on ONE GPU**, while preserving **v3.2-level timing/meaning/voices + v3.5 emotion**, **zero time-stretching/pitch-shifting**, and **Wasim's silence-chunked section-parallel backbone + frozen step-wise ledger**.  
**Budget target:** 12 × 60-min episodes for **< $2 total** (~$0.167/episode) on RunPod.

---

## 1. Executive Summary

- **Why v3.5 takes ~161 min/episode (25.8 min for a 10-min slice) and why 4 threads only gave 1.22×:**
  1. **Coarse mutex locks serialize `batch_size=1` GPU calls.** In `layer_dub_v35.py:536-541`, `tts_lock`, `llm_lock`, `asr_lock`, `aux_lock`, and `emb_lock` force all 4 worker threads to queue behind a single unbatched forward pass. On `2m09s`, `l3_tts_synth` averaged **2,449 ms/call** at N=1, **4,848 ms/call** at N=2, and **5,706 ms/call** at N=4 (reaching **7,641 ms/call** on `ep10m_t4`). `l3_llm_judge_batch` jumped from **2,923 ms/call** (N=1) to **6,531 ms/call** (N=4).
  2. **Stock Chatterbox is ~4–10× slower than necessary.** `synth_tts_v35()` (`layer_dub_v35.py:193-203`) passes `audio_prompt_path=prompt_path` on **every single call** (354 calls for ~5–15 locked voices), re-computing speaker conditionals each time. Stock `resemble-ai/chatterbox` also runs T3 (0.5B Llama) through HF `transformers` with CPU-GPU syncs and disabled SDPA (`resemble-ai/chatterbox#127`), giving ~25–32 it/s (RTF ~1.0) instead of 100–155 it/s with CUDA graphs or >10× batched throughput with `chatterbox-vllm`.
  3. **Qwen2.5-7B-Instruct runs unbatched in FP16 via HF `AutoModelForCausalLM.generate()`** (`layer_dub_v34.py:986,1013`). It consumes **~14.5 GB VRAM** alone and executes ~343 sequential calls per 10 min (~2,200 calls/episode) at ~30–40 tok/s, instead of **800–2,000+ tok/s** with **vLLM + 4-bit AWQ** continuous batching.
  4. **Global stages alone project to ~24.8 min/episode** (`scene_emotion_batch` 9.6 min + `voice_analysis_source` 8.4 min at 27.4% GPU + `demucs_separation` 3.8 min at 28.5% GPU), almost exhausting the 30-min budget before L3 TTS even begins.
  5. **Excessive takes per line:** `ep10m_t4` ran **354 TTS calls for 128 lines (2.77 calls/line)** plus **166 rewrite + 166 judge LLM calls**.

- **Can we hit < 30 min/episode AND < $2 for 12 episodes on ONE GPU?**
  - **Yes — both goals are achievable simultaneously without dropping quality or abandoning Chatterbox.**
  - **Path A (Zero-compromise quality, per-line CFG & exaggeration preserved):** vLLM (`Qwen2.5-7B-Instruct-AWQ`) + `rsxdalv/chatterbox` CUDA graphs + cached `prepare_conditionals` + cross-section batched queues + batched source analysis & back-ASR + calibrated first-pass syllable budgeting → **~14–17 min/episode on RTX 4090** (**$0.08–$0.10/ep**, **$0.95–$1.16 for 12 episodes** on RunPod Community Cloud at $0.34/hr) or **~17–21 min/episode on A40** (**$0.10–$0.12/ep** Community, **$0.17–$0.21/ep** Secure).
  - **Path B (Maximum speed via `chatterbox-vllm` batched B=16–32, fixed CFG scale):** → **~10–13 min/episode on RTX 4090** (**$0.06–$0.08/ep**, **$0.72–$0.96 for 12 episodes**) or **~13–16 min/episode on A40** (**$1.53–$1.89 for 12 episodes even on Secure Cloud**).
  - **VRAM bonus:** Replacing FP16 Qwen2.5-7B (~14.5 GB) with 4-bit AWQ (~4.5 GB + 2.7 GB KV cache) drops peak L3 VRAM from **22.2 GB → ~15.5–16.5 GB**, unlocking cheap **24 GB RTX 4090 ($0.34/hr) and RTX 3090 ($0.22/hr)** pods.

---

## 2. Measured Bottleneck Breakdown (Code & Profile Audit)

From `out/speed_profile_v35_ep10m_t4.json` (10-min slice, 128 lines, 9 silence sections, A40 48GB, N=4 threads) and `2m09s` scaling runs:

### 2.1 Thread Scaling Evidence (`2m09s` clip, 24 lines)

| Run | Total Wall | GPU Mean / p90 | Peak VRAM | `l3_tts_synth` (calls @ avg) | `l3_llm_judge` (calls @ avg) | `l3_llm_rewrite` (calls @ avg) |
|---|---:|---:|---:|---:|---:|---:|
| `2m09s_seq` (N=1) | 751.0 s* | 36.6% / 96% | 22.1 GB | 203.3 s (83 @ **2,449 ms**) | 105.2 s (36 @ **2,923 ms**) | 55.0 s (36 @ **1,527 ms**) |
| `2m09s_t2` (N=2) | 468.5 s | 58.4% / 96% | 21.9 GB | 363.6 s (75 @ **4,848 ms**) | 206.6 s (40 @ **5,166 ms**) | 113.7 s (40 @ **2,842 ms**) |
| `2m09s_t4` (N=4) | 430.0 s | 55.7% / 96% | 22.0 GB | 433.7 s (76 @ **5,706 ms**) | 160.6 s (31 @ **5,180 ms**) | 92.9 s (31 @ **2,997 ms**) |
| `ep10m_t4` (N=4) | **1,545.8 s** | 66.0% / 96% | 22.2 GB | 2,705.0 s (354 @ **7,641 ms**) | 1,084.1 s (166 @ **6,531 ms**) | 658.9 s (166 @ **3,969 ms**) |

*Note: `2m09s_seq` included a one-time 130.1 s `anchor_load_and_analysis` + cold model download; excluding that, L3 wall time dropped only ~1.22× from N=1 to N=4 because `avg_ms` inside `prof.track()` inflated 2.3–3.1× from lock contention.*

### 2.2 Full 64-Min Episode Projection from `ep10m_t4` (×6.4 scale, ~820 lines, ~58 sections)

| Stage | 10-min Measured | Mean GPU % | 64-min Projected | Share of Episode | Root Cause |
|---|---:|---:|---:|---:|---|
| **Global: `scene_emotion_batch`** | 90.1 s | 94.3% | **9.6 min** | 5.9% | Sequential HF `generate()` in chunks of 12 lines |
| **Global: `voice_analysis_source`** | 78.4 s | **27.4%** | **8.4 min** | 5.1% | Unbatched per-line Wav2Vec2/SER/ECAPA/F0 loop |
| **Global: `demucs_separation`** | 35.6 s | **28.5%** | **3.8 min** | 2.3% | Default Demucs CLI/chunk settings |
| **Global: loads + clustering + names + bg** | 58.6 s | 0–36% | **3.0 min** | 1.8% | Model loads fixed (~37 s); name map uses HF LLM |
| **L3: `l3_tts_synth` (354 calls)** | ~770 s wall* | 69.4% | **~82.1 min** | **50.3%** | Stock Chatterbox B=1 + re-extracting prompt WAV + 2.77 takes/line |
| **L3: `l3_llm_judge_batch` (166 calls)** | ~310 s wall* | 89.6% | **~33.1 min** | **20.3%** | Unbatched HF Qwen2.5-7B FP16 behind `llm_lock` |
| **L3: `l3_llm_rewrite` (166 calls)** | ~188 s wall* | ~88% | **~20.1 min** | **12.3%** | Unbatched HF Qwen2.5-7B FP16 behind `llm_lock` |
| **L3: `l3_utmos_and_emo` + `post_analysis`** | ~49 s wall* | 35.8% | **~5.2 min** | 3.2% | Unbatched UTMOS + audeering + SER |
| **L3: `l3_back_asr` (354 calls)** | ~19 s wall* | ~40% | **~2.0 min** | 1.2% | Single-clip Whisper behind `asr_lock` |
| **Total** | **1,545.8 s (25.8m)** | 66.0% | **~163 min** | **100%** | **93.6% of L3 is unbatched TTS + unbatched LLM** |

*Approximate wall-clock share of the 1,300 s L3 phase across 4 contended threads.*

---

## 3. Deep Research Findings (With Sources)

### 3.1 Chatterbox TTS Throughput & Optimization

1. **Why stock Chatterbox is slow ([resemble-ai/chatterbox#127](https://github.com/resemble-ai/chatterbox/issues/127)):**
   - Chatterbox's T3 acoustic token generator is a **0.5B Llama** model run via Hugging Face `transformers`. Contributor `rsxdalv` documented that stock inference has excessive **CPU–GPU synchronization** per decode step, disables PyTorch **SDPA** due to unused layer modifications and `output_hidden_states=True`, and re-extracts speaker embeddings & mel conditionals whenever `audio_prompt_path` is passed to `model.generate()`.
2. **Fix 1 — Cache `prepare_conditionals()` per locked character voice (Zero risk, 15–25% immediate speedup):**
   - In `layer_dub_v35.py:193-203`, `audio_prompt_path=prompt_path` is passed on every call. Calling `model.prepare_conditionals(prompt_path, exaggeration=...)` **once per `(character_id, emotion_style)`** (~5–15 characters × up to 6 styles) and storing `conds` in a dict eliminates redundant disk I/O, resampling, S3Gen mel encoding, and VoiceEncoder passes on 354+ calls.
3. **Fix 2 — CUDA Graphs & Strided `torch.compile` ([rsxdalv/chatterbox `faster`](https://github.com/rsxdalv/chatterbox/blob/faster/README.md) & [r/LocalLLaMA 155it/s](https://www.reddit.com/r/LocalLLaMA/comments/1mza0wy/made_chatterbox_tts_a_bit_faster_again_on_cuda/)):**
   - Removes SDPA blockers and uses `cudagraphs-strided` / `inductor-strided` (`stride_length=4`) to reach **103–155 it/s on RTX 3090** (vs ~25–32 it/s stock — **3.5–5× unbatched speedup** with **zero quality loss** and full per-request `cfg_weight` & `exaggeration`).
   - [Moodo420 drop-in CUDA graph gist](https://gist.githubusercontent.com/Moodo420/bd9cf1442723019bad57993ea52a490c/raw/39dfec3ffad10327e6e7f8aba3d2e7dd9c6ca193/README.md): even a single-file `torch.cuda.CUDAGraph` replay (no Triton, no `torch.compile`) doubled T3 sampling from **~32 it/s → 65–71 it/s** on RTX 3090 with identical ear-tested output.
   - GigaGPU's optimized FP16 benchmark ([gigagpu.com/tts-latency-benchmarks](https://gigagpu.com/tts-latency-benchmarks/)) measures Chatterbox 0.5B at **RTF 0.08 on RTX 3090** and **0.05 on RTX 5090** (~2–3 GB VRAM), confirming stock AutoDub's RTF ~1.0 leaves **5–10×** on the table.
4. **Fix 3 — Batched Chatterbox on vLLM ([randombk/chatterbox-vllm](https://github.com/randombk/chatterbox-vllm)):**
   - Ports Chatterbox T3 onto vLLM's paged KV-cache & continuous batching engine: **~4× speedup unbatched, >10× speedup with batching** (`benchmark.py` runs **batch=15 on 8 GB, batch=40 on 16 GB, batch=80 on 24 GB**).
   - **Honest caveats:** (a) `cfg_weight` cannot vary per request — it is fixed per engine via `CHATTERBOX_CFG_SCALE` (`exaggeration` IS per-request); (b) pinned to vLLM `0.9.2` internal APIs ([vllm-project/vllm#21989](https://github.com/vllm-project/vllm/issues/21989)); (c) learned speech positional embeddings are not applied (minimal audible impact per author, must A/B verify on `2m09s`).
5. **Fix 4 — Chatterbox-Turbo (350M) ([ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo)):**
   - Streamlined 350M backbone + **distilled 1-step mel decoder** (down from 10 steps) + native paralinguistic tags (`[laugh]`, `[chuckle]`, `[cough]`), sub-200ms latency, lower VRAM. Previously OOM'd in v3.5 only because FP16 Qwen2.5-7B took 14.5 GB; with AWQ (~4.5 GB), Turbo (~1.5 GB) + Full (~2.5 GB) both fit easily on 24 GB.

### 3.2 Alternative Expressive Voice-Cloning TTS Models Compared

| Model | Params / VRAM (FP16) | GPU RTF (single stream) | Zero-Shot Cloning | Emotion Control | Batching / Speedup Path | Verdict for AutoDub |
|---|---|---:|---|---|---|---|
| **Chatterbox Full (optimized)** | 500M / ~2.5–3 GB | **0.08–0.20** (3090/4090 w/ CUDA graphs) | Yes (wav only, no transcript) | **Yes** (`exaggeration`, `cfg_weight`, emotional anchors) | `rsxdalv` CUDA graphs (4–5×) or `chatterbox-vllm` (>10× batched) | **Keep as primary.** Already proven on v3.2/v3.5; massive untapped speedup. |
| **Chatterbox-Turbo** | 350M / ~1.5–2 GB | **~0.04–0.08** (1-step decoder) | Yes (wav only) | Paralinguistic tags (`[laugh]`, `[cough]`), no `cfg`/`exag` | Native fast 1-step decoder | **Great for timing-draft takes** (or fast neutral lines); final emotional take on Full. |
| **IndexTTS2 / 2.5** ([arXiv:2506.21619](https://arxiv.org/abs/2506.21619), [Faster IndexTTS-2](https://arxiv.org/abs/2607.21042)) | ~1.5B / 6–8 GB | **0.89** default, **0.64** batch=2 ([indextts2-studio](https://github.com/lfandrh/indextts2-studio)); faster w/ TRT-LLM | Yes (wav only) | **Best-in-class** disentangled emotion + **native exact duration control** | Batching + TensorRT-LLM (Faster IndexTTS-2) | **Strongest Phase-2 upgrade** because native duration control could cut takes/line to ~1.0–1.2, offsetting higher RTF. |
| **CosyVoice2 / 3** ([arXiv:2412.10117](https://arxiv.org/abs/2412.10117), [FastCosyVoice](https://github.com/Brakanier/FastCosyVoice)) | ~0.5–1B / 8–12 GB | **0.93** basic → **0.44** (FP16+TRT Flow+compile on 3090) | Yes (wav + transcript) | **Yes** (natural-language emotion instructions) | TRT-LLM + Flow TRT | Good quality & emotion, but slower than optimized Chatterbox and heavier VRAM (8–12 GB). |
| **F5-TTS** ([gigagpu.com](https://gigagpu.com/tts-latency-benchmarks/)) | 336M / ~2 GB | **0.10** (3090), **0.07** (5090) | Yes (wav + transcript) | **Weak** (flat/neutral reading; lacks fine emotion tags) | Native batching | Fast, but **reject for AutoDub** — fails Wasim's emotional range requirement. |
| **Fish Speech / OpenAudio S1** | ~0.5–4B / 4–8 GB | ~0.15–0.30 (compiled) | Yes | Good (emotion markers in S1) | `torch.compile` / SGLang | Viable alternative, but requires re-tuning all anchors/scoring; no speed win over `chatterbox-vllm`. |
| **Orpheus (3B)** ([dograh.com](https://www.dograh.com/hub/blogs/kokoro-vs-orpheus)) | 3B (Llama 3.2) / 6–8 GB | ~0.25–0.50 (18× Kokoro compute) | Yes | Yes (emotion tags) | vLLM native | Too compute-heavy (3B) vs 0.5B Chatterbox; Meta Llama license. |
| **XTTS-v2** ([gigagpu.com](https://gigagpu.com/coqui-xtts-v2-on-rtx-3090-benchmark/)) | ~450M / 4–6 GB | **0.18** (3090), **0.12** (5090) | Yes (wav only) | Limited (anchor-only) | Streaming | Older quality, CPML non-commercial license, slower than optimized Chatterbox. |
| **Kokoro / StyleTTS2** ([gigagpu.com](https://gigagpu.com/tts-latency-benchmarks/)) | 82M / 0.5 GB | **0.02** (3090), **0.01** (5090) | **No** zero-shot cloning | **No** per-line emotion control | 22–42 req/s | **Reject as final voice** (no cloning/emotion). |

**Recommendation:** **Stay on Chatterbox** now and unlock its **4–10× speedups** (conditional caching + CUDA graphs / `chatterbox-vllm`). Evaluate **IndexTTS2 (with Faster IndexTTS-2 TRT-LLM)** as a Phase-2 upgrade specifically for its **native autoregressive duration control**.

---

### 3.3 LLM Serving (vLLM / SGLang + Quantization + Call Collapsing)

1. **vLLM Continuous Batching vs HF `model.generate()`:**
   - Verified benchmark ([dev.to/qaisermehdi](https://dev.to/qaisermehdi/rtx-4090-l40s-and-h100-pcie-on-vllm-which-one-is-cheapest-depends-on-your-answer-time-1pim), Qwen2.5-7B-Instruct, 512 in / 256 out):
     - **RTX 4090:** **60 tok/s** (c=1) → **800 tok/s** (c=16) → **1,959 tok/s** (c=64) → **2,284 tok/s** (c=256).
     - **L40S:** **54 tok/s** (c=1) → **744 tok/s** (c=16) → **1,790 tok/s** (c=64) → **2,986 tok/s** (c=256).
     - **H100 PCIe:** **104 tok/s** (c=1) → **1,416 tok/s** (c=16) → **3,605 tok/s** (c=64) → **5,336 tok/s** (c=256).
   - AutoDub currently runs ~2,200 LLM calls per 64-min episode (~400K output tokens), taking **~63 min/episode** on HF `generate()`. On **vLLM at concurrency 16–32 (~800–1,200 tok/s)** plus call collapsing & reduced takes, total LLM time drops to **~2.0–3.5 min/episode (~20× speedup)**.
2. **Quantization — Use 4-bit AWQ, NEVER uncalibrated FP8 KV-cache:**
   - Verified benchmark ([InferonAI vLLM 0.34.0 on RTX 4090](https://x.com/inferonai/status/2126226105791094888), Qwen2.5-7B-Instruct, 1,319 GSM8K problems):
     - Default BF16: **6,027 tok/s**, **89.5%** accuracy, ~14.5 GB weights.
     - **4-bit AWQ (`Qwen/Qwen2.5-7B-Instruct-AWQ`):** **6,558 tok/s (+8.6%)**, **87.8%** accuracy, **~4.5 GB weights** (**saves ~10 GB VRAM**).
     - **WARNING — `--kv-cache-dtype fp8` without calibrated scales:** **6.3% accuracy** (repetition loops, broken numbers, role-token leaks). **Never enable uncalibrated FP8 KV cache.**
3. **Collapsing LLM Calls & Prefix Caching:**
   - Enable `--enable-prefix-caching`: every `llm_judge_meaning` and `generate_graded_rewrites` call shares the same ~250-token rules prefix, eliminating redundant prefill on >2,000 calls/episode.
   - Send all 58 sections' `scene_emotion_batch` prompts concurrently to vLLM (c=16–32) → **9.6 min drops to ~20 seconds**.
   - Collapse rewrite + invariant self-check so the independent meaning judge only runs on candidates passing deterministic invariant checks. With vLLM + AWQ 7B already down to ~2–3 min/episode, keep **Qwen2.5-7B-Instruct-AWQ** (rather than risking quality drop on a 3B judge).
4. **Co-locating vLLM + TTS + Whisper on ONE GPU:**
   - Run vLLM with `--model Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq_marlin --max-model-len 4096 --enable-prefix-caching --gpu-memory-utilization 0.28` (6.7 GB on 24 GB GPU; or `0.18` = 8.6 GB on 48 GB GPU). Leaves **17+ GB free on 24 GB** for Chatterbox (~3–6 GB) + Whisper (~2.2 GB) + Aux (~3.5 GB).

---

### 3.4 Single-GPU Concurrency Done Right (Keeping Wasim's Method as the Backbone)

- **Why 4 Python threads only gave 1.22×:** `batch_size=1` behind `tts_lock` / `llm_lock` cannot combine work across threads; 3 threads sit idle waiting on the lock while 1 thread under-utilizes the GPU.
- **Cross-Section Dynamic Batching (Producer/Consumer Queues) — preserves Wasim's 4 steps 100%:**
  1. **Chunking (Wasim Step 1):** Split episode at VAD+SRT silence boundaries into timestamped sections `S0..S57`.
  2. **Section Workers (Wasim Step 2):** Spawn N=8–16 lightweight Python section worker threads (zero per-worker model copies). Each walks its lines through the **step-wise frozen ledger**.
  3. **3 Dedicated GPU Batcher Queues (separate OS processes + NVIDIA MPS):**
     - **`LLM_QUEUE`** → local vLLM server process (continuous batching c=16–32, zero Python GIL contention).
     - **`TTS_QUEUE`** → dedicated TTS batcher process collecting pending lines across all active sections for 15–30 ms (Path B: `chatterbox-vllm` B=16–32; Path A: 2× `rsxdalv/chatterbox` CUDA-graph workers via **NVIDIA MPS** to overlap T3 decode + S3Gen vocoding and push SM util from ~55% → ~90%).
     - **`VERIFY_QUEUE`** → dedicated verification batcher running `faster-whisper` (`BatchedInferencePipeline`, FP16, B=16) + batched UTMOS/audeering/SER (B=16) concurrently while TTS/LLM run.
  4. **Section Stacking & Global Stitch (Wasim Steps 3–4):** Each section worker stacks passed lines onto its section background WAV on CPU, then the main thread stitches all sections at exact timestamps and runs one final cross-check.
- **NVIDIA MPS & Multiprocessing vs Python GIL:** Per [NVIDIA MPS Architecture Docs](https://docs.nvidia.com/deploy/mps/architecture.html) and [arXiv:2110.00459](https://ar5iv.labs.arxiv.org/html/2110.00459), separate OS processes bypass the Python GIL and NVIDIA MPS (`nvidia-cuda-mps-control -d`) lets vLLM, Chatterbox, and Whisper/Aux kernels spatially co-execute on SMs simultaneously.
- **Dynamic Batch Sizing by VRAM (NOT RAM-aware chunking):** Audio chunking stays strictly silence-based (honoring Wasim's *no RAM-aware chunking* rule). Only the GPU queue batch caps scale once at startup from `torch.cuda.get_device_properties(0).total_memory` (24 GB → `vllm_util=0.28, tts_batch=16`; 48 GB → `vllm_util=0.18, tts_batch=32`).

---

### 3.5 Other High-Impact Wins

1. **Pre-TTS Per-Speaker Syllable Calibration → Cut Takes/Line from 2.77 → ~1.5:** `anchors[key]['syl_rate']` is already computed (`layer_dub_v35.py:166`), yet `cand0` still synthesizes raw `ref_text` even when it is >18% over budget. Skipping doomed `cand0` calls and accepting first-pass takes within `|end_delta_ms| <= 180 ms` when all gates pass cuts TTS + back-ASR + UTMOS volume by **~40–45%**.
2. **Batch `voice_analysis_source` (8.4 min → ~1.0 min/episode):** Currently runs at **27.4% GPU** looping 1 clip at a time. Batching Wav2Vec2/SER/ECAPA at B=32 gives a **6–8× speedup** with identical outputs.
3. **Batched `faster-whisper` with FP16 (avoid pure `int8` speech drops):** Use `BatchedInferencePipeline` (B=16) with `compute_type='float16'`. Per [dev.to/prime619](https://dev.to/prime619/faster-whisper-int8-dropped-up-to-60-s-of-speech-float32-didnt-4nba), pure `int8` can drop quiet speech segments, whereas `float16` takes only ~2.2 GB VRAM for `large-v3-turbo` and runs at full Tensor Core speed.
4. **Demucs once globally (`htdemucs`, FP16, `--two-stems=vocals`):** ~2.5–3.0 min/episode, then unload Demucs before L3 to free ~1.5 GB VRAM.

---

## 4. Ranked Plan of Concrete Changes

| Rank | Change | Expected Speedup (on stage) | Episode Time Saved | Quality Risk | Effort | Fits Wasim's Method? |
|---:|---|---|---:|---|---|---|
| **1** | **Replace HF Qwen2.5-7B FP16 with vLLM (`Qwen2.5-7B-Instruct-AWQ`, `awq_marlin`, prefix caching, `gpu_memory_utilization=0.25–0.30`) + async concurrent calls** | **15–25×** on all LLM stages (63 min → ~3 min); frees ~10 GB VRAM | **~60 min** | **Very low** (AWQ GSM8K 87.8% vs 89.5% BF16; no FP8 KV cache) | Medium (1 day) | 100% — section threads call local vLLM HTTP API; frozen ledger unchanged. |
| **2A** | **Chatterbox: cache `prepare_conditionals()` per locked `(character, style)` + `rsxdalv/chatterbox` CUDA graphs (`cudagraphs-strided`)** | **4–5×** on TTS (82 min → ~17–20 min) | **~62 min** | **Zero** (exact same weights, full per-line CFG & exaggeration) | Low–Medium (0.5–1 day) | 100% — drop-in inside TTS worker. |
| **2B** | *(Alternative/Upgrade to 2A)* **`randombk/chatterbox-vllm` cross-section batched TTS (B=16–32)** | **8–12×** on TTS (82 min → ~7–10 min) | **~73 min** | **Low–Medium** (fixed CFG per engine; skip learned pos emb — must A/B test on `2m09s`) | Medium (1–1.5 days) | 100% — cross-section `TTS_QUEUE` batches across sections while keeping per-section stacking. |
| **3** | **Cross-section Producer/Consumer GPU Queues + NVIDIA MPS (separate vLLM, TTS, Verify processes)** | **1.5–2.0×** wall-time overlap; GPU util 66% → **85–95%** | **~10–15 min** (overlaps LLM + Verify under TTS) | **Zero** (deterministic per-line seeds preserved) | Medium (1 day) | 100% — preserves silence-bounded sections, per-section stacking, exact timestamps, frozen ledger. |
| **4** | **Pre-TTS per-speaker syllable calibration + smarter first-pass acceptance (takes/line 2.77 → ~1.5)** | **1.7–1.8×** fewer TTS + back-ASR + UTMOS calls | **~8–12 min** (after #2) | **Low** (keeps exact ref when syllable budget fits) | Low (0.5 day) | 100% — uses existing `anchors[key]['syl_rate']`. |
| **5** | **Batch `voice_analysis_source`, `l3_utmos_and_emo`, and `l3_back_asr` (B=16–32)** | **6–8×** on global voice analysis (8.4 min → 1.0 min) & 4× on aux/back-ASR | **~10 min** | **Zero** (mathematically identical) | Low (0.5 day) | 100% — global step still runs once. |
| **6** | **GPU Switch: RunPod Community RTX 4090 ($0.34/hr) or RTX 3090 ($0.22/hr) instead of Secure A40 ($0.59/hr)** | **1.3–1.4×** faster on 4090 vs A40 + **42–63% cheaper/hr** | **~3–4 min** + **~60% cost cut** | **Zero** (AWQ drops VRAM to ~16 GB, fitting 24 GB easily) | Trivial (config) | 100% — strictly single GPU. |
| **7** | *(Optional Phase 2)* **Hybrid Chatterbox-Turbo (350M) timing drafts + Full final, OR IndexTTS2 (Faster IndexTTS-2 TRT-LLM)** | **1.3–1.6×** extra on TTS | **~3–5 min** | **Low–Medium** (verify Turbo timing correlation; IndexTTS2 needs full re-eval) | Medium–High | 100% — pluggable TTS backend. |

---

## 5. Projected Full-Episode (64-Min) Time & Cost

RunPod pricing verified from [blurstudio.ai/knowledge/runpod-pricing](https://www.blurstudio.ai/knowledge/runpod-pricing) (Oct 2026 RunPod rates):

| GPU (VRAM) | Community $/hr | Secure $/hr | Baseline v3.5 Time / 12-ep Cost | **Path A (CUDA-Graph CB + vLLM AWQ)** Time / 12-ep Cost | **Path B (`chatterbox-vllm` B=24 + vLLM AWQ)** Time / 12-ep Cost |
|---|---:|---:|---|---|---|
| **RTX 3090** (24 GB) | **$0.22** | $0.50 | OOM (22.2 GB tight) | ~20–24 min / **$0.88–$1.06** (Comm) | ~14–17 min / **$0.62–$0.75** (Comm) |
| **RTX 4090** (24 GB) | **$0.34** | $0.89 | OOM (22.2 GB tight) | **~14–17 min** / **$0.95–$1.16** (Comm) | **~10–13 min** / **$0.68–$0.88** (Comm) |
| **RTX A6000** (48 GB) | **$0.33** | $0.59 | ~163 min / $10.76 (Comm) | ~17–21 min / **$1.12–$1.39** (Comm) | ~13–16 min / **$0.86–$1.06** (Comm) |
| **A40** (48 GB) | **$0.35** | $0.59 | ~163 min / $11.41–$19.23 | ~17–21 min / **$1.19–$1.47** (Comm) · $2.01–$2.48 (Sec) | ~13–16 min / **$0.91–$1.12** (Comm) · **$1.53–$1.89** (Sec) |
| **RTX 5090** (32 GB) | $0.69 | $1.19 | ~105 min / $14.49 (Comm) | ~10–13 min / $1.38–$1.79 (Comm) | ~7–10 min / **$0.97–$1.38** (Comm) |
| **L40S** (48 GB) | $0.79 | $1.09 | ~110 min / $17.38 (Comm) | ~12–15 min / $1.90–$2.37 (Comm) | ~9–11 min / **$1.42–$1.74** (Comm) |
| **H100 PCIe** (80 GB) | $1.99 | $2.89 | ~80 min / $31.84 (Comm) | ~8–10 min / $3.18–$3.98 (Comm) | ~6–8 min / $2.39–$3.18 (Comm) |

**Sweet spot:** **RTX 4090 Community Cloud ($0.34/hr)** or **A40/A6000 Community Cloud ($0.33–$0.35/hr)**:
- **Both Path A and Path B beat `< 30 min/episode` (10–17 min) AND `< $2 for 12 episodes` ($0.68–$1.47).**
- If **Secure Cloud** is required for reliability, **A40 Secure ($0.59/hr)** hits **~$1.53–$1.89 for 12 episodes** on Path B, or **~$2.01–$2.48** on Path A (+$0.50 total across 12 episodes for guaranteed Secure Cloud + 100% per-line CFG).
- **H100 PCIe is never cost-optimal** (3–4× pricier per episode for only ~1.6× faster wall time, matching [Qaiser Mehdi's vLLM benchmark](https://dev.to/qaisermehdi/rtx-4090-l40s-and-h100-pcie-on-vllm-which-one-is-cheapest-depends-on-your-answer-time-1pim)).

---

## 6. Recommended Single-GPU Architecture (Wasim's Method + Cross-Section Batching)

```text
================================================================================
                        SINGLE GPU (RTX 4090 24GB or A40 48GB)
                      NVIDIA MPS Enabled (nvidia-cuda-mps-control -d)
================================================================================

[GLOBAL PHASE — RUNS ONCE PER EPISODE]
  1. Demucs (htdemucs, FP16, --two-stems=vocals) ──► vocals.wav + no_vocals.wav
     (Unload Demucs after step 1 to free ~1.5 GB VRAM)
  2. Source ASR (if no SRT: faster-whisper large-v3-turbo, FP16, batched B=16)
  3. Batched Source Voice Analysis (Wav2Vec2/SER/ECAPA/F0, B=32) ──► ~1.0 min
  4. Global Speaker Clustering & Voice Lock + Pre-compute Chatterbox Conditionals
     (model.prepare_conditionals() ONCE per locked character × emotion style)
  5. Global Scene Emotion + Name Pronunciation Map ──► concurrent vLLM (c=16) (~20s)
  6. WASIM STEP 1: Split at VAD+SRT silence boundaries ──► Sections S0 .. S57
     Initialize Step-Wise FROZEN LEDGER (Steps 1–4 locked per dialogue_id)

--------------------------------------------------------------------------------
[L3 SECTION-PARALLEL PHASE — WASIM STEP 2 + CROSS-SECTION BATCHED GPU QUEUES]

   Section Worker Pool (N = 8..16 lightweight Python threads, 1 section each)
   ┌──────────┐  ┌──────────┐  ┌──────────┐       ┌───────────┐
   │ Worker   │  │ Worker   │  │ Worker   │  ...  │ Worker    │
   │ Section0 │  │ Section1 │  │ Section2 │       │ Section57 │
   └────┬─────┘  └────┬─────┘  └────┬─────┘       └─────┬─────┘
        │             │             │                   │
        │  (Each line follows Frozen Ledger with per-line deterministic seed;
        │   later steps record disagreements, never silently override earlier ones)
        ▼             ▼             ▼                   ▼
   ┌─────────────────────────┬──────────────────────────┬──────────────────────┐
   │   QUEUE 1: LLM_QUEUE    │    QUEUE 2: TTS_QUEUE    │ QUEUE 3: VERIFY_QUEUE│
   │  (async HTTP / IPC)     │  (15–30ms micro-batch)   │ (15–30ms micro-batch)│
   └────────────┬────────────┴────────────┬─────────────┴──────────┬───────────┘
                ▼                         ▼                        ▼
   ┌─────────────────────────┐ ┌────────────────────────┐ ┌────────────────────┐
   │ Process A: vLLM Server  │ │ Process B: TTS Engine  │ │ Process C: Verify  │
   │ Qwen2.5-7B-Instruct-AWQ │ │ Path A: 2× rsxdalv CB  │ │ faster-whisper     │
   │ awq_marlin, prefix-cache│ │   (CUDA graphs+cached  │ │   (FP16, B=16)     │
   │ --gpu-mem-util 0.28     │ │    conds) via MPS      │ │ + UTMOS/audeering/ │
   │ (~6.7 GB VRAM)          │ │ Path B: chatterbox-vllm│ │   SER (B=16)       │
   │ 800–2,000 tok/s         │ │   (batched B=16..32)   │ │ (~4.5 GB VRAM)     │
   │                         │ │ (~5–6 GB VRAM)         │ │                    │
   └─────────────────────────┘ └────────────────────────┘ └────────────────────┘
        │                                                          │
        └────────► Results routed back to each Section Worker ◄────┘
                   Worker stacks passed lines onto Section BG WAV (CPU)

--------------------------------------------------------------------------------
[FINAL STITCH & CROSS-CHECK — WASIM STEPS 3 & 4]
  7. Stitch all stacked sections S0..S57 at exact timestamps onto full no_vocals.wav
  8. Run ONE global final cross-check (boundary overlaps, loudness, Korean leak,
     frozen-ledger audit, scorecard) + ffmpeg mux ──► final_dub.mp4
================================================================================
Peak L3 VRAM: ~16 GB (fits 24 GB RTX 4090 / 3090 with 8 GB headroom; 32 GB free on A40)
```

---

## 7. Ordered GPU PoC Experiments (Total Budget: ≤ $0.30 on 3-Min Sub-Slice)

Run all 5 experiments **inside ONE RTX 4090 Community ($0.34/hr) or A40 Secure ($0.59/hr) pod session** (models loaded once; ~25–30 min total pod time = **$0.15–$0.30 total**) on a **3-min sub-slice** (~38 lines, 3 silence sections) plus the **2m09s golden parity clip** (24 lines):

1. **Exp 1 (~4 min, $0.03): Conditional Caching + `rsxdalv/chatterbox` CUDA Graphs (A/B vs v3.5 baseline)**
   - Measure: `l3_tts_synth` ms/call (target: `2,449 ms → < 650 ms`), GPU util, and **same-ruler quality check** on `2m09s` (must keep 24/24 core & ≥ 22/24 emotion).
2. **Exp 2 (~5 min, $0.04): vLLM `Qwen2.5-7B-Instruct-AWQ` (`--enable-prefix-caching --gpu-memory-utilization 0.28`)**
   - Measure: `scene_emotion_batch`, `l3_llm_rewrite`, `l3_llm_judge_batch` total time (target: **>12× speedup**), peak VRAM (target: **< 17 GB**), and rewrite/judge parity on `2m09s` (zero meaning regressions).
3. **Exp 3 (~5 min, $0.04): Batched `voice_analysis_source` (B=32) + Batched `faster-whisper` & Aux (B=16) + Pre-TTS Syllable Calibration**
   - Measure: global voice analysis time (target: **>6× faster**), average TTS calls/line (target: `2.77 → ≤ 1.6`), and timing/core pass rate on `2m09s`.
4. **Exp 4 (~6 min, $0.05): Cross-Section Producer/Consumer Queues + NVIDIA MPS (N=8 section threads)**
   - Measure: 3-min sub-slice end-to-end wall time (target: **< 45–60 s** → projects to **16–20 min** for 64-min episode) and verify **100% deterministic match** vs sequential run.
5. **Exp 5 (~6 min, $0.05): `randombk/chatterbox-vllm` Batched B=16–24 A/B Test (Path B)**
   - Measure: 3-min sub-slice TTS wall time (target: **< 20 s** → projects to **10–13 min** for 64-min episode) and ear/scorecard check whether fixed `CHATTERBOX_CFG_SCALE` hurts emotional range on `2m09s`. Adopt Path B only if emotion ≥ 22/24 and core = 24/24; otherwise ship Path A.
