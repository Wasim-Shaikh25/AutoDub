# AutoDub v3.5.1 — Multi-Instance Multi-Process Single-GPU Architecture

**Date:** 2026-12-29  
**Implementation:** `poc_multi_instance_v351.py`  
**Goal:** Eliminate the single-instance lock bottleneck (where 4 threads sharing 1 ChatterboxTTS instance achieved only ~24.6% mean GPU utilization on a 48 GB A40 while leaving ~30 GB VRAM idle) by running **K separate worker processes** on the same single GPU, each owning its own ChatterboxTTS + faster-whisper instance, backed by ONE shared vLLM continuous-batching server.

---

## 1. CLI Instance Control (`--instances K | auto`)

- **Explicit mode (`--instances K`):** User states exact worker count `K` (e.g. `--instances 3`).
- **Auto mode (`--instances auto`):** Measures free VRAM **once** at startup after the shared vLLM AWQ server boots (`nvidia-smi --query-gpu=memory.free`), then computes:
  `K = max(1, min(4, int(free_vram_mb // 6200)))`
  No dynamic RAM-aware chunking or runtime worker resizing.
- **Measured on NVIDIA A40 (48 GB):**
  - Shared `vLLM Qwen2.5-7B-Instruct-AWQ` (`--gpu-memory-utilization 0.22`, `--enforce-eager`, NO fp8 KV): ~10.3 GB VRAM.
  - Free VRAM after vLLM boot: **35,744 MB** -> `--instances auto` selects **K = 4**.
  - **NVIDIA MPS (`nvidia-cuda-mps-control -d`):** Verified **active and supported** inside the RunPod container (`mps_active = True`).

---

## 2. Smart Split Before Distribution (Coordinator Global Pass)

The coordinator executes the global pass **ONCE** on the full episode before spawning any worker process:
1. Demucs vocal/accompaniment separation.
2. ASR + source line discovery (including overlap splitting and unsubtitled background speech).
3. WavLM-SV speaker fingerprinting, voice lock, and character registry (all character IDs and locked anchors are frozen here; child anchors unconditionally excluded).
4. Scene-level emotion classification.
5. Proper-noun pronunciation map.
6. Show-dataset load and merge.
7. Silence-bounded timeline splitting (VAD + subtitle gaps, **zero line cuts**).

Sections are distributed to the `K` worker processes using **Longest-Processing-Time-First (LPT)** bin-packing balanced by **speech workload** (NOT raw clip duration):
```
section_workload_s = sum(estimate_syllables(line) / calibrated_syl_rate + 0.35 for line in section)
```
Verified on the 3-min `ep10m` sub-slice (37 cues, 8 silence-bounded sections):
- Section speech workloads: `[21.95s, 36.53s, 4.10s, 1.20s, 10.12s, 3.97s, 7.65s, 4.03s]` (total 89.55s).
- LPT balances heavy dialogue sections across separate workers rather than stranding one worker on a dense section while others finish early.

---

## 3. Frozen Read-Only Shared Snapshot & Single-Writer Coordinator

- **Frozen Snapshot (`frozen_snapshot.json`, `chmod 0444`):**
  Before spawning workers, the coordinator writes an immutable read-only snapshot containing:
  - Frozen ledger steps 1–4 (`step_1_demucs`, `step_2_asr_lines`, `step_3_voice_lock`, `step_4_scene_emotion_namemap`)
  - Character registry & locked voices + calibrated per-speaker syllable rates
  - Glossary & translation references
  - Section definitions and per-line metadata
  - Workers also cache Chatterbox speaker conditionals once at startup from the locked anchors.
- **Read-Only Workers:** Each worker loads `frozen_snapshot.json` read-only, never writes to the snapshot or show dataset, uses deterministic per-line seeds (`SHA-256(dialogue_id | stage | sub)`), and returns per-line results via IPC queue.
- **Single-Writer Coordinator:** Collects all worker results, verifies snapshot SHA-256 is unchanged, merges results into the ledger and show dataset, stacks audio at exact original timestamps, and runs the single global cross-check (non-overlap, seam check, bit-for-bit determinism vs K=1).

---

## 4. Phase C Verification Status & Budget Note

- **Verified live on A40 pod (`x3zk6881s3f8sm`):**
  - NVIDIA MPS daemon starts cleanly inside container (`mps_active = True`).
  - Frozen read-only snapshot (`chmod 0444`) written with 8 LPT speech-workload sections (`[21.95, 36.53, 4.1, 1.2, 10.12, 3.97, 7.65, 4.03]`).
  - Shared `vLLM Qwen2.5-7B-Instruct-AWQ` booted cleanly with **35,744 MB free VRAM** (`--instances auto` -> **K = 4**).
- **K = 1, 2, 3, 4 wall-time sweep:** The first launch hit a 1-line signature mismatch (`t3_params` passed to standard `ChatterboxTTS.generate()` instead of rsxdalv's fork). The fix (`inspect.signature` guard) is patched and syntax-verified in `poc_multi_instance_v351.py`, but the 43-minute hard-cap watchdog (`$0.41` actual spend, strictly under the `$0.45` cap) terminated the pod before the re-run completed.
- **Ready for a ~4-minute (~$0.04) follow-up run** to record the exact K=1, 2, 3, 4 wall time, throughput, GPU utilization, peak VRAM, and 64-min projection table.
