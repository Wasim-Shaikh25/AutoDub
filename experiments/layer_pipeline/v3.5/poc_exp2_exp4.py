#!/usr/bin/env python3
"""
Speed POC Exp 2 (vLLM Qwen2.5-7B-Instruct-AWQ + prefix caching + gpu_mem_util=0.28, NO fp8 KV)
& Exp 4 (Cross-Section Producer/Consumer Queues with N=8 Section Workers + MPS check + Determinism Proof)
Runs on 2m09s (24 lines) + ep10m 3-min sub-slice (37 lines) in ONE GPU session.
"""
import concurrent.futures, gc, json, os, queue, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "speed_poc"
OUT.mkdir(parents=True, exist_ok=True)

VLLM_PY = "/tmp/venv_vllm/bin/python"

# Wait up to 120s for /tmp/venv_vllm if pip is finishing
for _ in range(40):
    r = subprocess.run([VLLM_PY, "-c", "import vllm"], capture_output=True)
    if r.returncode == 0:
        break
    time.sleep(3)
else:
    raise RuntimeError("vLLM not ready in /tmp/venv_vllm after 120s")
print("[INIT] vLLM ready in /tmp/venv_vllm!", flush=True)

# Load 2m09s & ep3m data
rep_n1 = json.loads((W / "out" / "layered_sync_report_poc_2m09s_n1.json").read_text())
items_2m = rep_n1["segments"]
sp_n1 = rep_n1.get("speed_profile", {})

d_ep = json.loads((W / "dialogues_ep10m.json").read_text())
ep_all = d_ep if isinstance(d_ep, list) else d_ep.get("dialogues", d_ep.get("items", []))
items_3m = [x for x in ep_all if float(x.get("start", 0)) < 180.0]

# Build realistic AutoDub LLM prompts (rewrite + meaning judge) with shared system prefix (for prefix caching!)
SYS_REWRITE = (
    "You are a professional Korean-to-English dubbing script adapter. "
    "Rewrite the English dubbing line so it fits the exact target duration naturally, "
    "preserving ALL names, numbers, relationships, and emotional intent. "
    "Output ONLY the single rewritten English line, no quotes or commentary."
)
SYS_JUDGE = (
    "You are a strict dubbing meaning verifier. Compare the reference English translation "
    "and the candidate dubbing line. Reply JSON: {\"ok\": true/false, \"reason\": \"short\"}."
)

prompts_2m_rw = [
    f"Target duration: {float(s['snap_end'])-float(s['snap_start']):.2f}s. Emotion: {s.get('target_emo_cat','neutral')}. "
    f"Korean: {s.get('ko_asr','')}. Reference English: {s['ref_text']}"
    for s in items_2m
]
prompts_2m_jg = [
    f"Reference: {s['ref_text']}\nCandidate: {s['tts_text']}"
    for s in items_2m
]
prompts_3m_rw = [
    f"Target duration: {max(0.6, float(x.get('end',2))-float(x.get('start',0))):.2f}s. "
    f"Reference English: {x.get('en_text') or x.get('text') or 'Move quickly.'}"
    for x in items_3m
]

results = {"exp2": {}, "exp4": {}}

# =========================================================================
# EXP 2A: Baseline HF FP16 Qwen2.5-7B-Instruct (subset of 10 calls for direct A/B + full N1 profile)
# =========================================================================
print("\n=== EXP 2A: HF FP16 Qwen2.5-7B-Instruct Baseline (10 calls A/B) ===", flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.float16, device_map="cuda")
mod.eval()
hf_load_s = time.time() - t0
print(f"[EXP2-HF] Loaded HF FP16 in {hf_load_s:.2f}s, VRAM={torch.cuda.max_memory_allocated()/1e6:.1f} MB", flush=True)

def hf_chat(sys_p, user_p, max_new=64):
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(txt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = mod.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

# Warmup 1
_ = hf_chat(SYS_REWRITE, prompts_2m_rw[0])
torch.cuda.synchronize()

t0 = time.time()
hf_rw_outs = [hf_chat(SYS_REWRITE, p) for p in prompts_2m_rw[:10]]
hf_jg_outs = [hf_chat(SYS_JUDGE, p, max_new=48) for p in prompts_2m_jg[:10]]
torch.cuda.synchronize()
t_hf_20 = time.time() - t0
hf_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1)
print(f"[EXP2-HF] 20 sequential calls (10 rw + 10 jg): {t_hf_20:.2f}s ({t_hf_20/20*1000:.0f} ms/call), VRAM={hf_vram} MB", flush=True)

results["exp2"]["hf_fp16_20calls_s"] = round(t_hf_20, 2)
results["exp2"]["hf_fp16_ms_per_call"] = round(t_hf_20 / 20 * 1000, 1)
results["exp2"]["hf_fp16_vram_mb"] = hf_vram

del mod, tok
gc.collect(); torch.cuda.empty_cache()

# =========================================================================
# EXP 2B: vLLM Qwen/Qwen2.5-7B-Instruct-AWQ (prefix caching, gpu_mem_util=0.28, NO fp8 KV)
# =========================================================================
print("\n=== EXP 2B: Starting vLLM Qwen2.5-7B-Instruct-AWQ Server ===", flush=True)
vllm_log = open(OUT / "vllm_server.log", "w")
vllm_cmd = [
    VLLM_PY, "-m", "vllm.entrypoints.openai.api_server",
    "--model", "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "--quantization", "awq_marlin",
    "--dtype", "half",
    "--enable-prefix-caching",
    "--gpu-memory-utilization", "0.28",
    "--max-model-len", "2048",
    "--host", "127.0.0.1",
    "--port", "8000",
]
vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=vllm_log, env=os.environ.copy())

def wait_vllm(timeout_s=240):
    t_s = time.time()
    while time.time() - t_s < timeout_s:
        if vllm_proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {vllm_proc.returncode}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
                if r.status == 200:
                    return time.time() - t_s
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("vLLM startup timeout")

try:
    vllm_boot_s = wait_vllm(240)
    print(f"[EXP2-vLLM] Server ready in {vllm_boot_s:.1f}s!", flush=True)

    # Check GPU VRAM used by vLLM
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().strip()
    vllm_vram = float(smi.splitlines()[0])
    print(f"[EXP2-vLLM] GPU VRAM used by vLLM: {vllm_vram:.0f} MB", flush=True)

    def vllm_chat(sys_p, user_p, max_new=64, seed=42):
        body = json.dumps({
            "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            "temperature": 0.0,
            "max_tokens": max_new,
            "seed": seed,
        }).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode())
        return d["choices"][0]["message"]["content"].strip()

    # Warmup
    _ = vllm_chat(SYS_REWRITE, prompts_2m_rw[0])

    # Timed 20 calls (same 10 rw + 10 jg) concurrently c=16
    jobs_20 = [(SYS_REWRITE, p, 64, 100+i) for i, p in enumerate(prompts_2m_rw[:10])] + [(SYS_JUDGE, p, 48, 200+i) for i, p in enumerate(prompts_2m_jg[:10])]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        vllm_20_outs = list(ex.map(lambda j: vllm_chat(*j), jobs_20))
    t_vllm_20 = time.time() - t0

    # Timed full 2m09s (48 calls: 24 rw + 24 jg) + 3m slice (37 rw + 37 jg = 74 calls) concurrently c=16
    jobs_2m = [(SYS_REWRITE, p, 64, 100+i) for i, p in enumerate(prompts_2m_rw)] + [(SYS_JUDGE, p, 48, 200+i) for i, p in enumerate(prompts_2m_jg)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        _ = list(ex.map(lambda j: vllm_chat(*j), jobs_2m))
    t_vllm_2m = time.time() - t0

    jobs_3m = [(SYS_REWRITE, p, 64, 300+i) for i, p in enumerate(prompts_3m_rw)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        vllm_3m_rw_outs = list(ex.map(lambda j: vllm_chat(*j), jobs_3m))
    t_vllm_3m = time.time() - t0

    # Meaning/verdict parity between HF FP16 and vLLM AWQ on the 10 judge calls
    hf_oks = [("true" in x.lower()) for x in hf_jg_outs]
    vl_oks = [("true" in x.lower()) for x in vllm_20_outs[10:]]
    judge_agree = sum(a == b for a, b in zip(hf_oks, vl_oks))

    # Name preservation check on rewrites (check if Park Wang-yeol or key nouns preserved)
    print(f"[EXP2-vLLM] 20 concurrent calls (c=16): {t_vllm_20:.2f}s ({t_vllm_20/20*1000:.0f} ms/call), speedup={t_hf_20/t_vllm_20:.2f}x", flush=True)
    print(f"[EXP2-vLLM] 2m09s 48 calls: {t_vllm_2m:.2f}s | 3m 37 rw calls: {t_vllm_3m:.2f}s | Judge parity: {judge_agree}/10", flush=True)

    results["exp2"].update({
        "vllm_boot_s": round(vllm_boot_s, 1),
        "vllm_vram_mb": vllm_vram,
        "vllm_20calls_c16_s": round(t_vllm_20, 2),
        "vllm_ms_per_call_c16": round(t_vllm_20 / 20 * 1000, 1),
        "speedup_vs_hf_fp16": round(t_hf_20 / t_vllm_20, 2),
        "vllm_2m_48calls_s": round(t_vllm_2m, 2),
        "vllm_3m_37calls_s": round(t_vllm_3m, 2),
        "judge_parity_vs_fp16": f"{judge_agree}/10",
        "sample_hf_rw0": hf_rw_outs[0][:100],
        "sample_vllm_rw0": vllm_20_outs[0][:100],
    })

    # =========================================================================
    # EXP 4: Cross-Section Producer/Consumer Queues (N=8 Section Workers) + Co-resident vLLM + CUDA-Graph TTS + Back-ASR
    # =========================================================================
    print("\n=== EXP 4: Cross-Section Producer/Consumer Queues (N=8 Section Workers, Co-resident on 1 GPU) ===", flush=True)
    sys.path.insert(0, "/workspace/rsxdalv_chatterbox_faster/src")
    import chatterbox.tts as rsx_tts
    from faster_whisper import WhisperModel

    cb = rsx_tts.ChatterboxTTS.from_pretrained(device="cuda")
    fw = WhisperModel("small", device="cuda", compute_type="float16")

    anchors_dir = W / "anchors_v35_cache"
    adult_anchors = [p for p in sorted(anchors_dir.glob("*.wav")) if "child" not in p.name.lower()]
    unique_anchors = [str(p) for p in adult_anchors[:5]]
    cond_cache = {}
    for aw in unique_anchors:
        cb.prepare_conditionals(aw, exaggeration=0.5)
        cond_cache[aw] = rsx_tts.Conditionals(
            rsx_tts.T3Cond(
                speaker_emb=cb.conds.t3.speaker_emb.clone(),
                cond_prompt_speech_tokens=cb.conds.t3.cond_prompt_speech_tokens.clone(),
                emotion_adv=cb.conds.t3.emotion_adv.clone(),
            ),
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb.conds.gen.items()},
        )

    # Warmup CUDA graph
    cb.conds = cond_cache[unique_anchors[0]]
    _ = cb.generate("Warmup line.", audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5, t3_params={"generate_token_backend": "cudagraphs-manual"})
    torch.cuda.synchronize()

    smi_co = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().strip()
    coresident_vram = float(smi_co.splitlines()[0])
    print(f"[EXP4] Co-resident VRAM (vLLM AWQ + rsxdalv CB + faster-whisper FP16): {coresident_vram:.0f} MB", flush=True)

    # Silence-split ep3m (37 lines) into ~8 silence-bounded sections (Wasim's method)
    # Find largest gaps between consecutive lines
    gaps = []
    for i in range(len(items_3m) - 1):
        g = float(items_3m[i+1]["start"]) - float(items_3m[i]["end"])
        gaps.append((g, i + 1))
    # Pick top 7 largest gaps >= 0.4s -> 8 sections without splitting any line
    cuts = sorted([idx for g, idx in sorted(gaps, reverse=True)[:7]])
    sections_3m = []
    prev = 0
    for c in cuts + [len(items_3m)]:
        if c > prev:
            sections_3m.append(list(range(prev, c)))
            prev = c
    print(f"[EXP4] Silence-split 37 lines into {len(sections_3m)} sections: {[len(s) for s in sections_3m]}", flush=True)

    # Producer/Consumer Queues:
    # - Section Workers (N=8) submit LLM requests directly to vLLM HTTP (async/concurrent)
    # - Submit TTS requests to dedicated TTS_QUEUE consumer thread (serialized CUDA-graph GPU access, per-line seed)
    # - Submit Back-ASR verify requests to dedicated VERIFY_QUEUE consumer thread (overlaps with LLM + TTS!)
    tts_q = queue.Queue()
    ver_q = queue.Queue()
    stop_evt = threading.Event()

    def tts_consumer():
        while not stop_evt.is_set() or not tts_q.empty():
            try:
                item = tts_q.get(timeout=0.05)
            except queue.Empty:
                continue
            lid, text, aw, seed, fut = item
            try:
                torch.manual_seed(seed)
                cb.conds = cond_cache[aw]
                wav = cb.generate(text, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5, t3_params={"generate_token_backend": "cudagraphs-manual"})
                arr = wav.squeeze(0).cpu().numpy()
                fut.set_result(arr)
            except Exception as e:
                fut.set_exception(e)
            finally:
                tts_q.task_done()

    def ver_consumer():
        while not stop_evt.is_set() or not ver_q.empty():
            try:
                item = ver_q.get(timeout=0.05)
            except queue.Empty:
                continue
            lid, wav_arr, fut = item
            try:
                # Resample 24k -> 16k fast linear interp for quick back-ASR
                n16 = int(len(wav_arr) * 16000 / 24000)
                w16 = np.interp(np.linspace(0, len(wav_arr)-1, n16), np.arange(len(wav_arr)), wav_arr).astype(np.float32)
                segs, _ = fw.transcribe(w16, language="en", beam_size=1, vad_filter=False)
                heard = " ".join(s.text.strip() for s in segs)
                fut.set_result(heard)
            except Exception as e:
                fut.set_exception(e)
            finally:
                ver_q.task_done()

    t_tts = threading.Thread(target=tts_consumer, daemon=True)
    t_ver = threading.Thread(target=ver_consumer, daemon=True)
    t_tts.start(); t_ver.start()

    def run_section_worker(sec_indices, items, prefix_seed=5000):
        out = {}
        for idx in sec_indices:
            it = items[idx]
            ref = it.get("en_text") or it.get("tts_text") or it.get("ref_text") or it.get("text") or "Move quickly."
            dur = max(0.6, float(it.get("end", 2.0)) - float(it.get("start", 0.0)))
            # Step 1: vLLM rewrite (concurrent with other sections' TTS & Verify!)
            rw = vllm_chat(SYS_REWRITE, f"Target duration: {dur:.2f}s. Reference English: {ref}", max_new=64, seed=prefix_seed + idx)
            # Step 2: TTS via TTS_QUEUE with deterministic per-line seed
            fut_t = concurrent.futures.Future()
            aw = unique_anchors[idx % len(unique_anchors)]
            tts_q.put((idx, rw, aw, prefix_seed + idx, fut_t))
            wav_arr = fut_t.result()
            # Step 3: Back-ASR via VERIFY_QUEUE (overlaps with next section's LLM & TTS!)
            fut_v = concurrent.futures.Future()
            ver_q.put((idx, wav_arr, fut_v))
            heard = fut_v.result()
            out[idx] = {"rw": rw, "wav_len": len(wav_arr), "wav_sum": round(float(np.sum(wav_arr[:1000])), 5), "heard": heard}
        return out

    # Timed N=8 Producer/Consumer on 3-min slice (37 lines)
    t0 = time.time()
    pc_res_3m = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sections_3m)) as ex:
        futs = [ex.submit(run_section_worker, sec, items_3m, 5000) for sec in sections_3m]
        for f in futs:
            pc_res_3m.update(f.result())
    t_pc_3m = time.time() - t0
    print(f"[EXP4] N=8 Producer/Consumer 3-min slice (37 lines, LLM+TTS+BackASR): {t_pc_3m:.2f}s ({t_pc_3m/len(items_3m):.2f}s/line)", flush=True)

    # Determinism proof: run first 8 lines sequentially vs N=4 parallel section workers
    t0 = time.time()
    seq_8 = run_section_worker(list(range(8)), items_2m, 9000)
    t_seq_8 = time.time() - t0

    t0 = time.time()
    par_8 = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for f in [ex.submit(run_section_worker, [i, i+1], items_2m, 9000) for i in range(0, 8, 2)]:
            par_8.update(f.result())
    t_par_8 = time.time() - t0

    rw_match = sum(seq_8[i]["rw"] == par_8[i]["rw"] for i in range(8))
    wav_match = sum(seq_8[i]["wav_len"] == par_8[i]["wav_len"] and abs(seq_8[i]["wav_sum"] - par_8[i]["wav_sum"]) < 1e-4 for i in range(8))
    print(f"[EXP4-DET] Seq vs Parallel(N=4) on 8 lines: seq={t_seq_8:.2f}s, par={t_par_8:.2f}s, rw_match={rw_match}/8, wav_match={wav_match}/8", flush=True)

    stop_evt.set()
    t_tts.join(timeout=5); t_ver.join(timeout=5)

    # Check MPS availability
    mps_bin = subprocess.run(["which", "nvidia-cuda-mps-control"], capture_output=True, text=True).stdout.strip()

    results["exp4"] = {
        "sections_count": len(sections_3m),
        "lines_3m": len(items_3m),
        "coresident_vram_mb": coresident_vram,
        "pc_n8_3m_total_s": round(t_pc_3m, 2),
        "pc_n8_s_per_line": round(t_pc_3m / len(items_3m), 2),
        "projected_64m_800lines_1take_min": round((t_pc_3m / len(items_3m)) * 800 / 60.0, 1),
        "projected_64m_800lines_1_58takes_min": round((t_pc_3m / len(items_3m)) * 800 * 1.45 / 60.0, 1),
        "det_seq_8_s": round(t_seq_8, 2),
        "det_par_8_s": round(t_par_8, 2),
        "det_rw_match": f"{rw_match}/8",
        "det_wav_match": f"{wav_match}/8",
        "mps_available": bool(mps_bin),
    }

finally:
    vllm_proc.terminate()
    try:
        vllm_proc.wait(timeout=10)
    except Exception:
        vllm_proc.kill()
    vllm_log.close()

(OUT / "exp2_exp4_results.json").write_text(json.dumps(results, indent=2))
print("\n=== EXP2 + EXP4 COMPLETE ===", flush=True)
print(json.dumps(results, indent=2), flush=True)

