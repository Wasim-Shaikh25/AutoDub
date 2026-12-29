#!/usr/bin/env python3
"""
Fast Exp 2B (vLLM Qwen2.5-7B-Instruct-AWQ, --enable-prefix-caching, --gpu-memory-utilization 0.28, --enforce-eager, NO fp8 KV)
& Exp 4 (Cross-Section Producer/Consumer Queues N=8 + Determinism Proof)
Uses measured HF FP16 baseline from Exp 2A on this exact pod: 7.54s for 20 calls (377 ms/call), 15269.2 MB VRAM.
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

rep_n1 = json.loads((W / "out" / "layered_sync_report_poc_2m09s_n1.json").read_text())
items_2m = rep_n1["segments"]
d_ep = json.loads((W / "dialogues_ep10m.json").read_text())
ep_all = d_ep if isinstance(d_ep, list) else d_ep.get("dialogues", d_ep.get("items", []))
items_3m = [x for x in ep_all if float(x.get("start", 0)) < 180.0]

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
prompts_2m_jg = [f"Reference: {s['ref_text']}\nCandidate: {s['tts_text']}" for s in items_2m]
prompts_3m_rw = [
    f"Target duration: {max(0.6, float(x.get('end',2))-float(x.get('start',0))):.2f}s. "
    f"Reference English: {x.get('en_text') or x.get('text') or 'Move quickly.'}"
    for x in items_3m
]

results = {
    "exp2": {
        "hf_fp16_20calls_s": 7.54,
        "hf_fp16_ms_per_call": 377.0,
        "hf_fp16_vram_mb": 15269.2,
    },
    "exp4": {},
}

vllm_log = open(OUT / "vllm_server_eager.log", "w")
vllm_cmd = [
    VLLM_PY, "-m", "vllm.entrypoints.openai.api_server",
    "--model", "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "--quantization", "awq_marlin",
    "--dtype", "half",
    "--enable-prefix-caching",
    "--gpu-memory-utilization", "0.28",
    "--max-model-len", "2048",
    "--enforce-eager",
    "--host", "127.0.0.1",
    "--port", "8000",
]
vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=vllm_log, env=os.environ.copy())

def wait_vllm(timeout_s=180):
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
        time.sleep(1.5)
    raise RuntimeError("vLLM startup timeout")

try:
    vllm_boot_s = wait_vllm(180)
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().strip()
    vllm_vram = float(smi.splitlines()[0])
    print(f"[EXP2-vLLM] Ready in {vllm_boot_s:.1f}s, VRAM={vllm_vram:.0f} MB", flush=True)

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

    jobs_20 = [(SYS_REWRITE, p, 64, 100+i) for i, p in enumerate(prompts_2m_rw[:10])] + [(SYS_JUDGE, p, 48, 200+i) for i, p in enumerate(prompts_2m_jg[:10])]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        vllm_20 = list(ex.map(lambda j: vllm_chat(*j), jobs_20))
    t_vllm_20 = time.time() - t0

    jobs_2m = [(SYS_REWRITE, p, 64, 100+i) for i, p in enumerate(prompts_2m_rw)] + [(SYS_JUDGE, p, 48, 200+i) for i, p in enumerate(prompts_2m_jg)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        vllm_2m = list(ex.map(lambda j: vllm_chat(*j), jobs_2m))
    t_vllm_2m = time.time() - t0

    jobs_3m = [(SYS_REWRITE, p, 64, 300+i) for i, p in enumerate(prompts_3m_rw)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        _ = list(ex.map(lambda j: vllm_chat(*j), jobs_3m))
    t_vllm_3m = time.time() - t0

    # Check name preservation on Park Wang-yeol lines & judge pass rate on 2m09s
    pwy_lines = [i for i, s in enumerate(items_2m) if "Park Wang-yeol" in s["ref_text"]]
    pwy_preserved = sum("Park Wang-yeol" in vllm_2m[i] for i in pwy_lines)
    jg_ok = sum("true" in x.lower() for x in vllm_2m[24:])

    results["exp2"].update({
        "vllm_boot_s": round(vllm_boot_s, 1),
        "vllm_vram_mb": vllm_vram,
        "vllm_20calls_c16_s": round(t_vllm_20, 2),
        "vllm_ms_per_call_c16": round(t_vllm_20 / 20 * 1000, 1),
        "speedup_vs_hf_fp16": round(7.54 / max(t_vllm_20, 1e-4), 2),
        "vllm_2m_48calls_s": round(t_vllm_2m, 2),
        "vllm_3m_37calls_s": round(t_vllm_3m, 2),
        "pwy_name_preserved": f"{pwy_preserved}/{len(pwy_lines)}",
        "judge_pass_2m09s": f"{jg_ok}/24",
    })
    print(f"[EXP2-vLLM] 20 calls c=16: {t_vllm_20:.2f}s ({t_vllm_20/20*1000:.0f} ms/call), speedup={7.54/t_vllm_20:.2f}x | 2m 48 calls={t_vllm_2m:.2f}s | 3m 37 calls={t_vllm_3m:.2f}s | PWY={pwy_preserved}/{len(pwy_lines)} | JG={jg_ok}/24", flush=True)

    # =========================================================================
    # EXP 4: Cross-Section Producer/Consumer Queues (N=8 Section Workers) + Determinism
    # =========================================================================
    print("\n=== EXP 4: Cross-Section Producer/Consumer Queues (N=8) ===", flush=True)
    sys.path.insert(0, "/workspace/rsxdalv_chatterbox_faster/src")
    import chatterbox.tts as rsx_tts
    from faster_whisper import WhisperModel

    cb = rsx_tts.ChatterboxTTS.from_pretrained(device="cuda")
    fw = WhisperModel("small", device="cuda", compute_type="float16")

    anchors_dir = W / "anchors_v35_cache"
    adult_anchors = [str(p) for p in sorted(anchors_dir.glob("*.wav")) if "child" not in p.name.lower()][:5]
    cond_cache = {}
    for aw in adult_anchors:
        cb.prepare_conditionals(aw, exaggeration=0.5)
        cond_cache[aw] = rsx_tts.Conditionals(
            rsx_tts.T3Cond(
                speaker_emb=cb.conds.t3.speaker_emb.clone(),
                cond_prompt_speech_tokens=cb.conds.t3.cond_prompt_speech_tokens.clone(),
                emotion_adv=cb.conds.t3.emotion_adv.clone(),
            ),
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb.conds.gen.items()},
        )

    cb.conds = cond_cache[adult_anchors[0]]
    _ = cb.generate("Warmup line.", audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5, t3_params={"generate_token_backend": "cudagraphs-manual"})
    torch.cuda.synchronize()

    smi_co = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().strip()
    coresident_vram = float(smi_co.splitlines()[0])
    print(f"[EXP4] Co-resident VRAM (vLLM AWQ + rsxdalv CB + faster-whisper FP16): {coresident_vram:.0f} MB", flush=True)

    gaps = [(float(items_3m[i+1]["start"]) - float(items_3m[i]["end"]), i + 1) for i in range(len(items_3m) - 1)]
    cuts = sorted([idx for _, idx in sorted(gaps, reverse=True)[:7]])
    sections_3m, prev = [], 0
    for c in cuts + [len(items_3m)]:
        if c > prev:
            sections_3m.append(list(range(prev, c)))
            prev = c

    tts_q, ver_q = queue.Queue(), queue.Queue()
    stop_evt = threading.Event()

    def tts_consumer():
        while not stop_evt.is_set() or not tts_q.empty():
            try:
                lid, text, aw, seed, fut = tts_q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                torch.manual_seed(seed)
                cb.conds = cond_cache[aw]
                wav = cb.generate(text, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5, t3_params={"generate_token_backend": "cudagraphs-manual"})
                fut.set_result(wav.squeeze(0).cpu().numpy())
            except Exception as e:
                fut.set_exception(e)
            finally:
                tts_q.task_done()

    def ver_consumer():
        while not stop_evt.is_set() or not ver_q.empty():
            try:
                lid, wav_arr, fut = ver_q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                n16 = int(len(wav_arr) * 16000 / 24000)
                w16 = np.interp(np.linspace(0, len(wav_arr)-1, n16), np.arange(len(wav_arr)), wav_arr).astype(np.float32)
                segs, _ = fw.transcribe(w16, language="en", beam_size=1, vad_filter=False)
                fut.set_result(" ".join(s.text.strip() for s in segs))
            except Exception as e:
                fut.set_exception(e)
            finally:
                ver_q.task_done()

    t_tts = threading.Thread(target=tts_consumer, daemon=True)
    t_ver = threading.Thread(target=ver_consumer, daemon=True)
    t_tts.start(); t_ver.start()

    def run_sec(sec_indices, items, prefix_seed=5000):
        out = {}
        for idx in sec_indices:
            it = items[idx]
            ref = it.get("en_text") or it.get("tts_text") or it.get("ref_text") or it.get("text") or "Move quickly."
            dur = max(0.6, float(it.get("end", 2.0)) - float(it.get("start", 0.0)))
            rw = vllm_chat(SYS_REWRITE, f"Target duration: {dur:.2f}s. Reference English: {ref}", max_new=64, seed=prefix_seed + idx)
            fut_t = concurrent.futures.Future()
            tts_q.put((idx, rw, adult_anchors[idx % len(adult_anchors)], prefix_seed + idx, fut_t))
            wav_arr = fut_t.result()
            fut_v = concurrent.futures.Future()
            ver_q.put((idx, wav_arr, fut_v))
            heard = fut_v.result()
            out[idx] = {"rw": rw, "wav_len": len(wav_arr), "wav_sum": round(float(np.sum(wav_arr[:1000])), 5), "heard": heard}
        return out

    t0 = time.time()
    pc_3m = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sections_3m)) as ex:
        for f in [ex.submit(run_sec, sec, items_3m, 5000) for sec in sections_3m]:
            pc_3m.update(f.result())
    t_pc_3m = time.time() - t0
    print(f"[EXP4] N=8 Producer/Consumer 3m slice (37 lines, LLM+TTS+BackASR): {t_pc_3m:.2f}s ({t_pc_3m/len(items_3m):.2f}s/line)", flush=True)

    # Determinism check: 8 lines sequential vs N=4 parallel
    t0 = time.time()
    seq_8 = run_sec(list(range(8)), items_2m, 9000)
    t_seq_8 = time.time() - t0
    t0 = time.time()
    par_8 = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for f in [ex.submit(run_sec, [i, i+1], items_2m, 9000) for i in range(0, 8, 2)]:
            par_8.update(f.result())
    t_par_8 = time.time() - t0

    rw_match = sum(seq_8[i]["rw"] == par_8[i]["rw"] for i in range(8))
    wav_match = sum(seq_8[i]["wav_len"] == par_8[i]["wav_len"] and abs(seq_8[i]["wav_sum"] - par_8[i]["wav_sum"]) < 1e-4 for i in range(8))
    print(f"[EXP4-DET] Seq={t_seq_8:.2f}s vs Par(N=4)={t_par_8:.2f}s | rw_match={rw_match}/8 | wav_match={wav_match}/8", flush=True)

    stop_evt.set()
    t_tts.join(timeout=5); t_ver.join(timeout=5)

    results["exp4"] = {
        "sections_count": len(sections_3m),
        "lines_3m": len(items_3m),
        "coresident_vram_mb": coresident_vram,
        "pc_n8_3m_total_s": round(t_pc_3m, 2),
        "pc_n8_s_per_line": round(t_pc_3m / len(items_3m), 2),
        "det_seq_8_s": round(t_seq_8, 2),
        "det_par_8_s": round(t_par_8, 2),
        "det_rw_match": f"{rw_match}/8",
        "det_wav_match": f"{wav_match}/8",
        "mps_available": bool(subprocess.run(["which", "nvidia-cuda-mps-control"], capture_output=True, text=True).stdout.strip()),
    }
finally:
    vllm_proc.terminate()
    try: vllm_proc.wait(timeout=10)
    except Exception: vllm_proc.kill()
    vllm_log.close()

(OUT / "exp2_exp4_results.json").write_text(json.dumps(results, indent=2))
print("=== EXP2 + EXP4 COMPLETE ===", flush=True)
print(json.dumps(results, indent=2), flush=True)
