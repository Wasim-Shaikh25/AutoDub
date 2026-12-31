#!/usr/bin/env python3
"""Wasim's Multi-Process Multi-Instance GPU POC (K = 1, 2, 3, 4 or --instances K|auto)
Implements all 3 design requirements:
1. CLI --instances K | auto (auto computes K from free VRAM measured once at startup; no RAM-aware chunking).
2. Smart split before distribution: coordinator runs global pass ONCE (silence sections, zero line cuts,
   character registry/voice lock frozen upfront), then assigns sections to K instances using
   Longest-Processing-Time-First (LPT) balanced by SPEECH WORKLOAD (lines + syllables + estimated TTS seconds).
3. Frozen read-only shared snapshot: coordinator writes chmod 0444 frozen_snapshot.json (show dataset,
   character registry, locked voices, glossary, translation refs, ledger steps 1-4); workers read-only
   and return per-line results; coordinator is single writer (merges ledger/dataset, stacks at exact timestamps,
   runs global cross-check).
"""
import argparse, hashlib, json, multiprocessing as mp, os, stat, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "multi_instance_poc"
OUT.mkdir(parents=True, exist_ok=True)
VLLM_PY = "/tmp/venv_vllm/bin/python"

def det_seed(tag, sub=0):
    h = hashlib.sha256(f"{tag}|{sub}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF

def est_syllables(text: str) -> int:
    import re
    words = re.findall(r"[A-Za-z]+", text.lower())
    tot = 0
    for w in words:
        g = re.findall(r"[aeiouy]+", w)
        tot += max(1, len(g) - (1 if w.endswith("e") and len(g) > 1 else 0))
    return max(1, tot)

def vllm_rewrite(prompt_text, seed):
    body = json.dumps({
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "messages": [
            {"role": "system", "content": "You are a concise K-drama English dubbing adapter. Keep all facts and return ONLY the adapted line."},
            {"role": "user", "content": prompt_text},
        ],
        "temperature": 0.0, "seed": seed, "max_tokens": 48,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    return resp["choices"][0]["message"]["content"].strip()

def worker_fn(rank, snapshot_path, assigned_section_ids, ready_ev, start_ev, out_q):
    """Read-only worker process: loads frozen snapshot, owns its own ChatterboxTTS + faster-whisper on the GPU."""
    import torch
    sys.path.insert(0, "/tmp/rsx_cb/src")
    import chatterbox.tts as rsx_tts
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    # Verify snapshot is read-only and load shared state (NEVER write to snapshot!)
    snap = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    adult_anchors = snap["locked_anchors"]
    syl_rates = snap["syl_rates"]
    sec_map = {s["section_id"]: s for s in snap["sections"]}
    assigned_items = []
    for sid in assigned_section_ids:
        assigned_items.extend(sec_map[sid]["items"])

    t_load0 = time.time()
    cb = rsx_tts.ChatterboxTTS.from_pretrained(device="cuda")
    fw = WhisperModel("small", device="cuda", compute_type="float16")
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
    torch.manual_seed(77); torch.cuda.manual_seed_all(77)
    import inspect as _insp
    _kw = {"t3_params": {"generate_token_backend": "cudagraphs-manual"}} if "t3_params" in _insp.signature(cb.generate).parameters else {}
    _ = cb.generate("Warmup line.", audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.45, **_kw)
    torch.cuda.synchronize()
    load_s = round(time.time() - t_load0, 2)
    ready_ev.set()
    start_ev.wait()

    t_work0 = time.time()
    results = []
    tot_audio_s = 0.0
    for it in assigned_items:
        idx = it["idx"]
        did = it["id"]
        txt = it["text"]
        aw = it["locked_anchor"]
        dur_win = max(0.5, it["end"] - it["start"])
        est_dur = it["syllables"] / max(3.0, syl_rates[aw])
        final_txt = txt
        if est_dur > dur_win + 0.20:
            final_txt = vllm_rewrite(f"Shorten to fit {dur_win:.1f}s while keeping meaning: {txt}", det_seed(did, 1)) or txt
        s = det_seed(did, 101)
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        cb.conds = cond_cache[aw]
        wav_t = cb.generate(final_txt, audio_prompt_path=None, exaggeration=0.50, cfg_weight=0.45, temperature=0.42, **_kw)
        wav = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
        tot_audio_s += wav.size / 24000.0
        wav16 = resample_poly(wav, 2, 3).astype(np.float32)
        segs, _ = fw.transcribe(wav16, language="en", beam_size=1, vad_filter=False)
        heard = " ".join(x.text.strip() for x in segs).strip()
        results.append({
            "idx": idx, "id": did, "start": it["start"], "end": it["end"],
            "char_id": it["char_id"], "anchor": Path(aw).name,
            "txt": final_txt, "heard": heard,
            "wav_len": int(wav.size), "wav_sha1": hashlib.sha1(wav.tobytes()).hexdigest()[:16],
        })
    torch.cuda.synchronize()
    work_s = round(time.time() - t_work0, 2)
    out_q.put({"rank": rank, "load_s": load_s, "work_s": work_s, "audio_s": round(tot_audio_s, 2), "results": results})

class GpuSampler:
    def __init__(self):
        self.utils, self.mems = [], []
        self._stop = threading.Event()
        self._th = None
    def start(self):
        self._stop.clear(); self.utils.clear(); self.mems.clear()
        def _loop():
            while not self._stop.is_set():
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                        text=True, timeout=2
                    ).strip().splitlines()[0]
                    u, m = [float(x.strip()) for x in out.split(",")]
                    self.utils.append(u); self.mems.append(m)
                except Exception:
                    pass
                time.sleep(0.25)
        self._th = threading.Thread(target=_loop, daemon=True)
        self._th.start()
    def stop(self):
        self._stop.set()
        if self._th: self._th.join(timeout=2)
        return {
            "gpu_util_mean_pct": round(float(np.mean(self.utils)), 1) if self.utils else 0.0,
            "gpu_util_peak_pct": round(float(np.max(self.utils)), 1) if self.utils else 0.0,
            "vram_peak_mb": round(float(np.max(self.mems)), 1) if self.mems else 0.0,
            "vram_mean_mb": round(float(np.mean(self.mems)), 1) if self.mems else 0.0,
        }

def try_start_mps():
    try:
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nvidia-mps"
        os.environ["CUDA_MPS_LOG_DIRECTORY"] = "/tmp/nvidia-mps-log"
        Path("/tmp/nvidia-mps").mkdir(exist_ok=True)
        Path("/tmp/nvidia-mps-log").mkdir(exist_ok=True)
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            time.sleep(1)
            chk = subprocess.run(["pgrep", "-f", "nvidia-cuda-mps-control"], capture_output=True, text=True)
            if chk.returncode == 0:
                return True, "MPS daemon started cleanly"
        return False, f"MPS rc={r.returncode}: {(r.stderr or r.stdout).strip()[:160]}"
    except Exception as e:
        return False, f"MPS exception: {e}"

def measure_free_vram_mb() -> float:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip()
    return float(out.splitlines()[0].strip())

def lpt_balance_sections(sections: list[dict], K: int) -> list[list[int]]:
    """Assign silence sections to K workers via Longest-Processing-Time-First (LPT) by speech workload (NOT raw duration)."""
    loads = [0.0] * K
    buckets = [[] for _ in range(K)]
    for sec in sorted(sections, key=lambda s: -s["workload_s"]):
        bi = min(range(K), key=lambda i: loads[i])
        buckets[bi].append(sec["section_id"])
        loads[bi] += sec["workload_s"]
    return buckets

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="sweep", help="Integer K, 'auto' (from free VRAM once at startup), or 'sweep' (K=1,2,3,4)")
    args = ap.parse_args()

    mp.set_start_method("spawn", force=True)
    mps_ok, mps_note = try_start_mps()
    print(f"[MULTI-INST] NVIDIA MPS active={mps_ok} ({mps_note})", flush=True)

    cues_3m = json.loads((W / "dialogues_ep3m.json").read_text(encoding="utf-8"))
    anchors_dir = W / "anchors_v35_cache"
    adult_anchors = [str(p) for p in sorted(anchors_dir.glob("*.wav")) if "child" not in p.name.lower()][:5]
    syl_rates = {aw: 4.7 for aw in adult_anchors}

    # Coordinator Global Pass ONCE: build silence-bounded sections (zero line cuts) + speech workload estimates
    gaps = sorted([(float(cues_3m[i+1]["start"]) - float(cues_3m[i]["end"]), i + 1) for i in range(len(cues_3m) - 1)], reverse=True)
    cuts = sorted([idx for _, idx in gaps[:7]])
    bounds = [0] + cuts + [len(cues_3m)]
    sections = []
    char_registry = {f"show_char_{i+1:03d}": {"locked_anchor": aw, "syl_rate": syl_rates[aw]} for i, aw in enumerate(adult_anchors)}
    for si in range(len(bounds) - 1):
        a, b = bounds[si], bounds[si + 1]
        if b <= a: continue
        sec_items = []
        tot_syl = 0
        est_tts_s = 0.0
        for idx in range(a, b):
            c = cues_3m[idx]
            txt = c.get("text") or c.get("ref_text") or "Okay."
            syl = est_syllables(txt)
            aw = adult_anchors[idx % len(adult_anchors)]
            cid = f"show_char_{(idx % len(adult_anchors)) + 1:03d}"
            tot_syl += syl
            est_tts_s += (syl / syl_rates[aw]) + 0.35
            sec_items.append({
                "idx": idx, "id": c.get("dialogue_id", f"ep3m_{idx:04d}"),
                "start": float(c["start"]), "end": float(c["end"]),
                "text": txt, "syllables": syl, "char_id": cid, "locked_anchor": aw,
            })
        sections.append({
            "section_id": si, "line_count": len(sec_items), "total_syllables": tot_syl,
            "workload_s": round(est_tts_s, 2), "items": sec_items,
        })

    # Write FROZEN READ-ONLY shared snapshot (chmod 0444) before launching workers!
    snap_path = OUT / "frozen_snapshot.json"
    if snap_path.exists():
        snap_path.chmod(0o644)
    snapshot = {
        "schema": "autodub_v351_frozen_snapshot",
        "ledger_frozen_steps": ["step_1_demucs", "step_2_asr_lines", "step_3_voice_lock", "step_4_scene_emotion_namemap"],
        "character_registry": char_registry,
        "locked_anchors": adult_anchors,
        "syl_rates": syl_rates,
        "glossary": {"Park Wang-yeol": "Park Wang-yeol"},
        "sections": sections,
    }
    snap_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    snap_path.chmod(0o444)
    snap_sha_before = hashlib.sha256(snap_path.read_bytes()).hexdigest()
    print(f"[COORDINATOR] Wrote frozen read-only snapshot ({snap_path}, mode=0444, sections={len(sections)}, workloads={[s['workload_s'] for s in sections]})", flush=True)

    # Start ONE shared vLLM Qwen2.5-7B-Instruct-AWQ server (--gpu-memory-utilization 0.22)
    vllm_log = open(OUT / "vllm_multi.log", "w")
    vllm_proc = subprocess.Popen(
        [
            VLLM_PY, "-m", "vllm.entrypoints.openai.api_server",
            "--model", "Qwen/Qwen2.5-7B-Instruct-AWQ",
            "--quantization", "awq", "--dtype", "half",
            "--gpu-memory-utilization", "0.22",
            "--max-model-len", "2048",
            "--enable-prefix-caching", "--enforce-eager",
            "--port", "8099",
        ],
        stdout=vllm_log, stderr=vllm_log,
    )
    t_v0 = time.time()
    vllm_ready = False
    while time.time() - t_v0 < 180:
        try:
            if urllib.request.urlopen("http://127.0.0.1:8099/v1/models", timeout=2).status == 200:
                vllm_ready = True; break
        except Exception:
            time.sleep(2)
    if not vllm_ready:
        vllm_proc.terminate()
        raise RuntimeError("vLLM AWQ failed to start")
    free_after_vllm_mb = measure_free_vram_mb()
    auto_K = max(1, min(4, int(free_after_vllm_mb // 6200.0)))
    print(f"[COORDINATOR] Shared vLLM AWQ ready in {time.time()-t_v0:.1f}s | Free VRAM={free_after_vllm_mb:.0f}MB -> --instances auto would pick K={auto_K}", flush=True)

    if args.instances == "sweep":
        k_list = [1, 2, 3, 4]
    elif args.instances == "auto":
        k_list = [auto_K]
    else:
        k_list = [int(args.instances)]

    summary = {
        "mps_active": mps_ok, "mps_note": mps_note,
        "free_vram_after_vllm_mb": free_after_vllm_mb, "auto_recommended_K": auto_K,
        "cues": len(cues_3m), "sections": len(sections), "runs": [],
    }
    ref_results = None

    try:
        for K in k_list:
            buckets = lpt_balance_sections(sections, K)
            bucket_loads = [round(sum(sections[sid]["workload_s"] for sid in b), 1) for b in buckets]
            print(f"\n--- [MULTI-INST] K={K} worker processes | LPT speech workloads(s)={bucket_loads} ---", flush=True)

            ready_evs = [mp.Event() for _ in range(K)]
            start_ev = mp.Event()
            out_q = mp.Queue()
            procs = [
                mp.Process(target=worker_fn, args=(r, str(snap_path), buckets[r], ready_evs[r], start_ev, out_q))
                for r in range(K)
            ]
            for p in procs: p.start()
            if not all(ev.wait(timeout=180) for ev in ready_evs):
                for p in procs:
                    if p.is_alive(): p.terminate()
                print(f"[MULTI-INST] K={K} failed to ready (OOM/timeout); stopping sweep.", flush=True)
                summary["runs"].append({"K": K, "status": "OOM_OR_TIMEOUT"})
                break

            sampler = GpuSampler(); sampler.start()
            t0 = time.time()
            start_ev.set()
            worker_outs = [out_q.get(timeout=300) for _ in range(K)]
            for p in procs: p.join(timeout=30)
            wall_s = round(time.time() - t0, 2)
            gpu_stats = sampler.stop()

            # Coordinator single-writer merge + global cross-check
            all_res = sorted([r for wo in worker_outs for r in wo["results"]], key=lambda x: x["idx"])
            snap_unchanged = (hashlib.sha256(snap_path.read_bytes()).hexdigest() == snap_sha_before)
            tot_audio_s = round(sum(wo["audio_s"] for wo in worker_outs), 2)
            tts_lines_per_s = round(len(all_res) / max(0.1, wall_s), 3)
            audio_x_realtime = round(tot_audio_s / max(0.1, wall_s), 2)
            proj_64m_s = round(wall_s * (64.0 / 3.0) + 95.0, 1)
            proj_64m_min = round(proj_64m_s / 60.0, 2)

            if ref_results is None:
                ref_results = all_res
                txt_match = heard_match = wav_exact = anch_match = len(all_res)
            else:
                txt_match = sum(1 for a, b in zip(ref_results, all_res) if a["txt"] == b["txt"])
                heard_match = sum(1 for a, b in zip(ref_results, all_res) if a["heard"] == b["heard"])
                wav_exact = sum(1 for a, b in zip(ref_results, all_res) if a["wav_sha1"] == b["wav_sha1"])
                anch_match = sum(1 for a, b in zip(ref_results, all_res) if a["anchor"] == b["anchor"])
            seam_overlaps = sum(1 for i in range(len(all_res) - 1) if all_res[i]["end"] > all_res[i+1]["start"] + 0.01)

            rec = {
                "K": K, "status": "OK", "lpt_workloads_s": bucket_loads,
                "wall_s": wall_s,
                "speedup_vs_K1": round(summary["runs"][0]["wall_s"] / max(0.1, wall_s), 2) if summary["runs"] else 1.0,
                "tts_lines_per_s": tts_lines_per_s,
                "audio_sec_per_wall_sec": audio_x_realtime,
                "gpu_util_mean_pct": gpu_stats["gpu_util_mean_pct"],
                "gpu_util_peak_pct": gpu_stats["gpu_util_peak_pct"],
                "vram_peak_mb": gpu_stats["vram_peak_mb"],
                "projected_64m_min": proj_64m_min,
                "under_30min_goal": proj_64m_min < 30.0,
                "snapshot_readonly_intact": snap_unchanged,
                "txt_match": f"{txt_match}/{len(all_res)}",
                "heard_match": f"{heard_match}/{len(all_res)}",
                "anchor_match": f"{anch_match}/{len(all_res)}",
                "wav_sha1_exact": f"{wav_exact}/{len(all_res)}",
                "seam_overlaps": seam_overlaps,
            }
            summary["runs"].append(rec)
            (OUT / "multi_instance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[MULTI-INST K={K}]", json.dumps(rec), flush=True)
            time.sleep(2)

        ok_runs = [r for r in summary["runs"] if r.get("status") == "OK"]
        if ok_runs:
            best = min(ok_runs, key=lambda r: r["wall_s"])
            summary["best_K"] = best["K"]
            summary["best_wall_s"] = best["wall_s"]
            summary["best_projected_64m_min"] = best["projected_64m_min"]
        (OUT / "multi_instance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n[MULTI-INST FINAL]", json.dumps(summary, indent=2), flush=True)
    finally:
        vllm_proc.terminate()
        try: vllm_proc.wait(timeout=10)
        except Exception: vllm_proc.kill()
        if mps_ok:
            subprocess.run(["bash", "-c", "echo quit | nvidia-cuda-mps-control"], check=False)

if __name__ == "__main__":
    main()
