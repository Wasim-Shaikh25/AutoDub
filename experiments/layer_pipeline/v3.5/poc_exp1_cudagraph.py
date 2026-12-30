#!/usr/bin/env python3
"""Exp 1D: REAL rsxdalv/chatterbox 'faster' branch with CUDA graphs (cudagraphs-strided / cudagraphs-manual) + cached conds."""
import gc, json, os, sys, time, subprocess, inspect
from pathlib import Path
import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "speed_poc"
OUT.mkdir(parents=True, exist_ok=True)

rsx_dir = Path("/workspace/rsxdalv_chatterbox_faster")
if not rsx_dir.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-b", "faster", "https://github.com/rsxdalv/chatterbox.git", str(rsx_dir)], check=True, timeout=90)
sys.path.insert(0, str(rsx_dir / "src"))

import chatterbox.tts as rsx_tts
sig = inspect.signature(rsx_tts.ChatterboxTTS.generate)
print("[CG] generate params:", list(sig.parameters.keys()), flush=True)

rep_n1 = json.loads((W / "out" / "layered_sync_report_poc_2m09s_n1.json").read_text())
items_2m = rep_n1["segments"]
d_ep = json.loads((W / "dialogues_ep10m.json").read_text())
ep_all = d_ep if isinstance(d_ep, list) else d_ep.get("dialogues", d_ep.get("items", []))
items_3m = [x for x in ep_all if float(x.get("start", 0)) < 180.0]

anchors_dir = W / "anchors_v35_cache"
adult_anchors = [p for p in sorted(anchors_dir.glob("*.wav")) if "child" not in p.name.lower()]

test_lines_2m = []
for i, it in enumerate(items_2m):
    txt = it.get("tts_text") or it.get("ref_text") or "Hello there."
    la, st = it.get("locked_anchor", ""), it.get("anchor_style", "neutral")
    cand = anchors_dir / f"{la}_{st}.wav"
    if not cand.exists(): cand = anchors_dir / f"{la}.wav"
    aw = str(cand) if cand.exists() else str(adult_anchors[i % 5])
    tp = it.get("tts_params") or {}
    test_lines_2m.append({"id": i, "text": txt, "anchor": aw, "exag": float(tp.get("exag", 0.5)), "cfg": float(tp.get("cfg_w", 0.5))})

unique_anchors = sorted(set(ln["anchor"] for ln in test_lines_2m))
test_lines_3m = [{"id": i, "text": (it.get("en_text") or it.get("text") or "We need to move quickly."), "anchor": unique_anchors[i % len(unique_anchors)], "exag": 0.5, "cfg": 0.5} for i, it in enumerate(items_3m)]

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
cb = rsx_tts.ChatterboxTTS.from_pretrained(device="cuda")
print(f"[CG] Loaded rsxdalv faster in {time.time()-t0:.2f}s", flush=True)
t3_sig = inspect.signature(cb.t3.inference)
print("[CG] t3.inference params:", list(t3_sig.parameters.keys()), flush=True)

# Cache conditionals
cache = {}
for aw in unique_anchors:
    cb.prepare_conditionals(aw, exaggeration=0.5)
    cache[aw] = rsx_tts.Conditionals(
        rsx_tts.T3Cond(
            speaker_emb=cb.conds.t3.speaker_emb.clone(),
            cond_prompt_speech_tokens=cb.conds.t3.cond_prompt_speech_tokens.clone(),
            emotion_adv=cb.conds.t3.emotion_adv.clone(),
        ),
        {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb.conds.gen.items()},
    )

# Inspect what backend options exist
res = {}
for backend in ["cudagraphs-strided", "cudagraphs-manual", "cudagraphs"]:
    try:
        gen_kw = {}
        if "t3_params" in sig.parameters:
            gen_kw["t3_params"] = {"generate_token_backend": backend}
        elif "generate_token_backend" in sig.parameters:
            gen_kw["generate_token_backend"] = backend
        else:
            # check if t3.inference takes generate_token_backend
            if "generate_token_backend" in t3_sig.parameters:
                gen_kw["t3_params"] = {"generate_token_backend": backend}
        # Warmup 2 lines
        t_w0 = time.time()
        for ln in test_lines_2m[:2]:
            cb.conds = cache[ln["anchor"]]
            _ = cb.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kw)
        torch.cuda.synchronize()
        t_warm = time.time() - t_w0

        # 2m09s (24 lines)
        t0 = time.time()
        for ln in test_lines_2m:
            torch.manual_seed(1000 + ln["id"])
            cb.conds = cache[ln["anchor"]]
            _ = cb.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kw)
        torch.cuda.synchronize()
        t_2m = time.time() - t0

        # 3m slice (37 lines)
        t0 = time.time()
        for ln in test_lines_3m:
            torch.manual_seed(2000 + ln["id"])
            cb.conds = cache[ln["anchor"]]
            _ = cb.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kw)
        torch.cuda.synchronize()
        t_3m = time.time() - t0

        vram = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        res = {
            "backend": backend,
            "warmup_s": round(t_warm, 2),
            "2m09s_24lines_s": round(t_2m, 2),
            "2m09s_ms_per_call": round(t_2m / 24 * 1000, 1),
            "speedup_vs_base_2m": round(60.41 / t_2m, 2),
            "3m_37lines_s": round(t_3m, 2),
            "3m_ms_per_call": round(t_3m / len(test_lines_3m) * 1000, 1),
            "peak_vram_mb": vram,
        }
        print(f"[CG] SUCCESS backend={backend}: {res}", flush=True)
        break
    except Exception as e:
        print(f"[CG] backend={backend} failed: {e}", flush=True)
        res[f"err_{backend}"] = str(e)

(OUT / "exp1_cudagraph_results.json").write_text(json.dumps(res, indent=2))
print("=== EXP1D DONE ===", flush=True)
