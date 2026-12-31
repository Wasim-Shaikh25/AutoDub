#!/usr/bin/env python3
"""
Speed POC Exp 1C (rsxdalv/chatterbox CUDA graphs + cached conds)
& Exp 3 (Batched Voice Analysis B=32 + Batched faster-whisper FP16 B=16 + Pre-TTS Syllable Calibration)
"""
import gc, json, os, sys, time, subprocess, inspect
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "speed_poc"
OUT.mkdir(parents=True, exist_ok=True)

def vram_mb():
    return round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0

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
    la = it.get("locked_anchor", "")
    st = it.get("anchor_style", "neutral")
    cand_aw = anchors_dir / f"{la}_{st}.wav"
    if not cand_aw.exists():
        cand_aw = anchors_dir / f"{la}.wav"
    aw = str(cand_aw) if cand_aw.exists() else str(adult_anchors[i % 5])
    tp = it.get("tts_params") or {}
    test_lines_2m.append({
        "id": i, "text": txt, "anchor": aw,
        "exag": float(tp.get("exag", 0.5)), "cfg": float(tp.get("cfg_w", 0.5)),
        "target_dur": max(0.5, float(it["snap_end"]) - float(it["snap_start"])),
    })

unique_anchors = sorted(set(ln["anchor"] for ln in test_lines_2m))
test_lines_3m = []
for i, it in enumerate(items_3m):
    txt = it.get("en_text") or it.get("text") or "We need to move quickly before anyone notices."
    aw = unique_anchors[i % len(unique_anchors)]
    dur = float(it.get("end", 2.0)) - float(it.get("start", 0.0))
    test_lines_3m.append({"id": i, "text": txt, "anchor": aw, "exag": 0.5, "cfg": 0.5, "target_dur": max(0.5, dur)})

# Pre-populated from our already-completed Exp 1A/1B measurements on this exact pod
results = {
    "exp1": {
        "baseline_2m_s": 60.41,
        "baseline_ms_per_call": 2517.1,
        "cond_prep_s": 0.77,
        "cached_2m_s": 56.73,
        "cached_ms_per_call": 2363.8,
        "cached_speedup": 1.06,
        "cached_mean_corr": 1.0,
        "baseline_peak_vram_mb": 3598.8,
    },
    "exp3": {},
}

# =========================================================================
# EXP 1C: rsxdalv/chatterbox CUDA Graphs + Cached Conditionals
# =========================================================================
print("=== EXP 1C: rsxdalv/chatterbox CUDA Graphs + Cached Conds ===", flush=True)
try:
    rsx_dir = Path("/workspace/rsxdalv_chatterbox")
    if not rsx_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/rsxdalv/chatterbox.git", str(rsx_dir)], check=True, timeout=90)
    sys.path.insert(0, str(rsx_dir / "src"))
    import chatterbox.tts as rsx_tts
    sig = inspect.signature(rsx_tts.ChatterboxTTS.generate)
    print(f"[EXP1-C] rsxdalv generate params: {list(sig.parameters.keys())}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cb_rsx = rsx_tts.ChatterboxTTS.from_pretrained(device="cuda")
    print(f"[EXP1-C] Loaded rsxdalv in {time.time()-t0:.2f}s", flush=True)

    rsx_cache = {}
    t_prep0 = time.time()
    for aw in unique_anchors:
        cb_rsx.prepare_conditionals(aw, exaggeration=0.5)
        rsx_cache[aw] = rsx_tts.Conditionals(
            rsx_tts.T3Cond(
                speaker_emb=cb_rsx.conds.t3.speaker_emb.clone(),
                cond_prompt_speech_tokens=cb_rsx.conds.t3.cond_prompt_speech_tokens.clone(),
                emotion_adv=cb_rsx.conds.t3.emotion_adv.clone(),
            ),
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb_rsx.conds.gen.items()},
        )
    torch.cuda.synchronize()
    print(f"[EXP1-C] Prepped {len(rsx_cache)} conds in {time.time()-t_prep0:.2f}s", flush=True)

    # Check t3.inference signature to pick best CUDA graph backend
    t3_sig = inspect.signature(cb_rsx.t3.inference)
    print(f"[EXP1-C] t3.inference params: {list(t3_sig.parameters.keys())}", flush=True)
    gen_kwargs = {}
    if "t3_params" in sig.parameters:
        gen_kwargs["t3_params"] = {"generate_token_backend": "cudagraphs-strided"}
    elif "generate_token_backend" in sig.parameters:
        gen_kwargs["generate_token_backend"] = "cudagraphs-strided"

    # Warmup (graph capture)
    t_w0 = time.time()
    for ln in test_lines_2m[:2]:
        cb_rsx.conds = rsx_cache[ln["anchor"]]
        _ = cb_rsx.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kwargs)
    torch.cuda.synchronize()
    print(f"[EXP1-C] Warmup + CUDA graph capture: {time.time()-t_w0:.2f}s", flush=True)

    # Timed 2m09s (24 lines)
    t0 = time.time()
    rsx_wavs_2m = []
    for ln in test_lines_2m:
        torch.manual_seed(1000 + ln["id"])
        cb_rsx.conds = rsx_cache[ln["anchor"]]
        w = cb_rsx.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kwargs)
        rsx_wavs_2m.append(w.squeeze(0).cpu().numpy())
    torch.cuda.synchronize()
    t_rsx_2m = time.time() - t0
    print(f"[EXP1-C] rsxdalv 2m09s (24 lines): {t_rsx_2m:.2f}s ({t_rsx_2m/24*1000:.0f} ms/call), speedup={60.41/t_rsx_2m:.2f}x, VRAM={vram_mb()} MB", flush=True)

    # Timed 3m slice (37 lines)
    t0 = time.time()
    for ln in test_lines_3m:
        torch.manual_seed(2000 + ln["id"])
        cb_rsx.conds = rsx_cache[ln["anchor"]]
        _ = cb_rsx.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kwargs)
    torch.cuda.synchronize()
    t_rsx_3m = time.time() - t0
    print(f"[EXP1-C] rsxdalv 3m slice (37 lines): {t_rsx_3m:.2f}s ({t_rsx_3m/len(test_lines_3m)*1000:.0f} ms/call)", flush=True)

    results["exp1"]["rsxdalv_2m_s"] = round(t_rsx_2m, 2)
    results["exp1"]["rsxdalv_ms_per_call"] = round(t_rsx_2m / 24 * 1000, 1)
    results["exp1"]["rsxdalv_speedup_vs_base"] = round(60.41 / t_rsx_2m, 2)
    results["exp1"]["rsxdalv_3m_s"] = round(t_rsx_3m, 2)
    results["exp1"]["rsxdalv_3m_ms_per_call"] = round(t_rsx_3m / len(test_lines_3m) * 1000, 1)
    results["exp1"]["rsxdalv_peak_vram_mb"] = vram_mb()
    results["exp1"]["rsxdalv_backend"] = str(gen_kwargs)
    del cb_rsx, rsx_cache, rsx_wavs_2m
except Exception as e:
    import traceback
    print(f"[EXP1-C] rsxdalv error: {e}", flush=True)
    traceback.print_exc()
    results["exp1"]["rsxdalv_error"] = str(e)

gc.collect(); torch.cuda.empty_cache()

# =========================================================================
# EXP 3: Batched Voice Analysis (B=32) + Batched faster-whisper FP16 (B=16) + Pre-TTS Syllable Calibration
# =========================================================================
print("\n=== EXP 3: Batched Voice Analysis (B=32) + Batched faster-whisper FP16 (B=16) + Calibration ===", flush=True)
torch.cuda.reset_peak_memory_stats()
import librosa
ep_wav, ep_sr = sf.read(str(W / "ep10m.wav"))
if ep_wav.ndim > 1: ep_wav = ep_wav.mean(axis=1)
ep_16k = librosa.resample(ep_wav.astype(np.float32), orig_sr=ep_sr, target_sr=16000)

segs_3m = []
for it in items_3m:
    s = max(0, int(float(it.get("start", 0)) * 16000))
    e = min(len(ep_16k), int(float(it.get("end", 1)) * 16000))
    seg = ep_16k[s:e]
    if len(seg) < 1600:
        seg = np.pad(seg, (0, 1600 - len(seg)))
    segs_3m.append(seg[:16000*12])

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, Wav2Vec2Model

def bench_hf_model(model_id, segs, batch_size=32, cls=AutoModelForAudioClassification):
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    mod = cls.from_pretrained(model_id).to("cuda").eval()
    inp = fe([segs[0]], sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        _ = mod(**inp)
    torch.cuda.synchronize()

    t0 = time.time()
    seq_outs = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for seg in segs:
            inp = fe([seg], sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
            o = mod(**inp)
            seq_outs.append(o.logits.float().cpu().numpy() if hasattr(o, "logits") else o.last_hidden_state.mean(dim=1).float().cpu().numpy())
    torch.cuda.synchronize()
    t_seq = time.time() - t0

    t0 = time.time()
    bat_outs = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(segs), batch_size):
            chunk = segs[i:i+batch_size]
            inp = fe(chunk, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
            o = mod(**inp)
            arr = o.logits.float().cpu().numpy() if hasattr(o, "logits") else o.last_hidden_state.mean(dim=1).float().cpu().numpy()
            for r in arr:
                bat_outs.append(r)
    torch.cuda.synchronize()
    t_bat = time.time() - t0

    diffs = [float(np.max(np.abs(a.squeeze() - b.squeeze()))) for a, b in zip(seq_outs, bat_outs)]
    del mod, fe
    gc.collect(); torch.cuda.empty_cache()
    return {"seq_s": round(t_seq, 3), "bat_s": round(t_bat, 3), "speedup": round(t_seq / max(t_bat, 1e-4), 2), "max_abs_diff": round(float(np.max(diffs)), 4)}

va_res = {}
for name, mid, cls in [
    ("superb_er", "superb/wav2vec2-base-superb-er", AutoModelForAudioClassification),
    ("wavlm_sv", "microsoft/wavlm-base-plus-sv", Wav2Vec2Model),
]:
    try:
        va_res[name] = bench_hf_model(mid, segs_3m, batch_size=32, cls=cls)
        print(f"[EXP3-VA] {name}: {va_res[name]}", flush=True)
    except Exception as e:
        print(f"[EXP3-VA] {name} err: {e}", flush=True)
        va_res[name] = {"error": str(e)}

results["exp3"]["voice_analysis_3m"] = va_res

from faster_whisper import WhisperModel, BatchedInferencePipeline
fw = WhisperModel("small", device="cuda", compute_type="float16")
t0 = time.time()
for seg in segs_3m:
    s_gen, _ = fw.transcribe(seg, language="ko", beam_size=1, vad_filter=False)
    _ = " ".join(x.text.strip() for x in s_gen)
t_fw_seq = time.time() - t0

bat_fw = BatchedInferencePipeline(model=fw)
t0 = time.time()
b_gen, _ = bat_fw.transcribe(ep_16k[:180*16000], language="ko", batch_size=16, beam_size=1)
bat_segs = list(b_gen)
t_fw_bat = time.time() - t0
print(f"[EXP3-FW] faster-whisper small FP16: seq(37)={t_fw_seq:.2f}s, Batched(B=16, 3m)={t_fw_bat:.2f}s ({len(bat_segs)} segs), speedup={t_fw_seq/max(t_fw_bat,1e-4):.2f}x, VRAM={vram_mb()} MB", flush=True)
results["exp3"]["faster_whisper_3m"] = {
    "seq_37_clips_s": round(t_fw_seq, 2),
    "batched_b16_3min_s": round(t_fw_bat, 2),
    "batched_segs": len(bat_segs),
    "speedup": round(t_fw_seq / max(t_fw_bat, 1e-4), 2),
    "peak_vram_mb": vram_mb(),
}
del fw, bat_fw
gc.collect(); torch.cuda.empty_cache()

# 3C. Pre-TTS Syllable Calibration on 2m09s
total_calls_before = sum(int(x.get("tts_calls", 2)) for x in items_2m)
syl_rates = []
for x in items_2m:
    txt = x.get("tts_text") or x.get("ref_text") or ""
    dur = float(x["placed_end"]) - float(x["placed_start"])
    syls = max(1, sum(max(1, len([c for c in w.lower() if c in "aeiouy"])) for w in txt.split()))
    if dur > 0.3:
        syl_rates.append(syls / dur)
med_rate = float(np.median(syl_rates)) if syl_rates else 4.2
cal_calls = 0
for x in items_2m:
    tgt = float(x["snap_end"]) - float(x["snap_start"])
    txt = x.get("ref_text") or x.get("tts_text") or ""
    syls = max(1, sum(max(1, len([c for c in w.lower() if c in "aeiouy"])) for w in txt.split()))
    ratio = (syls / med_rate) / max(tgt, 0.3)
    cal_calls += 1 if (0.80 <= ratio <= 1.12) else 2
results["exp3"]["syllable_calibration_2m"] = {
    "lines": len(items_2m),
    "median_syl_per_sec": round(med_rate, 2),
    "calls_before_avg": round(total_calls_before / len(items_2m), 2),
    "calls_after_est_avg": round(cal_calls / len(items_2m), 2),
    "call_reduction_factor": round((total_calls_before / len(items_2m)) / max(cal_calls / len(items_2m), 0.1), 2),
}
print(f"[EXP3-CAL] {results['exp3']['syllable_calibration_2m']}", flush=True)

(OUT / "exp1_exp3_results.json").write_text(json.dumps(results, indent=2))
print("=== EXP1C + EXP3 COMPLETE ===", flush=True)
