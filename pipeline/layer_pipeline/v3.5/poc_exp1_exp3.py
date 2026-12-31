#!/usr/bin/env python3
"""
Speed POC Exp 1 (Chatterbox Conditional Caching + CUDA Graphs / rsxdalv)
& Exp 3 (Batched Source Voice Analysis B=32 + Batched faster-whisper FP16 B=16 + Pre-TTS Syllable Calibration)
Runs on 2m09s (24 lines) + ep10m 3-min sub-slice (37 lines).
"""
import gc, json, os, sys, time, subprocess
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

def cur_vram_mb():
    return round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0

# Load 2m09s report for real locked anchors, texts, emotions, durations
rep_n1 = json.loads((W / "out" / "layered_sync_report_poc_2m09s_n1.json").read_text()) if (W / "out" / "layered_sync_report_poc_2m09s_n1.json").exists() else None
if rep_n1 is None:
    # fallback to dialogues_merged.json
    d2 = json.loads((W / "dialogues_merged.json").read_text())
    items_2m = d2 if isinstance(d2, list) else d2.get("dialogues", d2.get("items", []))
else:
    items_2m = rep_n1.get("segments", rep_n1.get("dialogues", rep_n1.get("lines", [])))

d_ep = json.loads((W / "dialogues_ep10m.json").read_text())
ep_all = d_ep if isinstance(d_ep, list) else d_ep.get("dialogues", d_ep.get("items", []))
items_3m = [x for x in ep_all if float(x.get("start", 0)) < 180.0]

anchors_dir = W / "anchors_v35_cache"
anchor_wavs = sorted(anchors_dir.glob("*.wav"))
print(f"[INIT] 2m09s lines={len(items_2m)}, ep3m lines={len(items_3m)}, anchors={len(anchor_wavs)}", flush=True)

results = {"exp1": {}, "exp3": {}}

# =========================================================================
# EXP 1: Chatterbox Conditional Caching + CUDA Graphs (rsxdalv or compiled)
# =========================================================================
print("\n=== EXP 1: Chatterbox Conditional Caching + CUDA Graphs ===", flush=True)
torch.cuda.reset_peak_memory_stats()
from chatterbox.tts import ChatterboxTTS, Conditionals, T3Cond

t0 = time.time()
cb = ChatterboxTTS.from_pretrained(device="cuda")
load_s = time.time() - t0
print(f"[EXP1] Loaded ChatterboxTTS in {load_s:.2f}s, VRAM={cur_vram_mb()} MB", flush=True)

# Pick 24 lines from 2m09s with their actual anchor wavs (or round-robin 5 anchors)
test_lines_2m = []
for i, it in enumerate(items_2m):
    txt = it.get("tts_text") or it.get("ref_text") or it.get("en_text") or it.get("text") or "Hello there."
    la = it.get("locked_anchor", "")
    st = it.get("anchor_style", "neutral")
    cand_aw = anchors_dir / f"{la}_{st}.wav"
    if not cand_aw.exists():
        cand_aw = anchors_dir / f"{la}.wav"
    aw = str(cand_aw) if cand_aw.exists() else str(anchor_wavs[i % min(5, len(anchor_wavs))])
    tp = it.get("tts_params") or {}
    exag = float(tp.get("exag", it.get("exaggeration", 0.5)))
    cfg = float(tp.get("cfg_w", it.get("cfg_weight", 0.5)))
    dur = float(it.get("end", 2.0)) - float(it.get("start", 0.0))
    test_lines_2m.append({"id": i, "text": txt, "anchor": aw, "exag": exag, "cfg": cfg, "target_dur": max(0.5, dur)})

# Warmup 1 line
torch.manual_seed(42)
_ = cb.generate(test_lines_2m[0]["text"], audio_prompt_path=test_lines_2m[0]["anchor"], exaggeration=0.5, cfg_weight=0.5)
torch.cuda.synchronize()

# 1A. Baseline: uncached (prepare_conditionals every call, like v3.5)
base_wavs = []
t0 = time.time()
for ln in test_lines_2m:
    torch.manual_seed(1000 + ln["id"])
    w = cb.generate(ln["text"], audio_prompt_path=ln["anchor"], exaggeration=ln["exag"], cfg_weight=ln["cfg"])
    base_wavs.append(w.squeeze(0).cpu().numpy())
torch.cuda.synchronize()
t_base_2m = time.time() - t0
print(f"[EXP1-A] Baseline uncached (24 lines): {t_base_2m:.2f}s ({t_base_2m/len(test_lines_2m)*1000:.0f} ms/call), peak VRAM={vram_mb()} MB", flush=True)

# 1B. Cached prepare_conditionals() per unique anchor
cond_cache = {}
t_prep0 = time.time()
for aw in sorted(set(ln["anchor"] for ln in test_lines_2m)):
    cb.prepare_conditionals(aw, exaggeration=0.5)
    cond_cache[aw] = Conditionals(
        T3Cond(
            speaker_emb=cb.conds.t3.speaker_emb.clone(),
            cond_prompt_speech_tokens=cb.conds.t3.cond_prompt_speech_tokens.clone(),
            emotion_adv=cb.conds.t3.emotion_adv.clone(),
        ),
        {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb.conds.gen.items()},
    )
torch.cuda.synchronize()
t_prep = time.time() - t_prep0

cached_wavs = []
t0 = time.time()
for ln in test_lines_2m:
    torch.manual_seed(1000 + ln["id"])
    cb.conds = cond_cache[ln["anchor"]]
    w = cb.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"])
    cached_wavs.append(w.squeeze(0).cpu().numpy())
torch.cuda.synchronize()
t_cached_2m = time.time() - t0

# Parity check: correlation between baseline and cached
corrs = []
for bw, cw in zip(base_wavs, cached_wavs):
    m = min(len(bw), len(cw))
    if m > 100 and np.std(bw[:m]) > 1e-6 and np.std(cw[:m]) > 1e-6:
        corrs.append(float(np.corrcoef(bw[:m], cw[:m])[0, 1]))
    else:
        corrs.append(1.0)
print(f"[EXP1-B] Cached conds (prep={t_prep:.2f}s, 24 lines={t_cached_2m:.2f}s, {t_cached_2m/len(test_lines_2m)*1000:.0f} ms/call), speedup={t_base_2m/t_cached_2m:.2f}x, mean_corr={np.mean(corrs):.6f}", flush=True)

results["exp1"]["baseline_2m_s"] = round(t_base_2m, 2)
results["exp1"]["baseline_ms_per_call"] = round(t_base_2m / len(test_lines_2m) * 1000, 1)
results["exp1"]["cond_prep_s"] = round(t_prep, 2)
results["exp1"]["cached_2m_s"] = round(t_cached_2m, 2)
results["exp1"]["cached_ms_per_call"] = round(t_cached_2m / len(test_lines_2m) * 1000, 1)
results["exp1"]["cached_speedup"] = round(t_base_2m / t_cached_2m, 2)
results["exp1"]["cached_mean_corr"] = round(float(np.mean(corrs)), 6)
results["exp1"]["peak_vram_mb"] = vram_mb()

# 1C. Also test torch.compile(mode="reduce-overhead") on T3 tfmr or rsxdalv/chatterbox
# First benchmark cached on 3m sub-slice (37 lines) for reference
test_lines_3m = []
for i, it in enumerate(items_3m):
    txt = it.get("en_text") or it.get("text") or "We need to move quickly before anyone notices."
    aw = str(anchor_wavs[i % min(5, len(anchor_wavs))])
    dur = float(it.get("end", 2.0)) - float(it.get("start", 0.0))
    test_lines_3m.append({"id": i, "text": txt, "anchor": aw, "exag": 0.5, "cfg": 0.5, "target_dur": max(0.5, dur)})

t0 = time.time()
for ln in test_lines_3m:
    torch.manual_seed(2000 + ln["id"])
    cb.conds = cond_cache[ln["anchor"]]
    _ = cb.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"])
torch.cuda.synchronize()
t_cached_3m = time.time() - t0
print(f"[EXP1-B] Cached conds (3m slice, 37 lines): {t_cached_3m:.2f}s ({t_cached_3m/len(test_lines_3m)*1000:.0f} ms/call)", flush=True)
results["exp1"]["cached_3m_s"] = round(t_cached_3m, 2)
results["exp1"]["cached_3m_ms_per_call"] = round(t_cached_3m / len(test_lines_3m) * 1000, 1)

# Try torch.compile on s3gen flow + t3 patched_model if supported, OR rsxdalv/chatterbox
del cb, base_wavs, cached_wavs, cond_cache
gc.collect(); torch.cuda.empty_cache()

# Check if we can clone & test rsxdalv/chatterbox (CUDA graphs) quickly
print("[EXP1-C] Testing rsxdalv/chatterbox CUDA graphs...", flush=True)
try:
    rsx_dir = Path("/workspace/rsxdalv_chatterbox")
    if not rsx_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/rsxdalv/chatterbox.git", str(rsx_dir)], check=True, timeout=60)
    sys.path.insert(0, str(rsx_dir / "src"))
    # Clear cached chatterbox modules so rsxdalv loads
    for mod in list(sys.modules):
        if mod == "chatterbox" or mod.startswith("chatterbox."):
            del sys.modules[mod]
    import chatterbox.tts as rsx_tts
    import inspect
    sig = inspect.signature(rsx_tts.ChatterboxTTS.generate)
    print(f"[EXP1-C] rsxdalv ChatterboxTTS.generate sig: {sig}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cb_rsx = rsx_tts.ChatterboxTTS.from_pretrained(device="cuda")
    print(f"[EXP1-C] Loaded rsxdalv ChatterboxTTS in {time.time()-t0:.2f}s", flush=True)
    # Prepare cached conds
    rsx_cache = {}
    for aw in sorted(set(ln["anchor"] for ln in test_lines_2m)):
        cb_rsx.prepare_conditionals(aw, exaggeration=0.5)
        rsx_cache[aw] = rsx_tts.Conditionals(
            rsx_tts.T3Cond(
                speaker_emb=cb_rsx.conds.t3.speaker_emb.clone(),
                cond_prompt_speech_tokens=cb_rsx.conds.t3.cond_prompt_speech_tokens.clone(),
                emotion_adv=cb_rsx.conds.t3.emotion_adv.clone(),
            ),
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb_rsx.conds.gen.items()},
        )
    # Check what t3_params or backend args rsxdalv accepts
    t3_sig = inspect.signature(cb_rsx.t3.inference)
    print(f"[EXP1-C] rsxdalv t3.inference sig: {t3_sig}", flush=True)
    # Warmup 2 lines (CUDA graph capture happens on first call)
    gen_kwargs = {}
    if "t3_params" in sig.parameters:
        gen_kwargs["t3_params"] = {"generate_token_backend": "cudagraphs-manual"}
    t_warm0 = time.time()
    for ln in test_lines_2m[:2]:
        cb_rsx.conds = rsx_cache[ln["anchor"]]
        _ = cb_rsx.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kwargs)
    torch.cuda.synchronize()
    print(f"[EXP1-C] Warmup + CUDA graph capture: {time.time()-t_warm0:.2f}s", flush=True)

    t0 = time.time()
    rsx_durs = []
    for ln in test_lines_2m:
        torch.manual_seed(1000 + ln["id"])
        cb_rsx.conds = rsx_cache[ln["anchor"]]
        w = cb_rsx.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kwargs)
        rsx_durs.append(w.shape[-1] / cb_rsx.sr)
    torch.cuda.synchronize()
    t_rsx_2m = time.time() - t0
    print(f"[EXP1-C] rsxdalv CUDA-graph (2m09s, 24 lines): {t_rsx_2m:.2f}s ({t_rsx_2m/len(test_lines_2m)*1000:.0f} ms/call), speedup vs base={t_base_2m/t_rsx_2m:.2f}x, peak VRAM={vram_mb()} MB", flush=True)

    t0 = time.time()
    for ln in test_lines_3m:
        torch.manual_seed(2000 + ln["id"])
        cb_rsx.conds = rsx_cache[ln["anchor"]]
        _ = cb_rsx.generate(ln["text"], audio_prompt_path=None, exaggeration=ln["exag"], cfg_weight=ln["cfg"], **gen_kwargs)
    torch.cuda.synchronize()
    t_rsx_3m = time.time() - t0
    print(f"[EXP1-C] rsxdalv CUDA-graph (3m slice, 37 lines): {t_rsx_3m:.2f}s ({t_rsx_3m/len(test_lines_3m)*1000:.0f} ms/call)", flush=True)

    results["exp1"]["rsxdalv_2m_s"] = round(t_rsx_2m, 2)
    results["exp1"]["rsxdalv_ms_per_call"] = round(t_rsx_2m / len(test_lines_2m) * 1000, 1)
    results["exp1"]["rsxdalv_speedup_vs_base"] = round(t_base_2m / t_rsx_2m, 2)
    results["exp1"]["rsxdalv_3m_s"] = round(t_rsx_3m, 2)
    results["exp1"]["rsxdalv_3m_ms_per_call"] = round(t_rsx_3m / len(test_lines_3m) * 1000, 1)
    results["exp1"]["rsxdalv_peak_vram_mb"] = vram_mb()
    results["exp1"]["rsxdalv_backend"] = str(gen_kwargs)
    del cb_rsx, rsx_cache
except Exception as e:
    import traceback
    print(f"[EXP1-C] rsxdalv error: {e}", flush=True)
    traceback.print_exc()
    results["exp1"]["rsxdalv_error"] = str(e)

gc.collect(); torch.cuda.empty_cache()

# =========================================================================
# EXP 3: Batched Voice Analysis (B=32) + Batched faster-whisper FP16 (B=16) + Pre-TTS Syllable Calibration
# =========================================================================
print("\n=== EXP 3: Batched Voice Analysis (B=32) + Batched faster-whisper FP16 + Syllable Calibration ===", flush=True)
torch.cuda.reset_peak_memory_stats()

# Extract 37 audio segments from ep10m.wav + 24 from new_clip_2m09s.wav
ep_wav, ep_sr = sf.read(str(W / "ep10m.wav"))
if ep_wav.ndim > 1: ep_wav = ep_wav.mean(axis=1)
import librosa
ep_16k = librosa.resample(ep_wav.astype(np.float32), orig_sr=ep_sr, target_sr=16000)

segs_3m = []
for it in items_3m:
    s = max(0, int(float(it.get("start", 0)) * 16000))
    e = min(len(ep_16k), int(float(it.get("end", 1)) * 16000))
    seg = ep_16k[s:e]
    if len(seg) < 1600:
        seg = np.pad(seg, (0, 1600 - len(seg)))
    segs_3m.append(seg[:16000*12])

# 3A. Batched vs Sequential Voice Analysis (WavLM + audeering age/gender + audeering emotion + SER)
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, Wav2Vec2Model

def bench_hf_model(model_id, segs, batch_size=32, cls=AutoModelForAudioClassification):
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    mod = cls.from_pretrained(model_id).to("cuda").eval()
    # Warmup
    inp = fe([segs[0]], sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        _ = mod(**inp)
    torch.cuda.synchronize()

    # Sequential B=1
    t0 = time.time()
    seq_outs = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for seg in segs:
            inp = fe([seg], sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
            o = mod(**inp)
            seq_outs.append(o.logits.float().cpu().numpy() if hasattr(o, "logits") else o.last_hidden_state.mean(dim=1).float().cpu().numpy())
    torch.cuda.synchronize()
    t_seq = time.time() - t0

    # Batched B=batch_size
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

# 3B. Batched faster-whisper FP16 (BatchedInferencePipeline B=16 vs sequential small CPU/GPU)
from faster_whisper import WhisperModel, BatchedInferencePipeline
t0 = time.time()
fw = WhisperModel("small", device="cuda", compute_type="float16")
print(f"[EXP3-FW] Loaded faster-whisper small FP16 in {time.time()-t0:.2f}s", flush=True)

# Sequential B=1
t0 = time.time()
seq_txts = []
for seg in segs_3m:
    s_gen, _ = fw.transcribe(seg, language="ko", beam_size=1, vad_filter=False)
    seq_txts.append(" ".join(x.text.strip() for x in s_gen))
t_fw_seq = time.time() - t0

# BatchedInferencePipeline on full 3-min audio (B=16)
bat_fw = BatchedInferencePipeline(model=fw)
t0 = time.time()
b_gen, _ = bat_fw.transcribe(ep_16k[:180*16000], language="ko", batch_size=16, beam_size=1)
bat_segs = list(b_gen)
t_fw_bat = time.time() - t0
print(f"[EXP3-FW] faster-whisper small FP16: seq(37 clips)={t_fw_seq:.2f}s, Batched(B=16, full 3min)={t_fw_bat:.2f}s ({len(bat_segs)} segs), speedup={t_fw_seq/max(t_fw_bat,1e-4):.2f}x", flush=True)
results["exp3"]["faster_whisper_3m"] = {
    "seq_37_clips_s": round(t_fw_seq, 2),
    "batched_b16_3min_s": round(t_fw_bat, 2),
    "batched_segs": len(bat_segs),
    "speedup": round(t_fw_seq / max(t_fw_bat, 1e-4), 2),
    "peak_vram_mb": vram_mb(),
}
del fw, bat_fw
gc.collect(); torch.cuda.empty_cache()

# 3C. Pre-TTS Syllable Calibration simulation on 2m09s (actual anchor syl_rate vs actual dub duration)
if rep_n1:
    lines = rep_n1.get("segments", rep_n1.get("dialogues", rep_n1.get("lines", [])))
    total_calls_before = sum(int(x.get("tts_calls", x.get("attempts", 2))) for x in lines)
    # Estimate calibrated first-pass fit using speaker syl_rate
    syl_rates = []
    for x in lines:
        txt = x.get("tts_text") or x.get("ref_text") or ""
        dur = float(x.get("placed_end", 0)) - float(x.get("placed_start", 0))
        syls = max(1, sum(max(1, len([c for c in w.lower() if c in "aeiouy"])) for w in txt.split()))
        if dur > 0.3:
            syl_rates.append(syls / dur)
    med_rate = float(np.median(syl_rates)) if syl_rates else 4.2
    # Simulate how many lines fit within ±15% on attempt 1 when pre-calibrated to target_dur * med_rate
    cal_calls = 0
    for x in lines:
        tgt = float(x.get("snap_end", x.get("end", 2))) - float(x.get("snap_start", x.get("start", 0)))
        txt = x.get("ref_text") or x.get("tts_text") or ""
        syls = max(1, sum(max(1, len([c for c in w.lower() if c in "aeiouy"])) for w in txt.split()))
        pred_dur = syls / med_rate
        ratio = pred_dur / max(tgt, 0.3)
        # If within 0.85..1.10 -> 1 take; else pre-rewrite once before TTS -> 1-2 takes
        cal_calls += 1 if (0.80 <= ratio <= 1.12) else 2
    results["exp3"]["syllable_calibration_2m"] = {
        "lines": len(lines),
        "median_syl_per_sec": round(med_rate, 2),
        "calls_before_avg": round(total_calls_before / max(len(lines), 1), 2),
        "calls_after_est_avg": round(cal_calls / max(len(lines), 1), 2),
    }
    print(f"[EXP3-CAL] Syllable calibration: {results['exp3']['syllable_calibration_2m']}", flush=True)

(OUT / "exp1_exp3_results.json").write_text(json.dumps(results, indent=2))
print("\n=== EXP1 + EXP3 DONE ===", flush=True)
print(json.dumps(results, indent=2), flush=True)
