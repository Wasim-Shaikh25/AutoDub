#!/usr/bin/env python3
"""Phase C.3: Emotion Detector GPU POC (emotion2vec_plus_large, SenseVoiceSmall, WavLM-Large MSP-Dim SAILER)
on 2m09s (24 lines) and clip3 (16 lines) source Korean vs dubbed English audio."""
import gc, json, os, re, tempfile, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")
os.environ.setdefault("MODELSCOPE_CACHE", "/workspace/ms_cache")

W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "emo_poc"
OUT.mkdir(parents=True, exist_ok=True)

def load_mono_16k(wav_path):
    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(16000, sr)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x, 16000

def extract_pairs(rep_path, voc_wav_path, dub_fg_path, tag):
    rep = json.loads(Path(rep_path).read_text())
    voc, sr = load_mono_16k(voc_wav_path)
    dub, _ = load_mono_16k(dub_fg_path)
    tmp_dir = OUT / f"clips_{tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for s in rep["segments"]:
        did = s["dialogue_id"]
        ks, ke = float(s["ko_active_start"]), float(s["ko_active_end"])
        ds, de = float(s["placed_start"]), float(s["placed_end"])
        k_seg = voc[max(0, int(ks*sr)):min(len(voc), int(ke*sr))]
        d_seg = dub[max(0, int(ds*sr)):min(len(dub), int(de*sr))]
        if len(k_seg) < 1600: k_seg = np.pad(k_seg, (0, 1600 - len(k_seg)))
        if len(d_seg) < 1600: d_seg = np.pad(d_seg, (0, 1600 - len(d_seg)))
        kp = tmp_dir / f"{did}_ko.wav"
        dp = tmp_dir / f"{did}_en.wav"
        sf.write(str(kp), k_seg, sr, subtype="PCM_16")
        sf.write(str(dp), d_seg, sr, subtype="PCM_16")
        pairs.append({
            "id": did, "ref_text": s["ref_text"], "tts_text": s["tts_text"],
            "target_emo": s.get("target_emo_cat", "neutral"),
            "base_ko_ser": s.get("ko_ser_emo", "neu"), "base_en_ser": s.get("dub_ser_emo", "neu"),
            "base_emo_pass": s.get("emo_pass", False),
            "ko_wav": str(kp), "en_wav": str(dp),
            "ko_arr": k_seg, "en_arr": d_seg,
        })
    return pairs

datasets = {
    "2m09s": extract_pairs(
        W / "out/layered_sync_report_v351_2m09s_n4.json",
        W / "demucs_v351_2m09s_n4/htdemucs/new_clip_2m09s/vocals.wav",
        W / "out/dubbed_fg_vocals_v351_2m09s_n4.wav", "2m09s"
    ),
    "clip3": extract_pairs(
        W / "out/layered_sync_report_v351_clip3_n4.json",
        W / "demucs_v351_clip3_n4/htdemucs/clip3_44k/vocals.wav",
        W / "out/dubbed_fg_vocals_v351_clip3_n4.wav", "clip3"
    ),
}

POL_GROUP = {
    "angry": "neg_high", "fearful": "neg_high", "disgusted": "neg_high",
    "sad": "neg_low", "happy": "pos", "surprised": "pos",
    "neutral": "neu", "other": "neu", "unknown": "neu",
    "ang": "neg_high", "fea": "neg_high", "dis": "neg_high",
    "sad": "neg_low", "hap": "pos", "sur": "pos", "neu": "neu",
    "ANGRY": "neg_high", "FEARFUL": "neg_high", "DISGUSTED": "neg_high",
    "SAD": "neg_low", "HAPPY": "pos", "SURPRISED": "pos", "NEUTRAL": "neu", "EMO_UNKNOWN": "neu",
}

results = {"models": {}, "per_dataset": {}}

def vram_mb():
    return round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0

# ---- Model 1: emotion2vec+ large (FunASR, hub="hf") ----
print("\n[EMO-POC 1] Loading emotion2vec/emotion2vec_plus_large...", flush=True)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
from funasr import AutoModel
e2v = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf", device="cuda:0")
e2v_load_s = round(time.time() - t0, 2)
e2v_out = {}
t1 = time.time()
n_utts = 0
for ds_name, pairs in datasets.items():
    e2v_out[ds_name] = []
    ko_embs, en_embs = [], []
    for p in pairs:
        rk = e2v.generate(p["ko_wav"], granularity="utterance", extract_embedding=True)[0]
        re_ = e2v.generate(p["en_wav"], granularity="utterance", extract_embedding=True)[0]
        n_utts += 2
        labels = [l.split("/")[-1].lower() for l in rk["labels"]]
        sk = np.array(rk["scores"], dtype=np.float32)
        se = np.array(re_["scores"], dtype=np.float32)
        # Drop '<unk>' / 'unknown' when ranking top-1 if another class has mass
        ek = np.array(rk["feats"], dtype=np.float32)
        ee = np.array(re_["feats"], dtype=np.float32)
        ek = ek / (np.linalg.norm(ek) + 1e-9)
        ee = ee / (np.linalg.norm(ee) + 1e-9)
        ko_embs.append(ek); en_embs.append(ee)
        klab = labels[int(np.argmax(sk))]
        elab = labels[int(np.argmax(se))]
        k_top2 = {labels[i] for i in np.argsort(sk)[-2:]}
        e_top2 = {labels[i] for i in np.argsort(se)[-2:]}
        prob_cos = float(np.dot(sk, se) / (np.linalg.norm(sk)*np.linalg.norm(se) + 1e-9))
        e2v_out[ds_name].append({
            "id": p["id"], "ko_lab": klab, "en_lab": elab,
            "ko_conf": round(float(np.max(sk)), 3), "en_conf": round(float(np.max(se)), 3),
            "exact_match": (klab == elab),
            "top2_match": bool(k_top2 & e_top2),
            "pol_match": (POL_GROUP.get(klab, "neu") == POL_GROUP.get(elab, "neu")),
            "prob_cos": round(prob_cos, 3),
            "raw_emb_cos": round(float(np.dot(ek, ee)), 3),
        })
    # Language mean-centered (CORAL) embedding cosine!
    mu_k = np.mean(ko_embs, axis=0)
    mu_e = np.mean(en_embs, axis=0)
    for idx, row in enumerate(e2v_out[ds_name]):
        ck = ko_embs[idx] - mu_k; ck /= (np.linalg.norm(ck) + 1e-9)
        ce = en_embs[idx] - mu_e; ce /= (np.linalg.norm(ce) + 1e-9)
        row["centered_emb_cos"] = round(float(np.dot(ck, ce)), 3)
e2v_ms = round((time.time() - t1) * 1000.0 / max(1, n_utts), 1)
e2v_vram = vram_mb()
results["models"]["emotion2vec_plus_large"] = {"load_s": e2v_load_s, "ms_per_utt": e2v_ms, "peak_vram_mb": e2v_vram}
del e2v; gc.collect(); torch.cuda.empty_cache()

# ---- Model 2: SenseVoiceSmall (FunASR, hub="hf") ----
print("\n[EMO-POC 2] Loading FunAudioLLM/SenseVoiceSmall...", flush=True)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
sv = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0")
sv_load_s = round(time.time() - t0, 2)
sv_out = {}
t1 = time.time()
def parse_sv_tag(txt):
    m = re.search(r"<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|EMO_UNKNOWN)\|>", txt)
    ev = re.findall(r"<\|(Laughter|BGM|Applause|Cry|Cough|Sneeze|Speech)\|>", txt)
    return (m.group(1) if m else "NEUTRAL"), ev

for ds_name, pairs in datasets.items():
    sv_out[ds_name] = []
    for p in pairs:
        rk = sv.generate(input=p["ko_wav"], language="ko", use_itn=False)[0]["text"]
        re_ = sv.generate(input=p["en_wav"], language="en", use_itn=False)[0]["text"]
        kl, kev = parse_sv_tag(rk)
        el, eev = parse_sv_tag(re_)
        sv_out[ds_name].append({
            "id": p["id"], "ko_lab": kl, "en_lab": el,
            "ko_events": kev, "en_events": eev,
            "exact_match": (kl == el),
            "pol_match": (POL_GROUP.get(kl, "neu") == POL_GROUP.get(el, "neu")),
        })
sv_ms = round((time.time() - t1) * 1000.0 / max(1, n_utts), 1)
sv_vram = vram_mb()
results["models"]["SenseVoiceSmall"] = {"load_s": sv_load_s, "ms_per_utt": sv_ms, "peak_vram_mb": sv_vram}
del sv; gc.collect(); torch.cuda.empty_cache()

# ---- Model 3: WavLM-Large MSP-Podcast Dimensional (tiantiaf / SAILER IS2025 or audeering calibrated) ----
print("\n[EMO-POC 3] Loading dimensional intensity model (WavLM-Large MSP-Dim / audeering calibrated)...", flush=True)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor, Wav2Vec2Processor
dim_model_name = "tiantiaf/wavlm-large-msp-podcast-emotion-dim"
dim_out = {}
import sys as _sys
_sys.path.insert(0, str(W))
from v35_emotion_and_chunking import load_emo_dim_model, predict_emo_dim
import layer_dub_v34 as _v34
dim_used = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (z-score calibrated)"
_ep, _em = load_emo_dim_model("cuda")
def pred_dim(arr):
    d = predict_emo_dim(_ep, _em, arr, 16000, "cuda", _v34.resample_audio)
    return float(d["arousal"]), float(d["dominance"]), float(d["valence"])

dim_load_s = round(time.time() - t0, 2)
t1 = time.time()
for ds_name, pairs in datasets.items():
    raw_k, raw_e = [], []
    for p in pairs:
        raw_k.append(pred_dim(p["ko_arr"]))
        raw_e.append(pred_dim(p["en_arr"]))
    ak = np.array([x[0] for x in raw_k]); ae = np.array([x[0] for x in raw_e])
    vk = np.array([x[2] for x in raw_k]); ve = np.array([x[2] for x in raw_e])
    # Per-language z-score calibration!
    zk = (ak - ak.mean()) / (ak.std() + 1e-6)
    ze = (ae - ae.mean()) / (ae.std() + 1e-6)
    val_bias = max(0.0, float(vk.mean() - ve.mean()))
    dim_out[ds_name] = []
    for i, p in enumerate(pairs):
        z_diff = abs(float(zk[i] - ze[i]))
        raw_ad = abs(float(ak[i] - ae[i]))
        adj_vk = max(0.0, min(1.0, float(vk[i]) - val_bias)) if vk[i] > ve[i] else float(vk[i])
        dir_vd = abs(adj_vk - float(ve[i]))
        dim_out[ds_name].append({
            "id": p["id"], "ko_aro": round(float(ak[i]), 3), "en_aro": round(float(ae[i]), 3),
            "raw_dAro": round(raw_ad, 3), "z_dAro": round(z_diff, 3),
            "intensity_z_pass": (z_diff <= 0.85 or raw_ad <= 0.20),
            "dir_dVal": round(dir_vd, 3),
        })
dim_ms = round((time.time() - t1) * 1000.0 / max(1, n_utts), 1)
dim_vram = vram_mb()
results["models"][dim_used] = {"load_s": dim_load_s, "ms_per_utt": dim_ms, "peak_vram_mb": dim_vram}

# ---- Aggregate & Cross-Detector Agreement ----
for ds_name, pairs in datasets.items():
    n = len(pairs)
    e2 = e2v_out[ds_name]
    s2 = sv_out[ds_name]
    d2 = dim_out[ds_name]
    # Cross-detector agreement (emotion2vec vs SenseVoice polarity group on Korean & English)
    agree_ko = sum(1 for i in range(n) if POL_GROUP.get(e2[i]["ko_lab"], "neu") == POL_GROUP.get(s2[i]["ko_lab"], "neu"))
    agree_en = sum(1 for i in range(n) if POL_GROUP.get(e2[i]["en_lab"], "neu") == POL_GROUP.get(s2[i]["en_lab"], "neu"))
    # Combined new metric: intensity_z_pass AND (e2v pol_match OR sv pol_match OR e2v centered_emb_cos >= 0.45)
    combined_pass = sum(
        1 for i in range(n)
        if d2[i]["intensity_z_pass"] and (e2[i]["pol_match"] or s2[i]["pol_match"] or e2[i]["centered_emb_cos"] >= 0.45)
    )
    results["per_dataset"][ds_name] = {
        "n": n,
        "baseline_superb_cat_match": sum(1 for p in pairs if p["base_ko_ser"] == p["base_en_ser"]),
        "baseline_v351_emo_pass": sum(1 for p in pairs if p["base_emo_pass"]),
        "e2v_exact_match": sum(1 for r in e2 if r["exact_match"]),
        "e2v_top2_match": sum(1 for r in e2 if r["top2_match"]),
        "e2v_pol_match": sum(1 for r in e2 if r["pol_match"]),
        "e2v_mean_prob_cos": round(float(np.mean([r["prob_cos"] for r in e2])), 3),
        "e2v_mean_raw_emb_cos": round(float(np.mean([r["raw_emb_cos"] for r in e2])), 3),
        "e2v_mean_centered_emb_cos": round(float(np.mean([r["centered_emb_cos"] for r in e2])), 3),
        "sv_exact_match": sum(1 for r in s2 if r["exact_match"]),
        "sv_pol_match": sum(1 for r in s2 if r["pol_match"]),
        "dim_intensity_z_pass": sum(1 for r in d2 if r["intensity_z_pass"]),
        "dim_mean_raw_dAro": round(float(np.mean([r["raw_dAro"] for r in d2])), 3),
        "dim_mean_z_dAro": round(float(np.mean([r["z_dAro"] for r in d2])), 3),
        "e2v_vs_sv_agree_ko": f"{agree_ko}/{n}",
        "e2v_vs_sv_agree_en": f"{agree_en}/{n}",
        "combined_new_metric_pass": f"{combined_pass}/{n}",
        "lines": [
            {
                "id": pairs[i]["id"], "ref": pairs[i]["ref_text"][:50],
                "target": pairs[i]["target_emo"],
                "e2v": f"{e2[i]['ko_lab']}->{e2[i]['en_lab']}(cos={e2[i]['centered_emb_cos']})",
                "sv": f"{s2[i]['ko_lab']}->{s2[i]['en_lab']}",
                "dim": f"zA={d2[i]['z_dAro']}(ok={d2[i]['intensity_z_pass']})",
            } for i in range(n)
        ],
    }

(OUT / "emo_poc_summary.json").write_text(json.dumps(results, indent=2))
print("\n[EMO-POC SUMMARY]", json.dumps({k: v for k, v in results.items() if k != "per_dataset"}, indent=2))
for ds_name, d in results["per_dataset"].items():
    print(f"=== {ds_name} ===", json.dumps({k: v for k, v in d.items() if k != "lines"}, indent=2))
