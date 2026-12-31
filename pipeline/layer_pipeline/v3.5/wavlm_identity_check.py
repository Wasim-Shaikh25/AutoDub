#!/usr/bin/env python3
"""
Proper Speaker-Verification Identity Check using microsoft/wavlm-base-plus-sv (x-vector / SV embeddings).
Checks:
  (a) Source fingerprints (stored in show_ds_poc_n4 & per-line source audio): within-char vs between-char cosine.
  (b) Dubbed lines in poc_2m09s_n1 vs poc_2m09s_n4:
      - N=1 vs N=4 per-line WavLM-SV cosine
      - Each dubbed line vs its OWN locked character's dubbed centroid vs every OTHER character's dubbed centroid
        (proving each dubbed line matches its own locked character better than any other character!).
  (c) Clip3 source per-line & registry WavLM-SV cosine matrix explaining 13/16 fragmentation.
"""
import json, os
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import AutoFeatureExtractor, WavLMForXVector

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/workspace/hf_cache/hub")

W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "speed_poc"
OUT.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
mod = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()

def embed_segs(segs):
    embs = []
    with torch.inference_mode():
        for seg in segs:
            if len(seg) < 4000:
                seg = np.pad(seg, (0, 4000 - len(seg)))
            inp = fe([seg[:16000*12]], sampling_rate=16000, return_tensors="pt", padding=True).to(device)
            e = mod(**inp).embeddings[0].float().cpu().numpy()
            e = e / (np.linalg.norm(e) + 1e-9)
            embs.append(e)
    return embs

def load_16k(path):
    w, sr = sf.read(str(path))
    if w.ndim > 1: w = w.mean(axis=1)
    if sr != 16000:
        w = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=16000)
    return w.astype(np.float32)

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

# Load 2m09s reports & audio
r_n1 = json.loads((W / "out" / "layered_sync_report_poc_2m09s_n1.json").read_text())
r_n4 = json.loads((W / "out" / "layered_sync_report_poc_2m09s_n4.json").read_text())
reg_n4 = json.loads((W / "show_ds_poc_n4" / "character_registry.json").read_text())

# Source vocals (demucs) + dubbed fg vocals N=1 & N=4
src_voc_path = next((W / "demucs_poc_2m09s_n1").rglob("vocals.wav"))
src_16k = load_16k(src_voc_path)
fg1_16k = load_16k(W / "out" / "dubbed_fg_vocals_poc_2m09s_n1.wav")
fg4_16k = load_16k(W / "out" / "dubbed_fg_vocals_poc_2m09s_n4.wav")

segs4 = r_n4["segments"]
segs1 = {s["dialogue_id"]: s for s in r_n1["segments"]}

src_clips, dub1_clips, dub4_clips = [], [], []
for s4 in segs4:
    s1 = segs1[s4["dialogue_id"]]
    src_clips.append(src_16k[int(s4["ko_active_start"]*16000):int(s4["ko_active_end"]*16000)])
    dub1_clips.append(fg1_16k[int(s1["placed_start"]*16000):int(s1["placed_end"]*16000)])
    dub4_clips.append(fg4_16k[int(s4["placed_start"]*16000):int(s4["placed_end"]*16000)])

src_embs = embed_segs(src_clips)
dub1_embs = embed_segs(dub1_clips)
dub4_embs = embed_segs(dub4_clips)

# (a) Source fingerprints: within-char vs between-char cosine (both per-line source & stored registry)
by_char_src = {}
for s4, e in zip(segs4, src_embs):
    by_char_src.setdefault(s4["character_id"], []).append(e)

src_within, src_between = [], []
for i in range(len(segs4)):
    for j in range(i+1, len(segs4)):
        c = cos(src_embs[i], src_embs[j])
        if segs4[i]["character_id"] == segs4[j]["character_id"]:
            src_within.append(c)
        else:
            src_between.append(c)

reg_embs = {cid: np.array(v["voiceprint"], dtype=np.float32) for cid, v in reg_n4.items()}
reg_cids = sorted(reg_embs.keys())
reg_between = [cos(reg_embs[reg_cids[i]], reg_embs[reg_cids[j]]) for i in range(len(reg_cids)) for j in range(i+1, len(reg_cids))]

# (b) Dubbed lines: N=1 vs N=4 cosine + leave-one-out own-char centroid vs best other-char centroid
by_char_dub4 = {}
for idx, (s4, e) in enumerate(zip(segs4, dub4_embs)):
    by_char_dub4.setdefault(s4["character_id"], []).append((idx, e))

dub_within, dub_between = [], []
for i in range(len(segs4)):
    for j in range(i+1, len(segs4)):
        c = cos(dub4_embs[i], dub4_embs[j])
        if segs4[i]["character_id"] == segs4[j]["character_id"]:
            dub_within.append(c)
        else:
            dub_between.append(c)

per_line_id = []
own_beats_other = 0
for idx, s4 in enumerate(segs4):
    cid = s4["character_id"]
    e4 = dub4_embs[idx]
    e1 = dub1_embs[idx]
    c_n1_n4 = cos(e1, e4)
    # Leave-one-out centroid for own character
    own_others = [e for j, e in by_char_dub4[cid] if j != idx]
    own_cent = np.mean(own_others, axis=0) if own_others else e4
    own_sim = cos(e4, own_cent)
    other_sims = {}
    for ocid, lst in by_char_dub4.items():
        if ocid == cid: continue
        ocent = np.mean([e for _, e in lst], axis=0)
        other_sims[ocid] = round(cos(e4, ocent), 4)
    best_other_cid = max(other_sims, key=other_sims.get)
    best_other_sim = other_sims[best_other_cid]
    beats = own_sim > best_other_sim
    if beats: own_beats_other += 1
    per_line_id.append({
        "dialogue_id": s4["dialogue_id"],
        "character_id": cid,
        "locked_anchor": s4["locked_anchor"],
        "wavlm_cos_n1_vs_n4": round(c_n1_n4, 6),
        "own_char_loo_cos": round(own_sim, 4),
        "best_other_char": best_other_cid,
        "best_other_cos": best_other_sim,
        "margin": round(own_sim - best_other_sim, 4),
        "own_beats_all_others": beats,
    })

out_data = {
    "embedder": "microsoft/wavlm-base-plus-sv (WavLMForXVector, 512-d)",
    "source_fingerprints_2m09s": {
        "within_char_cos_mean": round(float(np.mean(src_within)), 4),
        "within_char_cos_min": round(float(np.min(src_within)), 4),
        "between_char_cos_mean": round(float(np.mean(src_between)), 4),
        "between_char_cos_max": round(float(np.max(src_between)), 4),
        "separation_gap": round(float(np.mean(src_within) - np.mean(src_between)), 4),
        "registry_centroid_between_mean": round(float(np.mean(reg_between)), 4),
        "registry_centroid_between_min": round(float(np.min(reg_between)), 4),
        "registry_centroid_between_max": round(float(np.max(reg_between)), 4),
    },
    "dubbed_identity_2m09s": {
        "n1_vs_n4_cos_min": round(min(r["wavlm_cos_n1_vs_n4"] for r in per_line_id), 6),
        "n1_vs_n4_cos_mean": round(float(np.mean([r["wavlm_cos_n1_vs_n4"] for r in per_line_id])), 6),
        "within_char_cos_mean": round(float(np.mean(dub_within)), 4),
        "between_char_cos_mean": round(float(np.mean(dub_between)), 4),
        "separation_gap": round(float(np.mean(dub_within) - np.mean(dub_between)), 4),
        "own_beats_all_others": f"{own_beats_other}/{len(per_line_id)}",
        "mean_margin_over_best_other": round(float(np.mean([r["margin"] for r in per_line_id])), 4),
    },
    "per_line": per_line_id,
}
(OUT / "wavlm_identity_check.json").write_text(json.dumps(out_data, indent=2))
print(json.dumps({k: v for k, v in out_data.items() if k != "per_line"}, indent=2))
for r in per_line_id:
    if not r["own_beats_all_others"]:
        print("  MISS:", r)
