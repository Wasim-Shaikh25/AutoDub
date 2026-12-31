#!/usr/bin/env python3
"""AutoDub v3.5.2 detector wrappers: WavLM-Large dimensional emotion, SenseVoice, emotion2vec+, WavLM-Large speaker embedding."""
from __future__ import annotations
import re, time
import numpy as np
import torch


# ---------------- WavLM-Large MSP-Podcast dimensional emotion (tiantiaf) ----------------
def load_wavlm_large_dim(device="cuda", vox_dir="/workspace/voxprof"):
    import sys
    sys.path.insert(0, vox_dir)
    from src.model.emotion.wavlm_emotion_dim import WavLMWrapper
    t0 = time.time()
    m = WavLMWrapper.from_pretrained("tiantiaf/wavlm-large-msp-podcast-emotion-dim")
    m = m.to(device).eval()
    print(f"[DET] Loaded tiantiaf/wavlm-large-msp-podcast-emotion-dim in {time.time()-t0:.1f}s", flush=True)
    return m


@torch.no_grad()
def predict_wavlm_large_dim(model, arr16k: np.ndarray, device="cuda") -> dict:
    x = np.asarray(arr16k, dtype=np.float32)
    if x.size < 1600:
        x = np.pad(x, (0, 1600 - x.size))
    x = x[: 15 * 16000]
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    a, v, d = model(t)
    return {"arousal": float(a.reshape(-1)[0]), "valence": float(v.reshape(-1)[0]), "dominance": float(d.reshape(-1)[0])}


# ---------------- SenseVoice ----------------
_SV_TAG = re.compile(r"<\|([^|]+)\|>")

def load_sensevoice(device="cuda"):
    """v3.5.3: reuse ONE local copy of SenseVoiceSmall when present (HF cache or explicit dir) instead of a
    second ModelScope download of the same 936 MB checkpoint."""
    import os
    from funasr import AutoModel
    local = os.environ.get("SENSEVOICE_DIR")
    if not local:
        try:
            from huggingface_hub import snapshot_download
            cand = snapshot_download("FunAudioLLM/SenseVoiceSmall", local_files_only=True)
            if os.path.exists(os.path.join(cand, "model.pt")):
                local = cand
        except Exception:
            local = None
    if local:
        return AutoModel(model=local, trust_remote_code=False, device=device, disable_update=True)
    return AutoModel(model="iic/SenseVoiceSmall", trust_remote_code=False, device=device, disable_update=True)


def predict_sensevoice(model, wav_path: str, lang: str = "ko") -> dict:
    # v3.5.3: ask for the best real emotion as well (ban_emo_unk=True). With ban_emo_unk=False this
    # checkpoint answered <|EMO_UNKNOWN|> on every party/dash line AND on the angry anchor, which the
    # fusion then flattened to neutral. The unconstrained tag is kept in "cat_raw" for the record.
    lang_ = lang if lang in ("zh", "en", "yue", "ja", "ko") else "auto"
    res0 = model.generate(input=wav_path, cache={}, language=lang_, use_itn=False, ban_emo_unk=False)
    raw0 = res0[0]["text"] if res0 else ""
    res = model.generate(input=wav_path, cache={}, language=lang_, use_itn=False, ban_emo_unk=True)
    raw = res[0]["text"] if res else ""
    tags = _SV_TAG.findall(raw)
    emo = "unknown"
    events = []
    for t in tags:
        tl = t.lower()
        if tl in ("happy", "sad", "angry", "neutral", "fearful", "disgusted", "surprised", "emo_unknown"):
            emo = tl
        elif tl in ("laughter", "cry", "sneeze", "breath", "cough", "applause", "bgm", "speech", "event_unk"):
            events.append(tl)
    conf = 1.0 if emo not in ("unknown", "emo_unknown") else 0.0
    raw_tags = [t.lower() for t in _SV_TAG.findall(raw0)]
    cat_raw = next((t for t in raw_tags if t in ("happy", "sad", "angry", "neutral", "fearful", "disgusted", "surprised", "emo_unknown")), "unknown")
    return {"cat": emo, "conf": conf, "events": events, "raw": raw, "cat_raw": cat_raw, "raw_unconstrained": raw0}


# ---------------- emotion2vec+ large ----------------
def load_emotion2vec():
    from funasr import AutoModel
    return AutoModel(model="iic/emotion2vec_plus_large", disable_update=True)


E2V_MAP = {"angry": "angry", "disgusted": "disgusted", "fearful": "fearful", "happy": "happy", "neutral": "neutral",
           "other": "other", "sad": "sad", "surprised": "surprised", "unknown": "unknown"}

def predict_emotion2vec(model, wav_path: str) -> dict:
    res = model.generate(wav_path, granularity="utterance", extract_embedding=False)
    r = res[0]
    labels = [str(l).split("/")[-1].lower() for l in r["labels"]]
    scores = [float(s) for s in r["scores"]]
    order = np.argsort(scores)[::-1]
    top = labels[order[0]]
    top2 = [labels[i] for i in order[:2]]
    return {"cat": E2V_MAP.get(top, top), "conf": float(scores[order[0]]), "top2": [E2V_MAP.get(x, x) for x in top2],
            "probs": {labels[i]: round(scores[i], 4) for i in range(len(labels))}}


# ---------------- Speaker embeddings ----------------
def load_speaker(kind: str, device="cuda"):
    if kind == "wavlm-base-plus-sv":
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector
        mid = "microsoft/wavlm-base-plus-sv"
        fe = AutoFeatureExtractor.from_pretrained(mid)
        mod = AutoModelForAudioXVector.from_pretrained(mid).to(device).eval()
        return {"kind": kind, "fe": fe, "mod": mod}
    if kind == "wavlm-large":
        from transformers import AutoFeatureExtractor, WavLMModel
        mid = "microsoft/wavlm-large"
        fe = AutoFeatureExtractor.from_pretrained(mid)
        mod = WavLMModel.from_pretrained(mid, output_hidden_states=True).to(device).eval()
        return {"kind": kind, "fe": fe, "mod": mod}
    raise ValueError(kind)


@torch.no_grad()
def embed_speaker(bundle, arr16k: np.ndarray, device="cuda", layers=(1, 2, 3, 4, 5, 6)) -> dict:
    x = np.asarray(arr16k, dtype=np.float32)[: 16000 * 12]
    if x.size < 1600:
        x = np.pad(x, (0, 1600 - x.size))
    inp = bundle["fe"](x, sampling_rate=16000, return_tensors="pt", padding=True)
    inp = {k: v.to(device) for k, v in inp.items()}
    out = {}
    if bundle["kind"] == "wavlm-base-plus-sv":
        e = bundle["mod"](**inp).embeddings[0].float().cpu().numpy()
        out["sv"] = e / (np.linalg.norm(e) + 1e-9)
    else:
        hs = bundle["mod"](**inp).hidden_states  # tuple of 25 (B,T,1024)
        for li in layers:
            h = hs[li][0].float()
            e = torch.cat([h.mean(0), h.std(0)]).cpu().numpy()
            out[f"L{li}_meanstd"] = e / (np.linalg.norm(e) + 1e-9)
            em = h.mean(0).cpu().numpy()
            out[f"L{li}_mean"] = em / (np.linalg.norm(em) + 1e-9)
        # average of lower-middle layers (speaker info concentrated in lower layers)
        cat = np.mean([hs[li][0].float().mean(0).cpu().numpy() for li in (2, 3, 4, 5)], axis=0)
        out["L2to5_mean"] = cat / (np.linalg.norm(cat) + 1e-9)
    return out

# ---------------- Pipeline adapter: WavLM-Large speaker embedding as a v34-style bundle ----------------
WAVLM_LARGE_SPK_LAYER = 4  # lower-middle layer; final choice confirmed by the v3.5.2 comparison

def load_wavlm_large_speaker_bundle(device="cuda"):
    from transformers import AutoFeatureExtractor, WavLMModel
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-large")
    mod = WavLMModel.from_pretrained("microsoft/wavlm-large", output_hidden_states=True).to(device).eval()
    print("[SPK-EMB] Loaded microsoft/wavlm-large (mean-pooled hidden layer %d)" % WAVLM_LARGE_SPK_LAYER, flush=True)
    return ("wavlm_large", mod, fe)


def install_wavlm_large_speaker_support(v34):
    """Extend v34.extract_speaker_embedding to handle kind == 'wavlm_large' (mean-pooled hidden layer, L2 norm)."""
    orig = v34.extract_speaker_embedding
    if getattr(orig, "_v352_wrapped", False):
        return
    def extract(spk_bundle, wav, sr, device):
        kind = spk_bundle[0]
        if kind != "wavlm_large":
            return orig(spk_bundle, wav, sr, device)
        _, mod, fe = spk_bundle
        y = v34.resample_audio(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
        if y.size < 1600:
            return np.zeros((1024,), dtype=np.float32)
        y = y[: 16000 * 12]
        inp = fe(y, sampling_rate=16000, return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            hs = mod(**inp).hidden_states
        e = hs[WAVLM_LARGE_SPK_LAYER][0].float().mean(0).cpu().numpy().astype(np.float32)
        return e / (float(np.linalg.norm(e)) + 1e-9)
    extract._v352_wrapped = True
    v34.extract_speaker_embedding = extract
