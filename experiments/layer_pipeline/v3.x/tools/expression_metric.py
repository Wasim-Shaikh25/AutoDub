import os, json, math, warnings
warnings.filterwarnings("ignore")
os.environ["HF_HOME"] = "/workspace/hf_cache_v353"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel, Wav2Vec2Processor, Wav2Vec2Model

BASE = "/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35"
OUT = f"{BASE}/out/emotion_research"
SAMPLES = f"{OUT}/samples"
os.makedirs(SAMPLES, exist_ok=True)


class AudeeringEmotionModel(nn.Module):
    """Exact audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim head."""
    def __init__(self, model_name="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, local_files_only=True)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name, config=self.config, local_files_only=True)
        self.dense = nn.Linear(self.config.hidden_size, self.config.hidden_size)
        self.dropout = nn.Dropout(self.config.final_dropout)
        self.out_proj = nn.Linear(self.config.hidden_size, self.config.num_labels)
        # Load classifier weights from checkpoint
        from huggingface_hub import hf_hub_download
        import safetensors.torch
        ckpt = None
        for fname in ["model.safetensors", "pytorch_model.bin"]:
            try:
                p = hf_hub_download(model_name, fname, local_files_only=True)
                ckpt = safetensors.torch.load_file(p) if fname.endswith(".safetensors") else torch.load(p, map_location="cpu")
                break
            except Exception:
                pass
        if ckpt is not None:
            sd = {}
            for k, v in ckpt.items():
                if k.startswith("classifier.dense."):
                    sd[k.replace("classifier.", "")] = v
                elif k.startswith("classifier.out_proj."):
                    sd[k.replace("classifier.", "")] = v
            if sd:
                self.load_state_dict(sd, strict=False)

    @torch.no_grad()
    def forward(self, input_values):
        out = self.wav2vec2(input_values)[0]
        pooled = torch.mean(out, dim=1)
        x = torch.tanh(self.dense(self.dropout(pooled)))
        logits = self.out_proj(self.dropout(x))
        # Returns (arousal, dominance, valence), pooled 1024-d emotion embedding
        return logits, pooled


class ExpressionScorer:
    def __init__(self):
        print("[METRIC] Loading audeering MSP-dim emotion model...", flush=True)
        emo_id = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
        self.emo_proc = Wav2Vec2Processor.from_pretrained(emo_id, local_files_only=True)
        self.emo_mod = AudeeringEmotionModel(emo_id).eval()

        print("[METRIC] Loading WavLM-base-plus-sv speaker verification model...", flush=True)
        sv_id = "microsoft/wavlm-base-plus-sv"
        self.sv_fe = AutoFeatureExtractor.from_pretrained(sv_id, local_files_only=True)
        self.sv_mod = AutoModel.from_pretrained(sv_id, local_files_only=True).eval()

    def _load_16k(self, wav_or_path, sr=None):
        if isinstance(wav_or_path, str):
            y, sr = sf.read(wav_or_path)
        else:
            y = wav_or_path
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = y.astype(np.float32)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        return y

    def _trim_active(self, y, sr=16000, top_db=30):
        if len(y) < int(0.1 * sr):
            return y
        yt, _ = librosa.effects.trim(y, top_db=top_db)
        return yt if len(yt) >= int(0.15 * sr) else y

    @torch.no_grad()
    def extract_emotion(self, y16):
        y16 = self._trim_active(y16)
        if len(y16) < 400:
            return {"arousal": 0.5, "dominance": 0.5, "valence": 0.5, "emb": np.zeros(1024, dtype=np.float32)}
        inp = self.emo_proc(y16, sampling_rate=16000, return_tensors="pt")["input_values"]
        logits, pooled = self.emo_mod(inp)
        adv = logits[0].cpu().numpy().tolist()
        emb = F.normalize(pooled[0], dim=0).cpu().numpy()
        return {"arousal": float(adv[0]), "dominance": float(adv[1]), "valence": float(adv[2]), "emb": emb}

    @torch.no_grad()
    def extract_speaker(self, y16):
        y16 = self._trim_active(y16)
        if len(y16) < 400:
            return np.zeros(512, dtype=np.float32)
        inp = self.sv_fe(y16, sampling_rate=16000, return_tensors="pt")
        out = self.sv_mod(**inp)
        emb = out.embeddings[0] if hasattr(out, "embeddings") else out.last_hidden_state.mean(dim=1)[0]
        return F.normalize(emb, dim=0).cpu().numpy()

    def extract_prosody(self, y16, sr=16000):
        y16 = self._trim_active(y16)
        dur = len(y16) / sr
        if dur < 0.15:
            return {"dur_s": dur, "f0_med_hz": 0.0, "f0_range_st": 0.0, "f0_std_st": 0.0,
                    "f0_contour": np.zeros(32), "eng_dyn_db": 0.0, "eng_contour": np.zeros(32), "rms_db": -60.0}
        f0, voiced_flag, _ = librosa.pyin(y16, fmin=75, fmax=600, sr=sr, frame_length=1024, hop_length=160)
        voiced = f0[~np.isnan(f0)]
        if len(voiced) >= 4:
            st = 12.0 * np.log2(voiced / np.median(voiced))
            f0_med = float(np.median(voiced))
            f0_range_st = float(np.percentile(st, 90) - np.percentile(st, 10))
            f0_std_st = float(np.std(st))
            # Interpolate voiced F0 across frames and resample to 32 points
            idx = np.arange(len(f0))
            good = ~np.isnan(f0)
            f0_interp = np.interp(idx, idx[good], 12.0 * np.log2(f0[good] / f0_med))
            f0_32 = np.interp(np.linspace(0, len(f0_interp) - 1, 32), idx, f0_interp)
        else:
            f0_med, f0_range_st, f0_std_st, f0_32 = 0.0, 0.0, 0.0, np.zeros(32)

        rms = librosa.feature.rms(y=y16, frame_length=512, hop_length=160)[0]
        rms_db_frames = 20.0 * np.log10(np.maximum(rms, 1e-6))
        active_rms = rms_db_frames[rms_db_frames > np.max(rms_db_frames) - 30.0]
        eng_dyn_db = float(np.percentile(active_rms, 95) - np.percentile(active_rms, 20)) if len(active_rms) >= 4 else 0.0
        eng_32 = np.interp(np.linspace(0, len(rms_db_frames) - 1, 32), np.arange(len(rms_db_frames)), rms_db_frames)
        rms_overall = float(20.0 * np.log10(np.sqrt(np.mean(y16 ** 2)) + 1e-9))

        return {
            "dur_s": round(dur, 3),
            "f0_med_hz": round(f0_med, 1),
            "f0_range_st": round(f0_range_st, 2),
            "f0_std_st": round(f0_std_st, 2),
            "f0_contour": f0_32,
            "eng_dyn_db": round(eng_dyn_db, 2),
            "eng_contour": eng_32,
            "rms_db": round(rms_overall, 2),
        }

    def score_pair(self, src_path, dub_path, ref_path=None):
        ys = self._load_16k(src_path)
        yd = self._load_16k(dub_path)
        es = self.extract_emotion(ys)
        ed = self.extract_emotion(yd)
        ps = self.extract_prosody(ys)
        pd = self.extract_prosody(yd)

        emo_cos = float(np.dot(es["emb"], ed["emb"]))
        d_a = abs(ed["arousal"] - es["arousal"])
        d_d = abs(ed["dominance"] - es["dominance"])
        d_v = abs(ed["valence"] - es["valence"])
        adv_l2 = math.sqrt(d_a**2 + d_d**2 + d_v**2)

        def corr(a, b):
            if np.std(a) < 1e-6 or np.std(b) < 1e-6:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        f0_corr = corr(ps["f0_contour"], pd["f0_contour"])
        eng_corr = corr(ps["eng_contour"], pd["eng_contour"])
        f0_ratio = (pd["f0_range_st"] / max(ps["f0_range_st"], 0.5)) if ps["f0_range_st"] > 0 else 1.0
        eng_ratio = (pd["eng_dyn_db"] / max(ps["eng_dyn_db"], 1.0)) if ps["eng_dyn_db"] > 0 else 1.0

        # Composite expression match score (0-100)
        s_emo = max(0.0, min(1.0, (emo_cos - 0.3) / 0.65))  # 0.30->0, 0.95->1
        s_adv = max(0.0, 1.0 - adv_l2 / 0.60)
        s_f0 = 0.5 * min(1.0, f0_ratio) + 0.5 * max(0.0, f0_corr)
        s_eng = 0.5 * min(1.0, eng_ratio) + 0.5 * max(0.0, eng_corr)
        expr_score = round(100.0 * (0.35 * s_emo + 0.25 * s_adv + 0.20 * s_f0 + 0.20 * s_eng), 1)

        spk_cos = None
        if ref_path and os.path.exists(ref_path):
            yr = self._load_16k(ref_path)
            spk_cos = round(float(np.dot(self.extract_speaker(yd), self.extract_speaker(yr))), 3)

        return {
            "expr_score": expr_score,
            "emo_emb_cos": round(emo_cos, 3),
            "arousal_src": round(es["arousal"], 3),
            "arousal_dub": round(ed["arousal"], 3),
            "arousal_delta": round(d_a, 3),
            "dominance_src": round(es["dominance"], 3),
            "dominance_dub": round(ed["dominance"], 3),
            "valence_src": round(es["valence"], 3),
            "valence_dub": round(ed["valence"], 3),
            "adv_l2": round(adv_l2, 3),
            "f0_range_st_src": ps["f0_range_st"],
            "f0_range_st_dub": pd["f0_range_st"],
            "f0_range_ratio": round(f0_ratio, 2),
            "f0_contour_corr": round(f0_corr, 3),
            "eng_dyn_db_src": ps["eng_dyn_db"],
            "eng_dyn_db_dub": pd["eng_dyn_db"],
            "eng_contour_corr": round(eng_corr, 3),
            "dur_src": ps["dur_s"],
            "dur_dub": pd["dur_s"],
            "spk_cos_to_ref": spk_cos,
        }


def slice_wav(in_path, start_s, end_s, out_path):
    y, sr = sf.read(in_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    s0 = max(0, int(round(start_s * sr)))
    s1 = min(len(y), int(round(end_s * sr)))
    sf.write(out_path, y[s0:s1], sr)
    return out_path


if __name__ == "__main__":
    lines = [
        # (id, scene, start, end, src_stem, v352_dub_wav, ref_wav, emotion_true, en_text)
        ("dash_0001_s1", "dash", 7.851, 10.551,
         f"{BASE}/out/v353_offline/char_stems/dash_char_01.wav",
         f"{BASE}/out/v352/dubbed_fg_vocals_mc352_dash.wav",
         f"{BASE}/out/v353_offline/show_dataset_v353/voice_refs/show_char_001_F.wav",
         "surprised/urgent", "Is she Um Hye-rin's daughter?"),
        ("dash_0001_s2", "dash", 9.131, 11.312,
         f"{BASE}/out/v353_offline/char_stems/dash_char_02.wav",
         f"{BASE}/out/v352/dubbed_fg_vocals_mc352_dash.wav",
         f"{BASE}/out/v353_offline/show_dataset_v353/dash/char_02_separated_stream_reference.wav",
         "sad/urgent", "What is the cause of Um Hye-rin's death?"),
        ("dash_0002_s1", "dash", 11.563, 12.962,
         f"{BASE}/out/v353_offline/char_stems/dash_char_01.wav",
         f"{BASE}/out/v352/dubbed_fg_vocals_mc352_dash.wav",
         f"{BASE}/out/v353_offline/show_dataset_v353/voice_refs/show_char_001_F.wav",
         "sad/intense", "Did Um Hye-rin kill herself?"),
        ("dash_0002_s2", "dash", 12.523, 13.356,
         f"{BASE}/out/v353_offline/char_stems/dash_char_01.wav",
         f"{BASE}/out/v352/dubbed_fg_vocals_mc352_dash.wav",
         f"{BASE}/out/v353_offline/show_dataset_v353/voice_refs/show_char_001_F.wav",
         "angry", "Step aside!"),
        ("party_0001", "party", 2.927, 4.595,
         f"{BASE}/out/v353_offline/char_stems/party_char_01.wav",
         f"{BASE}/out/v352/dubbed_fg_vocals_mc352_party.wav",
         f"{BASE}/out/v353_offline/show_dataset_v353/voice_refs/show_char_002_F.wav",
         "happy/excited", "Champagne for everybody!"),
        ("party_0002", "party", 29.245, 30.371,
         f"{BASE}/out/v353_offline/char_stems/party_char_02.wav",
         f"{BASE}/out/v352/dubbed_fg_vocals_mc352_party.wav",
         f"{BASE}/out/v353_offline/show_dataset_v353/voice_refs/show_char_001_F.wav",
         "surprised", "What happened?"),
    ]

    scorer = ExpressionScorer()
    results = []
    for lid, sc, s0, s1, src_stem, dub_wav, ref_wav, emo_true, en_text in lines:
        src_clip = slice_wav(src_stem, s0, s1, f"{SAMPLES}/{lid}_src_ko.wav")
        dub_clip = slice_wav(dub_wav, s0, s1, f"{SAMPLES}/{lid}_v352_dub.wav")
        m = scorer.score_pair(src_clip, dub_clip, ref_wav)
        row = {"line_id": lid, "scene": sc, "emotion_true": emo_true, "en_text": en_text, **m}
        results.append(row)
        print(f"{lid:14s} | score={m['expr_score']:5.1f} | emo_cos={m['emo_emb_cos']:.3f} | "
              f"A:{m['arousal_src']:.2f}->{m['arousal_dub']:.2f} D:{m['dominance_src']:.2f}->{m['dominance_dub']:.2f} V:{m['valence_src']:.2f}->{m['valence_dub']:.2f} | "
              f"F0rng:{m['f0_range_st_src']:4.1f}->{m['f0_range_st_dub']:4.1f}st (r={m['f0_contour_corr']:+.2f}) | "
              f"Eng:{m['eng_dyn_db_src']:4.1f}->{m['eng_dyn_db_dub']:4.1f}dB (r={m['eng_contour_corr']:+.2f}) | spk={m['spk_cos_to_ref']}", flush=True)

    avg_score = round(float(np.mean([r["expr_score"] for r in results])), 1)
    avg_emo = round(float(np.mean([r["emo_emb_cos"] for r in results])), 3)
    avg_f0r = round(float(np.mean([r["f0_range_ratio"] for r in results])), 2)
    print(f"\nBASELINE v3.5.2 AVERAGE: expr_score={avg_score}/100, emo_emb_cos={avg_emo}, f0_range_ratio={avg_f0r}", flush=True)
    with open(f"{OUT}/baseline_v352_scores.json", "w") as f:
        json.dump({"average_expr_score": avg_score, "average_emo_cos": avg_emo, "lines": results}, f, indent=2)
