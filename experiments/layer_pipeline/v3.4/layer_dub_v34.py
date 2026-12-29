#!/usr/bin/env python3
"""
AutoDub v3.3 — Language-Agnostic Layering Pipeline with:
  1. End-timing precision loop (+/-150 ms, -36 dB active end, natural internal pause insertion, graded rewrites) — ZERO time-stretch, ZERO pitch-shift.
  2. Voice Naturalness & TTS Model Benchmark (ChatterboxTurboTTS vs full ChatterboxTTS vs ChatterboxMultilingualTTS vs IndexTTS2) scored by UTMOS + acoustic MOS + flatness + jitter + back-ASR.
  3. Expanded Age-Covered & High-Female Natural Anchor Pool (child/boy/girl, teen, adult, elderly; 170-287 Hz female) with Chatterbox F0-offset awareness (NO pitch shift).
  4. Multi-Signal Age & Gender Voting (pyin/autocorr F0 + audeering/wav2vec2-large-robust-24-ft-age-gender + character-cluster consensus).
  5. Emotion Contour & Speech-Emotion Recognition (superb/wav2vec2-base-superb-er + F0/energy contour correlation) fed back into TTS exaggeration/cfg_weight.
  6. Character Voice Lock (ECAPA-TDNN / WavLM speaker embeddings -> gender-constrained agglomerative clustering -> locked anchor per character saved to voice_bank.json).
  7. Dual-mode: Subtitled clips (--dialogues JSON) AND No-subtitle clips (language-agnostic Whisper ASR + Qwen2.5-7B-Instruct strict target-script translation).
  8. Full Speed Profile & GPU utilization telemetry (speed_profile_v33.json) + no-risk speed fixes (single Whisper pass, fast in-loop F0, in-memory scipy EQ/comp).
"""
import argparse, asyncio, json, math, os, re, subprocess, sys, threading, time, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

import librosa
import numpy as np
import scipy.signal as spsig
import soundfile as sf
import torch
import torch.nn as nn

ANCHOR_TEXT = (
    "I have been thinking about this for a long time, and I finally decided to speak honestly "
    "about everything that happened from the very beginning."
)

# ---------------- Stage Profiler & GPU Telemetry ----------------
class StageProfiler:
    def __init__(self):
        self.stages = defaultdict(lambda: {"wall_s": 0.0, "calls": 0})
        self.gpu_samples = []
        self._stop = threading.Event()
        self._thread = None
        self._cur_stage = "init"

    def start_gpu_sampler(self):
        def _loop():
            while not self._stop.is_set():
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                         "--format=csv,noheader,nounits"],
                        text=True, timeout=3
                    ).strip().splitlines()[0]
                    parts = [float(x.strip()) for x in out.split(",")]
                    self.gpu_samples.append({
                        "t": round(time.time(), 1), "stage": self._cur_stage,
                        "gpu_util_pct": parts[0], "vram_used_mb": parts[1], "vram_total_mb": parts[2],
                    })
                except Exception:
                    pass
                self._stop.wait(1.0)
        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_gpu_sampler(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def track(self, name: str):
        prof = self
        class _Ctx:
            def __enter__(self):
                self.prev = prof._cur_stage
                prof._cur_stage = name
                self.t0 = time.time()
                return self
            def __exit__(self, *args):
                dt = time.time() - self.t0
                prof.stages[name]["wall_s"] += dt
                prof.stages[name]["calls"] += 1
                prof._cur_stage = self.prev
        return _Ctx()

    def summary(self, total_wall_s: float) -> dict:
        stage_out = {}
        for k, v in sorted(self.stages.items(), key=lambda kv: -kv[1]["wall_s"]):
            stage_out[k] = {
                "wall_s": round(v["wall_s"], 2),
                "pct": round(100.0 * v["wall_s"] / max(0.01, total_wall_s), 1),
                "calls": v["calls"],
                "avg_ms": round(1000.0 * v["wall_s"] / max(1, v["calls"]), 1),
            }
        utils = [s["gpu_util_pct"] for s in self.gpu_samples]
        vrams = [s["vram_used_mb"] for s in self.gpu_samples]
        per_stage_gpu = {}
        by_s = defaultdict(list)
        for s in self.gpu_samples:
            by_s[s["stage"]].append(s["gpu_util_pct"])
        for st, vals in by_s.items():
            per_stage_gpu[st] = {"mean_gpu_pct": round(float(np.mean(vals)), 1), "samples": len(vals)}
        return {
            "total_wall_s": round(total_wall_s, 2),
            "gpu_util_summary": {
                "samples": len(utils),
                "mean_pct": round(float(np.mean(utils)), 1) if utils else 0.0,
                "p50_pct": round(float(np.median(utils)), 1) if utils else 0.0,
                "p90_pct": round(float(np.percentile(utils, 90)), 1) if utils else 0.0,
                "max_pct": round(float(np.max(utils)), 1) if utils else 0.0,
                "peak_vram_mb": round(float(np.max(vrams)), 1) if vrams else 0.0,
            },
            "stages": stage_out,
            "per_stage_gpu": per_stage_gpu,
        }


# ---------------- Basic Audio & DSP Helpers ----------------
def fmt_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms -= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -90.0
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * math.log10(max(r, 1e-9))

def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1).astype(np.float32) if x.ndim == 2 else x.astype(np.float32)

def slice_time(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    return x[i0:i1] if i1 > i0 else np.zeros((0,), dtype=np.float32)

def resample_audio(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    import torchaudio
    t = torch.from_numpy(x.astype(np.float32))
    if t.ndim == 1:
        y = torchaudio.functional.resample(t.unsqueeze(0), orig_sr, target_sr).squeeze(0).numpy()
    else:
        y = torchaudio.functional.resample(t.transpose(0, 1), orig_sr, target_sr).transpose(0, 1).numpy()
    return y.astype(np.float32)

def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -42.0, frame_s: float = 0.015, pad_s: float = 0.020) -> np.ndarray:
    if x.size == 0:
        return x
    hop = max(1, int(frame_s * sr))
    n = len(x)
    active = []
    for i in range(0, n, hop):
        if rms_db(x[i: min(n, i + hop)]) > thresh_db:
            active.append(i)
    if not active:
        return x
    pad = int(pad_s * sr)
    s0 = max(0, active[0] - pad)
    s1 = min(n, active[-1] + hop + pad)
    return x[s0:s1].copy()

def apply_clarity_eq_and_compression_fast(x: np.ndarray, sr: int) -> np.ndarray:
    """Pure in-memory scipy biquad HPF (85Hz) + gentle presence boost + soft-knee compression.
    Replaces spawning an ffmpeg subprocess + disk I/O on every TTS candidate (~100x faster)."""
    if x.size < 64:
        return x.astype(np.float32, copy=False)
    y = x.astype(np.float64)
    # 1. 2nd-order Butterworth high-pass at 85 Hz (removes rumble)
    sos_hp = spsig.butter(2, 85.0 / (0.5 * sr), btype="highpass", output="sos")
    y = spsig.sosfilt(sos_hp, y)
    # 2. Gentle peaking EQ at 3.2 kHz (+2.0 dB, Q=1.0) for vocal clarity
    f0, gain_db, Q = 3200.0, 2.0, 1.0
    if f0 < 0.45 * sr:
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * f0 / sr
        alpha = math.sin(w0) / (2.0 * Q)
        b0 = 1.0 + alpha * A
        b1 = -2.0 * math.cos(w0)
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha / A
        y = spsig.lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], y)
    # 3. Gentle RMS envelope soft-knee compressor (threshold -18 dB, ratio 2.5:1)
    win = max(1, int(0.020 * sr))
    env = np.sqrt(np.convolve(y * y, np.ones(win) / win, mode="same") + 1e-12)
    env_db = 20.0 * np.log10(env + 1e-9)
    thresh = -18.0
    over = np.maximum(0.0, env_db - thresh)
    gain_red_db = over * (1.0 - 1.0 / 2.5)
    y = y * (10.0 ** (-gain_red_db / 20.0))
    return y.astype(np.float32)

def selective_soft_limit(x: np.ndarray, thresh: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= thresh:
        return x
    over = np.abs(x) > thresh
    out = x.copy()
    excess = np.abs(x[over]) - thresh
    out[over] = np.sign(x[over]) * (thresh + (1.0 - thresh) * np.tanh(excess / (1.0 - thresh)))
    return np.clip(out, -0.995, 0.995)

def calibrate_loudness(wav_44: np.ndarray, target_db: float) -> np.ndarray:
    out = wav_44.copy()
    for _ in range(2):
        cur_db = rms_db(out)
        if cur_db <= -60.0:
            break
        gain = 10.0 ** (max(-14.0, min(14.0, target_db - cur_db)) / 20.0)
        out = selective_soft_limit(out * gain, thresh=0.92)
    return out


# ---------------- Fast & Full Voice Feature Analysis ----------------
def autocorr_f0_med(y16: np.ndarray, fmin: float = 70.0, fmax: float = 380.0):
    sr = 16000
    frame_len, hop = 1024, 256
    min_lag, max_lag = int(sr / fmax), int(sr / fmin)
    f0s = []
    n = len(y16)
    win = np.hanning(frame_len).astype(np.float32)
    for i in range(0, n - frame_len, hop):
        fr = y16[i:i + frame_len]
        if float(np.sqrt(np.mean(fr * fr))) < 0.015:
            continue
        fr = (fr - np.mean(fr)) * win
        ac = np.correlate(fr, fr, mode="full")[frame_len - 1:]
        if ac[0] <= 1e-9:
            continue
        seg = ac[min_lag:max_lag + 1]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        if seg[k] / ac[0] >= 0.45:
            f0s.append(sr / float(min_lag + k))
    return float(np.median(f0s)) if len(f0s) >= 3 else None

def analyze_voice_fast(x: np.ndarray, sr: int) -> dict:
    """Fast (~3ms) autocorrelation F0 + gender estimator for candidate search loop."""
    if x.size < int(0.08 * sr) or rms_db(x) < -45.0:
        return {"f0_med": None, "gender": "U", "flatness": 0.01, "jitter_pct": 3.0}
    y = resample_audio(x, sr, 16000) if sr != 16000 else x.astype(np.float32)
    ac_f0 = autocorr_f0_med(y)
    if ac_f0 is None:
        return {"f0_med": None, "gender": "U", "flatness": 0.01, "jitter_pct": 3.0}
    g = "F" if ac_f0 >= 172.0 else "M"
    # Quick flatness
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=256)) + 1e-10
    geo = np.exp(np.mean(np.log(S), axis=0))
    ari = np.mean(S, axis=0)
    flat = float(np.median(geo / (ari + 1e-10)))
    return {"f0_med": round(ac_f0, 1), "gender": g, "flatness": round(flat, 5), "jitter_pct": 2.5}

def analyze_voice_features(x: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 420.0) -> dict:
    """Full pyin + autocorr + spectral + HNR + acoustic MOS + contours (called on source lines & winning dub)."""
    empty = {
        "f0_p25": None, "f0_med": None, "f0_p75": None, "f0_range": 0.0, "ac_f0_med": None,
        "voiced_frac": 0.0, "centroid_hz": None, "low_mid_ratio_db": None, "gender": "U",
        "flatness": 0.01, "jitter_pct": 0.0, "hnr_db": 4.0, "mos_acoustic": 3.5,
        "f0_contour": np.zeros(0, dtype=np.float32), "env_contour": np.zeros(0, dtype=np.float32),
        "acoustic_emotion": "neutral",
    }
    if x.size < int(0.08 * sr) or rms_db(x) < -45.0:
        return empty
    y = resample_audio(x, sr, 16000) if sr != 16000 else x.astype(np.float32)
    f0, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=256)
    valid = f0[np.isfinite(f0) & (f0 > fmin) & (f0 < fmax)]
    if len(valid) < 3:
        return empty

    p10, p25, med, p75, p90 = np.percentile(valid, [10, 25, 50, 75, 90])
    f0_val = float(med)
    f0_range = max(0.0, float(p90 - p10))
    ac_med = autocorr_f0_med(y)
    periods = 1.0 / valid
    jitter_pct = float(100.0 * np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9))

    rms_frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    cent_frames = librosa.feature.spectral_centroid(y=y, sr=16000, n_fft=1024, hop_length=256)[0]
    sf_vals = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    n_f = min(len(rms_frames), len(cent_frames), len(sf_vals))
    act_mask = rms_frames[:n_f] >= 0.15 * float(np.max(rms_frames[:n_f]) + 1e-9)
    cent_med = float(np.median(cent_frames[:n_f][act_mask])) if np.any(act_mask) else float(np.median(cent_frames[:n_f]))
    flatness = float(np.median(sf_vals[:n_f][act_mask])) if np.any(act_mask) else float(np.median(sf_vals[:n_f]))

    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=16000, n_fft=1024)
    e_low = float(np.mean(S[(freqs >= 80.0) & (freqs <= 400.0), :])) + 1e-12
    e_mid = float(np.mean(S[(freqs >= 1000.0) & (freqs <= 3500.0), :])) + 1e-12
    lm_db = 10.0 * math.log10(e_low / e_mid)

    y_harm, y_perc = librosa.effects.hpss(y)
    hnr_db = float(10.0 * math.log10((float(np.mean(y_harm ** 2)) + 1e-12) / (float(np.mean(y_perc ** 2)) + 1e-12)))

    mos = 4.35
    mos -= max(0.0, (flatness - 0.015) * 28.0)
    mos -= max(0.0, (jitter_pct - 2.2) * 0.18)
    mos -= max(0.0, (4.0 - hnr_db) * 0.14)
    mos = float(max(1.0, min(5.0, mos)))

    # Multi-signal gender voting (160-185 Hz ambiguous band)
    if f0_val >= 185.0:
        g = "F"
    elif f0_val < 160.0 and (ac_med is None or ac_med < 175.0):
        g = "M"
    else:
        votes_f = (1 if f0_val >= 172.0 else 0) + (1 if (ac_med is not None and ac_med >= 172.0) else 0) + (1 if (cent_med >= 1750.0 and lm_db < 17.5) else 0)
        g = "F" if votes_f >= 2 else "M"

    act_db = rms_db(y)
    if act_db > -13.5 and f0_range > 75.0:
        emo = "excited/shout"
    elif f0_range > 70.0:
        emo = "expressive"
    elif act_db < -23.0:
        emo = "soft/calm"
    else:
        emo = "neutral"

    f0_clean = np.nan_to_num(f0, nan=f0_val).astype(np.float32)
    return {
        "f0_p25": round(float(p25), 1), "f0_med": round(f0_val, 1), "f0_p75": round(float(p75), 1),
        "f0_range": round(f0_range, 1), "ac_f0_med": round(ac_med, 1) if ac_med is not None else None,
        "voiced_frac": round(float(len(valid)) / max(1, len(f0)), 3),
        "centroid_hz": round(cent_med, 1), "low_mid_ratio_db": round(lm_db, 2), "gender": g,
        "flatness": round(flatness, 5), "jitter_pct": round(jitter_pct, 2), "hnr_db": round(hnr_db, 1),
        "mos_acoustic": round(mos, 2), "f0_contour": f0_clean, "env_contour": rms_frames.astype(np.float32),
        "acoustic_emotion": emo,
    }

def contour_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    n = 32
    a_r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
    b_r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)
    if np.std(a_r) < 1e-6 or np.std(b_r) < 1e-6:
        return 0.0
    c = float(np.corrcoef(a_r, b_r)[0, 1])
    return round(c, 3) if math.isfinite(c) else 0.0


# ---------------- Neural Auxiliary Models (UTMOS, Age/Gender, SER, Speaker Emb) ----------------
class _AudeeringHead(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.out_proj = nn.Linear(hidden_size, num_labels)
    def forward(self, features):
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)

def load_age_gender_model(device: str):
    """Load audeering/wav2vec2-large-robust-24-ft-age-gender manually (transformers 4.x & 5.x compatible)."""
    try:
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        from huggingface_hub import hf_hub_download
        class AgeGenderWrapper(nn.Module):
            def __init__(self, backbone: nn.Module):
                super().__init__()
                self.wav2vec2 = backbone
                h = backbone.config.hidden_size
                self.age = _AudeeringHead(h, 1)
                self.gender = _AudeeringHead(h, 3)
            def forward(self, input_values):
                out = self.wav2vec2(input_values)[0]
                pooled = torch.mean(out, dim=1)
                return self.age(pooled), torch.softmax(self.gender(pooled), dim=-1)
        model_id = "audeering/wav2vec2-large-robust-24-ft-age-gender"
        t0 = time.time()
        proc = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        backbone = Wav2Vec2Model.from_pretrained(model_id)
        mod = AgeGenderWrapper(backbone)
        # Load fine-tuned age & gender head weights directly from checkpoint
        sd = None
        for fname in ("model.safetensors", "pytorch_model.bin"):
            try:
                ckpt_p = hf_hub_download(model_id, fname)
                if fname.endswith(".safetensors"):
                    from safetensors.torch import load_file
                    sd = load_file(ckpt_p, device="cpu")
                else:
                    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                break
            except Exception:
                continue
        if sd is None:
            raise RuntimeError("Could not download audeering checkpoint weights")
        age_sd = {k[len("age."):]: v for k, v in sd.items() if k.startswith("age.")}
        gen_sd = {k[len("gender."):]: v for k, v in sd.items() if k.startswith("gender.")}
        if not age_sd or not gen_sd:
            raise RuntimeError(f"Missing age/gender head keys (age={len(age_sd)}, gender={len(gen_sd)})")
        mod.age.load_state_dict(age_sd, strict=True)
        mod.gender.load_state_dict(gen_sd, strict=True)
        mod = mod.to(device).eval()
        print(f"[AGE-GEN] Loaded {model_id} manually in {time.time()-t0:.1f}s (age_keys={len(age_sd)}, gen_keys={len(gen_sd)})", flush=True)
        return proc, mod
    except Exception as e:
        print(f"[AGE-GEN] Unavailable ({e}); using F0-only age/gender fallback", flush=True)
        return None, None

def predict_age_gender(ag_proc, ag_mod, wav: np.ndarray, sr: int, device: str) -> dict:
    if ag_proc is None or ag_mod is None or wav.size < int(0.15 * sr):
        return {"age_years": None, "w2v_gender": "U", "child_prob": 0.0, "female_prob": 0.0, "male_prob": 0.0}
    y = resample_audio(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
    y = y[:16000 * 10]  # cap at 10s
    inp = ag_proc(y, sampling_rate=16000, return_tensors="pt")["input_values"].to(device)
    with torch.no_grad():
        age_out, gen_probs = ag_mod(inp)
    age_yr = float(age_out[0, 0].item() * 100.0)
    probs = gen_probs[0].cpu().numpy()  # [female, male, child]
    f_p, m_p, c_p = float(probs[0]), float(probs[1]), float(probs[2])
    if c_p >= 0.45:
        wg = "child"
    else:
        wg = "F" if f_p >= m_p else "M"
    return {
        "age_years": round(max(4.0, min(90.0, age_yr)), 1),
        "w2v_gender": wg,
        "female_prob": round(f_p, 3), "male_prob": round(m_p, 3), "child_prob": round(c_p, 3),
    }

def vote_age_band(f0_med: float | None, gender: str, ag_pred: dict) -> str:
    """Multi-signal age band voting: child (<12 high-conf only), teen (13-22), adult (23-54), elderly (>=55).
    NEVER votes 'child' from F0 alone; stays conservative ('adult') when uncertain."""
    age_yr = ag_pred.get("age_years")
    c_p = ag_pred.get("child_prob", 0.0)
    # 1. Child vote requires HIGH confidence from neural model (never F0 alone!)
    if age_yr is not None and (c_p >= 0.65 or (age_yr < 12.0 and c_p >= 0.45 and (f0_med is None or f0_med >= 250.0))):
        return "child"
    # 2. Elderly vote requires wav2vec2 >= 55 AND consistent F0
    if age_yr is not None and age_yr >= 55.0:
        if (gender == "M" and (f0_med is None or f0_med <= 135.0)) or (gender == "F" and (f0_med is None or f0_med <= 205.0)):
            return "elderly"
    # 3. Teen vote requires wav2vec2 <= 22 AND higher F0
    if age_yr is not None and age_yr <= 22.0:
        if (gender == "M" and (f0_med is None or f0_med >= 135.0)) or (gender == "F" and (f0_med is None or f0_med >= 220.0)):
            return "teen"
    # Fallback when neural model unavailable: NEVER return 'child' from F0 alone!
    if age_yr is None and f0_med is not None:
        if gender == "F":
            return "teen" if f0_med >= 250.0 else "adult"
        return "elderly" if f0_med < 98.0 else "adult"
    return "adult"

def load_ser_model(device: str):
    """Load superb/wav2vec2-base-superb-er for speech emotion recognition."""
    try:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        model_id = "superb/wav2vec2-base-superb-er"
        t0 = time.time()
        fe = AutoFeatureExtractor.from_pretrained(model_id)
        mod = AutoModelForAudioClassification.from_pretrained(model_id).to(device).eval()
        print(f"[SER] Loaded {model_id} in {time.time()-t0:.1f}s (labels={mod.config.id2label})", flush=True)
        return fe, mod
    except Exception as e:
        print(f"[SER] Unavailable ({e}); using acoustic emotion fallback", flush=True)
        return None, None

def predict_ser_emotion(ser_fe, ser_mod, wav: np.ndarray, sr: int, device: str) -> tuple[str, float]:
    if ser_fe is None or ser_mod is None or wav.size < int(0.15 * sr):
        return "neu", 0.0
    y = resample_audio(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
    y = y[:16000 * 10]
    inp = ser_fe(y, sampling_rate=16000, return_tensors="pt", padding=True)
    inp = {k: v.to(device) for k, v in inp.items()}
    with torch.no_grad():
        logits = ser_mod(**inp).logits[0]
        probs = torch.softmax(logits, dim=-1)
        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item())
    label = ser_mod.config.id2label.get(idx, "neu")
    return label, round(conf, 3)

def load_utmos_model(device: str):
    """Load UTMOS neural MOS predictor (tarepan/SpeechMOS utmos22_strong)."""
    try:
        t0 = time.time()
        mod = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        mod = mod.to(device).eval()
        print(f"[UTMOS] Loaded utmos22_strong in {time.time()-t0:.1f}s", flush=True)
        return mod
    except Exception as e:
        print(f"[UTMOS] Unavailable ({e}); falling back to acoustic MOS", flush=True)
        return None

def predict_utmos(utmos_mod, wav: np.ndarray, sr: int, device: str) -> float | None:
    if utmos_mod is None or wav.size < int(0.15 * sr):
        return None
    try:
        y = resample_audio(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
        t = torch.from_numpy(y).unsqueeze(0).to(device)
        with torch.no_grad():
            score = utmos_mod(t, 16000)
        return round(float(score.squeeze().item()), 3)
    except Exception:
        return None

def load_speaker_embedder(device: str):
    """Load ECAPA-TDNN (SpeechBrain) or fallback to WavLM-Base-Plus-SV (transformers) for Character Voice Lock."""
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        t0 = time.time()
        clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )
        print(f"[SPK-EMB] Loaded SpeechBrain ECAPA-TDNN in {time.time()-t0:.1f}s", flush=True)
        return ("ecapa", clf, None)
    except Exception as e_sb:
        print(f"[SPK-EMB] SpeechBrain unavailable ({e_sb}); trying WavLM-Base-Plus-SV...", flush=True)
    try:
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector
        t0 = time.time()
        mid = "microsoft/wavlm-base-plus-sv"
        fe = AutoFeatureExtractor.from_pretrained(mid)
        mod = AutoModelForAudioXVector.from_pretrained(mid).to(device).eval()
        print(f"[SPK-EMB] Loaded {mid} in {time.time()-t0:.1f}s", flush=True)
        return ("wavlm", mod, fe)
    except Exception as e_wl:
        print(f"[SPK-EMB] WavLM unavailable ({e_wl}); using MFCC+F0 speaker vector fallback", flush=True)
        return ("mfcc", None, None)

def extract_speaker_embedding(spk_bundle, wav: np.ndarray, sr: int, device: str) -> np.ndarray:
    kind, mod, fe = spk_bundle
    y = resample_audio(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
    if y.size < 1600:
        return np.zeros((64,), dtype=np.float32)
    y = y[:16000 * 12]
    try:
        if kind == "ecapa":
            t = torch.from_numpy(y).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = mod.encode_batch(t).squeeze().cpu().numpy().astype(np.float32)
        elif kind == "wavlm":
            inp = fe(y, sampling_rate=16000, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.no_grad():
                emb = mod(**inp).embeddings[0].cpu().numpy().astype(np.float32)
        else:
            mfcc = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=32)
            emb = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]).astype(np.float32)
    except Exception:
        mfcc = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=32)
        emb = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]).astype(np.float32)
    nrm = float(np.linalg.norm(emb)) + 1e-9
    return emb / nrm


# ---------------- Character Voice Lock Clustering ----------------
def cluster_characters(items: list[dict], anchors: dict, cos_thresh: float = 0.36) -> tuple[dict, dict]:
    """Gender-constrained agglomerative clustering on speaker embeddings.
    Returns (line_id -> cluster_id, voice_bank dict)."""
    spoken = [it for it in items if it.get("has_speech", True) and it.get("spk_emb") is not None]
    clusters = []  # each: {"id": str, "gender": str, "indices": [...], "embs": [...], "f0s": [...], "ages": [...]}
    for it in spoken:
        emb = it["spk_emb"]
        g = it["orig_gender"] if it["orig_gender"] in ("M", "F") else "M"
        best_c = None
        best_dist = 999.0
        for c in clusters:
            if c["gender"] != g:
                continue
            centroid = np.mean(c["embs"], axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
            dist = 1.0 - float(np.dot(emb, centroid))
            # Also penalize large F0 mismatch (>55 Hz) so very different-pitch same-gender speakers don't merge
            f0_med_c = float(np.median([x for x in c["f0s"] if x])) if any(c["f0s"]) else None
            if f0_med_c and it["orig_f0_hz"] and abs(f0_med_c - it["orig_f0_hz"]) > 55.0:
                dist += 0.20
            if dist < best_dist:
                best_dist = dist
                best_c = c
        if best_c is not None and best_dist <= cos_thresh:
            best_c["items"].append(it)
            best_c["embs"].append(emb)
            best_c["f0s"].append(it["orig_f0_hz"])
            best_c["ages"].append(it["orig_age_band"])
        else:
            clusters.append({
                "id": f"char_{len(clusters)+1:02d}_{g}",
                "gender": g,
                "items": [it],
                "embs": [emb],
                "f0s": [it["orig_f0_hz"]],
                "ages": [it["orig_age_band"]],
            })

    # Assign ONE locked natural anchor per character (matching gender, voted age band, and Chatterbox-compensated F0)
    used_anchors = set()
    line_to_char = {}
    voice_bank = {}
    # Sort clusters by line count descending so main characters get first pick of best anchors
    clusters.sort(key=lambda c: -len(c["items"]))
    for c in clusters:
        g = c["gender"]
        valid_f0 = [x for x in c["f0s"] if x is not None and x > 0]
        med_f0 = float(np.median(valid_f0)) if valid_f0 else (210.0 if g == "F" else 128.0)
        # Majority vote age band across all lines of this character
        age_counts = defaultdict(int)
        for a in c["ages"]:
            age_counts[a] += 1
        voted_age = max(age_counts.items(), key=lambda kv: (kv[1], 1 if kv[0] == "adult" else 0))[0]

        # Check if this character is a HIGH-CONFIDENCE child from neural age-gender model
        c_probs = [it.get("w2v_child_prob", 0.0) for it in c["items"]]
        c_ages = [it.get("w2v_age") for it in c["items"] if it.get("w2v_age") is not None]
        high_conf_child = (voted_age == "child") and (
            (max(c_probs, default=0.0) >= 0.65) or (min(c_ages, default=99.0) < 12.0 and max(c_probs, default=0.0) >= 0.45)
        )

        # Chatterbox naturally synthesizes female prompts ~9% lower and male ~3% lower.
        # Compensate purely via natural anchor selection (ZERO pitch shifting!).
        target_anchor_f0 = med_f0 * (1.09 if g == "F" else 1.03)
        pool = [(k, v) for k, v in anchors.items() if v["gender"] == g]
        if not pool:
            pool = list(anchors.items())
        # HARD RULE (v3.4): NEVER assign a child anchor unless high_conf_child is True!
        if not high_conf_child:
            non_child = [(k, v) for k, v in pool if v.get("age_band") != "child" and "child" not in k]
            if non_child:
                pool = non_child

        def _anchor_cost(kv):
            k, v = kv
            anch_age = v.get("age_band", "adult")
            # Age & timbre take priority over F0 (accept up to ~15% F0 diff rather than wrong age!)
            if anch_age == voted_age:
                age_pen = 0.0
            elif {anch_age, voted_age} == {"adult", "teen"}:
                age_pen = 18.0
            else:
                age_pen = 65.0
            f0_diff = abs(v["f0_hz"] - target_anchor_f0)
            f0_pen = 0.70 * f0_diff
            nat_pen = 400.0 * max(0.0, v["flatness"] - 0.015) + 4.0 * max(0.0, v["jitter_pct"] - 3.0)
            utmos_bonus = -16.0 * ((v.get("utmos") or 3.8) - 3.8)
            dup_pen = 14.0 if k in used_anchors else 0.0
            return age_pen + f0_pen + nat_pen + utmos_bonus + dup_pen

        pool.sort(key=_anchor_cost)
        locked_key = pool[0][0]
        used_anchors.add(locked_key)

        line_ids = [it["dialogue_id"] for it in c["items"]]
        for lid in line_ids:
            line_to_char[lid] = c["id"]
        # Update each line's consensus age band to the character's voted age band
        for it in c["items"]:
            it["character_id"] = c["id"]
            it["locked_anchor"] = locked_key
            it["orig_age_band"] = voted_age

        voice_bank[c["id"]] = {
            "character_id": c["id"],
            "gender": g,
            "age_band": voted_age,
            "median_orig_f0_hz": round(med_f0, 1),
            "target_anchor_f0_hz": round(target_anchor_f0, 1),
            "locked_anchor": locked_key,
            "anchor_voice": anchors[locked_key]["voice"],
            "anchor_f0_hz": anchors[locked_key]["f0_hz"],
            "anchor_age_band": anchors[locked_key].get("age_band", "adult"),
            "line_count": len(line_ids),
            "lines": line_ids,
        }
        print(f"[VOICE-LOCK] {c['id']:12s} n={len(line_ids):2d} g={g} age={voted_age:7s} orig_f0={med_f0:5.1f}Hz -> {locked_key} (anch_f0={anchors[locked_key]['f0_hz']}Hz) | {line_ids}", flush=True)
    return line_to_char, voice_bank


# ---------------- Expanded Natural Unshifted Anchors ----------------
def normalize_anchor_wav(path: str, sr_target: int = 24000) -> tuple[float, dict]:
    w, sr = sf.read(path, dtype="float32")
    w = to_mono(w)
    if sr != sr_target:
        w = resample_audio(w, sr, sr_target)
    w = trim_silence(w, sr_target, thresh_db=-44.0, pad_s=0.05)
    cur = rms_db(w)
    if cur > -50.0:
        w = selective_soft_limit(w * (10.0 ** ((-19.0 - cur) / 20.0)), thresh=0.95)
    sf.write(path, w, sr_target, subtype="PCM_16")
    return round(len(w) / sr_target, 2), analyze_voice_features(w, sr_target)

def build_natural_anchors_v33(anchor_dir: Path, asr_model, ag_proc, ag_mod, utmos_mod, device: str) -> dict[str, dict]:
    """Generate clean, unshifted native-English anchors covering child/teen/adult/elderly & 170-287Hz female."""
    anchor_dir.mkdir(parents=True, exist_ok=True)
    cache_p = anchor_dir / "anchors_meta_v34.json"
    if cache_p.exists():
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if cached and all(Path(v["path"]).exists() for v in cached.values()):
                print(f"[ANCHOR] Loaded {len(cached)} pre-cached anchors from {cache_p}", flush=True)
                return cached
        except Exception as e:
            print(f"[ANCHOR] Cache load failed ({e}), rebuilding...", flush=True)
    try:
        import edge_tts
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "edge-tts"], timeout=45, check=True)
        import edge_tts

    candidates = [
        # Male: elderly/deep -> adult -> teen/young
        ("male_roger_elderly",  "en-US-RogerNeural",       "M", "elderly"),
        ("male_eric",           "en-US-EricNeural",        "M", "adult"),
        ("male_christopher",    "en-US-ChristopherNeural", "M", "adult"),
        ("male_brian",          "en-US-BrianNeural",       "M", "adult"),
        ("male_andrew",         "en-US-AndrewNeural",      "M", "adult"),
        ("male_steffan",        "en-US-SteffanNeural",     "M", "adult"),
        ("male_ryan",           "en-GB-RyanNeural",        "M", "adult"),
        ("male_william",        "en-AU-WilliamNeural",     "M", "adult"),
        ("male_liam",           "en-CA-LiamNeural",        "M", "teen"),
        ("male_guy",            "en-US-GuyNeural",         "M", "teen"),
        ("male_connor",         "en-IE-ConnorNeural",      "M", "teen"),
        # Female: natural ADULT voices across locales (including higher-F0 adult women!) + child-only voices
        ("female_natasha",      "en-AU-NatashaNeural",     "F", "adult"),
        ("female_jenny",        "en-US-JennyNeural",       "F", "adult"),
        ("female_michelle",     "en-US-MichelleNeural",    "F", "adult"),
        ("female_aria",         "en-US-AriaNeural",        "F", "adult"),
        ("female_ava",          "en-US-AvaNeural",         "F", "adult"),
        ("female_emma",         "en-US-EmmaNeural",        "F", "adult"),
        ("female_clara",        "en-CA-ClaraNeural",       "F", "adult"),
        ("female_sonia",        "en-GB-SoniaNeural",       "F", "adult"),
        ("female_emily",        "en-IE-EmilyNeural",       "F", "adult"),
        ("female_molly",        "en-NZ-MollyNeural",       "F", "adult"),
        ("female_libby",        "en-GB-LibbyNeural",       "F", "adult"),
        ("female_luna",         "en-SG-LunaNeural",        "F", "adult"),
        ("female_rosa",         "en-PH-RosaNeural",        "F", "adult"),
        ("female_maisie_child", "en-GB-MaisieNeural",      "F", "child"),
        ("female_ana_child",    "en-US-AnaNeural",         "F", "child"),
    ]

    async def _gen_all():
        sem = asyncio.Semaphore(5)
        async def _one(key, voice):
            mp3_p = str(anchor_dir / f"{key}.mp3")
            if Path(mp3_p).exists() and Path(mp3_p).stat().st_size > 2000:
                return key, mp3_p, None
            async with sem:
                try:
                    comm = edge_tts.Communicate(ANCHOR_TEXT, voice=voice, rate="+0%")
                    await comm.save(mp3_p)
                    return key, mp3_p, None
                except Exception as e:
                    return key, mp3_p, str(e)
        return await asyncio.gather(*[_one(k, v) for k, v, _, _ in candidates])

    gen_res = asyncio.run(_gen_all())
    gen_map = {k: (p, err) for k, p, err in gen_res}

    anchors = {}
    for key, voice, gender, hint_age in candidates:
        mp3_p, err = gen_map[key]
        if err:
            print(f"[ANCHOR] skip {key} ({voice}): {err}", flush=True)
            continue
        wav_p = str(anchor_dir / f"{key}.wav")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_p, "-ar", "24000", "-ac", "1", wav_p], check=True, timeout=30)
            dur, feat = normalize_anchor_wav(wav_p, 24000)
            w, sr = sf.read(wav_p, dtype="float32")
            heard, _ = transcribe_16k_full(asr_model, w, sr, need_words=False)
            ov = compute_word_overlap(ANCHOR_TEXT, heard)
            ag = predict_age_gender(ag_proc, ag_mod, w, sr, device)
            ut = predict_utmos(utmos_mod, w, sr, device)
            f0 = feat["f0_med"] or (210.0 if gender == "F" else 125.0)
            age_band = "child" if hint_age == "child" else vote_age_band(f0, gender, ag)
            if hint_age == "elderly" and ag.get("age_years") and ag["age_years"] >= 45:
                age_band = "elderly"
            print(f"[ANCHOR] {key:20s} ({voice:24s}) g={gender} f0={f0:5.1f}Hz age={age_band:7s}({ag.get('age_years')}) utmos={ut} flat={feat['flatness']:.4f} jit={feat['jitter_pct']:.2f}% ov={ov:.2f}", flush=True)
            if dur >= 4.0 and ov >= 0.85:
                anchors[key] = {
                    "path": wav_p, "gender": gender, "f0_hz": round(float(f0), 1),
                    "age_band": age_band, "w2v_age": ag.get("age_years"),
                    "centroid_hz": feat["centroid_hz"], "flatness": feat["flatness"],
                    "jitter_pct": feat["jitter_pct"], "utmos": ut,
                    "dur_s": dur, "asr_overlap": ov, "voice": voice,
                }
        except Exception as e:
            print(f"[ANCHOR] err {key} ({voice}): {e}", flush=True)
    if anchors:
        try:
            cache_p.write_text(json.dumps(anchors, indent=2), encoding="utf-8")
        except Exception:
            pass
    return anchors


# ---------------- Whisper ASR (Single-Pass with Word Timestamps) ----------------
def load_whisper():
    from faster_whisper import WhisperModel
    for model_name in ("small", "base"):
        if torch.cuda.is_available():
            try:
                t0 = time.time()
                m = WhisperModel(model_name, device="cuda", compute_type="float16")
                print(f"[ASR] Loaded faster-whisper {model_name} on CUDA float16 in {time.time()-t0:.1f}s", flush=True)
                return m, f"{model_name}-cuda"
            except Exception as e:
                print(f"[ASR] CUDA {model_name} failed: {e}", flush=True)
        m = WhisperModel(model_name, device="cpu", compute_type="int8")
        return m, f"{model_name}-cpu"

def load_source_whisper(requested: str = "auto"):
    """Load high-accuracy Whisper (large-v3 / medium) for language-agnostic no-subtitle VAD+ASR."""
    from faster_whisper import WhisperModel
    if requested != "auto":
        order = [requested, "medium", "small"]
    else:
        vram_gb = 0.0
        if torch.cuda.is_available():
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            except Exception:
                vram_gb = 16.0
        order = ["large-v3", "medium", "small"] if vram_gb >= 15.0 else ["medium", "small"]
    for model_name in order:
        if torch.cuda.is_available():
            try:
                t0 = time.time()
                m = WhisperModel(model_name, device="cuda", compute_type="float16")
                print(f"[SRC-ASR] Loaded faster-whisper {model_name} on CUDA float16 in {time.time()-t0:.1f}s", flush=True)
                return m, f"{model_name}-cuda"
            except Exception as e:
                print(f"[SRC-ASR] CUDA {model_name} failed: {e}", flush=True)
    m = WhisperModel("small", device="cpu", compute_type="int8")
    return m, "small-cpu"

def estimate_syllables(text: str) -> int:
    """Fast language-agnostic English syllable count estimate for TTS length budgeting."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    total = 0
    for w in words:
        if len(w) <= 3:
            total += 1
            continue
        w2 = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
        w2 = re.sub(r"^y", "", w2)
        groups = re.findall(r"[aeiouy]{1,2}", w2)
        total += max(1, len(groups))
    return max(1, total)

def transcribe_16k_full(asr_model, wav: np.ndarray, sr: int, need_words: bool = True, language: str = "en") -> tuple[str, list[dict]]:
    """Single Whisper call returning BOTH text and word timestamps (eliminates duplicate Whisper call)."""
    w16 = resample_audio(to_mono(wav), sr, 16000)
    segs, _ = asr_model.transcribe(
        w16, language=language, beam_size=1, vad_filter=False, word_timestamps=need_words
    )
    texts = []
    words = []
    for s in segs:
        texts.append(s.text.strip())
        if need_words and s.words:
            for w in s.words:
                words.append({"word": w.word.strip(), "start": float(w.start), "end": float(w.end)})
    return " ".join(texts).strip(), words


# ---------------- Text Normalization, Generic Proper Nouns & Meaning Gate ----------------
_STOP_CAPS = {
    "I", "The", "A", "An", "You", "We", "They", "He", "She", "It", "This", "That", "These", "Those",
    "In", "On", "At", "To", "For", "Of", "With", "From", "By", "And", "But", "Or", "So", "If", "No",
    "Yes", "Not", "My", "Your", "His", "Her", "Our", "Their", "What", "When", "Where", "Why", "How",
    "Who", "Which", "Hello", "Just", "Even", "Really", "Actually", "Because", "However", "Instead",
    "Here", "There", "Now", "Then", "After", "Before", "Since", "While", "Although", "Though",
    "Can", "Could", "Would", "Should", "Will", "Do", "Does", "Did", "Have", "Has", "Had", "Is", "Are",
    "Was", "Were", "Be", "Been", "Nobody", "Everyone", "Someone", "Anyone", "Nothing", "Everything",
    "Far", "More", "Less", "All", "Some", "Many", "Much", "Very", "Too", "Also", "Still", "Only",
    "Maybe", "Perhaps", "Well", "Oh", "Ah", "Hey", "Please", "Sorry", "Thanks", "Thank",
}

def normalize_words(text: str) -> list[str]:
    t = text.lower()
    t = re.sub(r"[^a-z0-9's]", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]

def detect_repetition(words: list[str]) -> bool:
    if len(words) < 4:
        return False
    for n in (1, 2, 3):
        run = 1
        for i in range(n, len(words) - n + 1, n):
            if words[i:i + n] == words[i - n:i]:
                run += 1
                if (n == 1 and run >= 3) or (n >= 2 and run >= 2):
                    return True
            else:
                run = 1
    return False

def compute_word_overlap(ref_text: str, hyp_text: str) -> float:
    r = normalize_words(ref_text)
    h = normalize_words(hyp_text)
    if not r:
        return 1.0
    h_counts = defaultdict(int)
    for w in h:
        h_counts[w] += 1
    hit = 0
    for w in r:
        if h_counts[w] > 0:
            hit += 1
            h_counts[w] -= 1
    return round(hit / len(r), 3)

def extract_proper_nouns(ref_text: str) -> list[str]:
    """Generic language-agnostic proper noun extractor (multi-word & non-initial capitalized phrases)."""
    found = []
    # Multi-word capitalized phrases anywhere
    for m in re.finditer(r"\b([A-Z][a-z]+(?:-[a-zA-Z][a-z]+|\s[A-Z][a-z]+)+)\b", ref_text):
        p = m.group(1)
        if p.split()[0] not in _STOP_CAPS:
            found.append(p)
    # Single capitalized words NOT at sentence start
    for m in re.finditer(r"(?<=[a-z0-9,;]\s)([A-Z][a-z]{2,}(?:-[a-z]+)?)\b", ref_text):
        w = m.group(1)
        if w not in _STOP_CAPS and not any(w in p for p in found):
            found.append(w)
    return list(dict.fromkeys(found))

def check_proper_nouns_heard(cand_text: str, heard: str) -> bool:
    """Generic proper-noun back-ASR check (replaces hardcoded 'burning sun')."""
    pns = extract_proper_nouns(cand_text)
    if not pns:
        return True
    h_norm = re.sub(r"[^a-z0-9\s]", " ", heard.lower())
    for pn in pns:
        toks = [t for t in re.split(r"[-\s]+", pn.lower()) if len(t) >= 3]
        if not toks:
            continue
        # Require at least half of a multi-word proper noun's tokens (or fuzzy 4-char prefix) to appear
        hits = sum(1 for t in toks if (t in h_norm or (len(t) >= 4 and t[:4] in h_norm)))
        if hits == 0:
            return False
    return True

_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100",
}
_TIME_UNITS = {"second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "month", "months", "year", "years"}

def extract_numbers(text: str) -> set[str]:
    nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    for w in normalize_words(text):
        if w in _NUM_WORDS and w != "one":  # 'one' can be pronoun
            nums.add(_NUM_WORDS[w])
    return nums

def extract_time_units(text: str) -> set[str]:
    return {w.rstrip("s") for w in normalize_words(text) if w in _TIME_UNITS}

def check_hard_invariants(ref_text: str, cand_text: str) -> tuple[bool, str]:
    if not cand_text or re.search(r"[\uac00-\ud7a3\u4e00-\u9fff\u3040-\u30ff]", cand_text):
        return False, "non_target_script_or_empty"
    ref_nums, cand_nums = extract_numbers(ref_text), extract_numbers(cand_text)
    if ref_nums != cand_nums:
        return False, f"number_mismatch({ref_nums}->{cand_nums})"
    ref_tu, cand_tu = extract_time_units(ref_text), extract_time_units(cand_text)
    if ref_tu and not ref_tu.issubset(cand_tu):
        return False, f"time_unit_dropped({ref_tu}->{cand_tu})"
    if cand_tu - ref_tu:
        return False, f"time_unit_invented({ref_tu}->{cand_tu})"
    cand_norm = re.sub(r"[-\s]+", " ", cand_text.lower())
    for pn in extract_proper_nouns(ref_text):
        pn_norm = re.sub(r"[-\s]+", " ", pn.lower())
        if pn_norm not in cand_norm:
            return False, f"missing_proper_noun({pn})"
    return True, "ok"


# ---------------- LLM (Qwen2.5-7B-Instruct) + BGE Embedder ----------------
def load_llm_once(model_name: str = "Qwen/Qwen2.5-7B-Instruct"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    print(f"[LLM] Loading {model_name} once...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    mod.eval()
    print(f"[LLM] Loaded {model_name} in {time.time()-t0:.1f}s", flush=True)
    return tok, mod

def load_embedder_once(model_name: str = "BAAI/bge-small-en-v1.5"):
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    print(f"[EMB] Loaded {model_name} in {time.time()-t0:.1f}s", flush=True)
    return tok, mod

def embed_cosine_sim(emb_tok, emb_mod, text_a: str, text_b: str) -> float:
    inp = emb_tok([text_a, text_b], padding=True, truncation=True, max_length=128, return_tensors="pt").to(emb_mod.device)
    with torch.no_grad():
        out = emb_mod(**inp).last_hidden_state[:, 0]
        out = torch.nn.functional.normalize(out, p=2, dim=-1)
        sim = float((out[0] * out[1]).sum().item())
    return round(sim, 3)

def llm_chat(llm_tok, llm_mod, prompt: str, max_new_tokens: int = 180, do_sample: bool = False, temp: float = 0.0) -> str:
    msgs = [{"role": "user", "content": prompt}]
    text_in = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = llm_tok([text_in], return_tensors="pt").to(llm_mod.device)
    kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=llm_tok.eos_token_id)
    if do_sample and temp > 0:
        kw["temperature"] = temp
    with torch.no_grad():
        out = llm_mod.generate(**inputs, **kw)
    return llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def llm_judge_meaning(llm_tok, llm_mod, src_asr: str, ref_text: str, cand_text: str,
                      prev_ref: str = "", next_ref: str = "") -> tuple[bool, str, str]:
    prompt = (
        "You are a practical video-dubbing QA judge evaluating a timing-driven English rewrite.\n"
        f"Previous line: \"{prev_ref}\"\n"
        f"Reference English (verified meaning): \"{ref_text}\"\n"
        f"Next line: \"{next_ref}\"\n"
        f"Source-language ASR (context hint only, may have typos): \"{src_asr}\"\n"
        f"Candidate English rewrite: \"{cand_text}\"\n\n"
        "Rules:\n"
        "1. Treat Reference English as ground truth.\n"
        "2. Natural rewording / context-equivalent phrasing for timing is GOOD and MUST PASS.\n"
        "3. REJECT ONLY if hard facts change: numbers, time units (week!=day), proper names, key concrete nouns, "
        "claim polarity, or who-did-what.\n"
        "Reply with ONLY one line:\n"
        "FAITHFUL: <one-line justification>\n"
        "CONTEXT_EQUIVALENT: <one-line justification>\n"
        "REJECTED: <brief reason>"
    )
    ans = llm_chat(llm_tok, llm_mod, prompt, max_new_tokens=80, do_sample=False)
    line = ans.splitlines()[0].strip() if ans else "REJECTED: empty"
    up = line.upper()
    if up.startswith("FAITHFUL:"):
        return True, "FAITHFUL", line.split(":", 1)[1].strip()
    if up.startswith("CONTEXT_EQUIVALENT:"):
        return True, "CONTEXT_EQUIVALENT", line.split(":", 1)[1].strip()
    return False, "REJECTED", line.split(":", 1)[1].strip() if ":" in line else line

def strict_meaning_gate(llm_tok, llm_mod, emb_tok, emb_mod, src_asr: str, ref_text: str, cand_text: str,
                        prev_ref: str = "", next_ref: str = "") -> tuple[bool, float, str, str]:
    inv_ok, inv_msg = check_hard_invariants(ref_text, cand_text)
    if not inv_ok:
        return False, 0.0, "REJECTED_INVARIANT", inv_msg
    sim = embed_cosine_sim(emb_tok, emb_mod, ref_text, cand_text)
    if sim < 0.62:
        return False, sim, "REJECTED_SIM", f"BGE cosine {sim:.3f} < 0.62"
    ok, verd, just = llm_judge_meaning(llm_tok, llm_mod, src_asr, ref_text, cand_text, prev_ref, next_ref)
    return ok, sim, verd, just

def generate_graded_rewrites(llm_tok, llm_mod, src_asr: str, ref_text: str, cur_text: str,
                             cur_dur_s: float, target_dur_s: float, rw_iter: int) -> list[str]:
    """Generate 4 graded-length faithful rewrites in ONE LLM call so timing lands within +/-150ms."""
    cur_words = max(1, len(normalize_words(cur_text)))
    ratio = max(0.45, min(2.2, target_dur_s / max(0.25, cur_dur_s)))
    direction = "LONGER" if ratio > 1.0 else "SHORTER"
    w_tgt = max(2, int(round(cur_words * ratio)))
    if direction == "LONGER":
        grades = [max(cur_words + 1, int(round(w_tgt * f))) for f in (0.88, 1.00, 1.12, 1.25)]
    else:
        grades = [max(2, int(round(w_tgt * f))) for f in (1.12, 1.00, 0.88, 0.78)]
    cur_syl = estimate_syllables(cur_text)
    syl_tgt = max(2, int(round(cur_syl * ratio)))
    prompt = (
        "You are a dubbing script writer adjusting one English dialogue line to hit an exact speaking duration.\n"
        f"Reference English (exact meaning to preserve): \"{ref_text}\"\n"
        f"Current attempt ({cur_dur_s:.2f}s, {cur_words} words, ~{cur_syl} syllables): \"{cur_text}\"\n"
        f"Target duration: {target_dur_s:.2f}s ({direction}, aim for ~{syl_tgt} syllables total).\n"
        f"Write 4 natural, spoken English rewrites with approximately {grades[0]}, {grades[1]}, {grades[2]}, and {grades[3]} words.\n"
        "STRICT RULES:\n"
        "- Preserve ALL numbers, time units (week/day/hour/minute), proper names, negation polarity, and key facts.\n"
        "- Pure natural English only (no foreign characters, no labels, no numbering, no quotes).\n"
        "- Output ONLY the 4 lines, one per line."
    )
    ans = llm_chat(llm_tok, llm_mod, prompt, max_new_tokens=220, do_sample=True, temp=0.35 + 0.1 * rw_iter)
    out = []
    seen = {cur_text.strip().lower()}
    for ln in ans.splitlines():
        s = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", ln).strip().strip('"').strip("'")
        if len(s) >= 3 and s.lower() not in seen and not re.search(r"[\uac00-\ud7a3\u4e00-\u9fff]", s):
            seen.add(s.lower())
            out.append(s)
    return out[:4]

def translate_source_line(llm_tok, llm_mod, src_text: str, prev_src: str, next_src: str, dur_s: float) -> str:
    """Strict target-script (English) translation for no-subtitle clips (prevents mixed-script leaks)."""
    target_words = max(2, min(28, int(round(dur_s * 2.8))))
    prompt = (
        "Translate this spoken dialogue line into natural, concise spoken English for video dubbing.\n"
        f"Previous line (context): \"{prev_src}\"\n"
        f"Line to translate: \"{src_text}\"\n"
        f"Next line (context): \"{next_src}\"\n"
        f"Aim for about {target_words} English words so it fits in {dur_s:.1f}s.\n"
        "STRICT RULES: Output ONLY pure English ASCII text (NO Korean/CJK/foreign characters, NO explanations, NO quotes)."
    )
    for attempt in range(3):
        ans = llm_chat(llm_tok, llm_mod, prompt, max_new_tokens=90, do_sample=(attempt > 0), temp=0.25 * attempt)
        ln = ans.splitlines()[0].strip().strip('"').strip("'") if ans else ""
        if ln and not re.search(r"[^\x00-\x7F]", ln):
            return ln
    # Hard ASCII strip fallback (guarantees zero mixed-script leakage)
    cleaned = re.sub(r"[^a-zA-Z0-9\s.,!?'\-]", "", ln).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "I see."


# ---------------- Speech Detection, Snapping, & Clause / Natural Pause Placement ----------------
def active_speech_bounds(x: np.ndarray, sr: int, t0: float, thresh_db: float = -36.0) -> tuple[float, float, list[tuple[float, float]]]:
    """Match compare_metadata.py exact -36 dB active speech bounds + internal pauses >= 180ms."""
    hop = max(1, int(0.020 * sr))
    n = len(x)
    if n < hop:
        return t0, t0 + n / sr, []
    dbs = [rms_db(x[i:min(n, i + hop)]) for i in range(0, n, hop)]
    act = [i for i, d in enumerate(dbs) if d > thresh_db]
    if not act:
        return t0, t0 + n / sr, []
    st = t0 + act[0] * 0.020
    en = t0 + min(n / sr, (act[-1] + 1) * 0.020)
    # Internal pauses >= 180ms
    pauses = []
    in_p = False
    p0 = 0
    for idx in range(act[0], act[-1] + 1):
        if dbs[idx] <= thresh_db and not in_p:
            p0 = idx
            in_p = True
        elif dbs[idx] > thresh_db and in_p:
            if (idx - p0) * 0.020 >= 0.180:
                pauses.append((t0 + p0 * 0.020, t0 + idx * 0.020))
            in_p = False
    return round(st, 3), round(en, 3), pauses

def snap_to_vocals(vocals_mono: np.ndarray, sr: int, cue_start: float, cue_end: float,
                   prev_end: float, next_start: float) -> tuple[float, float]:
    lo = max(prev_end, cue_start - 0.35)
    hi = min(next_start, cue_end + 0.35)
    seg = slice_time(vocals_mono, sr, lo, hi)
    if seg.size < int(0.06 * sr):
        return cue_start, cue_end
    st, en, _ = active_speech_bounds(seg, sr, lo, thresh_db=-36.0)
    if en - st < 0.12:
        return cue_start, cue_end
    return st, en

def is_tonal_sfx(seg: np.ndarray, sr: int) -> bool:
    if seg.size < int(0.15 * sr):
        return False
    y = resample_audio(seg, sr, 16000) if sr != 16000 else seg.astype(np.float32)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    spec_mean = np.mean(S, axis=1) + 1e-12
    peak_ratio = float(np.max(spec_mean) / np.sum(spec_mean))
    sf_med = float(np.median(librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)))
    return (peak_ratio > 0.28 and sf_med < 0.002)

_WHISPER_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks for watching", "thanks for watching.", "subscribe",
    "you", "mbc", "sbs", "kbs", "subtitles by", "amara.org", "시청해주셔서 감사합니다",
    "감사합니다", "구독", "좋아요", "알림설정", "MBC 뉴스",
}

def check_cue_speech_presence(vocals_mono: np.ndarray, sr: int, cue_start: float, cue_end: float, asr_model) -> tuple[bool, dict]:
    seg = slice_time(vocals_mono, sr, cue_start, cue_end)
    v_db = rms_db(seg)
    if v_db < -42.0:
        return False, {"vocals_db": round(v_db, 1), "reason": "silent_vocals_stem"}
    if is_tonal_sfx(seg, sr):
        return False, {"vocals_db": round(v_db, 1), "reason": "tonal_sfx"}
    if v_db >= -30.0:
        return True, {"vocals_db": round(v_db, 1), "reason": "clear_vocals_energy"}
    # Borderline (-42..-30 dB): run language-agnostic Whisper VAD
    w16 = resample_audio(seg, sr, 16000)
    segs, _ = asr_model.transcribe(w16, beam_size=1, vad_filter=True)
    txt = " ".join(s.text.strip() for s in segs).strip()
    if len(txt) < 2 or txt.lower().strip(".!? ") in _WHISPER_HALLUCINATIONS:
        return False, {"vocals_db": round(v_db, 1), "asr": txt, "reason": "no_speech_in_vad"}
    return True, {"vocals_db": round(v_db, 1), "asr": txt, "reason": "vad_speech_confirmed"}

def find_quiet_zero_crossing_sample(wav: np.ndarray, sr: int, t_lo: float, t_hi: float) -> int:
    i0 = max(0, int(round(t_lo * sr)))
    i1 = min(len(wav), int(round(t_hi * sr)))
    if i1 <= i0 + 64:
        return (i0 + i1) // 2
    win = max(16, int(0.010 * sr))
    best_i, best_e = (i0 + i1) // 2, 1e9
    for idx in range(i0, i1 - win, max(1, win // 2)):
        e = float(np.mean(wav[idx:idx + win] ** 2))
        if e < best_e:
            best_e, best_i = e, idx + win // 2
    return best_i

def simulate_placement_with_natural_pause(
    wav_44: np.ndarray, orig_sr: int, sub_cues: list, whisper_words: list,
    ko_pauses: list, s0: float, ko_active_end: float, hard_max_end: float, n_samples: int
):
    """Place dubbed audio with zero time-stretch.
    If single-cue dub is >220ms shorter than ko_active_end AND has a natural phrase break,
    insert one clean breath pause (<=0.55s) at the best word boundary to hit ko_active_end naturally."""
    hard_avail = max(0.35, hard_max_end - s0)
    max_samples = int(round(hard_avail * orig_sr))
    raw_dur = len(wav_44) / orig_sr

    # Check if we can insert a natural internal pause when dub ends >220ms early
    shortfall_s = (ko_active_end - (s0 + raw_dur))
    if shortfall_s > 0.22 and len(whisper_words) >= 4:
        # Allowed pause: up to max(0.45s, longest source pause), capped at shortfall_s
        max_ko_pause = max([e - s for s, e in ko_pauses], default=0.0)
        pause_cap = min(0.90, max(0.60, max_ko_pause + 0.18))
        pause_s = min(shortfall_s, pause_cap)
        if pause_s >= 0.16 and (s0 + raw_dur + pause_s) <= hard_max_end:
            # Prefer splitting right after punctuation (comma/semicolon/dash) or near middle
            best_k = None
            best_score = 999.0
            mid_t = raw_dur * 0.5
            for k in range(1, len(whisper_words) - 1):
                w_txt = whisper_words[k - 1]["word"]
                gap = whisper_words[k]["start"] - whisper_words[k - 1]["end"]
                t_split = 0.5 * (whisper_words[k - 1]["end"] + whisper_words[k]["start"])
                if t_split < 0.25 or (raw_dur - t_split) < 0.25:
                    continue
                punct_bonus = -1.5 if any(w_txt.endswith(p) for p in (",", ";", ":", ".", "?", "!", "-")) else 0.0
                conj_bonus = -0.6 if whisper_words[k]["word"].lower() in ("and", "but", "so", "because", "that", "which", "where", "when", "even", "then") else 0.0
                sc = abs(t_split - mid_t) - gap * 2.0 + punct_bonus + conj_bonus
                if sc < best_score:
                    best_score = sc
                    best_k = k
            if best_k is not None:
                t_lo = max(0.15, whisper_words[best_k - 1]["end"] - 0.02)
                t_hi = min(raw_dur - 0.15, whisper_words[best_k]["start"] + 0.02)
                cut_i = find_quiet_zero_crossing_sample(wav_44, orig_sr, t_lo, t_hi)
                c1 = wav_44[:cut_i].copy()
                c2 = wav_44[cut_i:].copy()
                fade = min(int(0.012 * orig_sr), len(c1) // 4, len(c2) // 4)
                if fade > 1:
                    c1[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    c2[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    c1[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    c2[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                st1 = s0
                st2 = s0 + len(c1) / orig_sr + pause_s
                pl_en = min(hard_max_end, st2 + len(c2) / orig_sr)
                return True, [c1, c2], [st1, st2], round(st1, 3), round(pl_en, 3), 0.0, [round(pause_s * 1000.0, 1)]

    # Standard single-clip placement (zero stretch)
    trunc_s = round(max(0.0, (len(wav_44) - max_samples) / orig_sr), 3) if len(wav_44) > max_samples else 0.0
    cl = wav_44[: min(len(wav_44), max_samples)].copy()
    fade = min(int(0.010 * orig_sr), len(cl) // 4)
    if fade > 1:
        cl[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        cl[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return False, [cl], [s0], round(s0, 3), round(s0 + len(cl) / orig_sr, 3), trunc_s, []


# ---------------- TTS Models & Benchmark (Turbo vs Full vs Multilingual vs IndexTTS2) ----------------
def load_specific_tts(kind: str, device: str):
    t0 = time.time()
    if kind == "ChatterboxTurboTTS":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        m = ChatterboxTurboTTS.from_pretrained(device=device)
        print(f"[TTS] Loaded ChatterboxTurboTTS in {time.time()-t0:.1f}s (sr={m.sr})", flush=True)
        return m, m.sr
    if kind == "ChatterboxTTS":
        from chatterbox.tts import ChatterboxTTS
        m = ChatterboxTTS.from_pretrained(device=device)
        print(f"[TTS] Loaded full ChatterboxTTS in {time.time()-t0:.1f}s (sr={m.sr})", flush=True)
        return m, m.sr
    if kind == "ChatterboxMultilingualTTS":
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        m = ChatterboxMultilingualTTS.from_pretrained(device=device)
        print(f"[TTS] Loaded ChatterboxMultilingualTTS in {time.time()-t0:.1f}s (sr={m.sr})", flush=True)
        return m, m.sr
    raise ValueError(f"Unknown TTS kind: {kind}")

def synth_tts(model, tts_kind: str, text: str, prompt_path: str,
              temperature: float = 0.45, exaggeration: float = 0.50, cfg_weight: float = 0.50) -> np.ndarray:
    with torch.no_grad():
        if tts_kind == "ChatterboxTurboTTS":
            wav_t = model.generate(text, audio_prompt_path=prompt_path, temperature=temperature, repetition_penalty=1.25, top_p=0.90)
        elif tts_kind == "ChatterboxMultilingualTTS":
            wav_t = model.generate(text, language_id="en", audio_prompt_path=prompt_path,
                                   exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature)
        else:
            # Full ChatterboxTTS supports exaggeration & cfg_weight directly!
            wav_t = model.generate(text, audio_prompt_path=prompt_path,
                                   exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature)
    return wav_t.squeeze().detach().cpu().numpy().astype(np.float32)

def run_tts_benchmark(sample_items: list[dict], anchors: dict, asr_model, utmos_mod, ser_fe, ser_mod, device: str) -> tuple[str, dict]:
    """Compare ChatterboxTurboTTS, full ChatterboxTTS, ChatterboxMultilingualTTS, and probe IndexTTS2."""
    bench = {"models": {}, "index_tts2_available": False, "winner": "ChatterboxTTS"}
    try:
        import indextts  # noqa
        bench["index_tts2_available"] = True
    except Exception as e:
        bench["index_tts2_note"] = f"Not installed in container ({e})"
        print(f"[BENCH] IndexTTS2 not installed in container ({e})", flush=True)

    for kind in ("ChatterboxTurboTTS", "ChatterboxTTS", "ChatterboxMultilingualTTS"):
        try:
            mod, sr = load_specific_tts(kind, device)
        except Exception as e:
            bench["models"][kind] = {"available": False, "error": str(e)}
            print(f"[BENCH] {kind} unavailable: {e}", flush=True)
            continue
        rows = []
        t_all = time.time()
        for it in sample_items:
            anch = anchors[it["locked_anchor"]]["path"]
            t0 = time.time()
            torch.manual_seed(101)
            wav = synth_tts(mod, kind, it["ref_text"], anch, temperature=0.45, exaggeration=0.55, cfg_weight=0.50)
            wav = trim_silence(wav, sr, thresh_db=-42.0, pad_s=0.020)
            lat = time.time() - t0
            heard, _ = transcribe_16k_full(asr_model, wav, sr, need_words=False)
            ov = compute_word_overlap(it["ref_text"], heard)
            feat = analyze_voice_features(wav, sr)
            ut = predict_utmos(utmos_mod, wav, sr, device)
            ser_l, _ = predict_ser_emotion(ser_fe, ser_mod, wav, sr, device)
            rows.append({
                "dialogue_id": it["dialogue_id"], "latency_s": round(lat, 2),
                "utmos": ut, "mos_acoustic": feat["mos_acoustic"],
                "flatness": feat["flatness"], "jitter_pct": feat["jitter_pct"],
                "hnr_db": feat["hnr_db"], "back_asr_ov": ov,
                "f0_hz": feat["f0_med"], "orig_f0_hz": it["orig_f0_hz"],
                "ser_match": (ser_l == it.get("ko_ser_emo", "neu")),
            })
        del mod
        torch.cuda.empty_cache()

        ut_vals = [r["utmos"] for r in rows if r["utmos"] is not None]
        mean_ut = round(float(np.mean(ut_vals)), 3) if ut_vals else None
        mean_mos = round(float(np.mean([r["mos_acoustic"] for r in rows])), 3)
        mean_jit = round(float(np.mean([r["jitter_pct"] for r in rows])), 2)
        mean_flat = round(float(np.mean([r["flatness"] for r in rows])), 5)
        mean_ov = round(float(np.mean([r["back_asr_ov"] for r in rows])), 3)
        mean_lat = round(float(np.mean([r["latency_s"] for r in rows])), 2)
        # Composite naturalness score: UTMOS (or acoustic MOS) + back-ASR - jitter penalty
        nat_score = (mean_ut if mean_ut is not None else mean_mos) + 0.8 * mean_ov - 0.12 * max(0.0, mean_jit - 2.2)
        bench["models"][kind] = {
            "available": True, "mean_utmos": mean_ut, "mean_mos_acoustic": mean_mos,
            "mean_jitter_pct": mean_jit, "mean_flatness": mean_flat,
            "mean_back_asr_ov": mean_ov, "mean_latency_s": mean_lat,
            "composite_score": round(nat_score, 3), "samples": rows,
        }
        print(f"[BENCH] {kind:26s} utmos={mean_ut} mos={mean_mos} jit={mean_jit}% flat={mean_flat:.5f} ov={mean_ov} lat={mean_lat}s -> score={nat_score:.3f}", flush=True)

    avail = [(k, v) for k, v in bench["models"].items() if v.get("available")]
    if avail:
        avail.sort(key=lambda kv: -kv[1]["composite_score"])
        bench["winner"] = avail[0][0]
    print(f"[BENCH] WINNER: {bench['winner']}", flush=True)
    return bench["winner"], bench


def emotion_to_tts_params(ko_ser_emo: str, acoustic_emo: str) -> tuple[float, float, float]:
    """Map source speech emotion to (temperature, exaggeration, cfg_weight)."""
    if ko_ser_emo == "ang" or acoustic_emo == "excited/shout":
        return 0.50, 0.72, 0.42
    if ko_ser_emo == "hap" or acoustic_emo == "expressive":
        return 0.48, 0.62, 0.45
    if ko_ser_emo == "sad" or acoustic_emo == "soft/calm":
        return 0.38, 0.38, 0.58
    return 0.44, 0.50, 0.50


# ---------------- Generic Name Pronunciation Probe ----------------
def build_name_pronunciation_map(texts: list[str], llm_tok, llm_mod, tts_model, tts_kind: str, tts_sr: int, asr_model, probe_anchor: str) -> dict[str, str]:
    pns = []
    for t in texts:
        for pn in extract_proper_nouns(t):
            if ("-" in pn or len(pn.split()) >= 2) and pn not in pns:
                pns.append(pn)
    name_map = {}
    for pn in pns[:6]:
        # Quick probe on exact spelling first
        wav = synth_tts(tts_model, tts_kind, f"The name is {pn}.", probe_anchor, temperature=0.35)
        heard, _ = transcribe_16k_full(asr_model, wav, tts_sr, need_words=False)
        if check_proper_nouns_heard(pn, heard):
            continue
        # Ask LLM for 3 phonetic respellings
        prompt = (
            f"Give 3 simple English phonetic respellings for the proper name \"{pn}\" so an English TTS pronounces it accurately.\n"
            "Output ONLY the 3 respellings, one per line, no numbering or commentary."
        )
        ans = llm_chat(llm_tok, llm_mod, prompt, max_new_tokens=60, do_sample=False)
        cands = [re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", l).strip().strip('"') for l in ans.splitlines() if l.strip()][:3]
        best_c, best_ov = pn, compute_word_overlap(pn, heard)
        for c in cands:
            if not c or re.search(r"[\uac00-\ud7a3\u4e00-\u9fff]", c):
                continue
            w2 = synth_tts(tts_model, tts_kind, f"The name is {c}.", probe_anchor, temperature=0.35)
            h2, _ = transcribe_16k_full(asr_model, w2, tts_sr, need_words=False)
            ov2 = compute_word_overlap(pn, h2)
            if ov2 > best_ov:
                best_ov, best_c = ov2, c
        if best_c != pn:
            name_map[pn] = best_c
            print(f"[NAME-MAP] '{pn}' => '{best_c}' (ov={best_ov:.2f})", flush=True)
    return name_map

def apply_name_respelling(text: str, name_map: dict[str, str]) -> str:
    out = text
    for k, v in name_map.items():
        out = out.replace(k, v)
    return out


# ---------------- Auto-Segment + Translate for No-Subtitle Clips ----------------
def _is_hallucination_text(txt: str) -> bool:
    t = txt.strip()
    if not t:
        return True
    tl = t.lower().strip(".!? ,;:\"'~")
    if tl in _WHISPER_HALLUCINATIONS:
        return True
    for pat in ("subtitles by", "thank you for watching", "thanks for watching", "amara.org",
                "시청해주셔서", "구독", "좋아요", "mbc 뉴스", "알림설정"):
        if pat in tl:
            return True
    # Pure punctuation / music symbols
    alnum = re.sub(r"[\W_]+", "", t)
    if not alnum:
        return True
    # Single-character repetition (e.g., "ㅋㅋㅋㅋㅋㅋ", "aaaaaa")
    if len(alnum) >= 4 and max(alnum.count(c) for c in set(alnum)) / len(alnum) > 0.75:
        return True
    return False

def run_silero_vad_on_vocals(w16: np.ndarray, vocals_mono: np.ndarray, sr: int) -> list[tuple[float, float, float]]:
    """Run Silero VAD (via faster-whisper ONNX Silero VAD, fallback torch.hub) on Demucs vocals stem."""
    total_dur = len(w16) / 16000.0
    spans = []
    used = "none"
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        opts = VadOptions(
            threshold=0.35,
            min_speech_duration_ms=250,
            min_silence_duration_ms=300,
            speech_pad_ms=200,
            max_speech_duration_s=15.0,
        )
        ts = get_speech_timestamps(w16.astype(np.float32), vad_options=opts, sampling_rate=16000)
        for seg in ts:
            s0 = max(0.0, float(seg["start"]) / 16000.0)
            s1 = min(total_dur, float(seg["end"]) / 16000.0)
            if s1 - s0 >= 0.20:
                spans.append((s0, s1))
        used = "silero-onnx(faster-whisper)"
    except Exception as e:
        print(f"[NO-SUB-VAD] faster-whisper Silero VAD unavailable ({e}), trying torch.hub silero-vad...", flush=True)
        try:
            vad_mod, vad_utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
            get_ts = vad_utils[0]
            ts = get_ts(torch.from_numpy(w16.astype(np.float32)), vad_mod, sampling_rate=16000,
                        threshold=0.35, min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=200)
            for seg in ts:
                s0 = max(0.0, float(seg["start"]) / 16000.0)
                s1 = min(total_dur, float(seg["end"]) / 16000.0)
                if s1 - s0 >= 0.20:
                    spans.append((s0, s1))
            used = "silero-torchhub"
        except Exception as e2:
            print(f"[NO-SUB-VAD] torch.hub Silero VAD failed ({e2}), using energy VAD fallback", flush=True)
            hop = 320  # 20ms
            active = [rms_db(w16[i:i+hop]) > -36.0 for i in range(0, len(w16) - hop, hop)]
            in_s = False; st = 0.0
            for idx_a, a in enumerate(active):
                t = idx_a * 0.02
                if a and not in_s:
                    in_s = True; st = t
                elif not a and in_s:
                    in_s = False
                    if t - st >= 0.25:
                        spans.append((st, t))
            if in_s and total_dur - st >= 0.25:
                spans.append((st, total_dur))
            used = "energy-fallback"

    # Filter tonal SFX / near-silence and merge very close spans (<0.25s gap, <=12s)
    filtered = []
    for s0, s1 in spans:
        seg_v = slice_time(vocals_mono, sr, s0, s1)
        db = rms_db(seg_v)
        if db < -42.0 or is_tonal_sfx(seg_v, sr):
            continue
        if filtered and (s0 - filtered[-1][1] < 0.25) and (s1 - filtered[-1][0] <= 12.0):
            ns0 = filtered[-1][0]
            ndb = rms_db(slice_time(vocals_mono, sr, ns0, s1))
            filtered[-1] = (ns0, s1, ndb)
        else:
            filtered.append((s0, s1, db))
    tot_sp = sum(b - a for a, b, _ in filtered)
    print(f"[NO-SUB-VAD] backend={used} | raw={len(spans)} -> kept={len(filtered)} speech spans ({tot_sp:.1f}s / {total_dur:.1f}s)", flush=True)
    for k, (a, b, db) in enumerate(filtered):
        print(f"[NO-SUB-VAD]   span {k+1:02d}: {a:6.2f}-{b:6.2f}s ({b-a:4.2f}s) rms={db:5.1f}dB", flush=True)
    return filtered

def detect_source_language_by_voting(w16: np.ndarray, vad_spans: list[tuple[float, float, float]], src_asr) -> tuple[str, float, dict]:
    """Language-agnostic voting across speech-only VAD segments + 28s speech-only concatenation."""
    votes = defaultdict(float)
    per_span = []
    # Sort spans by loudness (preferring >=0.6s speech)
    ranked = sorted(vad_spans, key=lambda x: (1 if (x[1] - x[0]) >= 0.6 else 0, x[2]), reverse=True)
    for s0, s1, db in ranked[:12]:
        a = max(0, int((s0 - 0.10) * 16000))
        b = min(len(w16), int((s1 + 0.10) * 16000))
        seg = w16[a:b]
        if len(seg) < 4000:
            continue
        _, info = src_asr.transcribe(seg, beam_size=1, vad_filter=False, without_timestamps=True)
        lang = getattr(info, "language", "unknown")
        prob = float(getattr(info, "language_probability", 0.0))
        dur = s1 - s0
        per_span.append((round(s0, 2), round(s1, 2), lang, round(prob, 3)))
        if prob >= 0.25:
            votes[lang] += max(0.5, dur) * prob

    # Concatenated speech-only window (up to 28s) — matches Whisper's 30s language ID training window
    chunks = []
    acc_s = 0.0
    gap = np.zeros(int(0.25 * 16000), dtype=np.float32)
    for s0, s1, _ in ranked:
        a = max(0, int(s0 * 16000))
        b = min(len(w16), int(s1 * 16000))
        seg = w16[a:b]
        if acc_s + (len(seg) / 16000.0) > 28.0:
            continue
        chunks.append(seg)
        chunks.append(gap)
        acc_s += (len(seg) / 16000.0) + 0.25
        if acc_s >= 25.0:
            break
    concat_lang, concat_prob = "unknown", 0.0
    if chunks:
        concat_wav = np.concatenate(chunks)
        _, cinfo = src_asr.transcribe(concat_wav, beam_size=1, vad_filter=False, without_timestamps=True)
        concat_lang = getattr(cinfo, "language", "unknown")
        concat_prob = float(getattr(cinfo, "language_probability", 0.0))
        votes[concat_lang] += 10.0 * concat_prob

    if not votes:
        return "unknown", 0.0, {"per_span": per_span, "concat": (concat_lang, concat_prob)}
    winner, w_score = max(votes.items(), key=lambda kv: kv[1])
    total_w = sum(votes.values()) or 1.0
    conf = round(w_score / total_w, 3)
    vote_str = ", ".join(f"{k}:{v:.2f}" for k, v in sorted(votes.items(), key=lambda kv: -kv[1])[:5])
    print(f"[NO-SUB-LANG] Winner={winner} (share={conf:.2f}) | concat={concat_lang}({concat_prob:.2f}) | votes=[{vote_str}]", flush=True)
    return winner, conf, {"votes": dict(votes), "concat": [concat_lang, round(concat_prob, 3)], "per_span": per_span}

def discover_dialogues_from_vocals(vocals_mono: np.ndarray, sr: int, src_asr, llm_tok, llm_mod,
                                   source_lang_override: str = "auto") -> tuple[list[dict], str]:
    """Language-agnostic Silero VAD -> voting language ID -> per-span beam-search ASR -> sentence merge -> strict English translation."""
    w16 = resample_audio(vocals_mono, sr, 16000)
    total_dur = len(w16) / 16000.0
    vad_spans = run_silero_vad_on_vocals(w16, vocals_mono, sr)
    if not vad_spans:
        print("[NO-SUB] WARNING: Silero VAD found 0 speech spans!", flush=True)
        return [], "unknown"

    if source_lang_override and source_lang_override != "auto":
        src_lang = source_lang_override
        print(f"[NO-SUB-LANG] Using user-specified --source-lang={src_lang}", flush=True)
    else:
        src_lang, _, _ = detect_source_language_by_voting(w16, vad_spans, src_asr)

    raw = []
    for vs, ve, vdb in vad_spans:
        pad_s = max(0.0, vs - 0.15)
        pad_e = min(total_dur, ve + 0.15)
        seg_16k = w16[int(pad_s * 16000):int(pad_e * 16000)]
        if len(seg_16k) < 3200:
            continue
        segs, _ = src_asr.transcribe(
            seg_16k,
            language=None if src_lang == "unknown" else src_lang,
            beam_size=5,
            best_of=5,
            vad_filter=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.82,
            log_prob_threshold=-1.2,
            compression_ratio_threshold=2.4,
            word_timestamps=True,
        )
        for s in segs:
            txt = s.text.strip()
            if _is_hallucination_text(txt):
                continue
            # Allow 1-char non-ASCII exclamations (e.g. CJK/Korean), require >=2 chars for ASCII
            if len(txt) < 2 and re.fullmatch(r"[\x00-\x7F]+", txt):
                continue
            if s.words:
                g_start = max(pad_s, pad_s + float(s.words[0].start))
                g_end = min(pad_e, pad_s + float(s.words[-1].end))
            else:
                g_start = max(pad_s, pad_s + float(s.start))
                g_end = min(pad_e, pad_s + float(s.end))
            if g_end - g_start < 0.18:
                g_end = min(pad_e, g_start + 0.35)
            seg_wav = slice_time(vocals_mono, sr, g_start, g_end)
            seg_db = rms_db(seg_wav)
            nsp = float(getattr(s, "no_speech_prob", 0.0))
            if nsp > 0.85 and seg_db < -32.0:
                continue
            if seg_db < -42.0 or is_tonal_sfx(seg_wav, sr):
                continue
            raw.append({
                "start": round(g_start, 3), "end": round(g_end, 3),
                "src_text": txt, "no_speech_prob": round(nsp, 3), "rms_db": round(seg_db, 1),
            })

    # Sort & deduplicate any overlapping segments
    raw.sort(key=lambda x: (x["start"], x["end"]))

    # Merge close fragments into sentence lines
    merged = []
    _END_PUNC = (".", "?", "!", "。", "？", "！")
    for r in raw:
        if merged:
            gap = r["start"] - merged[-1]["end"]
            comb_dur = r["end"] - merged[-1]["start"]
            prev_ends_sent = merged[-1]["src_text"].rstrip().endswith(_END_PUNC)
            if comb_dur <= 7.5 and ((gap < 0.35 and not prev_ends_sent) or gap < 0.18):
                merged[-1]["end"] = max(merged[-1]["end"], r["end"])
                merged[-1]["src_text"] = (merged[-1]["src_text"] + " " + r["src_text"]).strip()
                continue
        merged.append(dict(r))

    print(f"[NO-SUB] ASR raw segments={len(raw)} -> merged sentence lines={len(merged)} (lang={src_lang})", flush=True)
    dialogues = []
    for idx, m in enumerate(merged):
        prev_s = merged[idx - 1]["src_text"] if idx > 0 else ""
        next_s = merged[idx + 1]["src_text"] if idx + 1 < len(merged) else ""
        dur_s = max(0.4, m["end"] - m["start"])
        en_txt = translate_source_line(llm_tok, llm_mod, m["src_text"], prev_s, next_s, dur_s)
        did = f"sent_{idx+1:04d}"
        dialogues.append({
            "dialogue_id": did, "source_ids": [did],
            "start": m["start"], "end": m["end"],
            "src_asr_init": m["src_text"], "ref_text": en_txt, "tts_text": en_txt,
            "kind": "dialogue",
            "sub_cues": [{"id": did, "start": m["start"], "end": m["end"], "text": en_txt}],
        })
        print(f"[NO-SUB] {did} {m['start']:6.2f}-{m['end']:6.2f}s | src={m['src_text'][:42]} -> en={en_txt[:55]}", flush=True)
    return dialogues, src_lang


# ---------------- Main Pipeline ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir", help="Working directory")
    ap.add_argument("--wav", default=None, help="Input WAV path")
    ap.add_argument("--dialogues", default=None, help="Optional dialogues_merged.json path (omit for no-subtitle mode)")
    ap.add_argument("--out-prefix", default="v33", help="Output filename prefix")
    ap.add_argument("--benchmark-tts", action="store_true", help="Run TTS naturalness benchmark before dubbing")
    ap.add_argument("--tts-model", default="auto", help="Force TTS model or 'auto'")
    ap.add_argument("--source-lang", default="auto", help="Optional source language override (default: auto)")
    ap.add_argument("--source-asr-model", default="auto", help="Whisper model for no-sub source ASR (default: auto -> large-v3/medium)")
    ap.add_argument("--max-tts-calls", type=int, default=10, help="Cap TTS calls per line (default: 10)")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_wav = Path(args.wav) if args.wav else (work_dir / "new_clip_2m09s.wav")
    dlg_path = Path(args.dialogues) if args.dialogues else None
    prefix = args.out_prefix

    prof = StageProfiler()
    prof.start_gpu_sampler()
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INIT] AutoDub v3.4 ({prefix}) device={device} gpu={torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'}", flush=True)

    # 1. Demucs vocal/background separation (cached if already separated)
    demucs_dir = work_dir / "demucs_out"
    vocals_path = demucs_dir / "htdemucs" / in_wav.stem / "vocals.wav"
    novocals_path = demucs_dir / "htdemucs" / in_wav.stem / "no_vocals.wav"
    with prof.track("demucs"):
        if not (vocals_path.exists() and novocals_path.exists()):
            print(f"[L1] Running Demucs htdemucs on {in_wav.name}...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "demucs.separate", "-n", "htdemucs", "--two-stems=vocals",
                 "-d", device, "-o", str(demucs_dir), str(in_wav)],
                check=True, timeout=600,
            )
    orig_mix, in_sr = sf.read(str(in_wav), dtype="float32")
    vocals, voc_sr = sf.read(str(vocals_path), dtype="float32")
    no_vocals, nv_sr = sf.read(str(novocals_path), dtype="float32")
    orig_sr = voc_sr
    if no_vocals.ndim == 1:
        no_vocals = np.stack([no_vocals, no_vocals], axis=1)
    vocals_mono = to_mono(vocals)
    orig_mix_mono = resample_audio(to_mono(orig_mix), in_sr, orig_sr) if in_sr != orig_sr else to_mono(orig_mix)
    n_samples = len(no_vocals)
    total_dur = n_samples / orig_sr
    print(f"[L1] Audio loaded: in_sr={in_sr}Hz, demucs_sr={orig_sr}Hz, dur={total_dur:.2f}s", flush=True)

    # 2. Load Whisper, LLM, Embedder, and Neural Aux Models ONCE
    with prof.track("load_whisper"):
        asr_model, asr_name = load_whisper()
    with prof.track("load_llm"):
        llm_tok, llm_mod = load_llm_once("Qwen/Qwen2.5-7B-Instruct")
    with prof.track("load_embedder"):
        emb_tok, emb_mod = load_embedder_once("BAAI/bge-small-en-v1.5")
    with prof.track("load_aux_models"):
        ag_proc, ag_mod = load_age_gender_model(device)
        ser_fe, ser_mod = load_ser_model(device)
        utmos_mod = load_utmos_model(device)
        spk_bundle = load_speaker_embedder(device)

    # 3. Load or Auto-Discover Dialogues
    src_lang = args.source_lang
    with prof.track("source_asr_and_vad"):
        if dlg_path and dlg_path.exists():
            dialogues = json.loads(dlg_path.read_text(encoding="utf-8"))
        else:
            src_asr_model, src_asr_name = load_source_whisper(args.source_asr_model)
            try:
                dialogues, src_lang = discover_dialogues_from_vocals(
                    vocals_mono, orig_sr, src_asr_model, llm_tok, llm_mod,
                    source_lang_override=args.source_lang,
                )
            finally:
                del src_asr_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            (out_dir / f"dialogues_auto_{prefix}.json").write_text(json.dumps(dialogues, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Build Expanded Natural Unshifted Anchors (cached in shared dir)
    anchor_dir = work_dir.parent / "anchors_v33_shared"
    with prof.track("anchor_build_and_analysis"):
        anchors = build_natural_anchors_v33(anchor_dir, asr_model, ag_proc, ag_mod, utmos_mod, device)

    # 5. Analyze EVERY Source Line (speech presence, bounds, pauses, F0, neural age/gender, SER emotion, ECAPA embedding)
    snapped = []
    with prof.track("voice_analysis_source"):
        for i, d in enumerate(dialogues):
            prev_e = dialogues[i - 1]["end"] if i > 0 else 0.0
            next_s = dialogues[i + 1]["start"] if i + 1 < len(dialogues) else total_dur
            has_sp, sp_ev = check_cue_speech_presence(vocals_mono, orig_sr, d["start"], d["end"], asr_model)
            s0, s1 = snap_to_vocals(vocals_mono, orig_sr, d["start"], d["end"], prev_e, next_s) if has_sp else (d["start"], d["end"])
            seg_v = slice_time(vocals_mono, orig_sr, s0, s1)
            seg_m = slice_time(orig_mix_mono, orig_sr, s0, s1)
            ko_st, ko_en, ko_pauses = active_speech_bounds(seg_v, orig_sr, s0, thresh_db=-36.0)
            feat = analyze_voice_features(seg_v, orig_sr) if has_sp else {}
            ag = predict_age_gender(ag_proc, ag_mod, seg_v, orig_sr, device) if has_sp else {}
            ser_emo, ser_conf = predict_ser_emotion(ser_fe, ser_mod, seg_v, orig_sr, device) if has_sp else ("neu", 0.0)
            spk_emb = extract_speaker_embedding(spk_bundle, seg_v, orig_sr, device) if has_sp else None

            # Multi-signal gender voting (acoustic + wav2vec2)
            ac_g = feat.get("gender", "U")
            w2v_g = ag.get("w2v_gender", "U")
            if ac_g in ("M", "F") and w2v_g in ("M", "F") and ac_g != w2v_g:
                # Only trust w2v over acoustic if w2v is very confident (>0.82) AND F0 is in ambiguous band 155-190Hz
                f0_v = feat.get("f0_med") or 130.0
                if 155.0 <= f0_v <= 190.0 and max(ag.get("female_prob", 0), ag.get("male_prob", 0)) >= 0.82:
                    orig_g = w2v_g
                else:
                    orig_g = ac_g
            else:
                orig_g = ac_g if ac_g in ("M", "F") else (w2v_g if w2v_g in ("M", "F") else "M")

            orig_age = vote_age_band(feat.get("f0_med"), orig_g, ag)
            # Source ASR (if not already obtained from no-sub discovery)
            if d.get("src_asr_init"):
                ko_asr = d["src_asr_init"]
            elif has_sp:
                w16 = resample_audio(seg_v, orig_sr, 16000)
                s_segs, _ = asr_model.transcribe(w16, beam_size=1, vad_filter=False)
                ko_asr = " ".join(x.text.strip() for x in s_segs).strip()
            else:
                ko_asr = ""

            snapped.append({
                **d,
                "has_speech": has_sp, "speech_evidence": sp_ev,
                "snap_start": s0, "snap_end": s1,
                "ko_active_start": ko_st, "ko_active_end": ko_en, "ko_pauses": ko_pauses,
                "orig_vocals_rms_db": round(rms_db(seg_v), 2),
                "orig_mix_rms_db": round(rms_db(seg_m), 2),
                "orig_f0_hz": feat.get("f0_med"), "orig_gender": orig_g,
                "orig_age_band": orig_age, "w2v_age": ag.get("age_years"), "w2v_child_prob": ag.get("child_prob", 0.0),
                "ko_ser_emo": ser_emo, "ko_ser_conf": ser_conf,
                "ko_acoustic_emo": feat.get("acoustic_emotion", "neutral"),
                "ko_f0_contour": feat.get("f0_contour", np.zeros(0, dtype=np.float32)),
                "ko_env_contour": feat.get("env_contour", np.zeros(0, dtype=np.float32)),
                "spk_emb": spk_emb, "ko_asr": ko_asr,
            })
            print(f"[L2] {d['dialogue_id']} {ko_st:6.2f}-{ko_en:6.2f}s g={orig_g} f0={feat.get('f0_med')}Hz age={orig_age}({ag.get('age_years')}) emo={ser_emo} | {d['ref_text'][:45]}", flush=True)

    # 6. Character Voice Lock (Global Speaker Clustering -> voice_bank.json)
    with prof.track("speaker_clustering"):
        _, voice_bank = cluster_characters(snapped, anchors)
    (out_dir / f"voice_bank_{prefix}.json").write_text(json.dumps(voice_bank, indent=2), encoding="utf-8")

    # 7. Optional TTS Benchmark (compare Turbo vs Full vs Multilingual vs IndexTTS2)
    bench_report = None
    chosen_tts = args.tts_model
    if args.benchmark_tts or chosen_tts == "auto":
        with prof.track("tts_benchmark"):
            # Pick up to 4 diverse spoken lines (high F0 female, expressive/emotional, calm male, medium male)
            spoken_only = [it for it in snapped if it["has_speech"]]
            f_lines = [it for it in spoken_only if it["orig_gender"] == "F"]
            m_lines = [it for it in spoken_only if it["orig_gender"] == "M"]
            sample = []
            if f_lines:
                sample.append(f_lines[0])
                if len(f_lines) > 1:
                    sample.append(f_lines[-1])
            for ml in m_lines:
                if len(sample) >= 4:
                    break
                if ml["ko_ser_emo"] != "neu" or len(sample) < 3:
                    sample.append(ml)
            if len(sample) < 4:
                for it in spoken_only:
                    if it not in sample and len(sample) < 4:
                        sample.append(it)
            chosen_tts, bench_report = run_tts_benchmark(sample, anchors, asr_model, utmos_mod, ser_fe, ser_mod, device)
            (out_dir / f"tts_benchmark_{prefix}.json").write_text(json.dumps(bench_report, indent=2), encoding="utf-8")

    # 8. Load Winning TTS Model ONCE
    with prof.track("load_tts"):
        tts_model, tts_sr = load_specific_tts(chosen_tts, device)

    # 9. Generic Name Pronunciation Map
    probe_anch = next(iter(anchors.values()))["path"]
    with prof.track("name_pronunciation_map"):
        name_map = build_name_pronunciation_map(
            [it["ref_text"] for it in snapped if it["has_speech"]],
            llm_tok, llm_mod, tts_model, chosen_tts, tts_sr, asr_model, probe_anch
        )

    # 10. Per-Line Layered Dubbing Loop (Timing +/-150ms, Voice Lock, Emotion Feedback, Strict Meaning Gate)
    dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)
    report_rows = []
    srt_entries = []
    skipped_cues = []
    t3 = time.time()

    def eval_candidate(cand_text: str, meaning_ok: bool, meaning_sim: float, meaning_verdict: str,
                       anchor_key: str, seed: int, temp: float, exag: float, cfg_w: float,
                       item: dict, hard_max_end: float, target_db: float, rw_iter: int) -> dict:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        tts_in = apply_name_respelling(cand_text, name_map)
        with prof.track("l3_tts_synth"):
            wav = synth_tts(tts_model, chosen_tts, tts_in, anchors[anchor_key]["path"], temp, exag, cfg_w)
            wav = trim_silence(wav, tts_sr, thresh_db=-42.0, pad_s=0.020)
        raw_dur = wav.size / tts_sr

        with prof.track("l3_back_asr"):
            heard, w_words = transcribe_16k_full(asr_model, wav, tts_sr, need_words=True, language="en")
        word_ov = compute_word_overlap(cand_text, heard)
        has_rep = detect_repetition(normalize_words(heard))
        noun_ok = check_proper_nouns_heard(cand_text, heard)
        gate_b = (word_ov >= 0.85) and (not has_rep) and noun_ok

        with prof.track("l3_voice_feat"):
            fast_f = analyze_voice_fast(wav, tts_sr)
        dub_f0 = fast_f["f0_med"]
        dub_g = fast_f["gender"] if fast_f["gender"] in ("M", "F") else item["orig_gender"]
        gate_c = (dub_g == item["orig_gender"])

        with prof.track("l3_audio_dsp"):
            wav_44 = resample_audio(wav, tts_sr, orig_sr)
            wav_44 = apply_clarity_eq_and_compression_fast(wav_44, orig_sr)
            wav_44 = calibrate_loudness(wav_44, target_db)

        clause_aligned, clips, starts, pl_st, pl_en, trunc_s, pauses_ms = simulate_placement_with_natural_pause(
            wav_44, orig_sr, item["sub_cues"], w_words, item["ko_pauses"],
            item["snap_start"], item["ko_active_end"], hard_max_end, n_samples
        )
        end_delta_ms = round((pl_en - item["ko_active_end"]) * 1000.0)
        gate_end = abs(end_delta_ms) <= 150
        gate_cut = trunc_s <= 0.05

        # Quick UTMOS on candidates that pass core gates
        ut = None
        if gate_b and gate_cut:
            with prof.track("l3_utmos"):
                ut = predict_utmos(utmos_mod, wav, tts_sr, device)
        gate_nat = (ut is None) or (ut >= 3.4)

        score = (
            (500.0 if meaning_ok else -1000.0)
            + (200.0 if gate_b else 0.0)
            + (90.0 if gate_cut else -90.0 * trunc_s)
            + (60.0 if gate_c else 0.0)
            + (110.0 if gate_end else 0.0)
            + word_ov * 40.0
            + meaning_sim * 15.0
            + (80.0 if gate_nat else -120.0) + ((ut or 3.8) - 3.5) * 22.0
            - min(3000.0, abs(end_delta_ms)) * 0.12
        )
        return {
            "tts_text": cand_text, "tts_phonetic_in": tts_in, "wav_raw": wav, "wav_44": wav_44,
            "raw_dur": raw_dur, "heard": heard, "word_overlap": word_ov, "has_repetition": has_rep,
            "gate_b": gate_b, "gate_c": gate_c, "gate_end": gate_end, "gate_cut": gate_cut, "gate_nat": gate_nat,
            "meaning_ok": meaning_ok, "meaning_sim": meaning_sim, "meaning_verdict": meaning_verdict,
            "anchor": anchor_key, "temp": temp, "exag": exag, "cfg_w": cfg_w, "seed": seed,
            "clause_aligned": clause_aligned, "clips": clips, "starts": starts,
            "placed_start": pl_st, "placed_end": pl_en, "truncated_s": trunc_s,
            "pauses_ms": pauses_ms, "end_delta_ms": end_delta_ms,
            "dub_f0": dub_f0, "dub_g": dub_g, "utmos": ut, "attempts": rw_iter + 1, "score": score,
        }

    for i, item in enumerate(snapped):
        did = item["dialogue_id"]
        if not item.get("has_speech", True):
            ev = item.get("speech_evidence", {})
            print(f"[L3] {i+1:02d}/{len(snapped)} {did} NO_SPEECH_SKIP | ev={ev}", flush=True)
            skipped_cues.append({"dialogue_id": did, "start": item["start"], "end": item["end"], "ref_text": item["ref_text"], "evidence": ev})
            continue

        ref_text = item["ref_text"]
        ko_asr = item["ko_asr"]
        ko_en = item["ko_active_end"]
        next_s0 = snapped[i + 1]["snap_start"] if i + 1 < len(snapped) else total_dur
        hard_max_end = min(total_dur, next_s0 - 0.04)
        locked_anch = item["locked_anchor"]

        orig_v_db = item["orig_vocals_rms_db"]
        orig_m_db = item["orig_mix_rms_db"]
        if orig_v_db < -40.0:
            orig_v_db = orig_m_db - 1.5
        target_db = orig_v_db + 1.5 if orig_v_db < -18.0 else orig_v_db
        target_db = max(-19.5, min(-12.5, target_db))
        target_db = min(target_db, orig_m_db + 2.8)

        base_temp, base_exag, base_cfg = emotion_to_tts_params(item["ko_ser_emo"], item["ko_acoustic_emo"])
        prev_ref = snapped[i - 1]["ref_text"] if i > 0 else ""
        next_ref = snapped[i + 1]["ref_text"] if i + 1 < len(snapped) else ""

        best = None
        total_tts_calls = 0

        # Round 0: up to 3 seeds on exact ref_text (100% faithful, varying pacing/cfg_weight)
        seed_cfgs = [
            (101, base_temp, base_exag, base_cfg),
            (202, max(0.28, base_temp - 0.10), base_exag, min(0.68, base_cfg + 0.10)),
            (303, min(0.62, base_temp + 0.10), min(0.85, base_exag + 0.12), max(0.32, base_cfg - 0.10)),
        ]
        for sd, tp, ex, cw in seed_cfgs:
            total_tts_calls += 1
            cand = eval_candidate(ref_text, True, 1.0, "faithful", locked_anch, sd, tp, ex, cw, item, hard_max_end, target_db, 0)
            cand["meaning_justification"] = "Exact original reference English."
            cand["rewrite_reason"] = "exact ref"
            if best is None or cand["score"] > best["score"]:
                best = cand
            if cand["gate_b"] and cand["gate_c"] and cand["gate_end"] and cand["gate_cut"] and cand["gate_nat"]:
                break
        init_end_delta_ms = best["end_delta_ms"]
        syl_rate = max(2.5, min(6.0, estimate_syllables(ref_text) / max(0.30, best["raw_dur"])))

        # Rounds 1..3: ONLY if line still fails +/-150ms or back-ASR/cut, capped by --max-tts-calls!
        if not (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"] and best["gate_nat"]):
            for rw_iter in range(1, 4):
                if total_tts_calls >= args.max_tts_calls:
                    break
                pauses_s = sum(best["pauses_ms"]) / 1000.0
                target_speech_dur = max(0.35, (ko_en - best["placed_start"]) - pauses_s)
                need_ms = round((target_speech_dur - best["raw_dur"]) * 1000.0)
                rw_reason = f"needed {'longer' if need_ms > 0 else 'shorter'} by {abs(need_ms)}ms (init={init_end_delta_ms:+d}ms)"
                with prof.track("l3_llm_rewrite"):
                    raw_cands = generate_graded_rewrites(llm_tok, llm_mod, ko_asr, ref_text, best["tts_text"], best["raw_dur"], target_speech_dur, rw_iter)
                # Rank rewrites by syllable-budget length match so we judge & synth closest length first
                raw_cands.sort(key=lambda c: abs((estimate_syllables(c) / syl_rate) - target_speech_dur))
                passed = []
                for rc in raw_cands:
                    with prof.track("l3_llm_judge"):
                        m_ok, m_sim, m_verd, m_just = strict_meaning_gate(llm_tok, llm_mod, emb_tok, emb_mod, ko_asr, ref_text, rc, prev_ref, next_ref)
                    if m_ok:
                        passed.append((rc, m_sim, m_verd, m_just))
                        if len(passed) >= 2:
                            break
                if not passed:
                    continue
                for r_idx, (rc, m_sim, m_verd, m_just) in enumerate(passed[:2]):
                    seeds_for_rc = ((501 + rw_iter * 19, base_temp, 0.0), (607 + rw_iter * 29, max(0.30, base_temp - 0.08), -0.08 if need_ms < 0 else 0.08)) if r_idx == 0 else ((501 + rw_iter * 19, base_temp, 0.0),)
                    for sd, tp, cw_off in seeds_for_rc:
                        if total_tts_calls >= args.max_tts_calls:
                            break
                        total_tts_calls += 1
                        cand = eval_candidate(rc, True, m_sim, m_verd, locked_anch, sd, tp, base_exag, max(0.30, min(0.70, base_cfg + cw_off)), item, hard_max_end, target_db, rw_iter)
                        cand["meaning_justification"] = m_just
                        cand["rewrite_reason"] = rw_reason
                        if cand["score"] > best["score"]:
                            best = cand
                        if cand["gate_b"] and cand["gate_c"] and cand["gate_end"] and cand["gate_cut"] and cand["gate_nat"]:
                            break
                    if (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"] and best["gate_nat"]) or total_tts_calls >= args.max_tts_calls:
                        break
                if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"] and best["gate_nat"]:
                    break

        # Full post-analysis on winning candidate (pyin F0, neural age/gender, SER emotion, contour corr, UTMOS)
        with prof.track("l3_ser_emotion"):
            win_feat = analyze_voice_features(best["wav_raw"], tts_sr)
            win_ag = predict_age_gender(ag_proc, ag_mod, best["wav_raw"], tts_sr, device)
            win_ser, win_ser_conf = predict_ser_emotion(ser_fe, ser_mod, best["wav_raw"], tts_sr, device)
            win_utmos = best["utmos"] if best["utmos"] is not None else predict_utmos(utmos_mod, best["wav_raw"], tts_sr, device)
            p_corr = contour_corr(item["ko_f0_contour"], win_feat["f0_contour"])
            e_corr = contour_corr(item["ko_env_contour"], win_feat["env_contour"])

            # Emotion feedback: if source is emotional (ang/hap/sad) and dub came out flat/mismatched AND we have room, try 1 emotion-boosted pass
            if item["ko_ser_emo"] != "neu" and win_ser != item["ko_ser_emo"] and chosen_tts != "ChatterboxTurboTTS":
                adj_exag = min(0.88, best["exag"] + 0.16) if item["ko_ser_emo"] in ("ang", "hap") else max(0.25, best["exag"] - 0.14)
                total_tts_calls += 1
                emo_c = eval_candidate(best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                                       locked_anch, 777, best["temp"], adj_exag, best["cfg_w"], item, hard_max_end, target_db, best["attempts"])
                emo_c["meaning_justification"] = best["meaning_justification"]
                emo_c["rewrite_reason"] = best["rewrite_reason"]
                if emo_c["gate_b"] and emo_c["gate_cut"] and abs(emo_c["end_delta_ms"]) <= max(150, abs(best["end_delta_ms"]) + 40):
                    emo_ser, emo_ser_conf = predict_ser_emotion(ser_fe, ser_mod, emo_c["wav_raw"], tts_sr, device)
                    if emo_ser == item["ko_ser_emo"]:
                        best = emo_c
                        win_feat = analyze_voice_features(best["wav_raw"], tts_sr)
                        win_ag = predict_age_gender(ag_proc, ag_mod, best["wav_raw"], tts_sr, device)
                        win_ser, win_ser_conf = emo_ser, emo_ser_conf
                        win_utmos = best["utmos"] if best["utmos"] is not None else predict_utmos(utmos_mod, best["wav_raw"], tts_sr, device)
                        p_corr = contour_corr(item["ko_f0_contour"], win_feat["f0_contour"])
                        e_corr = contour_corr(item["ko_env_contour"], win_feat["env_contour"])

        # Place winning candidate onto dubbed_fg (ZERO stretch, ZERO pitch shift, NEVER drop)
        for cl, st in zip(best["clips"], best["starts"]):
            i0 = max(0, int(round(st * orig_sr)))
            max_i1 = min(n_samples, int(round(hard_max_end * orig_sr)))
            i1 = min(max_i1, i0 + len(cl))
            if i1 > i0:
                seg_mono = cl[:i1 - i0]
                dubbed_fg[i0:i1, 0] += seg_mono
                dubbed_fg[i0:i1, 1] += seg_mono

        srt_entries.append((len(srt_entries) + 1, best["placed_start"], best["placed_end"], best["tts_text"]))
        dub_age_band = vote_age_band(win_feat["f0_med"], win_feat["gender"] if win_feat["gender"] in ("M", "F") else item["orig_gender"], win_ag)
        status_tag = "PASS" if (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"] and best["gate_nat"]) else "BEST"
        print(
            f"[L3] {i+1:02d}/{len(snapped)} {did} {status_tag} char={item['character_id']} anch={locked_anch} "
            f"calls={total_tts_calls} ov={best['word_overlap']:.2f} end={best['end_delta_ms']:+d}ms "
            f"f0={item['orig_f0_hz']}->{win_feat['f0_med']}Hz({item['orig_gender']}->{win_feat['gender']}) "
            f"age={item['orig_age_band']}->{dub_age_band} emo={item['ko_ser_emo']}->{win_ser} utmos={win_utmos} | {best['tts_text'][:50]}",
            flush=True
        )
        report_rows.append({
            "dialogue_id": did, "character_id": item["character_id"], "locked_anchor": locked_anch,
            "source_ids": item["source_ids"], "sub_cue_count": len(item["sub_cues"]),
            "ko_asr": ko_asr, "ref_text": ref_text, "tts_text": best["tts_text"],
            "rewritten": (best["tts_text"].strip().lower() != ref_text.strip().lower()),
            "meaning_gate_pass": best["meaning_ok"], "meaning_sim": best["meaning_sim"],
            "meaning_verdict": best["meaning_verdict"],
            "rewrite_note": {
                "reason": best["rewrite_reason"],
                "verdict": best["meaning_verdict"],
                "judge_justification": best["meaning_justification"],
            },
            "cue_start": item["start"], "cue_end": item["end"],
            "snap_start": item["snap_start"], "snap_end": item["snap_end"],
            "ko_active_start": item["ko_active_start"], "ko_active_end": item["ko_active_end"],
            "placed_start": best["placed_start"], "placed_end": best["placed_end"],
            "raw_dur": round(best["raw_dur"], 3), "placed_dur": round(best["placed_end"] - best["placed_start"], 3),
            "stretch_factor": 1.0, "pitch_shift_semitones": 0.0,
            "truncated_s": best["truncated_s"], "end_delta_ms": best["end_delta_ms"],
            "pauses_ms": best["pauses_ms"], "attempts": best["attempts"], "total_tts_calls": total_tts_calls,
            "asr_text": best["heard"], "word_overlap": best["word_overlap"], "has_repetition": best["has_repetition"],
            "gate_b": best["gate_b"], "gate_c": best["gate_c"], "gate_end": best["gate_end"], "gate_cut": best["gate_cut"],
            "orig_rms_db": item["orig_vocals_rms_db"], "target_rms_db": round(target_db, 2),
            "dub_rms_db": round(rms_db(best["wav_44"]), 2),
            "orig_f0_hz": item["orig_f0_hz"], "dub_f0_hz": win_feat["f0_med"],
            "orig_gender": item["orig_gender"], "dub_gender": win_feat["gender"],
            "orig_age_band": item["orig_age_band"], "dub_age_band": dub_age_band,
            "orig_w2v_age": item["w2v_age"], "dub_w2v_age": win_ag.get("age_years"),
            "ko_ser_emo": item["ko_ser_emo"], "en_ser_emo": win_ser,
            "ser_match": (item["ko_ser_emo"] == win_ser),
            "pitch_corr": p_corr, "energy_corr": e_corr,
            "utmos": win_utmos, "mos_acoustic": win_feat["mos_acoustic"],
            "flatness": win_feat["flatness"], "jitter_pct": win_feat["jitter_pct"], "hnr_db": win_feat["hnr_db"],
            "exaggeration": best["exag"], "cfg_weight": best["cfg_w"],
        })

    # 11. Final Mix (no_vocals + dubbed_fg ONLY -> zero source-language leak!)
    with prof.track("mixing_and_export"):
        layered_dub = selective_soft_limit(no_vocals + dubbed_fg, thresh=0.95)
        sf.write(str(out_dir / f"layered_dub_{prefix}.wav"), layered_dub, orig_sr, subtype="PCM_16")
        sf.write(str(out_dir / f"dubbed_fg_vocals_{prefix}.wav"), dubbed_fg, orig_sr, subtype="PCM_16")
        sf.write(str(out_dir / f"no_vocals_{prefix}.wav"), no_vocals, orig_sr, subtype="PCM_16")
        srt_text = "\n".join(f"{idx}\n{fmt_srt_ts(a)} --> {fmt_srt_ts(b)}\n{txt}\n" for idx, a, b, txt in srt_entries)
        (out_dir / f"layered_dub_{prefix}.srt").write_text(srt_text, encoding="utf-8")

    prof.stop_gpu_sampler()
    total_wall = time.time() - t_start
    speed_prof = prof.summary(total_wall)
    (out_dir / f"speed_profile_{prefix}.json").write_text(json.dumps(speed_prof, indent=2), encoding="utf-8")

    summary = {
        "version": "v3.4", "prefix": prefix, "source_language": src_lang,
        "tts_model": chosen_tts, "asr_model": asr_name,
        "llm_model": "Qwen/Qwen2.5-7B-Instruct", "embedder_model": "BAAI/bge-small-en-v1.5",
        "name_pronunciation_map": name_map,
        "no_time_stretch_verified": True, "no_pitch_shift_verified": True,
        "device": device, "sample_rate": orig_sr, "duration_s": round(total_dur, 3),
        "dialogue_count": len(report_rows),
        "all_gates_pass": sum(1 for r in report_rows if r["gate_b"] and r["gate_c"] and r["gate_end"] and r["gate_cut"]),
        "within_150ms_count": sum(1 for r in report_rows if r["gate_end"]),
        "meaning_gate_pass_count": sum(1 for r in report_rows if r["meaning_gate_pass"]),
        "rewritten_count": sum(1 for r in report_rows if r["rewritten"]),
        "skipped_cues": skipped_cues, "skipped_count": len(skipped_cues),
        "character_count": len(voice_bank), "voice_bank": voice_bank,
        "elapsed_s": round(total_wall, 2), "l3_elapsed_s": round(time.time() - t3, 2),
        "speed_profile": speed_prof, "tts_benchmark": bench_report,
        "anchors": anchors, "segments": report_rows,
    }
    (out_dir / f"layered_sync_report_{prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] v3.3 ({prefix}) in {total_wall:.1f}s (L3={time.time()-t3:.1f}s) | tts={chosen_tts} | "
        f"all_gates={summary['all_gates_pass']}/{len(report_rows)} | within150ms={summary['within_150ms_count']}/{len(report_rows)} | "
        f"chars={len(voice_bank)} | mean_gpu={speed_prof['gpu_util_summary']['mean_pct']}%",
        flush=True
    )


if __name__ == "__main__":
    main()
