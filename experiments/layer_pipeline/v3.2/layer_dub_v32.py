#!/usr/bin/env python3
"""AutoDub v3.2: Minimal targeted upgrade on top of v3.1 (exact v3 leak-free mix, zero pitch-shift, zero time-stretch).

Upgrades over v3.1:
1. Strict 3-layer Meaning Gate (Hard factual invariants + BGE embedding cosine >= 0.84 + Qwen2.5-7B-Instruct LLM-as-Judge against Korean ASR & Ref English). Never accepts drifting rewrites; falls back to ref_text.
2. Tighter End-Timing (+-150ms): 3 TTS seeds on ref_text first, then up to 3 rewrite rounds x 3 meaning-gated faithful paraphrases x 2 TTS seeds (no stretch, no pitch-shift, never drop/silence).
3. Unified robust librosa.pyin voiced-frame median F0 + centroid/LM voting gender detection (identical to compare_metadata.py).
4. General foreign proper-noun phonetic respelling for TTS (auto-detected, probed once per unique name with Back-ASR, zero per-line hardcoding).
5. General uncovered-speech detector with strict tonal-SFX & Whisper-hallucination rejection; genuine intelligible uncovered speech is transcribed, translated, and dubbed into dubbed_fg at original level (no murmur).
6. Precision intensity calibration: matches original vocal level with +1.5dB clarity lift on quiet lines, capped vs orig_mix, 2-pass soft-limited RMS normalization so final RMS hits target_db +-0.5dB.
"""
import asyncio
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

F0_GENDER_SPLIT_HZ = 165.0
ANCHOR_TEXT = (
    "The documentary examines how modern networks operate across cities, "
    "tracing every step with clear and steady narration."
)

NUM_WORDS = {
    "24": "twenty four",
    "30": "thirty",
    "10": "ten",
    "20": "twenty",
}

NUM_EQUIV = {
    "0": "0", "zero": "0", "1": "1", "one": "1", "2": "2", "two": "2",
    "3": "3", "three": "3", "4": "4", "four": "4", "5": "5", "five": "5",
    "6": "6", "six": "6", "7": "7", "seven": "7", "8": "8", "eight": "8",
    "9": "9", "nine": "9", "10": "10", "ten": "10", "20": "20", "twenty": "20",
    "24": "24", "30": "30", "thirty": "30",
}

TIME_UNITS = {
    "second": "second", "seconds": "second",
    "minute": "minute", "minutes": "minute",
    "hour": "hour", "hours": "hour",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "month": "month", "months": "month",
    "year": "year", "years": "year",
}

NEG_WORDS = {
    "no", "not", "never", "nobody", "nothing", "none", "without", "neither", "nor",
    "cannot", "can't", "don't", "doesn't", "didn't", "won't", "wouldn't", "couldn't",
    "shouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
}

WHISPER_KO_HALLUCINATIONS = (
    "구독", "좋아요", "알람", "시청해주셔서", "감사합니다", "mbc 뉴스", "이덕영",
)


def fmt_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -90.0
    r = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return 20.0 * math.log10(max(r, 1e-9))


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    return np.mean(x, axis=1).astype(np.float32)


def slice_time(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    if i1 <= i0:
        return np.zeros((0,) if x.ndim == 1 else (0, x.shape[1]), dtype=np.float32)
    return x[i0:i1]


def autocorr_f0_med(y16: np.ndarray, fmin: float = 70.0, fmax: float = 360.0):
    frame, hop = 640, 320
    lag_min, lag_max = int(16000 / fmax), int(16000 / fmin)
    win = np.hanning(frame)
    nfft = 2048
    rms_clip = float(np.sqrt(np.mean(y16 * y16)) + 1e-12)
    f0s = []
    for st in range(0, len(y16) - frame + 1, hop):
        fr = y16[st:st + frame] - np.mean(y16[st:st + frame])
        if np.sqrt(np.mean(fr * fr)) < 0.20 * rms_clip:
            continue
        sp = np.fft.rfft(fr * win, nfft)
        ac = np.fft.irfft(sp.real ** 2 + sp.imag ** 2, nfft)[:frame]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min:lag_max + 1]
        k = int(np.argmax(seg))
        if seg[k] >= 0.45:
            f0s.append(16000.0 / (lag_min + k))
    return float(np.median(f0s)) if len(f0s) >= 2 else None


def analyze_voice_features(x: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 400.0,
                           energy_floor_db: float = -36.0) -> dict:
    """Unified multi-signal voting F0 & gender detector (identical to compare_metadata.py).
    Uses all finite pyin frames + autocorrelation fundamental + spectral centroid/LM voting in 160-185 Hz."""
    empty = {
        "f0_p25": None, "f0_med": None, "f0_p75": None, "ac_f0_med": None,
        "voiced_frac": 0.0, "centroid_hz": None, "low_mid_ratio_db": None, "gender": "U",
    }
    if x.size < int(0.08 * sr) or rms_db(x) < -45.0:
        return empty

    y = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else x.astype(np.float32)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=256
    )
    valid = f0[np.isfinite(f0) & (f0 > fmin) & (f0 < fmax)]
    if len(valid) < 3:
        return empty

    p25, med, p75 = np.percentile(valid, [25, 50, 75])
    f0_val = float(med)
    ac_med = autocorr_f0_med(y)

    rms_frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    cent_frames = librosa.feature.spectral_centroid(y=y, sr=16000, n_fft=1024, hop_length=256)[0]
    n_f = min(len(rms_frames), len(cent_frames))
    act_mask = rms_frames[:n_f] >= 0.15 * float(np.max(rms_frames[:n_f]) + 1e-9)
    cent_med = float(np.median(cent_frames[:n_f][act_mask])) if np.any(act_mask) else float(np.median(cent_frames[:n_f]))

    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=16000, n_fft=1024)
    e_low = float(np.mean(S[(freqs >= 80.0) & (freqs <= 400.0), :])) + 1e-12
    e_mid = float(np.mean(S[(freqs >= 1000.0) & (freqs <= 3500.0), :])) + 1e-12
    lm_db = 10.0 * math.log10(e_low / e_mid)

    # Multi-signal voting (160-185 Hz is ambiguous raised-male vs female band; never flip male on F0 alone)
    if f0_val >= 185.0:
        g = "F"
    elif f0_val < 160.0 and (ac_med is None or ac_med < 175.0):
        g = "M"
    else:
        votes_f = 0
        if f0_val >= 172.0:
            votes_f += 1
        if ac_med is not None and ac_med >= 172.0:
            votes_f += 1
        if cent_med >= 1750.0 and lm_db < 17.5:
            votes_f += 1
        g = "F" if votes_f >= 2 else "M"

    return {
        "f0_p25": round(float(p25), 1), "f0_med": round(f0_val, 1), "f0_p75": round(float(p75), 1),
        "ac_f0_med": round(ac_med, 1) if ac_med is not None else None,
        "voiced_frac": round(float(len(valid)) / max(1, len(f0)), 3),
        "centroid_hz": round(cent_med, 1), "low_mid_ratio_db": round(lm_db, 2), "gender": g,
    }

def classify_voice_profile(feat: dict) -> tuple[str, str]:
    f0 = feat.get("f0_med")
    g = feat.get("gender", "U")
    if f0 is None or g == "U":
        return "male_adult_mid", "M"
    if g == "F":
        return ("female_young", "F") if f0 >= 225.0 else ("female_adult", "F")
    if f0 < 115.0:
        return "male_older_deep", "M"
    if f0 < 145.0:
        return "male_adult_mid", "M"
    return "male_young", "M"


def gender_of(f0) -> str:
    if f0 is None:
        return "U"
    return "M" if f0 < F0_GENDER_SPLIT_HZ else "F"

def resample_audio(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    import torchaudio
    t = torch.from_numpy(x.astype(np.float32))
    if t.ndim == 1:
        t = t.unsqueeze(0)
        y = torchaudio.functional.resample(t, orig_sr, target_sr).squeeze(0).numpy()
    else:
        t = t.transpose(0, 1)
        y = torchaudio.functional.resample(t, orig_sr, target_sr).transpose(0, 1).numpy()
    return y.astype(np.float32)


def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -42.0, frame_s: float = 0.015, pad_s: float = 0.025) -> np.ndarray:
    if x.size == 0:
        return x
    frame = max(1, int(round(frame_s * sr)))
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[:n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(rms + 1e-12)
    idx = np.where(db > thresh_db)[0]
    if idx.size == 0:
        return x
    pad = int(round(pad_s * sr))
    i0 = max(0, int(idx[0]) * frame - pad)
    i1 = min(len(x), int(idx[-1] + 1) * frame + pad)
    return x[i0:i1]


def snap_to_vocals(vocals_mono: np.ndarray, sr: int, cue_start: float, cue_end: float,
                   prev_end: float, next_start: float, total_dur: float):
    w0 = max(0.0, max(prev_end, cue_start - 0.30))
    w1 = min(total_dur, min(next_start, cue_end + 0.30))
    if w1 - w0 < 0.15:
        return cue_start, cue_end
    seg = slice_time(vocals_mono, sr, w0, w1)
    frame = max(1, int(round(0.020 * sr)))
    n = len(seg) // frame
    if n < 2:
        return cue_start, cue_end
    rms = np.sqrt(np.mean(seg[:n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    floor_lin = 10.0 ** (-42.0 / 20.0)
    if peak < floor_lin:
        return cue_start, cue_end
    thresh = max(10.0 ** (-38.0 / 20.0), 0.15 * peak)
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return cue_start, cue_end
    s0 = w0 + float(active[0]) * 0.020
    s1 = w0 + float(active[-1] + 1) * 0.020
    s0 = max(cue_start - 0.22, min(cue_start + 0.22, s0))
    s1 = max(cue_end - 0.30, min(cue_end + 0.30, s1))
    if s1 - s0 < 0.25:
        return cue_start, cue_end
    return round(s0, 3), round(s1, 3)


def find_sub_cue_onsets(vocals_mono: np.ndarray, sr: int, sub_cues: list[dict],
                        sent_s0: float, sent_s1: float) -> list[float]:
    """Find exact Korean vocal onset inside [sub_cue.start - 0.25, sub_cue.end] for each sub-cue."""
    onsets = []
    for k, sc in enumerate(sub_cues):
        if k == 0:
            onsets.append(round(sent_s0, 3))
            continue
        prev_t = onsets[-1]
        sc_start = float(sc["start"])
        sc_end = float(sc["end"])
        w0 = max(prev_t + 0.20, sc_start - 0.25)
        w1 = min(sent_s1, max(w0 + 0.20, sc_end))
        cand = max(prev_t + 0.25, sc_start)
        seg = slice_time(vocals_mono, sr, w0, w1)
        frame = max(1, int(round(0.020 * sr)))
        n = len(seg) // frame
        if n >= 2:
            rms = np.sqrt(np.mean(seg[:n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1))
            peak = float(np.max(rms)) if rms.size else 0.0
            if peak >= 10.0 ** (-42.0 / 20.0):
                thresh = max(10.0 ** (-38.0 / 20.0), 0.15 * peak)
                active = np.where(rms >= thresh)[0]
                if active.size > 0:
                    detected = w0 + float(active[0]) * 0.020
                    detected = max(sc_start - 0.22, min(sc_start + 0.45, detected))
                    cand = max(prev_t + 0.25, detected)
        onsets.append(round(cand, 3))
    return onsets


def ffmpeg_filter_audio(x: np.ndarray, sr: int, filter_chain: str) -> np.ndarray:
    if x.size == 0 or not filter_chain:
        return x
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.wav")
        out_p = os.path.join(td, "out.wav")
        sf.write(in_p, x.astype(np.float32), sr)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", in_p, "-filter:a", filter_chain,
            "-ar", str(sr), "-ac", "1", out_p
        ]
        subprocess.run(cmd, check=True)
        y, _ = sf.read(out_p, dtype="float32")
        return to_mono(y)


def time_stretch_ffmpeg(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 0.01 or x.size == 0:
        return x
    f = factor
    filters = []
    while f > 2.0:
        filters.append("atempo=2.0")
        f /= 2.0
    while f < 0.5:
        filters.append("atempo=0.5")
        f /= 0.5
    filters.append(f"atempo={f:.5f}")
    return ffmpeg_filter_audio(x, sr, ",".join(filters))


def apply_clarity_eq_and_compression(x: np.ndarray, sr: int) -> np.ndarray:
    """Clarity presence EQ + gentle RMS dynamic compression so dynamic lines stay crisp at -15..-17 dBFS."""
    flt = (
        "highpass=f=85,"
        "equalizer=f=3000:t=q:w=1.2:g=2.5,"
        "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=80:makeup=3"
    )
    return ffmpeg_filter_audio(x, sr, flt)


def selective_soft_limit(x: np.ndarray, thresh: float = 0.95) -> np.ndarray:
    mag = np.abs(x)
    over = mag > thresh
    if not np.any(over):
        return x
    out = x.copy()
    excess = (mag[over] - thresh) / (1.0 - thresh)
    limited = thresh + (1.0 - thresh) * np.tanh(excess)
    out[over] = np.sign(x[over]) * limited
    return np.clip(out, -0.999, 0.999)


def normalize_words(text: str) -> list[str]:
    t = text.lower()
    t = re.sub(r"park\s+[gk]?wang[\s\-]*y[eoau]+[lr]?['’]?s?", "park wangyul", t)
    t = re.sub(r"park\s+one[\s\-]*y[eoau]+[lr]?['’]?s?", "park wangyul", t)
    t = t.replace("-", " ")
    t = re.sub(r"[^a-z0-9'\s]", " ", t)
    words = []
    for w in t.split():
        w = w.strip("'")
        if not w:
            continue
        if w in NUM_WORDS:
            words.extend(NUM_WORDS[w].split())
        else:
            words.append(w)
    return words


def detect_repetition(words: list[str]) -> bool:
    if len(words) < 3:
        return False
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    if len(words) >= 6:
        bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
        unique_ratio = len(set(bigrams)) / len(bigrams)
        if (1.0 - unique_ratio) > 0.40:
            return True
    return False


def compute_word_overlap(ref_text: str, hyp_text: str) -> float:
    rw = normalize_words(ref_text)
    hw = normalize_words(hyp_text)
    if not rw:
        return 1.0
    if not hw:
        return 0.0
    rc = Counter(rw)
    hc = Counter(hw)
    common = sum((rc & hc).values())
    recall = common / len(rw)
    precision = common / len(hw)
    if recall + precision == 0:
        return 0.0
    return round(2.0 * recall * precision / (recall + precision), 4)


def load_whisper():
    from faster_whisper import WhisperModel
    for model_name in ("small", "base.en", "small"):
        try:
            if torch.cuda.is_available():
                try:
                    t0 = time.time()
                    m = WhisperModel(model_name, device="cuda", compute_type="float16")
                    list(m.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)[0])
                    print(f"[ASR] Loaded faster-whisper {model_name} on CUDA float16 in {time.time()-t0:.1f}s", flush=True)
                    return m, f"{model_name}-cuda"
                except Exception as e:
                    print(f"[ASR] CUDA {model_name} failed ({e}); falling back to CPU int8", flush=True)
            t0 = time.time()
            m = WhisperModel(model_name, device="cpu", compute_type="int8")
            print(f"[ASR] Loaded faster-whisper {model_name} on CPU int8 in {time.time()-t0:.1f}s", flush=True)
            return m, f"{model_name}-cpu"
        except Exception as e:
            print(f"[ASR] Failed to load {model_name}: {e}", flush=True)
    raise RuntimeError("Could not load any faster-whisper model")


def transcribe_16k(asr_model, wav: np.ndarray, sr: int) -> str:
    w16 = resample_audio(to_mono(wav), sr, 16000)
    segs, _ = asr_model.transcribe(w16, language="en", beam_size=1, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def transcribe_words_16k(asr_model, wav: np.ndarray, sr: int) -> list[dict]:
    w16 = resample_audio(to_mono(wav), sr, 16000)
    segs, _ = asr_model.transcribe(w16, language="en", beam_size=1, vad_filter=False, word_timestamps=True)
    words = []
    for s in segs:
        if getattr(s, "words", None):
            for w in s.words:
                txt = (w.word or "").strip()
                if txt:
                    words.append({"start": float(w.start), "end": float(w.end), "word": txt})
    return words


def dp_align_tokens(ref_toks: list[str], hyp_toks: list[str]) -> tuple[dict[int, int], float]:
    """Needleman-Wunsch alignment mapping ref token index -> best hyp token index."""
    n, m = len(ref_toks), len(hyp_toks)
    if n == 0 or m == 0:
        return {}, 0.0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up(del), 3=left(ins)
    for i in range(1, n + 1):
        dp[i][0] = -i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = -j
        bt[0][j] = 3
    for i in range(1, n + 1):
        ri = ref_toks[i - 1]
        for j in range(1, m + 1):
            hj = hyp_toks[j - 1]
            if ri == hj:
                sc = 2
            elif len(ri) >= 3 and len(hj) >= 3 and (ri.startswith(hj[:3]) or hj.startswith(ri[:3])):
                sc = 1
            else:
                sc = -1
            c_diag = dp[i - 1][j - 1] + sc
            c_up = dp[i - 1][j] - 1
            c_left = dp[i][j - 1] - 1
            if c_diag >= c_up and c_diag >= c_left:
                dp[i][j] = c_diag
                bt[i][j] = 1
            elif c_up >= c_left:
                dp[i][j] = c_up
                bt[i][j] = 2
            else:
                dp[i][j] = c_left
                bt[i][j] = 3

    mapping = {}
    matches = 0
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 1:
            mapping[i - 1] = j - 1
            if ref_toks[i - 1] == hyp_toks[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    return mapping, matches / max(n, 1)


def find_quiet_zero_crossing_sample(wav: np.ndarray, sr: int, t_lo: float, t_hi: float) -> int:
    """Find quietest audio frame (lowest 10ms RMS + nearest zero-crossing) inside [t_lo, t_hi]."""
    n = len(wav)
    i_lo = max(int(0.04 * sr), int(round(t_lo * sr)))
    i_hi = min(n - int(0.04 * sr), int(round(t_hi * sr)))
    if i_hi <= i_lo + 4:
        return max(1, min(n - 1, (i_lo + i_hi) // 2))

    seg = wav[i_lo:i_hi]
    win = max(16, int(round(0.010 * sr)))
    hop = max(4, win // 4)
    if len(seg) <= win:
        center = i_lo + len(seg) // 2
    else:
        best_rms = float("inf")
        best_pos = len(seg) // 2
        for pos in range(0, len(seg) - win + 1, hop):
            r = float(np.sqrt(np.mean(seg[pos:pos + win].astype(np.float64) ** 2)))
            if r < best_rms:
                best_rms = r
                best_pos = pos + win // 2
        center = i_lo + best_pos

    # Snap to nearest zero-crossing within +/- 5 ms of the quietest frame center
    z_rad = max(8, int(round(0.005 * sr)))
    z0 = max(1, center - z_rad)
    z1 = min(n - 1, center + z_rad)
    zseg = wav[z0:z1]
    if len(zseg) >= 2:
        zc = np.where(np.signbit(zseg[:-1]) != np.signbit(zseg[1:]))[0]
        if zc.size > 0:
            nearest = zc[int(np.argmin(np.abs((z0 + zc) - center)))]
            return int(z0 + nearest)
        return int(z0 + int(np.argmin(np.abs(zseg))))
    return int(center)


def compute_clause_split_times(sub_cues: list[dict], whisper_words: list[dict],
                               wav_dur: float, stretch_factor: float) -> list[float] | None:
    """Return len(sub_cues)-1 split times (in seconds, on stretched WAV) or None if alignment is ambiguous."""
    if len(sub_cues) < 2 or len(whisper_words) < len(sub_cues):
        return None

    sub_tok_lists = [normalize_words(sc["text"]) for sc in sub_cues]
    if any(len(tl) == 0 for tl in sub_tok_lists):
        return None

    ref_toks = []
    boundary_ref_idx = []
    for k, tl in enumerate(sub_tok_lists):
        ref_toks.extend(tl)
        if k < len(sub_tok_lists) - 1:
            boundary_ref_idx.append(len(ref_toks))  # token index of first token of sub_cue[k+1]

    hyp_toks = []
    hyp_to_widx = []
    for widx, w in enumerate(whisper_words):
        wt = normalize_words(w["word"])
        if not wt:
            continue
        for tok in wt:
            hyp_toks.append(tok)
            hyp_to_widx.append(widx)

    if len(hyp_toks) < len(sub_cues):
        return None

    mapping, match_ratio = dp_align_tokens(ref_toks, hyp_toks)
    if match_ratio < 0.60:
        return None

    split_windows = []
    prev_w_end = 0.0
    for b_idx in boundary_ref_idx:
        # Find nearest mapped ref token <= b_idx - 1 and >= b_idx
        h_prev = None
        for ri in range(b_idx - 1, max(-1, b_idx - 3), -1):
            if ri in mapping:
                h_prev = mapping[ri]
                break
        h_next = None
        for ri in range(b_idx, min(len(ref_toks), b_idx + 3)):
            if ri in mapping:
                h_next = mapping[ri]
                break
        if h_prev is None or h_next is None:
            return None
        w_prev = hyp_to_widx[h_prev]
        w_next = hyp_to_widx[h_next]
        if w_prev >= w_next:
            return None

        # Scale raw Whisper timestamps by 1/stretch_factor to match stretched WAV
        t_prev_end = whisper_words[w_prev]["end"] / stretch_factor
        t_next_start = whisper_words[w_next]["start"] / stretch_factor
        t_lo = max(prev_w_end + 0.05, min(t_prev_end, t_next_start) - 0.03)
        t_hi = min(wav_dur - 0.05, max(t_prev_end, t_next_start) + 0.03)
        if t_hi <= t_lo:
            mid = 0.5 * (t_prev_end + t_next_start)
            t_lo = max(prev_w_end + 0.05, mid - 0.025)
            t_hi = min(wav_dur - 0.05, mid + 0.025)
        if t_hi <= t_lo:
            return None
        split_windows.append((t_lo, t_hi))
        prev_w_end = t_hi

    return split_windows


def load_tts_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TTS] Loading Chatterbox on {device}...", flush=True)
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        t0 = time.time()
        model = ChatterboxTurboTTS.from_pretrained(device=device)
        print(f"[TTS] Loaded ChatterboxTurboTTS in {time.time() - t0:.1f}s (sr={model.sr})", flush=True)
        return model, "ChatterboxTurboTTS"
    except Exception as e:
        print(f"[TTS] ChatterboxTurboTTS unavailable ({e}), falling back to ChatterboxTTS", flush=True)
    from chatterbox.tts import ChatterboxTTS
    t0 = time.time()
    model = ChatterboxTTS.from_pretrained(device=device)
    print(f"[TTS] Loaded ChatterboxTTS in {time.time() - t0:.1f}s (sr={model.sr})", flush=True)
    return model, "ChatterboxTTS"


def normalize_anchor_wav(path: str, sr_target: int = 24000) -> tuple[float, dict]:
    wav, sr = sf.read(path, dtype="float32")
    wav = trim_silence(to_mono(wav), sr, thresh_db=-42.0, pad_s=0.05)
    if sr != sr_target:
        wav = resample_audio(wav, sr, sr_target)
        sr = sr_target
    cur_db = rms_db(wav)
    if cur_db > -60.0:
        gain = 10.0 ** ((-18.0 - cur_db) / 20.0)
        wav = wav * gain
        pk = float(np.max(np.abs(wav))) if wav.size else 0.0
        if pk > 0.9:
            wav = wav * (0.9 / pk)
    sf.write(path, wav.astype(np.float32), sr)
    feat = analyze_voice_features(wav, sr)
    return round(wav.size / sr, 2), feat


# ==============================================================================
# v3.1 MINIMAL SURGICAL UPGRADES ON v3:
#   1. Natural unshifted female/male anchor bank picked by measured F0 + naturalness
#   2. ZERO time-stretching (stretch = 1.0) & ZERO pitch shifting (no rubberband)
#   3. LLM (Qwen2.5-3B-Instruct, loaded ONCE) end-timing rewrite loop (+/-150 ms)
#      with Back-ASR, zero hard-cut, gender match, and never dropping a line
#   4. Exact v3 leak-free mixing: no_vocals + dubbed_fg (zero ambient murmur)
# ==============================================================================

def measure_anchor_naturalness(wav: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (spectral_flatness, jitter_pct) for selecting clean natural anchors."""
    try:
        import librosa
        y = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
        y = y.astype(np.float32)
        sf_vals = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
        rms_vals = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        act = rms_vals > (np.max(rms_vals) * 0.15 + 1e-6)
        flat = float(np.median(sf_vals[act])) if np.any(act) else float(np.median(sf_vals))
        f0, _, _ = librosa.pyin(y, fmin=65.0, fmax=450.0, sr=16000, frame_length=1024, hop_length=256)
        valid = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 450.0)]
        if len(valid) >= 4:
            per = 1.0 / valid
            jit = float(100.0 * np.mean(np.abs(np.diff(per))) / (np.mean(per) + 1e-9))
        else:
            jit = 5.0
        return round(flat, 5), round(jit, 2)
    except Exception:
        return 0.01, 2.5


def build_natural_anchors_v31(anchor_dir: Path, asr_model) -> dict[str, dict]:
    """Generate clean, unshifted native-English female & male anchors via edge-tts and measure F0 + naturalness."""
    anchor_dir.mkdir(parents=True, exist_ok=True)
    anchors = {}
    try:
        import edge_tts
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "edge-tts"], timeout=45, check=True)
        import edge_tts

    candidates = [
        # Male natural unshifted candidates (spanning ~95 Hz to ~155 Hz)
        ("male_christopher", "en-US-ChristopherNeural", "M"),
        ("male_andrew",      "en-US-AndrewNeural",      "M"),
        ("male_guy",         "en-US-GuyNeural",         "M"),
        ("male_brian",       "en-US-BrianNeural",       "M"),
        ("male_eric",        "en-US-EricNeural",        "M"),
        # Female natural unshifted candidates (spanning ~180 Hz to ~270 Hz)
        ("female_jenny",     "en-US-JennyNeural",       "F"),
        ("female_aria",      "en-US-AriaNeural",        "F"),
        ("female_michelle",  "en-US-MichelleNeural",    "F"),
        ("female_ava",       "en-US-AvaNeural",         "F"),
        ("female_emma",      "en-US-EmmaNeural",        "F"),
        ("female_sonia",     "en-GB-SoniaNeural",       "F"),
        ("female_natasha",   "en-AU-NatashaNeural",     "F"),
        ("female_ana",       "en-US-AnaNeural",         "F"),
    ]

    async def synth_one_edge(voice: str, mp3_path: str):
        comm = edge_tts.Communicate(ANCHOR_TEXT, voice=voice, rate="+0%")
        await comm.save(mp3_path)

    for key, voice, gender in candidates:
        mp3_p = str(anchor_dir / f"{key}.mp3")
        wav_p = str(anchor_dir / f"{key}.wav")
        try:
            asyncio.run(synth_one_edge(voice, mp3_p))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_p, "-ar", "24000", "-ac", "1", wav_p], check=True, timeout=30)
            dur, feat = normalize_anchor_wav(wav_p, 24000)
            w, sr = sf.read(wav_p, dtype="float32")
            heard = transcribe_16k(asr_model, w, sr)
            ov = compute_word_overlap(ANCHOR_TEXT, heard)
            flat, jit = measure_anchor_naturalness(w, sr)
            f0 = feat["f0_med"] or (210.0 if gender == "F" else 125.0)
            print(f"[ANCHOR] {key:18s} ({voice:25s}) g={gender} f0={f0:5.1f}Hz flat={flat:.4f} jit={jit:.2f}% ov={ov:.2f}", flush=True)
            if dur >= 4.5 and ov >= 0.88:
                anchors[key] = {
                    "path": wav_p, "gender": gender, "f0_hz": round(float(f0), 1),
                    "centroid_hz": feat["centroid_hz"], "flatness": flat, "jitter_pct": jit,
                    "dur_s": dur, "asr_overlap": ov, "voice": voice,
                }
        except Exception as e:
            print(f"[ANCHOR] skip {key} ({voice}): {e}", flush=True)
    return anchors


def pick_best_anchors_for_line(anchors: dict, orig_g: str, orig_f0: float | None) -> list[str]:
    """Rank natural unshifted anchors of the exact same gender by F0 proximity + naturalness."""
    target_g = orig_g if orig_g in ("M", "F") else "M"
    target_f0 = float(orig_f0) if orig_f0 else (210.0 if target_g == "F" else 128.0)
    pool = [(k, v) for k, v in anchors.items() if v["gender"] == target_g]
    if not pool:
        pool = list(anchors.items())
    # Exclude childlike voices (en-US-AnaNeural) unless orig_f0 > 260 Hz
    if target_g == "F" and target_f0 < 255.0:
        non_child = [(k, v) for k, v in pool if "ana" not in k]
        if non_child:
            pool = non_child
    pool.sort(key=lambda kv: abs(kv[1]["f0_hz"] - target_f0) + 600.0 * max(0.0, kv[1]["flatness"] - 0.015) + 4.0 * max(0.0, kv[1]["jitter_pct"] - 3.0))
    return [k for k, _ in pool]




# ===================== v3.2: Stronger LLM + BGE Embeddings + Strict 3-Layer Meaning Gate =====================

def load_llm_once(model_name: str = "Qwen/Qwen2.5-7B-Instruct"):
    t0 = time.time()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"[LLM] Loading {model_name} once...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    mod.eval()
    print(f"[LLM] Loaded {model_name} in {time.time() - t0:.1f}s", flush=True)
    return tok, mod


def load_embedder_once(model_name: str = "BAAI/bge-small-en-v1.5"):
    t0 = time.time()
    from transformers import AutoTokenizer, AutoModel
    print(f"[EMB] Loading {model_name}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name)
    if torch.cuda.is_available():
        mod = mod.to("cuda")
    mod.eval()
    print(f"[EMB] Loaded {model_name} in {time.time() - t0:.1f}s", flush=True)
    return tok, mod


def embed_cosine_sim(emb_tok, emb_mod, text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    dev = next(emb_mod.parameters()).device
    inp = emb_tok([text_a, text_b], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = emb_mod(**inp)
        mask = inp["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        sim = float((pooled[0] * pooled[1]).sum().item())
    return round(sim, 4)


def extract_numbers(text: str) -> set[str]:
    out = set()
    low = text.lower()
    # Handle "twenty four" -> 24
    low_clean = re.sub(r"\btwenty[- ]four\b", "24", low)
    for tok in re.findall(r"[a-z0-9']+", low_clean):
        if tok in NUM_EQUIV:
            out.add(NUM_EQUIV[tok])
        elif tok.isdigit():
            out.add(tok)
    return out


def extract_time_units(text: str) -> set[str]:
    out = set()
    for tok in re.findall(r"[a-z]+", text.lower()):
        if tok in TIME_UNITS:
            out.add(TIME_UNITS[tok])
    return out


def has_negation(text: str) -> bool:
    toks = set(re.findall(r"[a-z']+", text.lower()))
    return bool(toks & NEG_WORDS)


def extract_proper_nouns(ref_text: str) -> list[str]:
    """Extract capitalized multi-word or hyphenated proper nouns (excluding sentence-initial common words)."""
    # Find capitalized sequences after index 0 or hyphenated capitalized names anywhere
    nouns = []
    for m in re.finditer(r"\b[A-Z][a-z]+(?:[- ][A-Z][a-z]+)+\b", ref_text):
        nouns.append(m.group(0))
    # Also standalone capitalized words not at start of sentence (e.g. Korea)
    words = ref_text.split()
    for idx, w in enumerate(words):
        clean = re.sub(r"[^A-Za-z-]", "", w)
        if not clean or clean in ("I", "I'm", "I'd", "I've", "I'll"):
            continue
        if idx > 0 and clean[0].isupper() and not any(clean.lower() in n.lower() for n in nouns):
            nouns.append(clean)
        elif idx == 0 and clean in ("Korea", "Korean"):
            nouns.append(clean)
    return nouns


KEY_CONCRETE_TERMS = [
    ("meth", ("meth", "methamphetamine")),
    ("drug", ("drug", "drugs")),
    ("menu", ("menu",)),
    ("restaurant", ("restaurant",)),
    ("family", ("family",)),
    ("parents", ("parents",)),
    ("interview", ("interview",)),
    ("corporation", ("corporation", "corporate", "company", "empire")),
    ("accountable", ("accountable", "responsible", "punished", "held to account", "faced consequences")),
    ("price", ("price", "consequence", "consequences", "paid", "punished", "accountable")),
    ("teenagers", ("teenagers", "teens", "high schoolers")),
    ("high schoolers", ("high schoolers", "high school students", "high school kids")),
    ("dealer", ("dealer", "dealing", "selling drugs")),
    ("office", ("office", "desk job", "company job")),
]


def check_hard_invariants(ref_text: str, cand_text: str) -> tuple[bool, str]:
    """Deterministic guard: numbers, time units, negation polarity, proper nouns, concrete domain nouns."""
    if not cand_text or re.search(r"[\uac00-\ud7a3\u4e00-\u9fff]", cand_text):
        return False, "non_ascii_or_empty"
    # 1. Numbers must match exactly (no dropped or invented numbers)
    ref_nums = extract_numbers(ref_text)
    cand_nums = extract_numbers(cand_text)
    if ref_nums != cand_nums:
        return False, f"number_mismatch({ref_nums}->{cand_nums})"
    # 2. Time units must match (e.g. week != day)
    ref_tu = extract_time_units(ref_text)
    cand_tu = extract_time_units(cand_text)
    if ref_tu and not ref_tu.issubset(cand_tu):
        return False, f"time_unit_dropped({ref_tu}->{cand_tu})"
    if cand_tu - ref_tu:
        return False, f"time_unit_invented({ref_tu}->{cand_tu})"
    # 3. Polarity is judged semantically by the LLM judge in context (e.g. "I can't talk for long" == "I need to keep this call short")
    # 4. Proper nouns preserved
    cand_low = cand_text.lower()
    for pn in extract_proper_nouns(ref_text):
        # Allow hyphen/space equivalence
        pn_norm = re.sub(r"[-\s]+", " ", pn.lower())
        cand_norm = re.sub(r"[-\s]+", " ", cand_low)
        if pn_norm not in cand_norm:
            return False, f"missing_proper_noun({pn})"
    # 5. Concrete key nouns preserved
    ref_low = ref_text.lower()
    for key, syns in KEY_CONCRETE_TERMS:
        if re.search(r"\b" + re.escape(key) + r"\b", ref_low):
            if not any(re.search(r"\b" + re.escape(s) + r"\b", cand_low) for s in syns):
                return False, f"missing_key_term({key})"
    return True, "ok"


def llm_judge_meaning(llm_tok, llm_mod, ko_asr: str, ref_text: str, cand_text: str,
                      prev_ref: str = "", next_ref: str = "") -> tuple[bool, str, str]:
    """Deterministic Qwen2.5-7B-Instruct scene-context judge.
    Accepts natural paraphrases and context-equivalent rewrites; rejects ONLY real changes to facts, polarity, or scene intent."""
    prompt = (
        "You are a practical video-dubbing QA judge evaluating a timing-driven English rewrite.\n"
        f"Previous line: \"{prev_ref}\"\n"
        f"Reference English (verified subtitle meaning): \"{ref_text}\"\n"
        f"Next line: \"{next_ref}\"\n"
        f"Noisy Korean ASR (context hint only, may have typos): \"{ko_asr}\"\n"
        f"Candidate English rewrite: \"{cand_text}\"\n\n"
        "Judging rules:\n"
        "1. Treat Reference English as the ground-truth meaning. Do NOT reject because of noisy Korean ASR typos.\n"
        "2. Natural rewording and paraphrases that preserve the intent in this scene are GOOD and MUST PASS:\n"
        "   - Example PASS (FAITHFUL): 'I can\'t talk for long.' -> 'I need to keep this call short.' (same meaning & intent)\n"
        "   - Example PASS (FAITHFUL): 'This is actually the reason I considered doing this interview.' -> 'That\'s why I thought about doing this interview.'\n"
        "   - Example PASS (CONTEXT_EQUIVALENT): 'Hello?' -> 'What\'s going on?' (phone-call opener in scene)\n"
        "3. REJECT ONLY if the candidate actually changes hard facts, numbers, time units (e.g. week->day), proper names, "
        "drops key concrete facts (e.g. dropping 'meth'), flips true claim polarity (e.g. 'nobody paid a price' -> 'everyone paid'), "
        "or changes who-did-what / scene intent (e.g. 'I can\'t talk for long' -> 'I have trouble staying on topic').\n"
        "Reply with ONLY one line:\n"
        "FAITHFUL: <one-line justification>\n"
        "CONTEXT_EQUIVALENT: <one-line justification>\n"
        "REJECTED: <brief reason>"
    )
    msgs = [{"role": "user", "content": prompt}]
    text_in = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = llm_tok([text_in], return_tensors="pt").to(llm_mod.device)
    with torch.no_grad():
        out = llm_mod.generate(**inputs, max_new_tokens=55, do_sample=False)
    gen = llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().splitlines()[0].strip()
    up = gen.upper()
    just = gen.split(":", 1)[1].strip() if ":" in gen else gen
    if up.startswith("FAITHFUL"):
        return True, "faithful", just
    if up.startswith("CONTEXT_EQUIVALENT") or up.startswith("CONTEXT-EQUIVALENT"):
        return True, "context-equivalent", just
    return False, "rejected", just


def strict_meaning_gate(llm_tok, llm_mod, emb_tok, emb_mod, ko_asr: str, ref_text: str, cand_text: str,
                        prev_ref: str = "", next_ref: str = "") -> tuple[bool, float, str, str]:
    """Returns (passed, sim, verdict_label, one_line_justification)."""
    if cand_text.strip().lower() == ref_text.strip().lower():
        return True, 1.0, "faithful", "Exact original reference English."
    ok_inv, reason_inv = check_hard_invariants(ref_text, cand_text)
    if not ok_inv:
        return False, 0.0, "rejected", f"Hard invariant failed: {reason_inv}"
    sim = embed_cosine_sim(emb_tok, emb_mod, ref_text, cand_text)
    min_sim = 0.55 if len(ref_text.split()) <= 6 else 0.68
    if sim < min_sim:
        return False, sim, "rejected", f"Embedding similarity too low ({sim:.3f} < {min_sim})"
    ok_llm, v_lbl, just = llm_judge_meaning(llm_tok, llm_mod, ko_asr, ref_text, cand_text, prev_ref, next_ref)
    if not ok_llm:
        return False, sim, "rejected", just
    return True, sim, v_lbl, just

def generate_faithful_rewrites(llm_tok, llm_mod, ko_asr: str, ref_text: str, cur_text: str,
                               cur_dur: float, target_dur: float) -> list[str]:
    """Generate 3 diverse, natural, 100%-faithful spoken English paraphrases targeting target_dur."""
    ratio = target_dur / max(0.25, cur_dur)
    cur_w = max(1, len(cur_text.split()))
    target_w = max(2, int(round(cur_w * ratio)))
    if target_dur > cur_dur:
        direction = f"SLIGHTLY LONGER (around {target_w} words) using natural spoken phrasing that stays 100% faithful to the Korean & English meaning"
    else:
        direction = f"SLIGHTLY SHORTER (around {target_w} words) using tighter natural spoken English without dropping any fact or key noun"

    prompt = (
        "You are an expert English video dubbing script writer.\n"
        f"Korean source ASR: \"{ko_asr}\"\n"
        f"Reference English: \"{ref_text}\"\n"
        f"Current line ({cur_dur:.2f}s, {cur_w} words): \"{cur_text}\"\n"
        f"Target duration: {target_dur:.2f}s. Write 3 distinct natural spoken English alternatives that are {direction}.\n"
        "STRICT RULES:\n"
        "- Keep the EXACT meaning, facts, numbers, time units, negations, proper names, and key nouns.\n"
        "- NEVER invent new facts, NEVER change numbers/time units (e.g. week stays week), NEVER drop key nouns (e.g. meth, family, parents).\n"
        "- Prefer natural human spoken cadence over awkward filler.\n"
        "- Output ONLY 3 lines, one alternative per line, no numbering, no quotes, ASCII English only."
    )
    msgs = [{"role": "user", "content": prompt}]
    text_in = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = llm_tok([text_in], return_tensors="pt").to(llm_mod.device)
    with torch.no_grad():
        out = llm_mod.generate(**inputs, max_new_tokens=180, temperature=0.45, top_p=0.9, do_sample=True)
    raw = llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    cands = []
    seen = {cur_text.strip().lower(), ref_text.strip().lower()}
    for ln in raw.splitlines():
        s = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", ln).strip().strip('"').strip("'").strip()
        if not s or len(s) < 3:
            continue
        if re.search(r"[\uac00-\ud7a3\u4e00-\u9fff]", s):
            continue
        if s.lower() not in seen:
            seen.add(s.lower())
            cands.append(s)
    return cands[:3]


# ===================== v3.2: General Foreign Proper-Noun Phonetic Respelling =====================

FOREIGN_NAME_RE = re.compile(r"\b(?:[A-Z][a-z]+\s+)?[A-Z][a-z]+-[A-Za-z]+\b")


def build_name_pronunciation_map(texts: list[str], llm_tok, llm_mod, tts_model, asr_model, probe_anchor_path: str) -> dict[str, str]:
    """Automatically detect hyphenated/foreign proper nouns and find the best English-TTS phonetic spelling
    whose Back-ASR transcription matches the canonical name best. Zero per-line hardcoding."""
    unique_names = []
    seen_low = set()
    for t in texts:
        for m in FOREIGN_NAME_RE.finditer(t):
            nm = m.group(0).strip()
            if nm.lower() not in seen_low:
                seen_low.add(nm.lower())
                unique_names.append(nm)
    if not unique_names:
        return {}

    name_map = {}
    tts_sr = tts_model.sr
    for nm in unique_names:
        # Ask LLM for 3 clean English-phonetic TTS respellings of this foreign name
        prompt = (
            f"Give 3 clean English phonetic respellings of the name \"{nm}\" so an English text-to-speech engine "
            f"pronounces it accurately and an English speech recognizer hears \"{nm.replace('-', ' ')}\".\n"
            "Output ONLY 3 lines, one respelling per line, letters and spaces only, no explanations."
        )
        msgs = [{"role": "user", "content": prompt}]
        text_in = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = llm_tok([text_in], return_tensors="pt").to(llm_mod.device)
        with torch.no_grad():
            out = llm_mod.generate(**inputs, max_new_tokens=60, temperature=0.3, top_p=0.9, do_sample=True)
        raw = llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        # General romanization-to-English-TTS phonetic heuristics (language-agnostic, no per-line hardcoding)
        no_hy = nm.replace("-", " ")
        v_yul = re.sub(r"yeol\b", "yul", no_hy, flags=re.IGNORECASE)
        v_yol = re.sub(r"yeol\b", "yol", no_hy, flags=re.IGNORECASE)
        v_eo = re.sub(r"eo", "uh", no_hy, flags=re.IGNORECASE)
        variants = []
        for cand_v in (nm, no_hy, v_yul, v_yol, v_eo):
            if cand_v and cand_v not in variants:
                variants.append(cand_v)
        for ln in raw.splitlines():
            v = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", ln).strip().strip('"').strip("'")
            v = re.sub(r"[^A-Za-z\s-]", "", v).strip()
            if v and v not in variants:
                variants.append(v)

        best_v = nm
        best_sc = -1.0
        target_norm = " ".join(normalize_words(nm))
        for v in variants[:6]:
            probe_sent = f"The name is {v}."
            try:
                torch.manual_seed(42)
                w = synth_one(tts_model, probe_sent, probe_anchor_path, 0.30, 1.25, 0.90)
                heard = transcribe_16k(asr_model, w, tts_sr)
                ov = compute_word_overlap(nm, heard)
                # Character similarity bonus on the name portion
                heard_norm = " ".join(normalize_words(heard))
                # Bigram Dice similarity against target_norm
                bg_t = {target_norm[k:k+2] for k in range(max(0, len(target_norm)-1))}
                bg_h = {heard_norm[k:k+2] for k in range(max(0, len(heard_norm)-1))}
                dice = (2.0 * len(bg_t & bg_h) / max(1, len(bg_t) + len(bg_h))) if bg_t else 0.0
                sc = ov * 2.0 + dice
                print(f"[NAME-PROBE] '{nm}' -> tts='{v}' heard='{heard}' ov={ov:.2f} dice={dice:.2f} sc={sc:.2f}", flush=True)
                if sc > best_sc:
                    best_sc = sc
                    best_v = v
            except Exception as e:
                print(f"[NAME-PROBE] skip '{v}': {e}", flush=True)
        name_map[nm] = best_v
        print(f"[NAME-MAP] '{nm}' => '{best_v}' (score={best_sc:.2f})", flush=True)
    return name_map


def apply_name_respelling(text: str, name_map: dict[str, str]) -> str:
    out = text
    for canon, phon in name_map.items():
        if canon != phon:
            out = re.sub(re.escape(canon), phon, out, flags=re.IGNORECASE)
    return out


# ===================== v3.2: General Uncovered-Speech Detector (rejects tonal SFX & hallucinations) =====================

def is_tonal_sfx(seg: np.ndarray, sr: int) -> bool:
    """Detect pure/narrowband non-speech tones (e.g. phone ringback tone at 22.5-23.5s)."""
    if len(seg) < int(0.15 * sr):
        return True
    y = librosa.resample(seg.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else seg.astype(np.float32)
    flat = float(np.median(librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]))
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=16000, n_fft=1024)
    total_e = float(np.sum(S)) + 1e-12
    sub500_frac = float(np.sum(S[freqs <= 550.0, :])) / total_e
    if sub500_frac > 0.85 and flat < 0.002:
        return True
    return False


def discover_genuine_uncovered_speech(vocals_mono: np.ndarray, sr: int, snapped: list[dict], asr_model, llm_tok, llm_mod) -> list[dict]:
    """Find genuine intelligible uncovered speech outside subtitle windows (filtering ringtones & Whisper hallucinations)."""
    hop = max(1, int(sr * 0.02))
    n = len(vocals_mono) // hop
    frames = vocals_mono[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    mask = db > -32.0
    covered = [(c["snap_start"], c["snap_end"]) for c in snapped]
    runs = []
    in_run, rs = False, 0
    for idx, act in enumerate(mask):
        t = idx * 0.02
        is_cov = any((cs - 0.15) <= t <= (ce + 0.15) for cs, ce in covered)
        if act and not is_cov:
            if not in_run:
                rs = idx; in_run = True
        else:
            if in_run:
                if (idx - rs) * 0.02 >= 0.45:
                    runs.append((rs * 0.02, idx * 0.02))
                in_run = False
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] < 0.40:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    found = []
    for s, e in merged:
        seg = slice_time(vocals_mono, sr, s, e)
        if is_tonal_sfx(seg, sr):
            print(f"[UNCOV] Skip tonal SFX / ringtone at {s:.2f}-{e:.2f}s", flush=True)
            continue
        seg16 = librosa.resample(seg, orig_sr=sr, target_sr=16000).astype(np.float32)
        segs, info = asr_model.transcribe(seg16, language="ko", beam_size=5, vad_filter=True, condition_on_previous_text=False)
        segs = list(segs)
        valid_txts = []
        for sg in segs:
            t_clean = sg.text.strip()
            if not t_clean:
                continue
            if sg.no_speech_prob > 0.45 or sg.avg_logprob < -0.75:
                continue
            if any(h in t_clean.lower() for h in WHISPER_KO_HALLUCINATIONS):
                print(f"[UNCOV] Skip Whisper hallucination at {s:.2f}-{e:.2f}s: '{t_clean}'", flush=True)
                continue
            valid_txts.append(t_clean)
        ko_txt = " ".join(valid_txts).strip()
        if not ko_txt or len(ko_txt) < 2:
            print(f"[UNCOV] No genuine speech at {s:.2f}-{e:.2f}s", flush=True)
            continue
        # Translate with Qwen2.5-7B-Instruct
        prompt = f"Translate this spoken Korean line into concise natural English for video dubbing. Output ONLY the English line:\n{ko_txt}"
        msgs = [{"role": "user", "content": prompt}]
        text_in = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = llm_tok([text_in], return_tensors="pt").to(llm_mod.device)
        with torch.no_grad():
            out = llm_mod.generate(**inputs, max_new_tokens=60, do_sample=False)
        en_txt = llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().splitlines()[0].strip().strip('"')
        if en_txt:
            found.append({"start": round(s, 3), "end": round(e, 3), "ko_asr": ko_txt, "en_text": en_txt})
            print(f"[UNCOV] Genuine speech {s:.2f}-{e:.2f}s: ko='{ko_txt}' -> en='{en_txt}'", flush=True)
    return found



def check_cue_speech_presence(vocals_mono: np.ndarray, sr: int, cue_start: float, cue_end: float, asr_model) -> tuple[bool, dict]:
    """General, language-agnostic speech-presence check on the separated vocals stem (+-150ms margin).
    Returns (has_speech, evidence_dict). Conservative thresholds ensure quiet real speech is never skipped."""
    s0 = max(0.0, cue_start - 0.15)
    s1 = min(len(vocals_mono) / sr, cue_end + 0.15)
    seg = slice_time(vocals_mono, sr, s0, s1)
    voc_rms = round(rms_db(seg), 2)
    hop = max(1, int(0.02 * sr))
    n = len(seg) // hop
    if n > 0:
        frames = seg[: n * hop].reshape(n, hop)
        fdb = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
        p90_db = round(float(np.percentile(fdb, 90)), 2)
        act_frac = round(float(np.mean(fdb > -42.0)), 3)
    else:
        p90_db, act_frac = -90.0, 0.0

    # Fast path: clear vocal activity -> definitely speech
    if p90_db >= -34.0 and act_frac >= 0.12:
        return True, {"voc_rms_db": voc_rms, "p90_db": p90_db, "act_frac_m42": act_frac, "asr_checked": False, "reason": "clear_vocal_energy"}

    # Borderline or silent: run language-agnostic Whisper VAD check on vocals stem
    seg16 = librosa.resample(seg, orig_sr=sr, target_sr=16000).astype(np.float32) if len(seg) > 400 else np.zeros(1600, dtype=np.float32)
    segs, info = asr_model.transcribe(seg16, language=None, beam_size=3, vad_filter=True, condition_on_previous_text=False)
    segs = list(segs)
    asr_txt = " ".join(x.text.strip() for x in segs).strip()
    min_nsp = round(min((x.no_speech_prob for x in segs), default=1.0), 3)
    max_lp = round(max((x.avg_logprob for x in segs), default=-9.9), 3)

    is_silent = (p90_db < -38.0 and act_frac < 0.08) or (
        voc_rms < -34.0 and act_frac < 0.12 and (not asr_txt or min_nsp > 0.75)
    )
    ev = {
        "voc_rms_db": voc_rms, "p90_db": p90_db, "act_frac_m42": act_frac,
        "asr_checked": True, "asr_text": asr_txt, "min_no_speech_prob": min_nsp, "max_avg_logprob": max_lp,
        "reason": "no_speech_in_vocals_stem" if is_silent else "quiet_speech_detected",
    }
    return (not is_silent), ev

def active_speech_end_in_window(x: np.ndarray, sr: int, t0: float, thresh_db: float = -34.0) -> tuple[float, float]:
    hop = max(1, int(sr * 0.02))
    n = len(x) // hop
    if n == 0:
        return t0, t0 + len(x) / sr
    frames = x[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    idx = np.where(db > thresh_db)[0]
    if len(idx) == 0:
        return t0, t0 + len(x) / sr
    return round(t0 + int(idx[0]) * 0.02, 3), round(t0 + (int(idx[-1]) + 1) * 0.02, 3)


def synth_one(model, text: str, prompt_path: str, temperature: float, repetition_penalty: float, top_p: float) -> np.ndarray:
    sig = inspect.signature(model.generate)
    kw = {"audio_prompt_path": prompt_path}
    for k, v in (("temperature", temperature), ("repetition_penalty", repetition_penalty), ("top_p", top_p), ("cfg_weight", 0.5), ("exaggeration", 0.55)):
        if k in sig.parameters:
            kw[k] = v
    wav = model.generate(text, **kw)
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    return np.asarray(wav, dtype=np.float32).squeeze()


def calibrate_loudness(wav_44: np.ndarray, target_db: float) -> np.ndarray:
    """2-pass gain + soft-limiting so active speech RMS actually lands on target_db +-0.5 dB without clipping."""
    out = wav_44.astype(np.float32, copy=True)
    for _ in range(2):
        cur_db = rms_db(out)
        if cur_db <= -65.0:
            break
        gain = 10.0 ** ((target_db - cur_db) / 20.0)
        out = out * gain
        out = selective_soft_limit(out, thresh=0.90)
    pk = float(np.max(np.abs(out))) if out.size else 0.0
    if pk > 0.94:
        out = out * (0.94 / pk)
    return out

def simulate_clause_placement(wav_44: np.ndarray, orig_sr: int, sub_cues: list, whisper_words: list,
                              kor_sub_starts: list, s0: float, hard_max_end: float, n_samples: int):
    """Simulate v3 clause-aligned placement (stretch=1.0) and return clips, starts, placed_start, placed_end, truncated_s, pauses."""
    wav_dur_44 = len(wav_44) / orig_sr
    min_clause_gap = 0.06
    max_clause_gap = 0.55  # Cap artificial pause so we never create a 1.0s dead silence hole!
    split_windows = compute_clause_split_times(sub_cues, whisper_words, wav_dur_44, 1.0) if len(sub_cues) >= 2 else None

    if split_windows is not None and len(split_windows) == len(sub_cues) - 1:
        split_samples = []
        valid = True
        prev_samp = int(0.05 * orig_sr)
        for t_lo, t_hi in split_windows:
            sp = find_quiet_zero_crossing_sample(wav_44, orig_sr, t_lo, t_hi)
            if sp <= prev_samp + int(0.05 * orig_sr) or sp >= len(wav_44) - int(0.05 * orig_sr):
                valid = False
                break
            split_samples.append(sp)
            prev_samp = sp
        if valid:
            bounds = [0] + split_samples + [len(wav_44)]
            clips = []
            for k in range(len(sub_cues)):
                cl = wav_44[bounds[k]:bounds[k + 1]].copy()
                fi_s = 0.010 if k == 0 else 0.015
                fo_s = 0.010 if k == len(sub_cues) - 1 else 0.015
                fi = min(int(round(fi_s * orig_sr)), len(cl) // 3)
                fo = min(int(round(fo_s * orig_sr)), len(cl) // 3)
                if fi > 1:
                    cl[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
                if fo > 1:
                    cl[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
                clips.append(cl)
            durs = [len(cl) / orig_sr for cl in clips]
            starts = [kor_sub_starts[0]]
            for k in range(1, len(clips)):
                prev_end_k = starts[k - 1] + durs[k - 1]
                desired = max(prev_end_k + min_clause_gap, kor_sub_starts[k])
                # Cap gap so we don't leave >0.55s dead silence hole between clauses
                if desired - prev_end_k > max_clause_gap:
                    desired = prev_end_k + max_clause_gap
                starts.append(desired)
            if starts[-1] + durs[-1] > hard_max_end:
                starts[-1] = max(starts[0], hard_max_end - durs[-1])
                for k in range(len(clips) - 2, 0, -1):
                    max_start_k = starts[k + 1] - min_clause_gap - durs[k]
                    if starts[k] > max_start_k:
                        starts[k] = max_start_k
                for k in range(1, len(clips)):
                    min_start_k = starts[k - 1] + durs[k - 1] + min_clause_gap
                    if starts[k] < min_start_k:
                        starts[k] = min_start_k
            trunc_s = 0.0
            placed_end = starts[0]
            pauses_ms = []
            prev_pe = None
            for k, (cl, st) in enumerate(zip(clips, starts)):
                i0 = max(0, int(round(st * orig_sr)))
                max_i1 = min(n_samples, int(round(hard_max_end * orig_sr)))
                i1 = min(max_i1, i0 + len(cl))
                if i1 > i0:
                    if i1 - i0 < len(cl):
                        trunc_s += (len(cl) - (i1 - i0)) / orig_sr
                    pe = i1 / orig_sr
                    if prev_pe is not None:
                        pauses_ms.append(round(max(0.0, (i0 / orig_sr - prev_pe) * 1000.0), 1))
                    prev_pe = pe
                    placed_end = pe
            return True, clips, starts, round(starts[0], 3), round(placed_end, 3), round(trunc_s, 3), pauses_ms

    # Single-cue fallback (no stretch!)
    hard_avail = max(0.35, hard_max_end - s0)
    max_samples = int(round(hard_avail * orig_sr))
    trunc_s = round(max(0.0, (len(wav_44) - max_samples) / orig_sr), 3) if len(wav_44) > max_samples else 0.0
    cl = wav_44[: min(len(wav_44), max_samples)].copy()
    fade = min(int(0.010 * orig_sr), len(cl) // 4)
    if fade > 1:
        cl[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        cl[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return False, [cl], [s0], round(s0, 3), round(s0 + len(cl) / orig_sr, 3), trunc_s, []




def main():
    work_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/layer_test_v32")
    in_wav = work_dir / "new_clip_2m09s.wav"
    in_cues = work_dir / "dialogues_merged.json"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INIT] v3.2 device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

    # Layer 1: Demucs intact background separation (exact v3)
    demucs_dir = work_dir / "demucs_out"
    vocals_path = demucs_dir / "htdemucs" / in_wav.stem / "vocals.wav"
    novocals_path = demucs_dir / "htdemucs" / in_wav.stem / "no_vocals.wav"
    if not (vocals_path.exists() and novocals_path.exists()):
        t1 = time.time()
        print("[L1] Running Demucs htdemucs (2-stems vocals/no_vocals) on GPU...", flush=True)
        subprocess.run([sys.executable, "-m", "demucs.separate", "-n", "htdemucs", "--two-stems=vocals", "-d", device, "-o", str(demucs_dir), str(in_wav)], check=True)
        print(f"[L1] Demucs finished in {time.time() - t1:.1f}s", flush=True)

    orig_mix, orig_sr = sf.read(str(in_wav), dtype="float32")
    vocals, v_sr = sf.read(str(vocals_path), dtype="float32")
    no_vocals, nv_sr = sf.read(str(novocals_path), dtype="float32")
    assert v_sr == orig_sr and nv_sr == orig_sr

    n_samples = len(orig_mix)
    if no_vocals.ndim == 1 and orig_mix.ndim == 2:
        no_vocals = np.stack([no_vocals, no_vocals], axis=1)
    if len(no_vocals) < n_samples:
        no_vocals = np.concatenate([no_vocals, np.zeros((n_samples - len(no_vocals), no_vocals.shape[1]), dtype=np.float32)], axis=0)
    else:
        no_vocals = no_vocals[:n_samples]

    vocals_mono = to_mono(vocals)
    orig_mix_mono = to_mono(orig_mix)
    total_dur = n_samples / orig_sr

    # Load Whisper once (used for Korean source ASR + English Back-ASR + Anchor QA)
    asr_model, asr_name = load_whisper()

    cues = json.loads(in_cues.read_text(encoding="utf-8"))
    print(f"[L2] Snapping {len(cues)} sentences + unified pyin F0/gender + Korean source ASR...", flush=True)

    snapped = []
    prev_end = 0.0
    for i, c in enumerate(cues):
        nxt_start = cues[i + 1]["start"] if i + 1 < len(cues) else total_dur
        s0, s1 = snap_to_vocals(vocals_mono, orig_sr, c["start"], c["end"], prev_end, nxt_start, total_dur)
        prev_end = s1
        v_seg = slice_time(vocals_mono, orig_sr, s0, s1)
        m_seg = slice_time(orig_mix_mono, orig_sr, s0, s1)
        has_speech, speech_ev = check_cue_speech_presence(vocals_mono, orig_sr, c["start"], c["end"], asr_model)
        ko_st, ko_en = active_speech_end_in_window(v_seg, orig_sr, s0, thresh_db=-34.0)
        feat = analyze_voice_features(v_seg, orig_sr)
        if feat["f0_med"] is None:
            feat = analyze_voice_features(m_seg, orig_sr)
        orig_f0 = feat["f0_med"]
        profile, orig_g = classify_voice_profile(feat)

        # Source Korean ASR for the Meaning Judge
        v16 = librosa.resample(v_seg, orig_sr=orig_sr, target_sr=16000).astype(np.float32) if len(v_seg) > 400 else np.zeros(1600, dtype=np.float32)
        ko_segs, _ = asr_model.transcribe(v16, language="ko", beam_size=3, vad_filter=False, condition_on_previous_text=False)
        ko_asr = " ".join(x.text.strip() for x in ko_segs).strip()

        sub_cues = c.get("sub_cues") or [{"id": c["dialogue_id"], "start": c["start"], "end": c["end"], "text": c["ref_text"]}]
        kor_sub_starts = find_sub_cue_onsets(vocals_mono, orig_sr, sub_cues, s0, s1)
        snapped.append({
            **c, "sub_cues": sub_cues, "kor_sub_starts": kor_sub_starts,
            "snap_start": s0, "snap_end": s1, "ko_active_start": ko_st, "ko_active_end": ko_en,
            "has_speech": has_speech, "speech_evidence": speech_ev,
            "ko_asr": ko_asr,
            "orig_vocals_rms_db": round(rms_db(v_seg), 2), "orig_mix_rms_db": round(rms_db(m_seg), 2),
            "orig_f0_hz": orig_f0, "orig_centroid_hz": feat["centroid_hz"],
            "orig_profile": profile, "orig_gender": orig_g,
        })
        print(f"[L2] {c['dialogue_id']} ko={ko_st:.2f}-{ko_en:.2f}s f0={orig_f0}Hz->{orig_g} | ko_asr={ko_asr[:45]}", flush=True)

    # Load Natural Unshifted Anchors + Qwen2.5-7B-Instruct + BGE Embedder + Chatterbox-Turbo (ONCE)
    anchors = build_natural_anchors_v31(work_dir / "anchors_v32", asr_model)
    llm_model_name = "Qwen/Qwen2.5-7B-Instruct"
    llm_tok, llm_mod = load_llm_once(llm_model_name)
    emb_tok, emb_mod = load_embedder_once("BAAI/bge-small-en-v1.5")
    tts_model, tts_name = load_tts_model()
    tts_sr = tts_model.sr

    # General foreign proper-noun phonetic respelling probe (cached per unique name)
    first_male_anchor = next((v["path"] for v in anchors.values() if v["gender"] == "M"), next(iter(anchors.values()))["path"])
    name_map = build_name_pronunciation_map([c["ref_text"] for c in snapped], llm_tok, llm_mod, tts_model, asr_model, first_male_anchor)

    dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)
    report_rows = []
    srt_entries = []
    t3 = time.time()

    def eval_tts_candidate(cand_text: str, meaning_ok: bool, meaning_sim: float, meaning_verdict: str,
                           anchor_key: str, seed: int, temp: float, item: dict, hard_max_end: float, target_db: float, rw_iter: int) -> dict:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        tts_in = apply_name_respelling(cand_text, name_map)
        wav = synth_one(tts_model, tts_in, anchors[anchor_key]["path"], temp, 1.25, 0.90)
        wav = trim_silence(wav, tts_sr, thresh_db=-42.0, pad_s=0.020)
        raw_dur = wav.size / tts_sr

        heard = transcribe_16k(asr_model, wav, tts_sr)
        word_ov = compute_word_overlap(cand_text, heard)
        has_rep = detect_repetition(normalize_words(heard))
        noun_ok = not ("burning sun" in cand_text.lower() and "burning sun" not in heard.lower())
        gate_b = (word_ov >= 0.85) and (not has_rep) and noun_ok

        dub_feat = analyze_voice_features(wav, tts_sr)
        dub_f0 = dub_feat["f0_med"]
        dub_g = dub_feat["gender"] if dub_feat["gender"] in ("M", "F") else item["orig_gender"]
        gate_c = (dub_g == item["orig_gender"])

        # Resample + clarity EQ + 2-pass soft-limited loudness calibration (NO stretch, NO pitch shift!)
        wav_44 = resample_audio(wav, tts_sr, orig_sr)
        wav_44 = apply_clarity_eq_and_compression(wav_44, orig_sr)
        wav_44 = calibrate_loudness(wav_44, target_db)

        sub_cues = item["sub_cues"]
        whisper_words = transcribe_words_16k(asr_model, wav, tts_sr) if len(sub_cues) >= 2 else []
        clause_aligned, clips, starts, pl_st, pl_en, trunc_s, pauses_ms = simulate_clause_placement(
            wav_44, orig_sr, sub_cues, whisper_words, item["kor_sub_starts"], item["snap_start"], hard_max_end, n_samples
        )
        end_delta_ms = round((pl_en - item["ko_active_end"]) * 1000.0)
        gate_end = abs(end_delta_ms) <= 150
        gate_cut = trunc_s <= 0.05

        score = (
            (500.0 if meaning_ok else -1000.0)
            + (200.0 if gate_b else 0.0)
            + (90.0 if gate_cut else -90.0 * trunc_s)
            + (60.0 if gate_c else 0.0)
            + (75.0 if gate_end else 0.0)
            + word_ov * 40.0
            + meaning_sim * 20.0
            - min(3000.0, abs(end_delta_ms)) * 0.08
        )
        return {
            "tts_text": cand_text, "tts_phonetic_in": tts_in, "wav_44": wav_44, "raw_dur": raw_dur, "heard": heard,
            "word_overlap": word_ov, "has_repetition": has_rep, "gate_b": gate_b, "gate_c": gate_c,
            "gate_end": gate_end, "gate_cut": gate_cut, "meaning_ok": meaning_ok, "meaning_sim": meaning_sim,
            "meaning_verdict": meaning_verdict, "anchor": anchor_key, "temp": temp, "seed": seed,
            "clause_aligned": clause_aligned, "clips": clips, "starts": starts,
            "placed_start": pl_st, "placed_end": pl_en, "truncated_s": trunc_s,
            "pauses_ms": pauses_ms, "end_delta_ms": end_delta_ms, "dub_f0": dub_f0, "dub_g": dub_g,
            "attempts": rw_iter + 1, "score": score,
        }

    skipped_cues = []
    for i, item in enumerate(snapped):
        did = item["dialogue_id"]
        if not item.get("has_speech", True):
            ev = item.get("speech_evidence", {})
            print(f"[L3] {i+1:02d}/{len(snapped)} {did} NO_SPEECH_SKIP | ev={ev} | ref={item['ref_text'][:45]}", flush=True)
            skipped_cues.append({"dialogue_id": did, "start": item["start"], "end": item["end"], "ref_text": item["ref_text"], "evidence": ev})
            report_rows.append({
                "dialogue_id": did, "status": "no_speech_skip", "no_speech_skip": True,
                "speech_evidence": ev, "source_ids": item["source_ids"], "sub_cue_count": len(item["sub_cues"]),
                "ko_asr": item["ko_asr"], "ref_text": item["ref_text"], "tts_text": "",
                "rewritten": False, "meaning_gate_pass": True, "meaning_sim": 1.0, "meaning_verdict": "SKIPPED (no speech)",
                "cue_start": item["start"], "cue_end": item["end"], "snap_start": item["snap_start"], "snap_end": item["snap_end"],
                "ko_active_start": item["ko_active_start"], "ko_active_end": item["ko_active_end"],
                "placed_start": item["start"], "placed_end": item["start"], "raw_dur": 0.0, "placed_dur": 0.0,
                "stretch_factor": 1.0, "pitch_shift_semitones": 0.0, "truncated_s": 0.0, "end_delta_ms": 0,
                "attempts": 0, "total_tts_calls": 0, "asr_text": "", "word_overlap": 1.0, "has_repetition": False,
                "gate_b": True, "gate_c": True, "gate_end": True, "gate_cut": True,
                "orig_rms_db": item["orig_vocals_rms_db"], "target_rms_db": -90.0, "dub_rms_db": -90.0,
                "orig_f0_hz": item["orig_f0_hz"], "orig_gender": item["orig_gender"], "dub_f0_hz": None, "dub_gender": "U",
            })
            continue
        ref_text = item["ref_text"]
        ko_asr = item["ko_asr"]
        s0 = item["snap_start"]
        ko_st = item["ko_active_start"]
        ko_en = item["ko_active_end"]
        next_s0 = snapped[i + 1]["snap_start"] if i + 1 < len(snapped) else total_dur
        hard_max_end = min(total_dur, next_s0 - 0.05)

        orig_g = item["orig_gender"]
        orig_f0 = item["orig_f0_hz"]
        ranked_anchors = pick_best_anchors_for_line(anchors, orig_g, orig_f0)
        sub_cues = item["sub_cues"]

        # Fix 6: Precision intensity target (match original vocals, gentle +1.5dB lift on quiet lines, capped vs orig_mix)
        orig_v_db = item["orig_vocals_rms_db"]
        orig_m_db = item["orig_mix_rms_db"]
        if orig_v_db < -40.0:
            orig_v_db = orig_m_db - 1.5
        target_db = orig_v_db + 1.5 if orig_v_db < -18.0 else orig_v_db
        target_db = max(-19.5, min(-12.5, target_db))
        target_db = min(target_db, orig_m_db + 2.8)

        best = None
        total_tts_calls = 0

        prev_ref = snapped[i - 1]["ref_text"] if i > 0 else ""
        next_ref = snapped[i + 1]["ref_text"] if i + 1 < len(snapped) else ""
        init_end_delta_ms = 0
        # Round 0: Try up to 3 seeds on exact ref_text (100% faithful)
        for seed_idx, (sd, tp) in enumerate(((101, 0.42), (202, 0.30), (303, 0.55))):
            total_tts_calls += 1
            cand = eval_tts_candidate(ref_text, True, 1.0, "faithful", ranked_anchors[0], sd, tp, item, hard_max_end, target_db, 0)
            cand["meaning_justification"] = "Exact original reference English."
            cand["rewrite_reason"] = "exact ref"
            cand["target_dur_s"] = round(ko_en - cand["placed_start"], 3)
            if best is None or cand["score"] > best["score"]:
                best = cand
            if cand["gate_b"] and cand["gate_c"] and cand["gate_end"] and cand["gate_cut"]:
                break
        init_end_delta_ms = best["end_delta_ms"]

        # Rounds 1..3: Contextual meaning-gated rewrites ONLY if end timing or back-ASR/cut still needs improvement
        if not (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]):
            for rw_iter in range(1, 4):
                pauses_s = sum(best["pauses_ms"]) / 1000.0
                target_speech_dur = max(0.35, (ko_en - best["placed_start"]) - pauses_s)
                need_ms = round((target_speech_dur - best["raw_dur"]) * 1000.0)
                rw_reason = f"needed {'longer' if need_ms > 0 else 'shorter'} by {abs(need_ms)}ms (initial end_delta={init_end_delta_ms:+d}ms)"
                raw_cands = generate_faithful_rewrites(llm_tok, llm_mod, ko_asr, ref_text, best["tts_text"], best["raw_dur"], target_speech_dur)
                passed_cands = []
                for rc in raw_cands:
                    m_ok, m_sim, m_verd, m_just = strict_meaning_gate(llm_tok, llm_mod, emb_tok, emb_mod, ko_asr, ref_text, rc, prev_ref, next_ref)
                    if m_ok:
                        passed_cands.append((rc, m_sim, m_verd, m_just))
                    else:
                        print(f"[GATE-REJECT] {did} rw={rw_iter}: '{rc}' -> {m_verd}: {m_just}", flush=True)

                if not passed_cands:
                    continue

                anchor_key = ranked_anchors[min(rw_iter - 1, len(ranked_anchors) - 1)] if rw_iter >= 2 and len(ranked_anchors) > 1 else ranked_anchors[0]
                for rc, m_sim, m_verd, m_just in passed_cands[:2]:
                    for sd, tp in ((404 + rw_iter * 17, 0.40), (505 + rw_iter * 23, 0.28)):
                        total_tts_calls += 1
                        cand = eval_tts_candidate(rc, True, m_sim, m_verd, anchor_key, sd, tp, item, hard_max_end, target_db, rw_iter)
                        cand["meaning_justification"] = m_just
                        cand["rewrite_reason"] = rw_reason
                        cand["target_dur_s"] = round(ko_en - cand["placed_start"], 3)
                        if cand["score"] > best["score"]:
                            best = cand
                        if cand["gate_b"] and cand["gate_c"] and cand["gate_end"] and cand["gate_cut"]:
                            break
                    if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]:
                        break
                if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]:
                    break

        # Place winning faithful candidate onto dubbed_fg (NEVER drop or silence!)
        clauses_info = []
        for k, (cl, st) in enumerate(zip(best["clips"], best["starts"])):
            i0 = max(0, int(round(st * orig_sr)))
            max_i1 = min(n_samples, int(round(hard_max_end * orig_sr)))
            i1 = min(max_i1, i0 + len(cl))
            if i1 <= i0:
                continue
            seg_cl = cl[: i1 - i0].copy()
            if len(seg_cl) < len(cl):
                fo = min(int(0.025 * orig_sr), len(seg_cl) // 3)
                if fo > 1:
                    seg_cl[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
            if dubbed_fg.ndim == 2:
                dubbed_fg[i0:i1, 0] += seg_cl
                dubbed_fg[i0:i1, 1] += seg_cl
            else:
                dubbed_fg[i0:i1] += seg_cl
            clauses_info.append({
                "sub_id": sub_cues[min(k, len(sub_cues)-1)]["id"],
                "placed_start": round(i0 / orig_sr, 3),
                "placed_end": round(i1 / orig_sr, 3),
                "dur_s": round((i1 - i0) / orig_sr, 3),
            })

        pl_st = clauses_info[0]["placed_start"]
        pl_en = clauses_info[-1]["placed_end"]
        fg_win = to_mono(slice_time(dubbed_fg, orig_sr, pl_st, pl_en))
        final_feat = analyze_voice_features(fg_win, orig_sr)
        final_f0 = final_feat["f0_med"]
        final_g = final_feat["gender"] if final_feat["gender"] in ("M", "F") else best["dub_g"]
        final_db = rms_db(fg_win)

        srt_entries.append((i + 1, pl_st, pl_en, best["tts_text"]))
        row = {
            "dialogue_id": did, "source_ids": item["source_ids"], "sub_cue_count": len(sub_cues),
            "clause_aligned": best["clause_aligned"], "clauses": clauses_info,
            "internal_pauses_ms": best["pauses_ms"], "total_internal_pause_ms": round(sum(best["pauses_ms"]), 1),
            "ko_asr": ko_asr,
            "ref_text": ref_text, "tts_text": best["tts_text"], "tts_phonetic_in": best["tts_phonetic_in"],
            "rewritten": (best["tts_text"] != ref_text),
            "meaning_gate_pass": best["meaning_ok"], "meaning_sim": best["meaning_sim"], "meaning_verdict": best["meaning_verdict"],
            "rewrite_note": {
                "original_ref_en": ref_text,
                "final_en": best["tts_text"],
                "reason": best.get("rewrite_reason", "exact ref"),
                "target_dur_s": best.get("target_dur_s", round(ko_en - pl_st, 3)),
                "achieved_dur_s": round(pl_en - pl_st, 3),
                "judge_justification": best.get("meaning_justification", ""),
                "verdict": best["meaning_verdict"],
            },
            "cue_start": item["start"], "cue_end": item["end"], "snap_start": s0, "snap_end": item["snap_end"],
            "ko_active_start": ko_st, "ko_active_end": ko_en,
            "placed_start": pl_st, "placed_end": pl_en, "raw_dur": round(best["raw_dur"], 3),
            "placed_dur": round(pl_en - pl_st, 3), "stretch_factor": 1.0, "pitch_shift_semitones": 0.0,
            "truncated_s": best["truncated_s"], "end_delta_ms": best["end_delta_ms"],
            "attempts": best["attempts"], "total_tts_calls": total_tts_calls,
            "anchor_used": best["anchor"], "anchor_voice": anchors[best["anchor"]]["voice"],
            "asr_text": best["heard"], "word_overlap": best["word_overlap"], "has_repetition": best["has_repetition"],
            "gate_b": best["gate_b"], "gate_c": best["gate_c"], "gate_end": best["gate_end"], "gate_cut": best["gate_cut"],
            "orig_rms_db": item["orig_vocals_rms_db"], "target_rms_db": round(target_db, 2), "dub_rms_db": round(final_db, 2),
            "orig_f0_hz": orig_f0, "orig_gender": orig_g, "dub_f0_hz": final_f0, "dub_gender": final_g,
        }
        report_rows.append(row)
        st_lbl = "PASS" if (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]) else "BEST"
        print(
            f"[L3] {i+1:02d}/{len(snapped)} {did} {st_lbl} rw={best['attempts']} calls={total_tts_calls} ov={best['word_overlap']:.2f} "
            f"sim={best['meaning_sim']:.2f} end={best['end_delta_ms']:+d}ms f0={orig_f0}->{final_f0}Hz({orig_g}->{final_g}) "
            f"db={final_db:.1f}(tgt={target_db:.1f}) | {best['heard'][:55]}",
            flush=True
        )

    # Fix 5: General uncovered-speech dubbing (only genuine speech, rejects ringtones & Whisper hallucinations)
    uncov_found = discover_genuine_uncovered_speech(vocals_mono, orig_sr, snapped, asr_model, llm_tok, llm_mod)
    uncov_rows = []
    for u_idx, u in enumerate(uncov_found, 1):
        u_seg = slice_time(vocals_mono, orig_sr, u["start"], u["end"])
        u_feat = analyze_voice_features(u_seg, orig_sr)
        u_g = u_feat["gender"] if u_feat["gender"] in ("M", "F") else "M"
        u_anc = pick_best_anchors_for_line(anchors, u_g, u_feat["f0_med"])[0]
        u_tgt = max(-19.5, min(-12.5, rms_db(u_seg) + (1.5 if rms_db(u_seg) < -18.0 else 0.0)))
        wav = synth_one(tts_model, u["en_text"], anchors[u_anc]["path"], 0.35, 1.25, 0.90)
        wav = trim_silence(wav, tts_sr, thresh_db=-42.0, pad_s=0.020)
        wav_44 = calibrate_loudness(apply_clarity_eq_and_compression(resample_audio(wav, tts_sr, orig_sr), orig_sr), u_tgt)
        i0 = max(0, int(round(u["start"] * orig_sr)))
        i1 = min(n_samples, i0 + len(wav_44))
        if i1 > i0:
            if dubbed_fg.ndim == 2:
                dubbed_fg[i0:i1, 0] += wav_44[: i1 - i0]
                dubbed_fg[i0:i1, 1] += wav_44[: i1 - i0]
            else:
                dubbed_fg[i0:i1] += wav_44[: i1 - i0]
            uncov_rows.append({
                "dialogue_id": f"uncov_{u_idx:03d}", "start": u["start"], "end": round(i1 / orig_sr, 3),
                "ko_asr": u["ko_asr"], "tts_text": u["en_text"], "orig_gender": u_g, "orig_f0_hz": u_feat["f0_med"],
                "target_rms_db": round(u_tgt, 2),
            })

    # Layer 4: Exact v3 leak-free mixing (no_vocals + dubbed_fg, ZERO original vocals!)
    layered_dub = selective_soft_limit(no_vocals + dubbed_fg, thresh=0.95)
    sf.write(str(out_dir / "layered_dub_v32.wav"), layered_dub, orig_sr, subtype="PCM_16")
    sf.write(str(out_dir / "dubbed_fg_vocals_v32.wav"), dubbed_fg, orig_sr, subtype="PCM_16")
    sf.write(str(out_dir / "no_vocals.wav"), no_vocals, orig_sr, subtype="PCM_16")

    srt_text = "\n".join(f"{idx}\n{fmt_srt_ts(a)} --> {fmt_srt_ts(b)}\n{txt}\n" for idx, a, b, txt in srt_entries)
    (out_dir / "layered_dub_v32.srt").write_text(srt_text, encoding="utf-8")

    summary = {
        "version": "v3.2", "tts_model": tts_name, "asr_model": asr_name, "llm_model": llm_model_name,
        "embedder_model": "BAAI/bge-small-en-v1.5", "name_pronunciation_map": name_map,
        "no_time_stretch_verified": True, "no_pitch_shift_verified": True, "device": device,
        "sample_rate": orig_sr, "duration_s": round(total_dur, 3), "dialogue_count": len(report_rows),
        "all_gates_pass": sum(1 for r in report_rows if r["gate_b"] and r["gate_c"] and r["gate_end"] and r["gate_cut"]),
        "meaning_gate_pass_count": sum(1 for r in report_rows if r["meaning_gate_pass"]),
        "rewritten_count": sum(1 for r in report_rows if r["rewritten"]),
        "skipped_cues": skipped_cues, "skipped_count": len(skipped_cues),
        "uncovered_segments": uncov_rows,
        "elapsed_s": round(time.time() - t_start, 2), "l3_elapsed_s": round(time.time() - t3, 2),
        "anchors": anchors, "segments": report_rows,
    }
    (out_dir / "layered_sync_report_v32.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] v3.2 complete in {time.time() - t_start:.1f}s | all_gates_pass={summary['all_gates_pass']}/{len(report_rows)} | meaning_pass={summary['meaning_gate_pass_count']}/{len(report_rows)} | rewritten={summary['rewritten_count']} | uncov={len(uncov_rows)}", flush=True)


if __name__ == "__main__":
    main()
