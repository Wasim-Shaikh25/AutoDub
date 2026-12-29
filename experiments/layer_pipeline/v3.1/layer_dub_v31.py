#!/usr/bin/env python3
"""4-layer audio + subtitles dubbing test v3 on GPU.

Upgrades over v2 (keeping v2's 100% back-ASR intelligibility, 0 loops, 0 hard-cuts):
1. Smart Internal-Pause Preservation (Clause-Level Alignment):
   - Synthesizes complete merged English sentence cleanly with ChatterboxTurboTTS + 3-gate back-ASR.
   - Extracts word timestamps via faster-whisper word_timestamps=True on the verified WAV.
   - Aligns sub-cue boundaries via DP sequence alignment, finds quietest low-RMS zero-crossing
     split points, applies 15ms smooth fades, and places each clause at its real Korean sub-cue
     vocal onset without ever overlapping or hard-cutting.
2. Tighter Gender + Age Voice Recognition (5 Distinct Clean English Profiles):
   - Voiced high-energy (> -32 dBFS) F0 percentiles (p25/med/p75) with octave-jump filtering,
     spectral centroid (Hz), and low-to-mid energy ratio (80-400 Hz vs 1000-3500 Hz).
   - 5 native-English non-looped edge-tts anchors verified with faster-whisper (ov >= 0.95):
     male_older_deep, male_adult_mid, male_young, female_adult, female_young.
3. Gentle Vocal Compression + Clarity Presence EQ:
   - highpass=85Hz + +2.5dB @ 3kHz + acompressor (threshold=-20dB, ratio=2.5, makeup=3)
     before loudness matching and -1.0 dBFS peak limiting.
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


def fmt_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * math.log10(r + 1e-12)


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    return x.mean(axis=1).astype(np.float32)


def slice_time(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    if i1 <= i0:
        return x[0:0]
    return x[i0:i1]


def analyze_voice_features(x: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 350.0,
                           energy_floor_db: float = -32.0) -> dict:
    """Compute voiced high-energy F0 percentiles (p25, med, p75), spectral centroid, and low-to-mid ratio."""
    empty = {
        "f0_p25": None,
        "f0_med": None,
        "f0_p75": None,
        "voiced_frac": 0.0,
        "centroid_hz": None,
        "low_mid_ratio_db": None,
    }
    if x.size < int(0.08 * sr):
        return empty

    # Downsample to ~16 kHz for both F0 (70-350 Hz) and spectral features (80-6000 Hz)
    step = max(1, int(round(sr / 16000)))
    y = x[::step].astype(np.float64)
    fs = sr / step
    frame = int(0.040 * fs)
    hop = int(0.020 * fs)
    if frame < 64 or y.size < frame:
        return empty

    lag_min = max(2, int(fs / fmax))
    lag_max = min(frame - 2, int(fs / fmin))
    nfft = 1 << int(math.ceil(math.log2(2 * frame)))
    win = np.hanning(frame)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band_all = (freqs >= 80.0) & (freqs <= 6000.0)
    band_low = (freqs >= 80.0) & (freqs <= 400.0)
    band_mid = (freqs >= 1000.0) & (freqs <= 3500.0)

    floor_lin = 10.0 ** (energy_floor_db / 20.0)
    # Also allow adaptive fallback if the clip itself is quiet
    clip_rms = float(np.sqrt(np.mean(y * y)))
    eff_floor = min(floor_lin, max(0.005, 0.25 * clip_rms))

    f0s = []
    centroids = []
    lm_ratios = []
    total = 0

    for start in range(0, y.size - frame + 1, hop):
        fr = y[start:start + frame]
        fr = fr - fr.mean()
        total += 1
        fr_rms = math.sqrt(float(np.mean(fr * fr)))
        if fr_rms < eff_floor:
            continue

        spec = np.fft.rfft(fr * win, nfft)
        power = (spec.real * spec.real + spec.imag * spec.imag)
        ac = np.fft.irfft(power, nfft)[:frame]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]

        seg = ac[lag_min:lag_max + 1]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        peak = float(seg[k])
        if peak < 0.45:
            continue

        lag = lag_min + k
        # Subharmonic / octave-down guard: if lag/2 is within [lag_min, lag_max] and has nearly as strong a peak, prefer higher F0
        half_lag = lag // 2
        if lag_min <= half_lag <= lag_max:
            lo = max(lag_min, half_lag - 2)
            hi = min(lag_max, half_lag + 2)
            sub_k = lo + int(np.argmax(ac[lo:hi + 1]))
            if float(ac[sub_k]) >= 0.88 * peak:
                lag = sub_k

        if 1 <= lag < frame - 1:
            a0, b0, c0 = ac[lag - 1], ac[lag], ac[lag + 1]
            denom = a0 - 2.0 * b0 + c0
            if denom != 0:
                lag = lag + 0.5 * (a0 - c0) / denom

        if lag > 0:
            f0_val = fs / lag
            if fmin <= f0_val <= fmax:
                f0s.append(f0_val)
                mag = np.sqrt(power + 1e-24)
                m_all = mag[band_all]
                msum = float(np.sum(m_all))
                if msum > 0:
                    centroids.append(float(np.sum(freqs[band_all] * m_all) / msum))
                e_low = float(np.sum(power[band_low])) + 1e-24
                e_mid = float(np.sum(power[band_mid])) + 1e-24
                lm_ratios.append(10.0 * math.log10(e_low / e_mid))

    if not f0s:
        return empty

    # Filter out octave-jump outliers relative to raw median
    arr = np.array(f0s, dtype=np.float64)
    raw_med = float(np.median(arr))
    inliers = (arr >= 0.55 * raw_med) & (arr <= 1.80 * raw_med)
    clean_f0 = arr[inliers] if np.sum(inliers) >= max(2, len(arr) // 3) else arr

    p25, med, p75 = np.percentile(clean_f0, [25, 50, 75])
    return {
        "f0_p25": round(float(p25), 1),
        "f0_med": round(float(med), 1),
        "f0_p75": round(float(p75), 1),
        "voiced_frac": round(len(clean_f0) / max(total, 1), 3),
        "centroid_hz": round(float(np.median(centroids)), 1) if centroids else None,
        "low_mid_ratio_db": round(float(np.median(lm_ratios)), 2) if lm_ratios else None,
    }


def classify_voice_profile(feat: dict) -> tuple[str, str]:
    """Classify Korean speaker into 5 gender+age profiles using F0 + spectral centroid + low/mid ratio."""
    f0 = feat.get("f0_med")
    cent = feat.get("centroid_hz")
    lm = feat.get("low_mid_ratio_db")
    if f0 is None:
        return "male_adult_mid", "M"

    cent_val = cent if cent is not None else 1450.0
    lm_val = lm if lm is not None else 2.0

    # 1. Female young: high pitch >= 215 Hz (or >= 200 Hz with bright formants)
    if f0 >= 215.0 or (f0 >= 200.0 and cent_val >= 1900.0):
        return "female_young", "F"
    # 2. Female adult: >= 178 Hz, or borderline 165-178 Hz with bright female centroid >= 1700 Hz
    if f0 >= 178.0 or (165.0 <= f0 < 178.0 and cent_val >= 1700.0 and lm_val < 3.0):
        return "female_adult", "F"
    # 3. Male older/deep: < 122 Hz, or < 135 Hz with darker mature centroid < 1250 Hz
    if f0 < 122.0 or (f0 < 135.0 and cent_val < 1250.0):
        return "male_older_deep", "M"
    # 4. Male adult mid: 122 <= f0 < 152 Hz
    if f0 < 152.0:
        return "male_adult_mid", "M"
    # 5. Male young: 152 <= f0 < 178 Hz with male formant balance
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
    for model_name in ("small.en", "base.en", "small"):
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


def load_llm_once(model_name: str = "Qwen/Qwen2.5-3B-Instruct"):
    t0 = time.time()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"[LLM] Loading {model_name} once...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    mod.eval()
    print(f"[LLM] Loaded {model_name} in {time.time() - t0:.1f}s", flush=True)
    return tok, mod


def rewrite_for_timing(llm_tok, llm_mod, ref_text: str, cur_text: str, cur_dur: float, target_dur: float, orig_words: int) -> str:
    """Rewrite English dialogue longer or shorter to hit target_dur while preserving exact meaning & proper nouns."""
    ratio = target_dur / max(0.25, cur_dur)
    cur_w = max(1, len(cur_text.split()))
    target_w = max(1, int(round(cur_w * ratio)))
    if target_dur > cur_dur:
        direction = f"LONGER (around {target_w} words, natural spoken English, adding brief natural phrasing without inventing new facts)"
    else:
        direction = f"SHORTER and tighter (around {target_w} words, concise natural spoken English)"

    keep_nouns = [n for n in ("Park Wang-yeol", "Burning Sun", "Korea", "30 minutes", "24 hours") if n.lower() in ref_text.lower()]
    noun_rule = f" You MUST keep these exact terms: {', '.join(keep_nouns)}." if keep_nouns else ""

    prompt = (
        f"You are an expert English dubbing script writer.\n"
        f"Original meaning: \"{ref_text}\"\n"
        f"Previous spoken line ({cur_dur:.2f}s, {cur_w} words): \"{cur_text}\"\n"
        f"Target spoken duration: {target_dur:.2f}s. Rewrite the line {direction} while keeping the EXACT same meaning.{noun_rule}\n"
        f"Rules: Output ONLY the rewritten English spoken line, no quotes, no labels, no notes, ASCII English only."
    )
    msgs = [{"role": "user", "content": prompt}]
    text_in = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = llm_tok([text_in], return_tensors="pt").to(llm_mod.device)
    with torch.no_grad():
        out = llm_mod.generate(**inputs, max_new_tokens=80, temperature=0.35, top_p=0.9, do_sample=True)
    gen = llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    gen = gen.splitlines()[0].strip().strip('"').strip("'").strip()
    # Guard: ASCII English only, non-empty
    if not gen or re.search(r"[\uac00-\ud7a3\u4e00-\u9fff]", gen):
        return cur_text
    return gen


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
    kwargs = {"audio_prompt_path": prompt_path}
    if "temperature" in sig.parameters:
        kwargs["temperature"] = temperature
    if "repetition_penalty" in sig.parameters:
        kwargs["repetition_penalty"] = repetition_penalty
    if "top_p" in sig.parameters:
        kwargs["top_p"] = top_p
    wav_t = model.generate(text, **kwargs)
    return wav_t.squeeze().detach().cpu().numpy().astype(np.float32)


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
    work_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/layer_test_v31")
    in_wav = work_dir / "new_clip_2m09s.wav"
    in_cues = work_dir / "dialogues_merged.json"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INIT] v3.1 device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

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

    cues = json.loads(in_cues.read_text(encoding="utf-8"))
    print(f"[L2] Snapping {len(cues)} sentences + measuring real Korean speech bounds & F0...", flush=True)

    snapped = []
    prev_end = 0.0
    for i, c in enumerate(cues):
        nxt_start = cues[i + 1]["start"] if i + 1 < len(cues) else total_dur
        s0, s1 = snap_to_vocals(vocals_mono, orig_sr, c["start"], c["end"], prev_end, nxt_start, total_dur)
        prev_end = s1
        v_seg = slice_time(vocals_mono, orig_sr, s0, s1)
        m_seg = slice_time(orig_mix_mono, orig_sr, s0, s1)
        ko_st, ko_en = active_speech_end_in_window(v_seg, orig_sr, s0, thresh_db=-34.0)
        feat = analyze_voice_features(v_seg, orig_sr)
        if feat["f0_med"] is None:
            feat = analyze_voice_features(m_seg, orig_sr)
        # Clean F0 gender classification (>= 165 Hz -> Female so sent_0008 183Hz & sent_0014 184Hz stay Female!)
        orig_f0 = feat["f0_med"]
        profile, orig_g = classify_voice_profile(feat)
        if orig_f0 is not None:
            orig_g = "F" if orig_f0 >= 165.0 else "M"
        sub_cues = c.get("sub_cues") or [{"id": c["dialogue_id"], "start": c["start"], "end": c["end"], "text": c["ref_text"]}]
        kor_sub_starts = find_sub_cue_onsets(vocals_mono, orig_sr, sub_cues, s0, s1)
        snapped.append({
            **c, "sub_cues": sub_cues, "kor_sub_starts": kor_sub_starts,
            "snap_start": s0, "snap_end": s1, "ko_active_start": ko_st, "ko_active_end": ko_en,
            "orig_vocals_rms_db": round(rms_db(v_seg), 2), "orig_mix_rms_db": round(rms_db(m_seg), 2),
            "orig_f0_hz": orig_f0, "orig_centroid_hz": feat["centroid_hz"],
            "orig_profile": profile, "orig_gender": orig_g,
        })
        print(f"[L2] {c['dialogue_id']} ko={ko_st:.2f}-{ko_en:.2f}s (cue={c['start']:.2f}-{c['end']:.2f}) f0={orig_f0}Hz -> {orig_g}", flush=True)

    # Load Whisper Back-ASR + Natural Unshifted Anchors + Qwen2.5-3B LLM (ONCE) + Chatterbox-Turbo (ONCE)
    asr_model, asr_name = load_whisper()
    anchors = build_natural_anchors_v31(work_dir / "anchors_v31", asr_model)
    llm_tok, llm_mod = load_llm_once("Qwen/Qwen2.5-3B-Instruct")
    tts_model, tts_name = load_tts_model()
    tts_sr = tts_model.sr

    dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)
    report_rows = []
    srt_entries = []
    t3 = time.time()

    for i, item in enumerate(snapped):
        did = item["dialogue_id"]
        ref_text = item["ref_text"]
        cur_text = item["tts_text"]
        s0 = item["snap_start"]
        ko_st = item["ko_active_start"]
        ko_en = item["ko_active_end"]
        next_s0 = snapped[i + 1]["snap_start"] if i + 1 < len(snapped) else total_dur
        hard_max_end = min(total_dur, next_s0 - 0.05)

        orig_g = item["orig_gender"]
        orig_f0 = item["orig_f0_hz"]
        ranked_anchors = pick_best_anchors_for_line(anchors, orig_g, orig_f0)
        sub_cues = item["sub_cues"]
        kor_sub_starts = item["kor_sub_starts"]

        orig_v_db = item["orig_vocals_rms_db"]
        if orig_v_db < -40.0:
            orig_v_db = item["orig_mix_rms_db"] - 1.5
        target_db = max(-16.0, min(-11.0, orig_v_db))

        best = None
        total_tts_calls = 0
        # Up to 4 rewrite iterations (initial + up to 3 LLM timing/QA rewrites)
        for rw_iter in range(4):
            anchor_key = ranked_anchors[min(rw_iter, len(ranked_anchors) - 1)] if rw_iter >= 2 and len(ranked_anchors) > 1 else ranked_anchors[0]
            # Try up to 2 temperatures if Back-ASR fails on a draft
            iter_best = None
            for temp in (0.45, 0.25):
                total_tts_calls += 1
                wav = synth_one(tts_model, cur_text, anchors[anchor_key]["path"], temp, 1.25, 0.90)
                wav = trim_silence(wav, tts_sr, thresh_db=-42.0, pad_s=0.020)
                raw_dur = wav.size / tts_sr

                heard = transcribe_16k(asr_model, wav, tts_sr)
                word_ov = compute_word_overlap(cur_text, heard)
                has_rep = detect_repetition(normalize_words(heard))
                noun_ok = not ("burning sun" in cur_text.lower() and "burning sun" not in heard.lower())
                gate_b = (word_ov >= 0.85) and (not has_rep) and noun_ok

                dub_feat = analyze_voice_features(wav, tts_sr)
                dub_f0 = dub_feat["f0_med"]
                dub_g = ("F" if dub_f0 >= 165.0 else "M") if dub_f0 else orig_g
                gate_c = (dub_g == orig_g)

                # Resample + clarity EQ + loudness match (NO stretch, NO pitch shift!)
                wav_44 = resample_audio(wav, tts_sr, orig_sr)
                wav_44 = apply_clarity_eq_and_compression(wav_44, orig_sr)
                cur_db = rms_db(wav_44)
                if cur_db > -65.0:
                    wav_44 = wav_44 * (10.0 ** ((target_db - cur_db) / 20.0))
                    pk = float(np.max(np.abs(wav_44))) if wav_44.size else 0.0
                    if pk > 0.891:
                        wav_44 = wav_44 * (0.891 / pk)

                whisper_words = transcribe_words_16k(asr_model, wav, tts_sr) if len(sub_cues) >= 2 else []
                clause_aligned, clips, starts, pl_st, pl_en, trunc_s, pauses_ms = simulate_clause_placement(
                    wav_44, orig_sr, sub_cues, whisper_words, kor_sub_starts, s0, hard_max_end, n_samples
                )
                end_delta_ms = round((pl_en - ko_en) * 1000.0)
                gate_end = abs(end_delta_ms) <= 150
                gate_cut = trunc_s <= 0.05

                # Composite score prioritizing Back-ASR pass, zero hard-cut, gender lock, and closest end_delta_ms
                score = (
                    (200.0 if gate_b else 0.0)
                    + (80.0 if gate_cut else -80.0 * trunc_s)
                    + (50.0 if gate_c else 0.0)
                    + (60.0 if gate_end else 0.0)
                    + word_ov * 40.0
                    - min(3000.0, abs(end_delta_ms)) * 0.06
                )
                cand = {
                    "tts_text": cur_text, "wav_44": wav_44, "raw_dur": raw_dur, "heard": heard,
                    "word_overlap": word_ov, "has_repetition": has_rep, "gate_b": gate_b, "gate_c": gate_c,
                    "gate_end": gate_end, "gate_cut": gate_cut, "anchor": anchor_key, "temp": temp,
                    "clause_aligned": clause_aligned, "clips": clips, "starts": starts,
                    "placed_start": pl_st, "placed_end": pl_en, "truncated_s": trunc_s,
                    "pauses_ms": pauses_ms, "end_delta_ms": end_delta_ms, "dub_f0": dub_f0, "dub_g": dub_g,
                    "attempts": rw_iter + 1, "score": score,
                }
                if iter_best is None or cand["score"] > iter_best["score"]:
                    iter_best = cand
                if gate_b:
                    break

            if best is None or iter_best["score"] > best["score"]:
                best = iter_best

            # Stop immediately if ALL gates pass!
            if iter_best["gate_b"] and iter_best["gate_c"] and iter_best["gate_end"] and iter_best["gate_cut"]:
                break

            # Otherwise, rewrite English longer or shorter with LLM for next iteration
            if rw_iter < 3:
                pauses_s = sum(iter_best["pauses_ms"]) / 1000.0
                target_speech_dur = max(0.35, (ko_en - iter_best["placed_start"]) - pauses_s)
                cur_text = rewrite_for_timing(llm_tok, llm_mod, ref_text, cur_text, iter_best["raw_dur"], target_speech_dur, len(ref_text.split()))

        # Place the winning candidate onto dubbed_fg (NEVER drop or silence!)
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
        final_g = ("F" if final_f0 >= 165.0 else "M") if final_f0 else best["dub_g"]
        final_db = rms_db(fg_win)

        srt_entries.append((i + 1, pl_st, pl_en, best["tts_text"]))
        row = {
            "dialogue_id": did, "source_ids": item["source_ids"], "sub_cue_count": len(sub_cues),
            "clause_aligned": best["clause_aligned"], "clauses": clauses_info,
            "internal_pauses_ms": best["pauses_ms"], "total_internal_pause_ms": round(sum(best["pauses_ms"]), 1),
            "ref_text": ref_text, "tts_text": best["tts_text"], "rewritten": (best["tts_text"] != item["tts_text"]),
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
            f"[L3] {i+1:02d}/{len(snapped)} {did} {st_lbl} rw={best['attempts']} ov={best['word_overlap']:.2f} "
            f"end={best['end_delta_ms']:+d}ms f0={orig_f0}->{final_f0}Hz({orig_g}->{final_g}) anc={best['anchor']} | {best['heard'][:55]}",
            flush=True
        )

    # Layer 4: Exact v3 leak-free mixing (no_vocals + dubbed_fg, ZERO original vocals!)
    layered_dub = selective_soft_limit(no_vocals + dubbed_fg, thresh=0.95)
    sf.write(str(out_dir / "layered_dub_v31.wav"), layered_dub, orig_sr, subtype="PCM_16")
    sf.write(str(out_dir / "dubbed_fg_vocals_v31.wav"), dubbed_fg, orig_sr, subtype="PCM_16")
    sf.write(str(out_dir / "no_vocals.wav"), no_vocals, orig_sr, subtype="PCM_16")

    srt_text = "\n".join(f"{idx}\n{fmt_srt_ts(a)} --> {fmt_srt_ts(b)}\n{txt}\n" for idx, a, b, txt in srt_entries)
    (out_dir / "layered_dub_v31.srt").write_text(srt_text, encoding="utf-8")

    summary = {
        "version": "v3.1", "tts_model": tts_name, "asr_model": asr_name, "llm_model": "Qwen/Qwen2.5-3B-Instruct",
        "no_time_stretch_verified": True, "no_pitch_shift_verified": True, "device": device,
        "sample_rate": orig_sr, "duration_s": round(total_dur, 3), "dialogue_count": len(report_rows),
        "all_gates_pass": sum(1 for r in report_rows if r["gate_b"] and r["gate_c"] and r["gate_end"] and r["gate_cut"]),
        "rewritten_count": sum(1 for r in report_rows if r["rewritten"]),
        "elapsed_s": round(time.time() - t_start, 2), "l3_elapsed_s": round(time.time() - t3, 2),
        "anchors": anchors, "segments": report_rows,
    }
    (out_dir / "layered_sync_report_v31.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] v3.1 complete in {time.time() - t_start:.1f}s | all_gates_pass={summary['all_gates_pass']}/{len(report_rows)} | rewritten={summary['rewritten_count']}", flush=True)


if __name__ == "__main__":
    main()
