"""Shared DSP helpers for the layering pipeline (language-agnostic)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

F0_GENDER_SPLIT_HZ = 165.0


def rms_db(x: np.ndarray) -> float:
    if x is None or np.size(x) == 0:
        return -120.0
    mono = to_mono(x)
    r = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    return 20.0 * math.log10(r + 1e-12)


def to_mono(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return arr.mean(axis=1).astype(np.float32)


def slice_time(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    if i1 <= i0:
        return x[0:0]
    return x[i0:i1]


def trim_silence(
    x: np.ndarray,
    sr: int,
    thresh_db: float = -42.0,
    frame_s: float = 0.015,
    pad_s: float = 0.025,
) -> np.ndarray:
    mono = to_mono(x)
    if mono.size == 0:
        return mono
    frame = max(1, int(round(frame_s * sr)))
    n = len(mono) // frame
    if n == 0:
        return mono
    rms = np.sqrt(np.mean(mono[: n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(rms + 1e-12)
    idx = np.where(db > thresh_db)[0]
    if idx.size == 0:
        return mono
    pad = int(round(pad_s * sr))
    i0 = max(0, int(idx[0]) * frame - pad)
    i1 = min(len(mono), int(idx[-1] + 1) * frame + pad)
    return mono[i0:i1]


def fade_edges(x: np.ndarray, sr: int, fade_s: float = 0.010) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    fade = min(int(round(fade_s * sr)), max(1, len(out) // 4))
    if fade > 1 and len(out) > 2 * fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def selective_soft_limit(x: np.ndarray, thresh: float = 0.95) -> np.ndarray:
    mag = np.abs(x)
    over = mag > thresh
    if not np.any(over):
        return x
    out = np.array(x, copy=True)
    excess = (mag[over] - thresh) / (1.0 - thresh)
    limited = thresh + (1.0 - thresh) * np.tanh(excess)
    out[over] = np.sign(x[over]) * limited
    return np.clip(out, -0.999, 0.999)


def analyze_voice_features(
    x: np.ndarray,
    sr: int,
    fmin: float = 70.0,
    fmax: float = 350.0,
    energy_floor_db: float = -32.0,
) -> dict:
    empty = {
        "f0_p25": None,
        "f0_med": None,
        "f0_p75": None,
        "voiced_frac": 0.0,
        "centroid_hz": None,
        "low_mid_ratio_db": None,
        "ac_f0_med": None,
        "gender": "U",
    }
    y0 = to_mono(x)
    if y0.size < int(0.08 * sr):
        return empty
    step = max(1, int(round(sr / 16000)))
    y = y0[::step].astype(np.float64)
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
    clip_rms = float(np.sqrt(np.mean(y * y)))
    eff_floor = min(floor_lin, max(0.005, 0.25 * clip_rms))

    f0s: list[float] = []
    centroids: list[float] = []
    lm_ratios: list[float] = []
    total = 0
    for start in range(0, y.size - frame + 1, hop):
        fr = y[start : start + frame]
        fr = fr - fr.mean()
        total += 1
        fr_rms = math.sqrt(float(np.mean(fr * fr)))
        if fr_rms < eff_floor:
            continue
        spec = np.fft.rfft(fr * win, nfft)
        power = spec.real * spec.real + spec.imag * spec.imag
        ac = np.fft.irfft(power, nfft)[:frame]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min : lag_max + 1]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        peak = float(seg[k])
        if peak < 0.45:
            continue
        lag = lag_min + k
        half_lag = lag // 2
        if lag_min <= half_lag <= lag_max:
            lo = max(lag_min, half_lag - 2)
            hi = min(lag_max, half_lag + 2)
            sub_k = lo + int(np.argmax(ac[lo : hi + 1]))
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
        "ac_f0_med": round(float(med), 1),
        "gender": vote_gender_from_features(float(med), float(med), float(np.median(centroids)) if centroids else None, float(np.median(lm_ratios)) if lm_ratios else None),
    }


def vote_gender_from_features(
    f0_val: float | None,
    ac_med: float | None,
    cent_med: float | None,
    lm_db: float | None,
) -> str:
    """Multi-signal gender vote. The 160-185 Hz band never flips on F0 alone."""
    if f0_val is None:
        return "U"
    if f0_val >= 185.0:
        return "F"
    if f0_val < 160.0 and (ac_med is None or ac_med < 175.0):
        return "M"
    votes_f = 0
    if f0_val >= 172.0:
        votes_f += 1
    if ac_med is not None and ac_med >= 172.0:
        votes_f += 1
    if (cent_med or 0.0) >= 1750.0 and (lm_db if lm_db is not None else 99.0) < 17.5:
        votes_f += 1
    return "F" if votes_f >= 2 else "M"


def gender_from_f0(f0: float | None) -> str:
    if f0 is None:
        return "U"
    return "M" if float(f0) < F0_GENDER_SPLIT_HZ else "F"


def age_band_from_f0(f0: float | None, gender: str) -> str:
    if f0 is None:
        return "unknown"
    value = float(f0)
    g = (gender or "").upper()[:1]
    if g == "F":
        if value >= 225.0:
            return "young"
        if value >= 180.0:
            return "adult"
        return "older"
    if g == "M":
        if value >= 145.0:
            return "young"
        if value >= 115.0:
            return "adult"
        return "older"
    return "unknown"


def classify_voice_profile(feat: dict) -> tuple[str, str]:
    f0 = feat.get("f0_med")
    cent = feat.get("centroid_hz")
    lm = feat.get("low_mid_ratio_db")
    if f0 is None:
        return "male_adult_mid", "M"
    cent_val = cent if cent is not None else 1450.0
    lm_val = lm if lm is not None else 2.0
    if f0 >= 215.0 or (f0 >= 200.0 and cent_val >= 1900.0):
        return "female_young", "F"
    if f0 >= 178.0 or (165.0 <= f0 < 178.0 and cent_val >= 1700.0 and lm_val < 3.0):
        return "female_adult", "F"
    if f0 < 122.0 or (f0 < 135.0 and cent_val < 1250.0):
        return "male_older_deep", "M"
    if f0 < 152.0:
        return "male_adult_mid", "M"
    return "male_young", "M"


def speech_bounds(x: np.ndarray, sr: int, t0: float, thresh_db: float = -36.0) -> tuple[float, float]:
    mono = to_mono(x)
    hop = max(1, int(sr * 0.02))
    n = len(mono) // hop
    if n == 0:
        return t0, t0 + len(mono) / max(sr, 1)
    frames = mono[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    idx = np.where(db > thresh_db)[0]
    if len(idx) == 0:
        return t0, t0 + len(mono) / sr
    return round(t0 + int(idx[0]) * 0.02, 3), round(t0 + (int(idx[-1]) + 1) * 0.02, 3)


def internal_pauses(
    x: np.ndarray,
    sr: int,
    t0: float,
    thresh_db: float = -36.0,
    min_pause_ms: float = 180.0,
) -> list[float]:
    mono = to_mono(x)
    hop = max(1, int(sr * 0.02))
    n = len(mono) // hop
    if n == 0:
        return []
    frames = mono[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    mask = db > thresh_db
    if not np.any(mask):
        return []
    idx = np.where(mask)[0]
    s_idx, e_idx = int(idx[0]), int(idx[-1])
    min_frames = int(round(min_pause_ms / 20.0))
    pauses: list[float] = []
    run = 0
    run_start = 0
    for i in range(s_idx, e_idx + 1):
        if not mask[i]:
            if run == 0:
                run_start = i
            run += 1
        else:
            if run >= min_frames:
                pauses.append(round(t0 + (run_start + run / 2.0) * 0.02, 2))
            run = 0
    return pauses


def normalize_words(text: str) -> list[str]:
    import re

    t = (text or "").lower().replace("-", " ")
    t = re.sub(r"[^\w'\s]", " ", t, flags=re.UNICODE)
    words = []
    for w in t.split():
        w = w.strip("'")
        if w:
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


def word_overlap(ref_text: str, hyp_text: str) -> float:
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


def count_syllables(text: str) -> int:
    import re

    hangul = re.findall(r"[\uac00-\ud7a3]", text or "")
    if hangul:
        return len(hangul)
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    total = 0
    for w in words:
        groups = re.findall(r"[aeiouy]+", w)
        s = max(1, len(groups))
        if w.endswith("e") and s > 1:
            s -= 1
        total += s
    if total:
        return total
    return max(1, len((text or "").split())) if (text or "").strip() else 0


def emotion_from_features(act_db: float, f0_range: float) -> str:
    if act_db > -13.0 and f0_range > 80.0:
        return "excited"
    if f0_range > 75.0:
        return "expressive"
    if act_db < -24.0:
        return "soft"
    return "neutral"


def voiceprint(x: np.ndarray, sr: int) -> np.ndarray:
    """Compact speaker embedding used when ECAPA is unavailable."""
    feat = analyze_voice_features(x, sr)
    mono = to_mono(x)
    if mono.size == 0:
        return np.zeros(8, dtype=np.float32)
    # Coarse spectral bands as a cheap MFCC stand-in.
    nfft = 512
    hop = 160
    y = mono
    if sr != 16000 and mono.size:
        step = max(1, int(round(sr / 16000)))
        y = mono[::step]
    frames = []
    win = np.hanning(nfft)
    for start in range(0, max(1, len(y) - nfft), hop):
        spec = np.abs(np.fft.rfft(y[start : start + nfft] * win, nfft))
        frames.append(spec)
    if not frames:
        bands = np.zeros(6, dtype=np.float32)
    else:
        mean_spec = np.mean(np.stack(frames, axis=0), axis=0)
        edges = np.linspace(0, len(mean_spec), 7, dtype=int)
        bands = np.array(
            [float(np.mean(mean_spec[edges[i] : edges[i + 1]] + 1e-9)) for i in range(6)],
            dtype=np.float32,
        )
        bands = bands / (np.linalg.norm(bands) + 1e-9)
    vec = np.concatenate(
        [
            bands,
            np.array(
                [
                    float(feat.get("f0_med") or 0.0) / 400.0,
                    float(feat.get("centroid_hz") or 0.0) / 4000.0,
                ],
                dtype=np.float32,
            ),
        ]
    )
    return vec.astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
