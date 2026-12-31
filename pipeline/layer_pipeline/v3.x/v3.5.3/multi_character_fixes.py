#!/usr/bin/env python3
"""AutoDub v3.5.3-dev offline fixes for the multi-character scenes (party / dash).

Root causes fixed (see out/debug_mc_v352/REPORT.md):
 1. Background discovery stacked duplicates / garbled lines on top of foreground lines.
 2. Loudness floor (-19.5 dB) made quiet scenes ~6 dB too loud.
 3. Gender / F0 / speaker identity measured on mixed overlap windows.
 4. Anchor chosen without pitch matching; adult female pool capped at ~230 Hz.
 5. SenseVoice never wired into fuse_emotion; dims polarity override flipped angry -> happy.
 6. No consistent name pronunciation; rewrites added facts.

Rules kept: no pitch shifting, no time stretching, child anchors never used.
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# This file has substantial internal differences between the M-line and D-line copies
# (level matching, fact gate, background filtering helpers per HANDOFF.md). The exact
# behavioural delta was not fully enumerated in this pass -- divergence reason not
# determined, flagging for human review. Not merged in this pass.
# --- end divergence note ---
from __future__ import annotations

import math
import os
import re
import threading
from pathlib import Path

import numpy as np

V353_VERSION = "v3.5.3-dev"


# ============================================================================
# small DSP helpers (self-contained so the module imports without GPU deps)
# ============================================================================
def rms_db(x: np.ndarray) -> float:
    if x is None or len(x) == 0:
        return -120.0
    return float(20.0 * math.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), 1e-9)))


def active_rms_db(x: np.ndarray, sr: int, frame_s: float = 0.025, rel_db: float = 30.0) -> float:
    """RMS over active frames only (frames within rel_db of the loudest frame), so leading/trailing
    silence inside a window does not bias the level."""
    if x is None or len(x) == 0:
        return -120.0
    hop = max(1, int(frame_s * sr))
    n = len(x) // hop
    if n < 2:
        return rms_db(x)
    fr = np.array([np.mean(np.square(x[i * hop:(i + 1) * hop], dtype=np.float64)) for i in range(n)])
    thr = fr.max() * (10 ** (-rel_db / 10.0))
    act = fr[fr >= thr]
    if act.size == 0:
        return rms_db(x)
    return float(10.0 * math.log10(max(float(act.mean()), 1e-18)))


_LUFS_METERS: dict[int, object] = {}
_LUFS_METERS_LOCK = threading.Lock()


def lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness (LUFS). Falls back to active RMS if pyloudnorm is unavailable or the
    clip is shorter than one 400 ms block."""
    try:
        import pyloudnorm as pyln
        if len(x) < int(0.45 * sr):
            return active_rms_db(x, sr)
        # Issue #57: guard the check-then-set on the module-global lazy-singleton cache with a lock
        # so concurrent threads (this codebase's documented multi-threaded N-instance design) can't
        # race to double-initialize a Meter for the same sample rate.
        with _LUFS_METERS_LOCK:
            m = _LUFS_METERS.get(sr)
            if m is None:
                m = pyln.Meter(sr)
                _LUFS_METERS[sr] = m
        v = float(m.integrated_loudness(np.asarray(x, dtype=np.float64)))
        if not math.isfinite(v):
            return active_rms_db(x, sr)
        return v
    except Exception:
        return active_rms_db(x, sr)


def slice_t(x: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    i0 = max(0, int(round(a * sr)))
    i1 = min(len(x), int(round(b * sr)))
    return x[i0:i1] if i1 > i0 else np.zeros(0, dtype=np.float32)


def median_f0(x: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 600.0):
    """Median pyin F0. fmax 600 so high female / shouted voices are not octave-limited."""
    try:
        import librosa
        if x is None or len(x) < int(0.08 * sr):
            return None
        y = x.astype(np.float32)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        f0, vf, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=160)
        v = f0[np.isfinite(f0)]
        if len(v) < 3:
            return None
        return float(np.median(v))
    except Exception:
        return None


def semitones(f_a, f_b) -> float | None:
    if not f_a or not f_b or f_a <= 0 or f_b <= 0:
        return None
    return float(12.0 * math.log2(float(f_a) / float(f_b)))


def cosine(a, b) -> float | None:
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        return None
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


# ============================================================================
# FIX 1: background speech discovery
# ============================================================================
BG_MIN_AVG_LOGPROB = -1.0      # drop low-confidence ASR
BG_MAX_NO_SPEECH = 0.50        # drop likely non-speech
BG_MIN_SRC_CHARS = 4           # very short Korean -> LLM guesses ("깨빡쳐" -> "Snap")
BG_DISTINCT_COS_MAX = 0.70     # wavlm-base-plus-sv cosine below this = distinct speaker
# Issue #58: this used to be duplicated as two constants with different values (BG_MIN_CLEAN_S=0.35
# here and MIN_CLEAN_ANALYSIS_S=0.30 near plan_clean_windows/separate_two_speakers below), even
# though both describe the same thing: the minimum non-overlapping audio needed for a reliable
# analysis (embedding-based speaker proof, or deciding whether separation is needed). Keep 0.35 as
# the single canonical value -- it's the one used for the higher-stakes decision (proving a
# distinct second speaker via embedding), and separate_two_speakers' own hard floor is 0.30s, so
# 0.35s stays safely above it with margin for embedding quality.
MIN_CLEAN_ANALYSIS_S = 0.35    # minimum non-overlapping audio for reliable clean-window analysis


def _hangul_count(s: str) -> int:
    return len(re.findall(r"[\uac00-\ud7a3]", s or ""))


def _is_garbled_src(txt: str) -> bool:
    t = (txt or "").strip()
    if "\ufffd" in t:
        return True
    # mixed scripts other than Korean/Latin (e.g. Vietnamese/Japanese glyphs inside Korean ASR)
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\u0100-\u024f\u1e00-\u1eff]", t):
        return True
    words = re.findall(r"[\w\uac00-\ud7a3]+", t)
    if len(words) >= 3 and len(set(w.lower() for w in words)) <= max(1, len(words) // 3):
        return True  # repeated-token hallucination
    return False


def _norm_words(s: str) -> set[str]:
    return set(w for w in re.findall(r"[a-z]+", (s or "").lower()) if len(w) > 2 and w not in
               {"the", "and", "for", "you", "that", "this", "with", "what", "are", "was"})


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def subtract_intervals(span, others):
    """Parts of span=(s,e) not covered by any interval in others."""
    s, e = span
    parts = [(s, e)]
    for o0, o1 in sorted(others):
        new = []
        for p0, p1 in parts:
            if o1 <= p0 or o0 >= p1:
                new.append((p0, p1))
                continue
            if o0 > p0:
                new.append((p0, o0))
            if o1 < p1:
                new.append((o1, p1))
        parts = new
    return [(a, b) for a, b in parts if b - a > 0.01]



def _to_16k_mono_f32(seg: np.ndarray, sr: int) -> np.ndarray:
    """Whisper wants 16 kHz mono float32. Feeding 44.1 kHz audio makes faster-whisper hear a slowed-down
    signal and return no segments (avg_logprob -9.00) or garbage like 'terterterterterteres'."""
    x = np.asarray(seg)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32, copy=False)
    if sr != 16000 and x.size:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(x, dtype=np.float32)


def retranscribe_bg_v353(asr_model, seg: np.ndarray, sr: int, lang: str = "ko", pad_s: float = 0.30) -> dict:
    """Robust re-transcription of one background candidate.
    - always 16 kHz mono float32
    - short clips (< 1 s) are zero-padded on both sides
    - pass 1: language forced, no VAD, thresholds disabled (a segment is never silently discarded)
    - pass 2 (only if pass 1 is empty): without timestamps
    Returns text, avg_logprob, no_speech_prob, compression_ratio, n_segments, pass used."""
    w = _to_16k_mono_f32(seg, sr)
    if w.size < int(1.0 * 16000):
        pad = np.zeros(int(pad_s * 16000) + max(0, int(0.5 * 16000) - w.size // 2), dtype=np.float32)
        w = np.concatenate([pad, w, pad])
    lang_arg = None if lang in (None, "auto") else lang
    attempts = [
        dict(language=lang_arg, beam_size=2, vad_filter=False, condition_on_previous_text=False,
             no_speech_threshold=None, log_prob_threshold=None, compression_ratio_threshold=None),
        dict(language=lang_arg, beam_size=2, vad_filter=False, condition_on_previous_text=False,
             no_speech_threshold=None, log_prob_threshold=None, compression_ratio_threshold=None,
             without_timestamps=True),
    ]
    out = {"text": "", "avg_logprob": None, "no_speech_prob": None, "compression_ratio": None,
           "n_segments": 0, "pass": None, "input_sr": int(sr), "samples_16k": int(w.size)}
    for k, kw in enumerate(attempts, 1):
        try:
            segs, _ = asr_model.transcribe(w, **kw)
            L = [s for s in segs]
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
            L = []
        txt = " ".join(s.text.strip() for s in L).strip()
        if L and txt:
            out.update({"text": txt, "avg_logprob": round(float(np.mean([s.avg_logprob for s in L])), 3),
                        "no_speech_prob": round(float(max(s.no_speech_prob for s in L)), 3),
                        "compression_ratio": round(float(max(s.compression_ratio for s in L)), 3),
                        "n_segments": len(L), "pass": k})
            return out
    return out


BG_LOWCONF_LOGPROB = -1.8      # below this the ASR text is not trusted at all



# ============================================================================
# v3.5.3: non-word vocalisations are preserved from the original audio, never dubbed
# ============================================================================
_NV_KO = re.compile(
    r"(?:"
    r"[아어으오우에애]{2,}[악억윽]?"                 # 아아, 으어, prolonged vowels
    r"|[아어으오우에애]?(?:아|어|으|오|우|에)+[아악억윽]*"
    r"|(?:꺄|캬|크|흐|하|허|으)+[아어으오우에]*(?:악|억|윽)?"
    r"|(?:하|허|히|호|헤|흐|크|흑|후){2,}"
    r"|[악억윽헉음흠흥]"
    r"|(?:흑|훌쩍|쿨럭|콜록)+[흑으]*"
    r"|[ㅋㅎㅠㅜ]+"
    r"|[아어으오우]"
    r")"
)
# Real Korean words whose spelling is made only of open vowels.
_NV_LEXICAL_EXCEPTIONS = {
    "아이", "우유", "오이", "이유", "이후", "이외", "우아", "유아", "여우", "예", "이", "야",
    "아이아", "오아", "우에", "아유", "의", "와", "이외의", "우와",
}
_NV_WEAK = {"아", "어", "으", "오", "우", "음", "흠", "악", "억", "윽", "헉", "흑", "하", "허", "흐", "후", "크",
            "ah", "oh", "uh", "um", "hm", "ugh", "ha", "ow", "eh", "huh", "oof"}
_NV_EN = re.compile(
    r"(?:a+h+|a{2,}|o+h{2,}|o{3,}|u+h{2,}|u+g+h{2,}|ugh|h+m{2,}|m{3,}|e{3,}|e+h{2,}|"
    r"(?:ha){2,}h?|(?:he){2,}|(?:hi){3,}|(?:ho){3,}|wa+h+|argh+|a+rgh+|ooh+|eek+|ew+)"
)
_NV_EVENTS = {"laughter", "cry", "sneeze", "breath", "cough", "scream", "gasp", "sigh", "sob", "laugh"}
_NV_FILLERS = {"어머", "아이고", "아이구", "후우", "어휴"}
_NV_LABEL = re.compile(
    r"^[\[\(（【]\s*(?:screams?|screaming|laughs?|laughter|laughing|gasps?|gasping|sighs?|sighing|"
    r"sobs?|sobbing|groans?|groaning|crying|coughs?|coughing|breathing|비명|비명소리|웃음|웃음소리|한숨|흐느낌|기침)"
    r"\s*[\]\)）】]$", re.I)


def _nv_token_kind(tok: str) -> str:
    t = tok.lower()
    if t in _NV_LEXICAL_EXCEPTIONS:
        return ""
    if t in _NV_WEAK:
        return "weak"
    if re.fullmatch(r"[가-힣ㅋㅎㅠㅜ]+", t) and _NV_KO.fullmatch(t):
        return "strong"
    # repeated identical vocal syllable, e.g. 음음음, 크크크
    if len(t) >= 3 and len(set(t)) == 1 and t[0] in "아어으오우에애하허히흐호헤크흑헉윽흠음악":
        return "strong"
    if re.fullmatch(r"[a-z]+", t) and _NV_EN.fullmatch(t):
        return "strong"
    return ""


def nonverbal_text_v353(text: str) -> dict:
    t = (text or "").strip()
    marker = bool(t and _NV_LABEL.fullmatch(t))
    words = re.findall(r"\w+", t, flags=re.UNICODE)
    kinds = [_nv_token_kind(w) for w in words]
    lexical = [w for w, k in zip(words, kinds) if not k]
    all_nv = bool(words) and not lexical
    # Issue #60: previously `len(words) >= 2` alone could mark ANY two *weak* tokens (e.g. a weak
    # "um" followed by a different weak "ha") as "strong", bypassing the detector-confirmation
    # safeguard with no real evidence they're even the same burst. Now a bare word-count no longer
    # qualifies by itself: either one token is independently classified as genuinely strong, or
    # the same weak interjection repeats 2+ times (e.g. "하 하 하") -- a real, recognizable burst
    # pattern, not just "any two weak words happened to appear".
    repeated_weak = all_nv and len(words) >= 2 and len({w.lower() for w in words}) == 1
    strong = marker or (all_nv and (any(k == "strong" for k in kinds) or repeated_weak))
    return {"words": len(words), "lexical_words": 0 if marker else len(lexical), "lexical": lexical,
            "strong": bool(strong), "weak": bool(all_nv and not strong), "marker": marker}


def classify_nonverbal_v353(src: str, *, subtitle: str = "", detector: bool | None = None, events=None) -> dict:
    """Combine source text, lexical word count and the nonverbal detector.
    Short real utterances (네, 아니, 사랑해, 'Stop!') remain dubbable speech."""
    info = nonverbal_text_v353(src)
    ev = [str(e).lower() for e in (events or [])]
    detected = bool(detector) or any(e in _NV_EVENTS for e in ev)
    wc = info["lexical_words"]
    out = {"nonverbal": False, "reason": "", "word_count": wc, "detector": detected, "events": ev}
    why = ""
    has_sub = bool((subtitle or "").strip())
    sub = nonverbal_text_v353(subtitle)
    sub_nv = sub["marker"] or sub["strong"] or sub["weak"]
    if info["strong"]:
        why = "scream_or_vocalisation_text"
    elif info["weak"] and detected:
        why = "nonverbal_detector_interjection"
    elif not (src or "").strip() and detected and (not has_sub or sub_nv):
        why = "nonverbal_detector_no_words"
    elif 0 < wc <= 2 and detected and all(w.lower() in _NV_FILLERS for w in info["lexical"]):
        why = "nonverbal_detector_low_word_count"
    # English translations can be hallucinated ("으아아아아아" -> "It's really crispy."), so an ordinary
    # subtitle never overrides source evidence. Only an explicit nonverbal subtitle is used as evidence.
    if not why and wc == 0 and (sub["marker"] or sub["strong"]):
        why = "nonverbal_subtitle"
    if why:
        out["nonverbal"] = True
        out["reason"] = (f"nonverbal_vocalisation({why}; words={wc}; detector={'yes' if detected else 'no'}): "
                         f"'{(src or subtitle or '').strip()}'")
    return out


def _to_mono_v353(x):
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim > 1 else x


def nonverbal_detector_v353(vocals, sr: int, start: float, end: float, source: str = "") -> bool:
    """Run the existing gap-based nonverbal detector on this line's own window.
    The legacy detector accepts bursts of 0.15-0.85 s with no words, so long sounds are probed in pieces.
    Its energy threshold was -34 dB; quiet background screams (about -33.5 dB or lower) are normalised
    only for the detection probe, never in the preserved audio."""
    if vocals is None or not sr:
        return False
    seg = _to_mono_v353(slice_t(vocals, sr, float(start), float(end)))
    if seg.size == 0:
        return False
    level = active_rms_db(seg, sr)
    if level < -45.0:
        return False
    from emotion_and_chunking import detect_nonverbal_bursts

    lexical = nonverbal_text_v353(source)["lexical"]
    def transcribe(_asr, _seg, _sr, **_kw):
        return (" ".join(lexical), [])

    probe = seg
    if level < -24.0:
        probe = probe * float(10 ** ((-24.0 - level) / 20.0))
    pieces = [probe]
    if len(probe) > int(0.80 * sr):
        n = int(0.60 * sr)
        pieces = [probe[i:i + n] for i in range(0, len(probe), n) if len(probe[i:i + n]) >= int(0.20 * sr)]
    pad = np.zeros(int(0.15 * sr), dtype=np.float32)
    hits = active = 0
    for p in pieces:
        if rms_db(p) < -40.0:
            continue
        active += 1
        w = np.concatenate([pad, np.asarray(p, dtype=np.float32), pad])
        if len(w) < sr:
            w = np.concatenate([w, np.zeros(sr - len(w), dtype=np.float32)])
        if detect_nonverbal_bursts(w, sr, [], None, rms_db, lambda *_: False, transcribe):
            hits += 1
    return hits > 0


def line_source_text_v353(d: dict) -> str:
    for k in ("src_asr", "ko_asr", "src_asr_init", "src_text", "source_text", "ko_text"):
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    v = d.get("text") or d.get("ref_text") or ""
    return v if isinstance(v, str) and re.search(r"[가-힣ㅋㅎㅠㅜ]", v) and not _NV_LABEL.fullmatch(v.strip()) else ""


def classify_line_nonverbal_v353(d: dict, vocals=None, sr: int | None = None) -> dict:
    src = line_source_text_v353(d)
    sub = d.get("text") or d.get("ref_text") or ""
    orig = d.get("src_asr_v352_report") or ""
    if orig and nonverbal_text_v353(orig)["strong"]:
        src = orig
    for alt in d.get("source_asr_alternatives", []) or []:
        if isinstance(alt, str) and nonverbal_text_v353(alt)["strong"]:
            src = alt
            break
    events = d.get("nonverbal_events") or []
    detected = d.get("nonverbal_detected")
    inf = nonverbal_text_v353(src)
    check_detector = inf["lexical_words"] == 0 or (
        inf["lexical_words"] <= 2 and all(w.lower() in _NV_FILLERS for w in inf["lexical"]))
    if vocals is not None and sr and check_detector:
        detected = nonverbal_detector_v353(vocals, sr, float(d["start"]), float(d["end"]), source=src) or bool(detected)
    return classify_nonverbal_v353(src, subtitle=sub, detector=detected, events=events)


def nonverbal_burst_record_v353(d: dict, decision: dict, vocals=None, sr: int | None = None) -> dict:
    st, en = float(d["start"]), float(d["end"])
    orig = d.get("src_asr_v352_report") or ""
    src = orig if orig and nonverbal_text_v353(orig)["strong"] else line_source_text_v353(d)
    rec = {"start": round(st, 3), "end": round(en, 3), "kind": "nonverbal",
           "dialogue_id": d.get("dialogue_id"), "src_asr": src,
           "reason": decision.get("reason", ""), "preserve_original": True}
    if vocals is not None and sr:
        rec["rms_db"] = round(rms_db(_to_mono_v353(slice_t(vocals, sr, st, en))), 1)
    return rec


def merge_nonverbal_bursts_v353(existing: list[dict], added: list[dict]) -> list[dict]:
    """Preserve every interval once, so overlapping detections do not double the original sound."""
    out = []
    for b in list(added) + list(existing):
        parts = subtract_intervals((float(b["start"]), float(b["end"])),
                                   [(float(a["start"]), float(a["end"])) for a in out])
        for st, en in parts:
            out.append({**b, "start": round(st, 3), "end": round(en, 3)})
    return sorted(out, key=lambda b: float(b["start"]))



# Voice-order (item 41) branches that mean "keep the original audio exactly, never synthesize"
# (HANDOFF.md standing rule 11): no fingerprint + no words, or an explicit nonverbal-gate decision.
KEEP_ORIGINAL_VOICE_BRANCHES = ("2_no_fingerprint_no_words_keep_original", "nonverbal_gate_keep_original")


def enforce_keep_original_decision_v353(it: dict, branch_result: dict, nonverbal_bursts: list[dict],
                                        vocals=None, sr: int | None = None) -> tuple[list[dict], bool]:
    """Make a voice-order "keep original" decision (branch_result from decide_line_voice /
    decide_voice_branch) actually happen, instead of only being logged.

    This is the same mechanism --preserve-nonverbals / detect_nonverbal_bursts already uses: add the
    line's interval to `nonverbal_bursts` (so GLOBAL PHASE 11 splices vocals[start:end] back into the
    dub), and flip `it["has_speech"]` to False (so process_section's existing has_speech-gated skip path
    never sends this line through TTS). Returns (possibly-updated nonverbal_bursts, whether enforcement
    applied). Mutates `it` in place when it applies; `nonverbal_bursts` is NOT mutated in place -- use the
    returned list.
    """
    if branch_result.get("branch") not in KEEP_ORIGINAL_VOICE_BRANCHES:
        return nonverbal_bursts, False
    it["has_speech"] = False
    rec = nonverbal_burst_record_v353(it, branch_result, vocals, sr)
    return merge_nonverbal_bursts_v353(nonverbal_bursts, [rec]), True


def filter_nonverbal_lines_v353(lines: list[dict], vocals=None, sr: int | None = None):
    """General intake: (dubbable lines, decision for every line, original nonverbal bursts)."""
    kept, decisions, bursts = [], [], []
    for d in lines:
        dec = classify_line_nonverbal_v353(d, vocals, sr)
        decisions.append({"dialogue_id": d.get("dialogue_id"), "start": float(d["start"]), "end": float(d["end"]),
                          "keep": not dec["nonverbal"], **dec})
        if dec["nonverbal"]:
            bursts.append(nonverbal_burst_record_v353(d, dec, vocals, sr))
        else:
            kept.append(d)
    return kept, decisions, bursts



def probe_nonverbal_subwindows_v353(c: dict, vocals, sr: int, asr_model, lang: str = "ko") -> dict:
    """Whisper can turn a scream or laugh into invented words on the whole window.
    For uncertain or short background candidates, check 2 s subwindows before translation."""
    a, b = float(c["start"]), float(c["end"])
    src = line_source_text_v353(c)
    lp = c.get("avg_logprob")
    words = len(re.findall(r"\w+", src))
    if asr_model is None or b - a < 2.0 or (words > 3 and lp is not None and -0.8 < float(lp)):
        return {"nonverbal": False, "checked": False}
    checks = []
    t = a
    while t < b - 0.30:
        e = min(b, t + 2.0)
        rt = retranscribe_bg_v353(asr_model, slice_t(vocals, sr, t, e), sr, lang)
        txt = rt.get("text") or ""
        nv = classify_line_nonverbal_v353({"start": t, "end": e, "src_asr": txt}, vocals, sr) if txt else {"nonverbal": False}
        checks.append({"start": round(t, 3), "end": round(e, 3), "text": txt[:120],
                       "nonverbal": bool(nv["nonverbal"])})
        t = e
    hits = [x for x in checks if x["nonverbal"]]
    nv_dur = sum(x["end"] - x["start"] for x in hits)
    lexical = []
    for x in checks:
        if not x["nonverbal"]:
            lexical.extend(nonverbal_text_v353(x["text"])["lexical"])
    # Drop when nonverbal windows cover at least half, or when nonverbal evidence exists and the
    # surrounding low-confidence ASR has no consistent lexical content.
    is_nv = bool(hits) and (nv_dur >= 0.5 * (b - a) or
                            (len(hits) >= 1 and words <= 2 and lp is not None and float(lp) < -0.8))
    out = {"nonverbal": is_nv, "checked": True, "windows": checks}
    if is_nv:
        evidence = " ".join(x["text"][:20] for x in hits)
        out.update({"reason": f"nonverbal_vocalisation(subwindow_probe; windows={len(hits)}/{len(checks)}; words={words}): '{evidence}'",
                    "word_count": words, "detector": True, "source_evidence": evidence})
    return out


def bg_text_quality_v353(src: str, avg_logprob, compression_ratio=None) -> tuple[bool, str]:
    """Is the re-transcribed source text real speech worth dubbing? Returns (ok, reason)."""
    t = (src or "").strip()
    if not t:
        return False, "no_asr_text"
    nv = classify_nonverbal_v353(t)
    if nv["nonverbal"]:
        return False, nv["reason"]
    if _is_garbled_src(t):
        return False, "garbled_source_asr"
    hang = _hangul_count(t)
    latin = len(re.findall(r"[A-Za-z]+", t))
    if hang < BG_MIN_SRC_CHARS and latin < 2:
        return False, f"source_too_short({hang} hangul chars: '{t}')"
    core = re.sub(r"[\s.,!?]", "", t)
    if len(core) >= 6:
        for n in (1, 2, 3):
            unit = core[:n]
            if core.count(unit) >= 3 and core.count(unit) * n >= 0.75 * len(core):
                return False, "repeated_syllable_loop"
    if compression_ratio is not None and float(compression_ratio) > 2.4:
        return False, f"repetitive_asr(compression_ratio={float(compression_ratio):.2f})"
    if avg_logprob is not None and float(avg_logprob) < BG_LOWCONF_LOGPROB:
        return False, f"low_asr_confidence(avg_logprob={float(avg_logprob):.2f})"
    return True, "ok"


def filter_bg_candidates(
    candidates: list[dict],
    foreground: list[dict],
    vocals: np.ndarray,
    sr: int,
    embed_fn=None,
    separate_fn=None,
    distinct_cos_max: float = BG_DISTINCT_COS_MAX,
    asr_model=None,
    lang: str = "ko",
) -> tuple[list[dict], list[dict]]:
    """Decide which discovered background candidates may be dubbed.

    candidates: dicts with start, end, src_asr, text (English), optional avg_logprob / no_speech_prob,
                optional is_bg_speech.
    foreground: subtitled / dash lines (start, end, dialogue_id, optional text/ref_text, character key).
    embed_fn(wav, sr) -> speaker embedding.
    Returns (kept, decisions). Every candidate gets a decision record with the reason.
    """
    kept, decisions = [], []
    fg = [d for d in foreground if not d.get("is_bg_speech")]
    fg_spans = [(float(d["start"]), float(d["end"])) for d in fg]
    for c in candidates:
        st, en = float(c["start"]), float(c["end"])
        src = c.get("src_asr") or ""
        en_txt = c.get("text") or c.get("ref_text") or ""
        dec = {"dialogue_id": c.get("dialogue_id"), "start": st, "end": en, "src_asr": src, "text": en_txt,
               "keep": False, "reason": ""}
        nv = classify_line_nonverbal_v353(c, vocals, sr)
        if not nv["nonverbal"] and asr_model is not None:
            probe = probe_nonverbal_subwindows_v353(c, vocals, sr, asr_model, lang)
            if probe["nonverbal"]:
                nv = probe
            elif probe.get("checked"):
                nv["subwindows"] = probe["windows"]
        dec["nonverbal_check"] = nv
        if nv["nonverbal"]:
            if nv.get("source_evidence"):
                dec["preserve_original"] = True
                dec["reason"] = nv["reason"]
                _c = {**c, "src_asr": nv["source_evidence"]}
                dec["nonverbal_burst"] = nonverbal_burst_record_v353(_c, nv, vocals, sr)
                decisions.append(dec)
                continue
            dec["reason"] = nv["reason"]
            dec["preserve_original"] = True
            dec["nonverbal_burst"] = nonverbal_burst_record_v353(c, nv, vocals, sr)
            decisions.append(dec)
            continue
        lp = c.get("avg_logprob")
        ns = c.get("no_speech_prob")
        overlaps_any = any(_overlap(st, en, float(d["start"]), float(d["end"])) > 0.10 for d in fg)
        # Issue #59: "no ASR segments at all" is now an explicit None/flag, not a magic
        # avg_logprob <= -8.9 float comparison that could also misfire on a genuinely very low
        # (but real) confidence score.
        if lp is None or c.get("no_asr_segments"):
            # unknown confidence (no segments produced), not "low confidence"
            if src.strip() and bg_text_quality_v353(src, None)[0]:
                dec["reason"] = ""
                dec["note"] = "retranscription_empty; discovery text used"
            else:
                dec["reason"] = "retranscription_empty(no_asr_segments)"
        elif ns is not None and float(ns) > BG_MAX_NO_SPEECH:
            dec["reason"] = f"low_asr_confidence(no_speech_prob={float(ns):.2f})"
        else:
            ok_t, why_t = bg_text_quality_v353(src, lp, c.get("compression_ratio"))
            if not ok_t:
                dec["reason"] = why_t
            elif lp is not None and float(lp) < BG_MIN_AVG_LOGPROB and overlaps_any:
                # moderate confidence is acceptable for non-overlapping chatter, not for a line that
                # would be stacked on top of a foreground line
                dec["reason"] = f"moderate_asr_confidence_on_overlapping_candidate(avg_logprob={float(lp):.2f})"
        if not dec["reason"] and len(re.findall(r"[A-Za-z']+", en_txt)) <= 1 and (en - st) < 1.2:
            dec["reason"] = "translation_single_word_from_short_audio"
        if dec["reason"]:
            decisions.append(dec)
            continue

        overlaps = [d for d in fg if _overlap(st, en, float(d["start"]), float(d["end"])) > 0.10]
        if not overlaps:
            # text-duplicate guard against nearby foreground lines (same English content)
            near = [d for d in fg if _overlap(st - 1.0, en + 1.0, float(d["start"]), float(d["end"])) > 0]
            dup = None
            for d in near:
                a, b = _norm_words(en_txt), _norm_words(d.get("text") or d.get("ref_text") or "")
                if a and b and len(a & b) / max(1, min(len(a), len(b))) >= 0.6:
                    dup = d
                    break
            if dup is not None:
                dec["reason"] = f"text_duplicate_of_foreground({dup.get('dialogue_id')})"
            else:
                dec["keep"], dec["reason"] = True, "non_overlapping_background"
                kept.append(c)
            decisions.append(dec)
            continue

        # Overlaps a subtitled / dash line: keep ONLY if a distinct second speaker is proven on a
        # non-overlapping portion of the candidate.
        ref = max(overlaps, key=lambda d: _overlap(st, en, float(d["start"]), float(d["end"])))
        a_w, b_w = _norm_words(en_txt), _norm_words(ref.get("text") or ref.get("ref_text") or "")
        if a_w and b_w and len(a_w & b_w) / max(1, min(len(a_w), len(b_w))) >= 0.5:
            dec["reason"] = f"overlaps_and_duplicates_foreground_text({ref.get('dialogue_id')})"
            decisions.append(dec)
            continue
        cand_clean = subtract_intervals((st, en), fg_spans)
        clean_dur = sum(b - a for a, b in cand_clean)
        ref_others = [sp for d, sp in zip(fg, fg_spans) if d is not ref] + [(st, en)]
        ref_clean = subtract_intervals((float(ref["start"]), float(ref["end"])), ref_others)
        ref_clean_dur = sum(b - a for a, b in ref_clean)
        dec["cand_clean_s"] = round(clean_dur, 3)
        dec["fg_clean_s"] = round(ref_clean_dur, 3)
        if embed_fn is None:
            dec["reason"] = f"overlaps_foreground({ref.get('dialogue_id')})_no_embedder_to_prove_second_speaker"
            decisions.append(dec)
            continue
        if clean_dur >= MIN_CLEAN_ANALYSIS_S and ref_clean_dur >= MIN_CLEAN_ANALYSIS_S:
            ca = np.concatenate([slice_t(vocals, sr, a, b) for a, b in cand_clean])
            ra = np.concatenate([slice_t(vocals, sr, a, b) for a, b in ref_clean])
            cos = cosine(embed_fn(ca, sr), embed_fn(ra, sr))
            dec["clean_cos"] = None if cos is None else round(cos, 3)
            if cos is not None and cos < distinct_cos_max:
                dec["keep"], dec["reason"] = True, f"distinct_second_speaker_proven(cos={cos:.2f})"
                kept.append(c)
            else:
                dec["reason"] = f"same_speaker_as_foreground({ref.get('dialogue_id')}, cos={cos})"
            decisions.append(dec)
            continue
        # No usable clean portion: try separation, otherwise reject.
        if separate_fn is not None:
            try:
                sep = separate_fn(vocals, sr, min(st, float(ref["start"])), max(en, float(ref["end"])))
            except Exception:
                sep = None
            if sep is not None and len(sep) == 2:
                cos = cosine(embed_fn(sep[0], sr), embed_fn(sep[1], sr))
                dec["sep_cos"] = None if cos is None else round(cos, 3)
                if cos is not None and cos < distinct_cos_max:
                    dec["keep"], dec["reason"] = True, f"distinct_second_speaker_after_separation(cos={cos:.2f})"
                    kept.append(c)
                    decisions.append(dec)
                    continue
        dec["reason"] = f"overlaps_foreground({ref.get('dialogue_id')})_second_speaker_not_proven"
        decisions.append(dec)
    return kept, decisions


def drop_bg_same_character(lines: list[dict]) -> tuple[list[dict], list[dict]]:
    """After voice lock: never stack a BG line on a foreground line of the same character."""
    fg = [d for d in lines if not d.get("is_bg_speech")]
    out, dropped = [], []
    for d in lines:
        if d.get("is_bg_speech"):
            same = [f for f in fg if f.get("character_id") and f.get("character_id") == d.get("character_id")
                    and _overlap(float(d["start"]), float(d["end"]), float(f["start"]), float(f["end"])) > 0.10]
            if same:
                dropped.append({"dialogue_id": d.get("dialogue_id"), "reason": f"bg_same_character_as_{same[0].get('dialogue_id')}",
                                "character_id": d.get("character_id")})
                continue
        out.append(d)
    return out, dropped


def bg_speech_presence_v353(vocals: np.ndarray, sr: int, start: float, end: float, asr_model, base_check):
    """BG lines at -42..-30 dB were skipped as 'no_speech_in_vad' although discovery had already
    transcribed and translated them. For BG lines, re-check without the VAD filter before skipping."""
    ok, ev = base_check(vocals, sr, start, end, asr_model)
    if ev.get("asr"):
        nv0 = classify_line_nonverbal_v353({"start": start, "end": end, "src_asr": ev["asr"]}, vocals, sr)
        if nv0["nonverbal"]:
            return False, {**ev, "reason": "nonverbal_vocalisation", "detail": nv0["reason"], "preserve_original": True}
    if ok or ev.get("reason") != "no_speech_in_vad":
        return ok, ev
    try:
        seg = slice_t(vocals, sr, start, end)
        rt = retranscribe_bg_v353(asr_model, seg, sr, "ko")
        txt = rt["text"]
        # Issue #59: keep "no ASR segments at all" as an explicit flag instead of baking a magic
        # -9.0 sentinel into avg_logprob, which downstream code could confuse with a genuinely very
        # low (but real) confidence score. lp/ns still get safe numeric defaults for the comparisons
        # below, but callers should check no_asr_segments rather than the float value.
        no_asr_segments = rt["avg_logprob"] is None
        lp = rt["avg_logprob"] if rt["avg_logprob"] is not None else -9.0
        ns = rt["no_speech_prob"] if rt["no_speech_prob"] is not None else 1.0
        nv = classify_line_nonverbal_v353({"start": start, "end": end, "src_asr": txt}, vocals, sr)
        if nv["nonverbal"]:
            return False, {**ev, "reason": "nonverbal_vocalisation", "detail": nv["reason"], "novad_asr": txt,
                           "preserve_original": True}
        if len(txt) >= 2 and lp >= BG_LOWCONF_LOGPROB and ns <= 0.60 and not _is_garbled_src(txt):
            return True, {"vocals_db": ev.get("vocals_db"), "asr": txt, "reason": "bg_speech_confirmed_novad",
                          "avg_logprob": round(lp, 2), "no_speech_prob": round(ns, 2),
                          "no_asr_segments": no_asr_segments}
        return False, {**ev, "novad_asr": txt, "avg_logprob": round(lp, 2), "no_speech_prob": round(ns, 2),
                       "no_asr_segments": no_asr_segments}
    except Exception as e:
        return ok, {**ev, "novad_error": str(e)}


# ============================================================================
# FIX 2: level matching (no -19.5 dB floor)
# ============================================================================
LEVEL_TOL_DB = 1.0
BG_REL_TOL_DB = 1.5


def target_level_v353(src_level_db: float, is_bg: bool = False) -> float:
    """Target = the line's own source level (no floor, no +1.5 dB boost)."""
    return float(src_level_db)


def scene_relative_offset_db(src_voc_db: float, src_bg_db: float, dub_bg_db: float) -> float:
    """Keep the dubbed line at the same distance above the background stem as the source voice was
    above the source background. Returns an offset added to the target (0 when the background stem is
    the original one, i.e. dub_bg_db == src_bg_db)."""
    if src_bg_db is None or dub_bg_db is None:
        return 0.0
    return float(dub_bg_db - src_bg_db)


def measure_line_levels(lines: list[dict], src_voc: np.ndarray, dub: np.ndarray, bg: np.ndarray | None, sr: int) -> list[dict]:
    rows = []
    for d in lines:
        a, b = float(d.get("src_start", d["start"])), float(d.get("src_end", d["end"]))
        c, e = float(d.get("dub_start", a)), float(d.get("dub_end", b))
        s = lufs(slice_t(src_voc, sr, a, b), sr)
        u = lufs(slice_t(dub, sr, c, e), sr)
        r = {"dialogue_id": d.get("dialogue_id"), "src_lufs": round(s, 2), "dub_lufs": round(u, 2),
             "delta_db": round(u - s, 2)}
        if bg is not None:
            bs = lufs(slice_t(bg, sr, a, b), sr)
            r["bg_lufs"] = round(bs, 2)
            r["src_minus_bg_db"] = round(s - bs, 2)
            r["dub_minus_bg_db"] = round(u - bs, 2)
        rows.append(r)
    return rows


def apply_line_gains(dub: np.ndarray, sr: int, lines: list[dict], gains_db: dict, fade_s: float = 0.01) -> np.ndarray:
    """Offline prototype: apply a per-line gain to placed windows of an existing dub stem."""
    out = dub.copy()
    ch_first = out.ndim == 2
    for d in lines:
        g = gains_db.get(d.get("dialogue_id"))
        if g is None:
            continue
        c, e = float(d.get("dub_start", d["start"])), float(d.get("dub_end", d["end"]))
        i0, i1 = max(0, int(round(c * sr))), min(len(out), int(round(e * sr)))
        if i1 <= i0:
            continue
        env = np.full(i1 - i0, 10 ** (g / 20.0), dtype=np.float32)
        f = min(int(fade_s * sr), (i1 - i0) // 4)
        if f > 1:
            env[:f] = np.linspace(1.0, env[0], f)
            env[-f:] = np.linspace(env[-1], 1.0, f)
        if ch_first:
            out[i0:i1] *= env[:, None]
        else:
            out[i0:i1] *= env
    return out


# ============================================================================
# FIX 3: overlap-aware analysis windows + separation fallback
# ============================================================================
# MIN_CLEAN_ANALYSIS_S is defined once, near BG_DISTINCT_COS_MAX above (issue #58).
LOW_GENDER_CONF = 0.65
_SEP_MODEL = {"m": None, "attempts": 0}
_SEP_MAX_ATTEMPTS = 2  # issue #55: allow one retry before treating the failure as permanent
_SEP_LOCK = threading.Lock()


def load_separator_cpu(savedir: str | None = None):
    """Lazily load (and cache) the CPU speaker separator.

    Issue #55: a transient failure (e.g. a flaky download) used to be cached forever after a single
    attempt, permanently disabling speaker separation for the rest of the run with no visible log.
    Now at least one retry is allowed, and a loud warning is printed only once retries are exhausted.
    Issue #57: guarded with a lock so concurrent threads can't race to double-initialize.
    """
    if savedir is None:
        savedir = str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "sepformer-wsj02mix")
    with _SEP_LOCK:
        if _SEP_MODEL["m"] is not None or _SEP_MODEL["attempts"] >= _SEP_MAX_ATTEMPTS:
            return _SEP_MODEL["m"]
        _SEP_MODEL["attempts"] += 1
        try:
            from speechbrain.inference.separation import SepformerSeparation
            _SEP_MODEL["m"] = SepformerSeparation.from_hparams(
                source="speechbrain/sepformer-wsj02mix", savedir=savedir, run_opts={"device": "cpu"})
        except Exception as e:  # pragma: no cover
            _SEP_MODEL["m"] = None
            if _SEP_MODEL["attempts"] >= _SEP_MAX_ATTEMPTS:
                print(f"[WARNING][SEPARATOR] speaker separation permanently disabled after "
                      f"{_SEP_MODEL['attempts']} attempt(s): {e}", flush=True)
            else:
                print(f"[WARNING][SEPARATOR] load attempt {_SEP_MODEL['attempts']}/{_SEP_MAX_ATTEMPTS} "
                      f"failed, will retry on next call: {e}", flush=True)
        return _SEP_MODEL["m"]


def separate_two_speakers(vocals: np.ndarray, sr: int, a: float, b: float):
    m = load_separator_cpu()
    if m is None:
        return None
    import torch, librosa
    seg = slice_t(vocals, sr, a, b)
    if len(seg) < int(0.3 * sr):
        return None
    x8 = librosa.resample(seg.astype(np.float32), orig_sr=sr, target_sr=8000) if sr != 8000 else seg
    with torch.no_grad():
        est = m.separate_batch(torch.from_numpy(x8).unsqueeze(0))
    outs = []
    for k in range(est.shape[-1]):
        y = est[0, :, k].cpu().numpy()
        outs.append(librosa.resample(y, orig_sr=8000, target_sr=sr))
    return outs


def plan_clean_windows(lines: list[dict]) -> dict:
    """For every line, find the part of its span not overlapped by any other line.
    lines: dicts with dialogue_id, start, end (analysis span)."""
    plan = {}
    for d in lines:
        st, en = float(d["start"]), float(d["end"])
        others = [(float(o["start"]), float(o["end"])) for o in lines if o is not d
                  and _overlap(st, en, float(o["start"]), float(o["end"])) > 0.02]
        clean = subtract_intervals((st, en), others)
        clean_dur = sum(b - a for a, b in clean)
        overlapped = bool(others)
        plan[d["dialogue_id"]] = {
            "span": [round(st, 3), round(en, 3)],
            "overlapped": overlapped,
            "clean_parts": [[round(a, 3), round(b, 3)] for a, b in clean],
            "clean_s": round(clean_dur, 3),
            "overlap_partners": [o["dialogue_id"] for o in lines if o is not d
                                 and _overlap(st, en, float(o["start"]), float(o["end"])) > 0.02],
            "mode": ("clean" if not overlapped else ("clean_portion" if clean_dur >= MIN_CLEAN_ANALYSIS_S else "needs_separation")),
        }
    return plan


def gender_from_signals(f0, w2v_g: str, w2v_conf: float, ac_g: str = "U") -> tuple[str, float, str]:
    """Canonical gender decision ladder (issue #78).

    This used to disagree with a separate inline ladder in layer_dub_pipeline.py on real inputs:
    when the acoustic classifier (ac_g) and w2v disagreed and w2v wasn't confident, this function
    fell straight to a crude F0-only default and silently dropped the acoustic vote, while the
    inline ladder checked ac_g before that default. The inline ladder's ordering was the more
    correct one (acoustic/w2v agreement first, then an unclear-pitch-band w2v vote, then a
    confident w2v-only vote, then an acoustic-only fallback, and only then the F0-only default),
    so it's reconciled here and the pipeline now calls this function instead of duplicating it.
    """
    if ac_g in ("M", "F") and w2v_g in ("M", "F") and ac_g == w2v_g:
        return ac_g, max(w2v_conf, 0.6), "acoustic_and_w2v_agree"
    if f0 is not None and 150.0 <= f0 <= 185.0 and w2v_g in ("M", "F") and w2v_conf >= 0.55:
        return w2v_g, w2v_conf, "unclear_pitch_w2v"
    if w2v_g in ("M", "F") and w2v_conf >= 0.72:
        return w2v_g, w2v_conf, "w2v_confident"
    if ac_g in ("M", "F"):
        return ac_g, max(w2v_conf, 0.5), "acoustic_only"
    return ("F" if (f0 or 130.0) >= 175.0 else "M"), 0.5, "pitch_only_default"


# ============================================================================
# FIX 4: anchor pitch matching
# ============================================================================
PITCH_FAIL_SEMITONES = 4.0
CHILD_MARKERS = ("child", "ana", "maisie")


EXCLUDED_ANCHORS = {"female_nanami_ja"}  # reads English with Japanese phonetics ("カームリー&ナチュラリー")


def is_child_anchor(key: str, rec: dict) -> bool:
    k = key.lower()
    return rec.get("age_band") == "child" or "child" in k or k in ("female_ana_child", "female_maisie_child")


def pick_anchor_by_pitch(anchors: dict, gender: str, src_f0, age_band: str = "adult",
                         dataset_anchor: str | None = None, used: set | None = None,
                         dataset_max_st: float = 2.0) -> dict:
    """Closest median F0 within the same gender (and age band when possible). A saved show-dataset
    anchor is kept only if it is within dataset_max_st semitones of the source; otherwise the closest
    pitch wins. Child anchors are never eligible. No pitch shifting is ever applied."""
    pool = [(k, v) for k, v in anchors.items() if v.get("gender") == gender and not is_child_anchor(k, v) and k not in EXCLUDED_ANCHORS]
    if not pool:
        pool = [(k, v) for k, v in anchors.items() if not is_child_anchor(k, v)]
    same_age = [(k, v) for k, v in pool if (v.get("age_band") or "adult") == age_band]
    if same_age:
        pool = same_age
    if not src_f0:
        k = pool[0][0]
        return {"anchor": k, "anchor_f0": pool[0][1].get("f0_hz"), "semitones": None, "source": "no_source_f0"}
    ranked = sorted(pool, key=lambda kv: abs(semitones(kv[1]["f0_hz"], src_f0)))
    best_k, best_v = ranked[0]
    src = "closest_f0"
    if dataset_anchor and dataset_anchor in anchors and not is_child_anchor(dataset_anchor, anchors[dataset_anchor]) \
            and anchors[dataset_anchor].get("gender") == gender:
        ds_st = abs(semitones(anchors[dataset_anchor]["f0_hz"], src_f0))
        if ds_st <= dataset_max_st or ds_st <= abs(semitones(best_v["f0_hz"], src_f0)) + 0.5:
            best_k, best_v, src = dataset_anchor, anchors[dataset_anchor], "show_dataset"
    st = semitones(best_v["f0_hz"], src_f0)
    return {"anchor": best_k, "anchor_f0": best_v["f0_hz"], "semitones": round(st, 2), "source": src,
            "pitch_gate": "PASS" if abs(st) <= PITCH_FAIL_SEMITONES else "FAIL",
            "top3": [(k, v["f0_hz"], round(semitones(v["f0_hz"], src_f0), 2)) for k, v in ranked[:3]]}


def pitch_distance_gate(src_f0, dub_or_anchor_f0) -> dict:
    st = semitones(dub_or_anchor_f0, src_f0)
    if st is None:
        return {"semitones": None, "gate_pitch": None}
    return {"semitones": round(st, 2), "gate_pitch": abs(st) <= PITCH_FAIL_SEMITONES}


# ============================================================================
# FIX 6: names + meaning gate
# ============================================================================
_NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:-[A-Z]?[a-z]+)?(?:\s+[A-Z][a-z]+(?:-[A-Z]?[a-z]+)?)*)\b")
_NAME_STOP = {"Did", "Do", "Does", "Is", "Are", "Was", "Were", "Can", "Could", "Will", "Would", "What", "Why",
              "I", "The", "A", "An", "Is", "Did", "What", "What's", "Step", "Hey", "Oh", "Champagne", "Snap", "And", "But",
              "You", "We", "He", "She", "It", "They", "No", "Yes", "Why", "How", "Who", "If", "So", "Are", "Do", "Can"}

# Issue #64 (left partially done): this is a hardcoded single-episode special case baked into a
# shared pipeline module. A per-show config file would be the right home for it, and
# pipeline/layer_pipeline/v3.x/v3.5.3-dev/show_dataset_v353/ has exactly that kind of
# infrastructure -- but that config layer was never ported into this canonical v3.5.3/ directory,
# so moving KNOWN_NAME_RESPELL out requires porting/wiring a whole new config-loading layer here
# first, which is bigger than a small, contained change. Left in place with this comment flagging
# the risk: if the pipeline is ever pointed at a different show/character named "Um Hye-rin" by
# coincidence, this respelling would incorrectly apply to them too.
# Curated respellings that make English TTS say the Korean name consistently. Keyed by canonical spelling.
KNOWN_NAME_RESPELL = {
    "Um Hye-rin": "Uhm Hyeh-rin",
}


def _name_key(n: str) -> str:
    return re.sub(r"[^a-z]", "", n.lower())


def _similar(a: str, b: str) -> bool:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, _name_key(a), _name_key(b)).ratio() >= 0.75


def extract_names(texts: list[str]) -> list[str]:
    out = []
    for t in texts:
        t2 = re.sub(r"(^|\s)-\s*", " ", t or "")
        for sent in re.split(r"(?<=[.!?])\s+", t2):
            for m in _NAME_RE.finditer(sent):
                nm = m.group(1)
                # strip leading question/auxiliary words captured at sentence start ("Did Ume Hye-rin ...")
                while nm.split() and nm.split()[0] in _NAME_STOP and len(nm.split()) > 1:
                    nm = nm.split(" ", 1)[1]
                first = nm.split()[0]
                at_start = m.start() == 0
                if nm in _NAME_STOP or (at_start and " " not in nm and "-" not in nm):
                    continue
                if first in _NAME_STOP and " " not in nm:
                    continue
                out.append(nm)
    return out


def build_name_map_v353(texts: list[str], korean_texts: list[str] | None = None, glossary: dict | None = None,
                        llm_fn=None) -> dict:
    """Build a consistent name map from the subtitle text (+ optional Korean cues / LLM).
    Returns {"canonical": {variant: canonical}, "tts": {canonical: respelling}, "clusters": [...]}.
    - Spelling variants of one name (Um Hye-rin / Ume Hye-rin / Um Hye Rin) collapse to ONE canonical form.
    - Canonical preference: saved glossary > Korean-derived Revised Romanization (Um over Ume) > most frequent.
    """
    names = extract_names(texts)
    clusters: list[list[str]] = []
    for n in names:
        for cl in clusters:
            if any(_similar(n, m) for m in cl):
                cl.append(n)
                break
        else:
            clusters.append([n])
    ko_join = " ".join(korean_texts or [])
    canon_map, tts_map, info = {}, {}, []
    gloss = glossary or {}
    for cl in clusters:
        variants = list(dict.fromkeys(cl))
        counts = {v: cl.count(v) for v in variants}
        canon = None
        for v in variants:
            if v in gloss:
                canon = v
                break
        if canon is None:
            for g_k in gloss:
                if any(_similar(g_k, v) for v in variants):
                    canon = g_k
                    break
        if canon is None and llm_fn is not None:
            try:
                ans = (llm_fn(f"Korean text: {ko_join}\nEnglish spellings seen: {variants}\n"
                              "Give ONE consistent English spelling (Revised Romanization) for this Korean personal name. "
                              "Output only the name.") or "").strip().strip('"')
                if ans and len(ans) < 40 and not re.search(r"[\uac00-\ud7a3]", ans):
                    canon = ans
            except Exception:
                canon = None
        if canon is None:
            # Prefer the variant without an epenthetic vowel after a final consonant (Um vs Ume) when tied.
            canon = sorted(variants, key=lambda v: (-counts[v], len(v)))[0]
            # Revised Romanization of 엄 is "Um" (no epenthetic vowel); prefer it when any variant uses it.
            um = [v for v in variants if v.lower().startswith("um ")]
            if um and any(v.lower().startswith("ume ") for v in variants):
                canon = um[0]
        for v in variants:
            canon_map[v] = canon
        respell = gloss.get(canon) if isinstance(gloss.get(canon), str) and gloss.get(canon) != canon else None
        if respell is None:
            # Exact match first; fall back to a fuzzy match so an LLM-derived canonical
            # spelling that differs only in casing/spacing/hyphenation from a curated entry
            # (e.g. "Um Hyerin" vs "Um Hye-rin") still finds its respelling.
            respell = KNOWN_NAME_RESPELL.get(canon)
            if respell is None:
                for _k, _v in KNOWN_NAME_RESPELL.items():
                    if _similar(canon, _k):
                        respell = _v
                        break
        tts_map[canon] = respell or canon
        info.append({"variants": variants, "counts": counts, "canonical": canon, "tts": tts_map[canon]})
    return {"canonical": canon_map, "tts": tts_map, "clusters": info}


def apply_name_map_v353(text: str, name_map: dict, for_tts: bool = False) -> str:
    out = text
    canon = name_map.get("canonical", {})
    for v in sorted(canon, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(v)}\b", canon[v], out)
        # also tolerate hyphen/space swaps
        alt = v.replace("-", " ")
        if alt != v:
            out = re.sub(rf"\b{re.escape(alt)}\b", canon[v], out)
    if for_tts:
        for c, r in name_map.get("tts", {}).items():
            out = re.sub(rf"\b{re.escape(c)}\b", r, out)
    return out


# Issue #64 (left partially done): same episode-specific-hardcoding concern as KNOWN_NAME_RESPELL
# above -- these fact groups (death_cause/relationship/daughter/suicide) were written for one
# specific episode's plot and are baked into this shared module. A per-show config file is the
# right place, but (as with KNOWN_NAME_RESPELL) the show-dataset config layer needed for that only
# exists in v3.5.3-dev/show_dataset_v353/, not here, so porting it is bigger than a contained
# change. Left in place: if this pipeline runs on a different show whose dialogue happens to
# mention death/relationship/daughter/suicide keywords in an unrelated context, this gate could
# misfire on content it was never meant to check.
_FACT_GROUPS = {
    "death_cause": {"ko": ["사인", "사망 원인", "죽음의 원인", "죽은 이유"], "sr": ["узрок", "смрти"],
                    "en": ["cause of death", "cause of her death", "cause of his death", "why did", "how did", "die", "died", "death"]},
    "relationship": {"ko": ["관계", "사이"], "en": ["relationship", "related", "connection"]},
    "daughter": {"ko": ["딸"], "en": ["daughter"]},
    "suicide": {"ko": ["자살"], "en": ["suicide", "kill herself", "kill himself", "killed herself"]},
}
_DESCRIPTIVE_ADD = re.compile(r",\s*(?:the|a|an)\s+[\w\s-]+?(?=[,.!?]|$)")


def _groups_in(text: str, lang_keys=("en",)) -> set[str]:
    t = (text or "").lower()
    found = set()
    for g, spec in _FACT_GROUPS.items():
        for lk in lang_keys:
            for kw in spec.get(lk, []):
                if kw in t:
                    found.add(g)
    return found


def meaning_gate_v353(ref_text: str, cand_text: str, ko_text: str = "", aux_source_texts: list[str] | None = None) -> tuple[bool, str]:
    """Fact gate on top of the v3.5 meaning gate.
    - A candidate may not ADD descriptive facts absent from the reference ("..., the renowned actress").
    - A candidate (or the reference subtitle itself) may not CHANGE a fact stated by the Korean source or a
      trusted parallel subtitle: e.g. Korean/Serbian 'cause of death' rendered as 'relationship'.
    """
    ref_l, cand_l = (ref_text or "").lower(), (cand_text or "").lower()
    for m in _DESCRIPTIVE_ADD.finditer(cand_text or ""):
        phrase = m.group(0).lstrip(", ").lower()
        core = re.sub(r"^(the|a|an)\s+", "", phrase)
        if core and core not in ref_l:
            return False, f"added_fact({phrase})"
    src_groups = _groups_in(ko_text, ("ko",))
    for aux in aux_source_texts or []:
        src_groups |= _groups_in(aux, ("sr", "ko", "en"))
    if src_groups:
        cand_groups = _groups_in(cand_text, ("en",))
        if "death_cause" in src_groups and "relationship" in cand_groups and "death_cause" not in cand_groups:
            return False, "fact_changed(source=cause_of_death, candidate=relationship)"
        if "relationship" in src_groups and "death_cause" not in src_groups and "death_cause" in cand_groups \
                and "relationship" not in cand_groups:
            return False, "fact_changed(source=relationship, candidate=cause_of_death)"
        # Issue #54: "daughter" and "suicide" were declared fact groups (computed into src_groups/
        # cand_groups above) but never actually checked -- wire them in with the same
        # swapped-fact pattern used for death_cause/relationship above.
        if "daughter" in src_groups and "suicide" in cand_groups and "daughter" not in cand_groups:
            return False, "fact_changed(source=daughter, candidate=suicide)"
        if "suicide" in src_groups and "daughter" not in src_groups and "daughter" in cand_groups \
                and "suicide" not in cand_groups:
            return False, "fact_changed(source=suicide, candidate=daughter)"
    ref_nums = set(re.findall(r"\d+", ref_text or ""))
    cand_nums = set(re.findall(r"\d+", cand_text or ""))
    if not ref_nums.issubset(cand_nums) and ref_nums:
        return False, "number_dropped"
    return True, "ok"
