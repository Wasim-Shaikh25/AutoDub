from pathlib import Path
p=Path('code/v353_fixes.py'); s=p.read_text()
helper = r'''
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


def bg_text_quality_v353(src: str, avg_logprob, compression_ratio=None) -> tuple[bool, str]:
    """Is the re-transcribed source text real speech worth dubbing? Returns (ok, reason)."""
    t = (src or "").strip()
    if not t:
        return False, "no_asr_text"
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


'''
assert "def retranscribe_bg_v353" not in s
s=s.replace('''def filter_bg_candidates(''', helper+'''def filter_bg_candidates(''',1)
old='''        lp = c.get("avg_logprob")
        ns = c.get("no_speech_prob")
        if lp is not None and float(lp) < BG_MIN_AVG_LOGPROB:
            dec["reason"] = f"low_asr_confidence(avg_logprob={float(lp):.2f})"
        elif ns is not None and float(ns) > BG_MAX_NO_SPEECH:
            dec["reason"] = f"low_asr_confidence(no_speech_prob={float(ns):.2f})"
        elif _is_garbled_src(src):
            dec["reason"] = "garbled_source_asr"
        elif _hangul_count(src) < BG_MIN_SRC_CHARS and len(re.findall(r"[A-Za-z]+", src)) < 2:
            dec["reason"] = f"source_too_short({_hangul_count(src)} hangul chars)"
        elif len(re.findall(r"[A-Za-z']+", en_txt)) <= 1 and (en - st) < 1.2:
            dec["reason"] = "translation_single_word_from_short_audio"
'''
new='''        lp = c.get("avg_logprob")
        ns = c.get("no_speech_prob")
        overlaps_any = any(_overlap(st, en, float(d["start"]), float(d["end"])) > 0.10 for d in fg)
        if lp is not None and float(lp) <= -8.9:
            # -9.00 = the re-transcription returned no segments at all: unknown, not "low confidence"
            if src.strip() and bg_text_quality_v353(src, None)[0]:
                dec["reason"] = ""
                dec["note"] = "retranscription_empty; discovery text used"
            else:
                dec["reason"] = "retranscription_empty(avg_logprob=-9.00)"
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
'''
assert old in s
s=s.replace(old,new,1)
old2='''        import librosa
        seg = slice_t(vocals, sr, start, end)
        w16 = librosa.resample(seg, orig_sr=sr, target_sr=16000) if sr != 16000 else seg
        segs, _ = asr_model.transcribe(w16, beam_size=2, vad_filter=False)
        L = list(segs)
        txt = " ".join(s.text.strip() for s in L).strip()
        lp = float(np.mean([s.avg_logprob for s in L])) if L else -9.0
        ns = float(np.max([s.no_speech_prob for s in L])) if L else 1.0
'''
new2='''        seg = slice_t(vocals, sr, start, end)
        rt = retranscribe_bg_v353(asr_model, seg, sr, "ko")
        txt = rt["text"]
        lp = rt["avg_logprob"] if rt["avg_logprob"] is not None else -9.0
        ns = rt["no_speech_prob"] if rt["no_speech_prob"] is not None else 1.0
'''
assert old2 in s
s=s.replace(old2,new2,1)
s=s.replace('''lp >= BG_MIN_AVG_LOGPROB and ns <= 0.60''','''lp >= BG_LOWCONF_LOGPROB and ns <= 0.60''',1)
p.write_text(s)
print("patched")
