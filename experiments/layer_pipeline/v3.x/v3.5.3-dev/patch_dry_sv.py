from pathlib import Path
p=Path('dry_run_v353.py'); s=p.read_text()
old='''    for c in recorded:
        import librosa
        w16 = librosa.resample(fx.slice_t(voc, sr, c["start"], c["end"]), orig_sr=sr, target_sr=16000)
        segs, _ = asr.transcribe(w16, language="ko", beam_size=2, vad_filter=False)
        L = list(segs)
        txt = " ".join(s.text.strip() for s in L).strip()
        c["src_asr_v352_report"] = c["src_asr"]
        if txt:
            c["src_asr"] = txt
        c["avg_logprob"] = round(float(np.mean([s.avg_logprob for s in L])), 3) if L else -9.0
        c["no_speech_prob"] = round(float(max(s.no_speech_prob for s in L)), 3) if L else 1.0
'''
new='''    for c in recorded:
        # v3.5.3: robust re-transcription (16 kHz mono float32, padded short clips, thresholds off, retry)
        rt = fx.retranscribe_bg_v353(asr, fx.slice_t(voc, sr, c["start"], c["end"]), sr, "ko")
        c["src_asr_v352_report"] = c["src_asr"]
        if rt["text"]:
            c["src_asr"] = rt["text"]
        c["avg_logprob"] = rt["avg_logprob"] if rt["avg_logprob"] is not None else -9.0
        c["no_speech_prob"] = rt["no_speech_prob"] if rt["no_speech_prob"] is not None else 1.0
        c["compression_ratio"] = rt["compression_ratio"]
        c["retranscribe"] = rt
        log("  BG re-ASR", c["dialogue_id"], f"{c['start']:.2f}-{c['end']:.2f}", repr(rt["text"]), "lp", c["avg_logprob"],
            "ns", c["no_speech_prob"], "cr", rt["compression_ratio"], "pass", rt["pass"])
'''
assert old in s; s=s.replace(old,new,1)
p.write_text(s)

p=Path('code/v352_detectors.py'); s=p.read_text()
old='''    res = model.generate(input=wav_path, cache={}, language=(lang if lang in ("zh", "en", "yue", "ja", "ko") else "auto"),
                         use_itn=False, ban_emo_unk=False)'''
new='''    # v3.5.3: ask for the best real emotion as well (ban_emo_unk=True). With ban_emo_unk=False this
    # checkpoint answered <|EMO_UNKNOWN|> on every party/dash line AND on the angry anchor, which the
    # fusion then flattened to neutral. The unconstrained tag is kept in "cat_raw" for the record.
    lang_ = lang if lang in ("zh", "en", "yue", "ja", "ko") else "auto"
    res0 = model.generate(input=wav_path, cache={}, language=lang_, use_itn=False, ban_emo_unk=False)
    raw0 = res0[0]["text"] if res0 else ""
    res = model.generate(input=wav_path, cache={}, language=lang_, use_itn=False, ban_emo_unk=True)'''
assert old in s; s=s.replace(old,new,1)
old='''    return {"cat": emo, "conf": conf, "events": events, "raw": raw}'''
new='''    raw_tags = [t.lower() for t in _SV_TAG.findall(raw0)]
    cat_raw = next((t for t in raw_tags if t in ("happy", "sad", "angry", "neutral", "fearful", "disgusted", "surprised", "emo_unknown")), "unknown")
    return {"cat": emo, "conf": conf, "events": events, "raw": raw, "cat_raw": cat_raw, "raw_unconstrained": raw0}'''
assert old in s; s=s.replace(old,new,1)
p.write_text(s)
print('ok')
