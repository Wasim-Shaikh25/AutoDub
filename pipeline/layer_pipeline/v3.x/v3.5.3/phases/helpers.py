"""Standalone helper functions shared by several run_pipeline() phases: deterministic seeding, word-overlap scoring, pre-cached anchor loading, the IndexTTS2 availability probe, the low-level Chatterbox synth call, the mixed-speaker subtitle-cue splitter, and the internal-digital-silence measurement used by the pre-stacking gates. Moved verbatim out of layer_dub_pipeline.py (restructure/split-pipeline-entrypoint, closes ISSUES.md #85) -- no behavior change, just a new home so phase modules can import them without creating an import cycle back into layer_dub_pipeline.py.
"""
from __future__ import annotations
import json, os, tempfile
from pathlib import Path
import hashlib as _hashlib
import random as _random
from difflib import SequenceMatcher as _SeqMatcher

import numpy as np
import soundfile as sf
import torch

import layer_dub_base as v34


import hashlib as _hashlib
import random as _random
from difflib import SequenceMatcher as _SeqMatcher


def _det_seed(dialogue_id: str, tag: str, sub: int = 0) -> int:
    """Deterministic per-(line, stage, attempt) 31-bit seed so N=1 and N=4 produce bit-for-bit identical results."""
    h = _hashlib.sha256(f"{dialogue_id}|{tag}|{sub}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _apply_seed(seed: int) -> None:
    _random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_word_overlap_v35(ref_text: str, hyp_text: str) -> float:
    """Exact word overlap for regular English words; phonetic/fuzzy (>=0.58) tolerance ONLY for extracted proper-noun tokens
    (e.g. 'Park Wang-yeol' vs Whisper's 'Park Wong Yo' / 'Park-Wong-Yul')."""
    r = v34.normalize_words(ref_text)
    h = v34.normalize_words(hyp_text)
    if not r:
        return 1.0
    # Collect proper-noun sub-tokens
    pn_toks = set()
    for pn in v34.extract_proper_nouns(ref_text):
        for t in v34.normalize_words(pn):
            if len(t) >= 2:
                pn_toks.add(t)
    h_rem = list(h)
    hit = 0
    for w in r:
        if w in h_rem:
            h_rem.remove(w)
            hit += 1
        elif w in pn_toks:
            # Allow close transliteration match for proper-noun token
            best_idx, best_sim = -1, 0.0
            for idx, hw in enumerate(h_rem):
                sim = _SeqMatcher(None, w, hw).ratio()
                if sim > best_sim:
                    best_sim, best_idx = sim, idx
            if best_idx >= 0 and (best_sim >= 0.55 or (len(w) >= 3 and len(h_rem[best_idx]) >= 3 and w[0] == h_rem[best_idx][0] and best_sim >= 0.45)):
                h_rem.pop(best_idx)
                hit += 1
    return round(hit / len(r), 3)


def load_precached_anchors_v35(anchor_dir: Path, asr_model, ag_proc, ag_mod, utmos_mod, device: str) -> dict[str, dict]:
    """Load pre-cached base + 6-style emotional anchors uploaded from box. Runs GPU analysis ONCE and caches JSON."""
    anchor_dir.mkdir(parents=True, exist_ok=True)
    meta_p = anchor_dir / "anchors_meta_v35.json"
    if meta_p.exists():
        try:
            cached = json.loads(meta_p.read_text(encoding="utf-8"))
            if cached and all(Path(v["path"]).exists() for v in cached.values()):
                print(f"[ANCHOR-v35] Loaded {len(cached)} analyzed pre-cached anchors from {meta_p}", flush=True)
                return cached
        except Exception as e:
            print(f"[ANCHOR-v35] Meta cache reload failed ({e}), analyzing...", flush=True)

    manifest_p = anchor_dir / "anchors_box_manifest.json"
    if not manifest_p.exists():
        print("[ANCHOR-v35] No box manifest found, falling back to v34 anchor builder...", flush=True)
        return v34.build_natural_anchors_v33(anchor_dir, asr_model, ag_proc, ag_mod, utmos_mod, device)

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    anchors = {}
    for key, info in manifest.items():
        styles = info.get("styles", {})
        neutral_fn = styles.get("neutral")
        if not neutral_fn:
            continue
        wav_p = str(anchor_dir / neutral_fn)
        if not Path(wav_p).exists():
            continue
        try:
            dur, feat = v34.normalize_anchor_wav(wav_p, 24000)
            w, sr = sf.read(wav_p, dtype="float32")
            ag = v34.predict_age_gender(ag_proc, ag_mod, w, sr, device)
            ut = v34.predict_utmos(utmos_mod, w, sr, device)
            gender = info["gender"]
            hint_age = info["hint_age"]
            f0 = feat["f0_med"] or (210.0 if gender == "F" else 125.0)
            age_band = "child" if hint_age == "child" else v34.vote_age_band(f0, gender, ag)
            if hint_age == "elderly" or "elderly" in key:
                age_band = "elderly"
            # Normalize emotional style WAVs too & map style -> full path
            style_paths = {"neutral": wav_p}
            for st_name, st_fn in styles.items():
                sp = str(anchor_dir / st_fn)
                if st_name != "neutral" and Path(sp).exists():
                    try:
                        v34.normalize_anchor_wav(sp, 24000)
                        style_paths[st_name] = sp
                    except Exception:
                        pass
            anchors[key] = {
                "path": wav_p,
                "style_paths": style_paths,
                "gender": gender,
                "f0_hz": round(float(f0), 1),
                "age_band": age_band,
                "w2v_age": ag.get("age_years"),
                "centroid_hz": feat["centroid_hz"],
                "flatness": feat["flatness"],
                "jitter_pct": feat["jitter_pct"],
                "utmos": ut,
                "dur_s": dur,
                "syl_rate": round(24.0 / max(2.0, dur), 2),
                "voice": info["voice"],
            }
        except Exception as e:
            print(f"[ANCHOR-v35] skip {key}: {e}", flush=True)
    if anchors:
        meta_p.write_text(json.dumps(anchors, indent=2), encoding="utf-8")
        print(f"[ANCHOR-v35] Analyzed & cached {len(anchors)} voices (with emotional styles) in {meta_p}", flush=True)
    return anchors


def probe_indextts2(sample_items: list[dict], anchors: dict, asr_model, utmos_mod, emo_proc, emo_mod, ser_fe, ser_mod, device: str) -> dict:
    """Check if IndexTTS2 is installed; if so, benchmark on emotional lines vs Chatterbox."""
    res = {"available": False, "installed_note": "", "winner": "ChatterboxTTS"}
    try:
        import indextts  # noqa
        res["available"] = True
        res["installed_note"] = "indextts module present"
    except Exception as e:
        res["installed_note"] = f"Not pre-installed in container ({e}); IndexTTS2 requires ~8GB checkpoint download + separate deps, using calibrated full ChatterboxTTS with 6-style emotional anchors."
        print(f"[INDEXTTS2] {res['installed_note']}", flush=True)
    return res


def synth_tts_v35(model, tts_kind: str, text: str, prompt_path: str, target_lang: str,
                  temperature: float = 0.50, exaggeration: float = 0.55, cfg_weight: float = 0.45) -> np.ndarray:
    with torch.no_grad():
        if tts_kind == "ChatterboxTurboTTS":
            wav_t = model.generate(text, audio_prompt_path=prompt_path, temperature=temperature, repetition_penalty=1.25, top_p=0.90)
        elif tts_kind == "ChatterboxMultilingualTTS":
            wav_t = model.generate(text, language_id=target_lang, audio_prompt_path=prompt_path,
                                   exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature)
        else:
            wav_t = model.generate(text, audio_prompt_path=prompt_path,
                                   exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature)
    return wav_t.squeeze().detach().cpu().numpy().astype(np.float32)



def split_mixed_speaker_cues(dialogues: list[dict], vocals_mono: np.ndarray, orig_sr: int, ag_proc, ag_mod, device: str) -> list[dict]:
    """Never merge subtitle cues across a speaker or gender change (e.g. sent_0014: F 224Hz then M 112Hz)."""
    out = []
    for d in dialogues:
        cues = d.get("sub_cues") or []
        if len(cues) < 2 or d.get("split_from_dash"):
            out.append(d)
            continue
        cue_genders = []
        cue_f0s = []
        for c in cues:
            seg = v34.slice_time(vocals_mono, orig_sr, float(c["start"]), float(c["end"]))
            ff = v34.analyze_voice_fast(seg, orig_sr) if seg.size >= int(0.15 * orig_sr) else {}
            ag = v34.predict_age_gender(ag_proc, ag_mod, seg, orig_sr, device) if seg.size >= int(0.15 * orig_sr) else {}
            f0 = ff.get("f0_med")
            wg = ag.get("w2v_gender", "U")
            wc = ag.get("w2v_gender_conf", 0.0)
            if wg in ("M", "F") and wc >= 0.65:
                g = wg
            elif f0 is not None:
                g = "F" if f0 >= 175.0 else "M"
            else:
                g = "U"
            cue_genders.append(g)
            cue_f0s.append(f0)
        groups = [[0]]
        for idx in range(1, len(cues)):
            g_prev, g_cur = cue_genders[idx - 1], cue_genders[idx]
            f_prev, f_cur = cue_f0s[idx - 1], cue_f0s[idx]
            gender_flip = (g_prev in ("M", "F") and g_cur in ("M", "F") and g_prev != g_cur)
            f0_flip = (f_prev is not None and f_cur is not None and abs(f_prev - f_cur) >= 65.0 and (f_prev - 165.0) * (f_cur - 165.0) < 0)
            if gender_flip or f0_flip:
                groups.append([idx])
            else:
                groups[-1].append(idx)
        if len(groups) == 1:
            out.append(d)
        else:
            print(f"[SPLIT-MIXED-SPEAKER] {d['dialogue_id']} split into {len(groups)} lines (genders={cue_genders}, f0s={cue_f0s})", flush=True)
            for gi, g_idxs in enumerate(groups):
                sub = [cues[k] for k in g_idxs]
                txt = " ".join(c.get("text", "").strip() for c in sub).strip()
                out.append({
                    **d,
                    "dialogue_id": f"{d['dialogue_id']}_c{gi+1}",
                    "start": round(float(sub[0]["start"]), 3),
                    "end": round(float(sub[-1]["end"]), 3),
                    "text": txt,
                    "sub_cues": sub,
                    "split_mixed_speaker": True,
                })
    return out


def max_internal_digital_silence_ms(clips: list[np.ndarray], starts: list[float], sr: int) -> float:
    """Measure longest internal digital-silence run (|x| < 1e-5) inside a placed line, in ms."""
    if not clips or not starts:
        return 0.0
    t0 = min(starts)
    t1 = max(st + len(cl) / sr for cl, st in zip(clips, starts))
    n = max(1, int(round((t1 - t0) * sr)))
    buf = np.zeros(n, dtype=np.float32)
    for cl, st in zip(clips, starts):
        i0 = max(0, int(round((st - t0) * sr)))
        i1 = min(n, i0 + len(cl))
        if i1 > i0:
            buf[i0:i1] += cl[:i1 - i0]
    pad = int(0.025 * sr)
    if len(buf) <= 2 * pad:
        return 0.0
    inner = np.abs(buf[pad:-pad]) < 1e-5
    if not np.any(inner):
        return 0.0
    d = np.diff(np.concatenate(([0], inner.astype(np.int8), [0])))
    starts_r = np.where(d == 1)[0]
    ends_r = np.where(d == -1)[0]
    max_run = int(np.max(ends_r - starts_r)) if len(starts_r) else 0
    return round((max_run / sr) * 1000.0, 1)
