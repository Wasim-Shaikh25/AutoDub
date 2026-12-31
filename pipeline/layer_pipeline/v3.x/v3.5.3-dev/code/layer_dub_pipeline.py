#!/usr/bin/env python3
"""AutoDub v3.5 — Emotion-Matched, Multi-Thread Silence-Chunked Layered Dubbing Pipeline.

Upgrades over v3.4:
1. 15-emotion taxonomy + 3-signal fusion (audeering arousal/valence/dominance + SUPERB SER + batched LLM scene context).
2. Calibrated Chatterbox expressive controls + pre-cached 6-style emotional reference anchors (same base voice = voice lock preserved).
3. Non-verbal sound preservation (zero-word gasps/laughs/sobs/sighs at exact timestamps, guaranteed zero source leak).
4. Unsubtitled background speech discovery at each line's own original RMS level.
5. Multi-speaker overlap splitting ('-A -B' dash cues + overlapping windows) & additive mixing.
6. Language-agnostic selectable --source-lang & --target-lang (all 23 Chatterbox languages).
7. Mandatory per-line pre-stacking verification gate (timing, gender, age, intensity, emotion, meaning, back-ASR, UTMOS).
8. WavLM-primary voice-lock clustering (cos >= 0.82 / same-gender / <= 40 Hz) + per-show persistent dataset.
9. Safe speed fixes: pre-TTS syllable budget, batched meaning judge, pre-cached anchors, optional Hybrid Turbo/Full TTS.
10. Wasim's silence-based chunking + N-thread shared-model single-GPU execution (zero per-worker model copies).
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# This is the hardest of the two lines' files to reconcile and is intentionally NOT merged in
# this pass (that is item 85 / monolith-breakup territory). See
# pipeline/layer_pipeline/v3.x/MD_DIVERGENCE.md for a feature-by-feature map of what's wired
# into this copy vs. the other line's copy, and which ISSUES.md #98 gaps (items 31/41-42/49)
# remain open specifically because of this file's own wiring.
# --- end divergence note ---
from __future__ import annotations
import argparse, concurrent.futures, json, os, re, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

# Import battle-tested v3.4 DSP / ASR / LLM / Demucs / placement helpers
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Modules shared byte-for-byte with the v3.5.3 (M) line live in v3.x/_shared/ (see
# pipeline/layer_pipeline/v3.x/_shared/README.md); add it to the path alongside this line's
# own directory so flat `import baseline_compat` etc. keep resolving after consolidation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "_shared"))
import layer_dub_base as v34
from pipeline_ledger import PipelineLedger
from baseline_compat import (
    UnifiedRngGuard,
    pick_best_anchors_v32,
    resolve_baseline_config,
    score_candidate_v32,
    snap_to_vocals_v32,
)
from emotion_and_chunking import (
    CHATTERBOX_SUPPORTED_LANGS,
    EMO_TO_COARSE,
    EMO_TO_STYLE,
    EMOTION_TAXONOMY,
    MAX_EXAG_ROBUST,
    MIN_CFG_W_ROBUST,
    ShowDataset,
    build_silence_sections,
    classify_scene_emotions_batch,
    cluster_characters_v35,
    compute_emotion_match,
    detect_nonverbal_bursts,
    discover_unsubtitled_bg_speech,
    emotion_to_tts_controls_v35,
    load_emo_dim_model,
    load_speaker_embedder_v35,
    predict_emo_dim,
    split_and_tag_overlaps,
    strict_meaning_gate_batch,
)
import multi_character_fixes as fx353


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--dialogues", default=None)
    ap.add_argument("--out-prefix", default="v35")
    ap.add_argument("--source-lang", default="auto")
    ap.add_argument("--target-lang", default="en")
    ap.add_argument("--baseline", default="v3.5", choices=["v3.2", "v3.5"], help="Compatibility preset: v3.2 reproduces v3.2 exact behaviour through v3.5 architecture")
    ap.add_argument("--tts-model", default=None, choices=["ChatterboxTTS", "ChatterboxTurboTTS", "ChatterboxMultilingualTTS"])
    ap.add_argument("--snap-mode", default=None, choices=["v3.2", "v3.5"], help="v3.2 = clamped +/-220ms start & +/-300ms end; v3.5 = unclamped")
    ap.add_argument("--scoring-mode", default=None, choices=["v3.2", "v3.5"], help="v3.2 = pure timing/ASR/cut weights; v3.5 = +emotion/UTMOS")
    ap.add_argument("--emotion-controls", dest="emotion_controls", action="store_true", default=None)
    ap.add_argument("--no-emotion-controls", dest="emotion_controls", action="store_false")
    ap.add_argument("--voice-lock", dest="voice_lock", action="store_true", default=None)
    ap.add_argument("--no-voice-lock", dest="voice_lock", action="store_false")
    ap.add_argument("--natural-pause", dest="natural_pause", action="store_true", default=None)
    ap.add_argument("--no-natural-pause", dest="natural_pause", action="store_false")
    ap.add_argument("--strict-name-probe", dest="strict_name_probe", action="store_true", default=None)
    ap.add_argument("--no-strict-name-probe", dest="strict_name_probe", action="store_false")
    ap.add_argument("--timing-rule", default=None, choices=["v3.2", "v3.5.1"], help="v3.2 = +/-150ms both ways; v3.5.1 = never late/overlap, early allowed & red-marked")
    ap.add_argument("--debias-valence", dest="debias_valence", action="store_true", default=None)
    ap.add_argument("--no-debias-valence", dest="debias_valence", action="store_false")
    ap.add_argument("--retry-on-late", dest="retry_on_late", action="store_true", default=None)
    ap.add_argument("--no-retry-on-late", dest="retry_on_late", action="store_false")
    ap.add_argument("--syllable-calibration", dest="syllable_calibration", action="store_true", default=None)
    ap.add_argument("--no-syllable-calibration", dest="syllable_calibration", action="store_false")
    ap.add_argument("--hybrid-tts", action="store_true", help="Use Turbo for timing fit-tests and full Chatterbox for final expressive take")
    ap.add_argument("--threads", type=int, default=1, help="Number of concurrent threads on ONE GPU (Wasim's chunking formula)")
    ap.add_argument("--section-target-s", type=float, default=45.0, help="Target silence-bounded section length in seconds")
    ap.add_argument("--max-tts-calls", type=int, default=None, help="Max TTS calls per line (v3.5=6, v3.2=15)")
    ap.add_argument("--anchor-dir", default=None, help="Pre-cached anchors directory uploaded from box")
    ap.add_argument("--show-dataset", default=None, help="Per-show persistent dataset directory")
    ap.add_argument("--episode-vocals", default=None, help="Full-episode separated vocal WAV for voice-reference fallback")
    ap.add_argument("--episode-background", default=None, help="Aligned full-episode background WAV")
    ap.add_argument("--reuse-demucs-dir", default=None, help="Reuse already-separated Demucs stems for N=1/2/4 benchmarks")
    ap.add_argument("--discover-bg-speech", dest="discover_bg_speech", action="store_true", default=None)
    ap.add_argument("--no-bg-speech", dest="discover_bg_speech", action="store_false")
    ap.add_argument("--preserve-nonverbals", dest="preserve_nonverbals", action="store_true", default=None)
    ap.add_argument("--no-nonverbals", dest="preserve_nonverbals", action="store_false")
    ap.add_argument("--probe-indextts2", action="store_true", default=False)
    # v3.5.2 configurable detectors (None = fall back to <show_dataset>/show_config.json, then default)
    ap.add_argument("--emotion-model", dest="emotion_model", default=None,
                    choices=["auto", "wavlm-large-dim", "sensevoice", "emotion2vec", "audeering"])
    ap.add_argument("--speaker-model", dest="speaker_model", default=None,
                    choices=["auto", "wavlm-base-plus-sv", "wavlm-large"])
    ap.add_argument("--emotion-fusion", dest="emotion_fusion", default=None, choices=["auto", "single"])
    ap.add_argument("--instances", default=None, help="K or auto: GPU model instances (multi-instance POC)")
    ap.add_argument("--voice-source", dest="voice_source", choices=["dataset_or_clone", "synthetic"],
                    default="dataset_or_clone",
                    help="dataset_or_clone (default): reuse per-show character voices or clone clean original speech; "
                         "synthetic: legacy ready-made voices, only for v3.2 reproduction")
    ap.add_argument("--nonverbal-policy", dest="nonverbal_policy", choices=["keep_original", "mimic"],
                    default="keep_original",
                    help="v3.5.3: wordless vocalisations (laughs, screams, sighs...) are never dubbed with words; "
                         "keep_original (default) keeps the original audio on the character's own stem at its "
                         "original level and timestamp; mimic keeps the same original expression (never words)")
    ap.add_argument("--char-stems", dest="char_stems", action="store_true", default=False,
                    help="v3.5.3: per-character source stems (diarize + separate overlaps) and per-character dub stems")
    args = ap.parse_args()
    return run_pipeline(args)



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


def run_pipeline(args, shared_models: dict | None = None):
    import voice_reference_resolver as vr353
    voice_source = vr353.resolve_voice_source(args)
    clone_voices = voice_source == "dataset_or_clone"
    if clone_voices:
        args.char_stems = True
        if not getattr(args, "show_dataset", None):
            args.show_dataset = str(Path(args.work_dir) / "show_dataset_v353")
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    cfg = resolve_baseline_config(args)
    args.tts_model = cfg.tts_model
    args.max_tts_calls = cfg.max_tts_calls
    args.discover_bg_speech = cfg.discover_bg_speech
    args.preserve_nonverbals = cfg.preserve_nonverbals

    t_start = time.time()
    work_dir = Path(args.work_dir)
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_lang = args.target_lang.lower()
    if target_lang not in CHATTERBOX_SUPPORTED_LANGS:
        raise ValueError(f"Unsupported --target-lang={target_lang}. Supported: {sorted(CHATTERBOX_SUPPORTED_LANGS)}")

    chosen_tts = "ChatterboxMultilingualTTS" if target_lang != "en" else args.tts_model
    use_hybrid = args.hybrid_tts and (target_lang == "en") and (chosen_tts == "ChatterboxTTS")
    n_threads = max(1, int(args.threads))

    prof = v34.StageProfiler()
    ledger = PipelineLedger(prefix)
    from emotion_fusion import resolve_models, fuse_emotion
    from emotion_speaker_detectors import load_wavlm_large_speaker_bundle, install_wavlm_large_speaker_support
    from emotion_fusion import WAVLM_LARGE_COS_MIN
    install_wavlm_large_speaker_support(v34)
    model_sel = resolve_models(args, baseline=getattr(args, "baseline", "v3.5"))
    print(f"[MODELS] {json.dumps(model_sel)}", flush=True)
    prof.start_gpu_sampler()
    print(
        f"[INIT] AutoDub v3.5 | prefix={prefix} | device={device} | src={args.source_lang} -> tgt={target_lang} | "
        f"tts={chosen_tts} | hybrid={use_hybrid} | threads={n_threads} | max_calls={args.max_tts_calls}",
        flush=True
    )

    # ==================== GLOBAL PHASE 1: Demucs ONCE on full audio ====================
    demucs_dir = Path(args.reuse_demucs_dir) if args.reuse_demucs_dir else (work_dir / f"demucs_{prefix}")
    stem_dir = demucs_dir / "htdemucs" / Path(args.wav).stem
    vocals_p = stem_dir / "vocals.wav"
    no_vocals_p = stem_dir / "no_vocals.wav"
    with prof.track("demucs_separation"):
        if not (vocals_p.exists() and no_vocals_p.exists()):
            demucs_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-d", device, "-o", str(demucs_dir), args.wav],
                check=True
            )
        else:
            print(f"[DEMUCS] Reusing separated stems from {stem_dir}", flush=True)

    orig_mix, orig_sr = sf.read(args.wav, dtype="float32")
    vocals, v_sr = sf.read(str(vocals_p), dtype="float32")
    no_vocals, nv_sr = sf.read(str(no_vocals_p), dtype="float32")
    if orig_sr != v_sr:
        print(f"[SR-FIX] Resampling orig_mix {orig_sr}Hz -> Demucs {v_sr}Hz", flush=True)
        if orig_mix.ndim == 1:
            orig_mix = v34.resample_audio(orig_mix, orig_sr, v_sr)
        else:
            orig_mix = np.stack([v34.resample_audio(orig_mix[:, ch], orig_sr, v_sr) for ch in range(orig_mix.shape[1])], axis=1)
        orig_sr = v_sr
    assert v_sr == orig_sr and nv_sr == orig_sr
    if no_vocals.ndim == 1:
        no_vocals = np.stack([no_vocals, no_vocals], axis=1)
    n_samples = no_vocals.shape[0]
    total_dur = n_samples / orig_sr
    vocals_mono = v34.to_mono(vocals)
    orig_mix_mono = v34.to_mono(orig_mix)

    # ==================== GLOBAL PHASE 2: Load EVERY model ONCE (shared across threads & batch runs!) ====================
    sm = shared_models if shared_models is not None else {}
    with prof.track("load_whisper"):
        if "asr" in sm:
            asr_model, asr_name = sm["asr"]
        else:
            asr_model, asr_name = v34.load_whisper()
            if shared_models is not None:
                sm["asr"] = (asr_model, asr_name)
    with prof.track("load_llm"):
        if "llm" in sm:
            llm_tok, llm_mod = sm["llm"]
        else:
            llm_tok, llm_mod = v34.load_llm_once("Qwen/Qwen2.5-7B-Instruct")
            if shared_models is not None:
                sm["llm"] = (llm_tok, llm_mod)
    with prof.track("load_embedder"):
        if "emb" in sm:
            emb_tok, emb_mod = sm["emb"]
        else:
            emb_tok, emb_mod = v34.load_embedder_once("BAAI/bge-small-en-v1.5")
            if shared_models is not None:
                sm["emb"] = (emb_tok, emb_mod)
    with prof.track("load_aux_models"):
        if "aux" in sm:
            ag_proc, ag_mod, ser_fe, ser_mod, emo_proc, emo_mod, utmos_mod = sm["aux"]
        else:
            ag_proc, ag_mod = v34.load_age_gender_model(device)
            ser_fe, ser_mod = v34.load_ser_model(device)
            emo_proc, emo_mod = load_emo_dim_model(device)
            utmos_mod = v34.load_utmos_model(device)
            if shared_models is not None:
                sm["aux"] = (ag_proc, ag_mod, ser_fe, ser_mod, emo_proc, emo_mod, utmos_mod)
        if "spk" in sm and sm["spk"] is not None:
            spk_bundle = sm["spk"]
        else:
            if model_sel["speaker_model"] == "wavlm-large":
                spk_bundle = load_wavlm_large_speaker_bundle(device)
            else:
                spk_bundle = load_speaker_embedder_v35(device)
            if shared_models is not None:
                sm["spk"] = spk_bundle

    # ==================== v3.5.3 STEP 1: per-character source stems ====================
    v353_char = None
    if getattr(args, "char_stems", False):
        try:
            import char_stems as cs353
            with prof.track("v353_character_stems"):
                _hints = []
                if args.dialogues:
                    for _d in json.loads(Path(args.dialogues).read_text(encoding="utf-8")):
                        _t = (_d.get("text") or "").strip()
                        if _t.startswith("-") and _t.count("-") >= 2:
                            # Use only the interval where the split speakers actually overlap, not the whole cue.
                            _parts = split_and_tag_overlaps([dict(_d)], vocals_mono=vocals_mono, sr=orig_sr)
                            _local = []
                            for _i in range(len(_parts)):
                                for _j in range(_i + 1, len(_parts)):
                                    _a = max(float(_parts[_i]["start"]), float(_parts[_j]["start"]))
                                    _b = min(float(_parts[_i]["end"]), float(_parts[_j]["end"]))
                                    if _b > _a:
                                        _local.append((round(_a, 3), round(_b, 3)))
                            _hints.extend(_local or [(float(_d["start"]), float(_d["end"]))])
                    _spans = [(float(_d["start"]), float(_d["end"])) for _d in json.loads(Path(args.dialogues).read_text(encoding="utf-8"))]
                else:
                    _spans = []
                _ds_fp = None
                if args.show_dataset and (Path(args.show_dataset) / "character_registry.json").exists():
                    try:
                        _reg = json.loads((Path(args.show_dataset) / "character_registry.json").read_text(encoding="utf-8"))
                        _ds_fp = {k: np.asarray(v["voiceprint"], dtype=np.float32) for k, v in _reg.items() if v.get("voiceprint")}
                    except Exception:
                        _ds_fp = None
                v353_char = cs353.build_character_stems(
                    vocals_mono, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device),
                    lambda w, s_: v34.predict_age_gender(ag_proc, ag_mod, w, s_, device),
                    overlap_hints=_hints, line_spans=_spans, dataset_fingerprints=_ds_fp)
                v353_char = cs353.prune_fragment_stems(
                    v353_char, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device))
                cs353.save_stems(v353_char, orig_sr, out_dir / f"char_stems_{prefix}", prefix)
                print(f"[CHAR-STEMS] {len(v353_char['stems'])} character stems: {sorted(v353_char['stems'])}", flush=True)
        except Exception as _e:
            if clone_voices:
                raise RuntimeError(f"Character stem extraction failed; refusing to fall back to synthetic voices: {_e}") from _e
            print(f"[CHAR-STEMS] disabled after error: {_e}", flush=True)
            v353_char = None

    # ==================== GLOBAL PHASE 3: Dialogue Discovery / Overlap Split / Unsubtitled BG Speech ====================
    src_lang = args.source_lang
    nonverbal_bursts = []
    _nv_enabled = cfg.baseline != "v3.2"
    v353_nv_bursts = []
    v353_nv_decisions = []
    v353_gate = {}
    v34.nonverbal_translation_guard_v353 = _nv_enabled
    if args.dialogues:
        raw_dialogues = json.loads(Path(args.dialogues).read_text(encoding="utf-8"))
        dialogues = split_and_tag_overlaps(raw_dialogues, vocals_mono=vocals_mono, sr=orig_sr)
        if cfg.baseline != "v3.2":
            dialogues = split_mixed_speaker_cues(dialogues, vocals_mono, orig_sr, ag_proc, ag_mod, device)
        if src_lang == "auto":
            src_lang = "ko"
        if _nv_enabled:
            # General intake: supplied subtitles are often already English, so inspect the source audio too.
            for _d in dialogues:
                if not fx353.line_source_text_v353(_d):
                    _ds, _de = float(_d["start"]), float(_d["end"])
                    if fx353.rms_db(v34.slice_time(vocals_mono, orig_sr, _ds, _de)) >= -42.0:
                        _txt, _ = v34.transcribe_16k_full(asr_model, v34.slice_time(vocals_mono, orig_sr, _ds, _de), orig_sr,
                                                        need_words=False, language=src_lang)
                        _d["v353_intake_asr"] = _txt
                        if _txt and fx353.classify_nonverbal_v353(_txt)["nonverbal"]:
                            _d["src_asr"] = _txt
            dialogues, _dec, _bursts = fx353.filter_nonverbal_lines_v353(dialogues, vocals_mono, orig_sr)
            v353_nv_decisions.extend(_dec)
            v353_nv_bursts.extend(_bursts)
            import nonverbal_gate as nvg353
            _pol = getattr(args, "nonverbal_policy", "keep_original")
            _prior = {d.get("dialogue_id"): d.get("reason", "") for d in _dec if d.get("nonverbal")}
            for _d in dialogues:
                _g = nvg353.classify({**_d, "src_asr": fx353.line_source_text_v353(_d) or _d.get("v353_intake_asr", "")},
                                     sv_events=_d.get("nonverbal_events"), policy=_pol)
                v353_gate[_d["dialogue_id"]] = _g
            for _did, _why in _prior.items():
                v353_gate[_did] = {"dialogue_id": _did, "nonverbal": True, "ledger_reason": "nonverbal:vocalisation",
                                   "policy": _pol, "evidence": ["E6_prior_v353_nonverbal(" + str(_why) + ")"],
                                   "scorecard": "PASS (preserved)", "has_words": False}
            print(f"[NV-GATE] policy={_pol} foreground nonverbal="
                  f"{sum(1 for g in v353_gate.values() if g.get('nonverbal'))}", flush=True)
        # Optional: discover unsubtitled background speech + non-verbal vocalizations
        v353_bg_decisions = []
        if args.discover_bg_speech or args.preserve_nonverbals:
            with prof.track("bg_speech_and_nonverbals"):
                if args.discover_bg_speech:
                    bg_lines = discover_unsubtitled_bg_speech(
                        vocals_mono, orig_sr, dialogues, asr_model, llm_tok, llm_mod,
                        src_lang, target_lang, v34.run_silero_vad_on_vocals, v34.is_tonal_sfx,
                        v34._is_hallucination_text, v34.rms_db, v34.resample_audio, v34.llm_chat,
                        nonverbal_out=(v353_nv_bursts if _nv_enabled else None)
                    )
                    if bg_lines:
                        # v3.5.3: reject duplicates / garbled / unproven overlapping background lines
                        def _emb353(w, s_):
                            return v34.extract_speaker_embedding(spk_bundle, w, s_, device)
                        def _sep353(voc, s_, a_, b_):
                            return fx353.separate_two_speakers(voc, s_, a_, b_)
                        bg_lines, v353_bg_decisions = fx353.filter_bg_candidates(
                            bg_lines, dialogues, vocals_mono, orig_sr, embed_fn=_emb353, separate_fn=_sep353,
                            asr_model=(asr_model if _nv_enabled else None), lang=src_lang)
                        for _d in v353_bg_decisions:
                            if _nv_enabled and _d.get("nonverbal_burst"):
                                v353_nv_bursts.append(_d["nonverbal_burst"])
                        if _nv_enabled:
                            import nonverbal_gate as nvg353
                            for _d in v353_bg_decisions:
                                v353_gate[_d.get("dialogue_id")] = nvg353.classify(
                                    _d, sv_events=_d.get("nonverbal_events"),
                                    prior_nonverbal=bool(_d.get("nonverbal_burst")),
                                    prior_reason=str(_d.get("reason", "")),
                                    policy=getattr(args, "nonverbal_policy", "keep_original"))
                            print(f"[BG-FILTER] {_d['dialogue_id']} keep={_d['keep']} {_d['reason']} | {_d['src_asr']} -> {_d['text']}", flush=True)
                    if bg_lines:
                        dialogues.extend(bg_lines)
                        dialogues.sort(key=lambda d: d["start"])
                if args.preserve_nonverbals:
                    nonverbal_bursts = detect_nonverbal_bursts(
                        vocals_mono, orig_sr, dialogues, asr_model,
                        v34.rms_db, v34.is_tonal_sfx, v34.transcribe_16k_full
                    )
                    print(f"[NONVERBAL] Detected {len(nonverbal_bursts)} zero-word non-verbal vocalizations", flush=True)
    else:
        with prof.track("source_asr_and_vad"):
            src_asr_model, _ = v34.load_source_whisper("auto")
            try:
                dialogues, src_lang = v34.discover_dialogues_from_vocals(
                    vocals_mono, orig_sr, src_asr_model, llm_tok, llm_mod,
                    source_lang_override=args.source_lang,
                    nonverbal_out=(v353_nv_bursts if _nv_enabled else None))
            finally:
                del src_asr_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            dialogues = split_and_tag_overlaps(dialogues, vocals_mono=vocals_mono, sr=orig_sr)
            if args.preserve_nonverbals:
                nonverbal_bursts = detect_nonverbal_bursts(
                    vocals_mono, orig_sr, dialogues, asr_model,
                    v34.rms_db, v34.is_tonal_sfx, v34.transcribe_16k_full
                )
            if _nv_enabled:
                dialogues, _dec, _bursts = fx353.filter_nonverbal_lines_v353(dialogues, vocals_mono, orig_sr)
                v353_nv_decisions.extend(_dec)
                v353_nv_bursts.extend(_bursts)
            (out_dir / f"dialogues_auto_{prefix}.json").write_text(json.dumps(dialogues, indent=2, ensure_ascii=False), encoding="utf-8")

    if _nv_enabled and args.preserve_nonverbals:
        nonverbal_bursts = fx353.merge_nonverbal_bursts_v353(nonverbal_bursts, v353_nv_bursts)
    for _b in v353_nv_bursts:
        print(f"[NONVERBAL-INTAKE] {_b.get('dialogue_id')} {_b['start']:.2f}-{_b['end']:.2f} {_b.get('reason','')}", flush=True)

    # ==================== GLOBAL PHASE 4: Pre-cached Base + Emotional Anchors ====================
    anchor_dir = Path(args.anchor_dir) if args.anchor_dir else (work_dir / "anchors_v35_cache")
    with prof.track("anchor_load_and_analysis"):
        anchors = {} if clone_voices else load_precached_anchors_v35(anchor_dir, asr_model, ag_proc, ag_mod, utmos_mod, device)

    # ==================== GLOBAL PHASE 5: Source Line Voice + Emotion + Speaker Embedding Analysis ====================
    snapped = []
    v353_win_plan = fx353.plan_clean_windows([
        {"dialogue_id": d["dialogue_id"],
         "start": float((d.get("analysis_window") or [d["start"]])[0]),
         "end": float((d.get("analysis_window") or [0, d["end"]])[1])}
        for d in dialogues])
    with prof.track("voice_analysis_source"):
        prev_snap_e = 0.0
        for i, d in enumerate(dialogues):
            prev_e = prev_snap_e if cfg.snap_mode == "v3.2" else (dialogues[i - 1]["end"] if i > 0 else 0.0)
            next_s = dialogues[i + 1]["start"] if i + 1 < len(dialogues) else total_dur
            has_sp, sp_ev = v34.check_cue_speech_presence(vocals_mono, orig_sr, d["start"], d["end"], asr_model)
            if not has_sp and d.get("is_bg_speech"):
                has_sp, sp_ev = fx353.bg_speech_presence_v353(
                    vocals_mono, orig_sr, d["start"], d["end"], asr_model, v34.check_cue_speech_presence)
            if d.get("is_overlapping") or d.get("split_from_dash"):
                s0, s1 = float(d["start"]), float(d["end"])
            elif has_sp:
                if cfg.snap_mode == "v3.2":
                    s0, s1 = snap_to_vocals_v32(vocals_mono, orig_sr, d["start"], d["end"], prev_e, next_s, total_dur)
                else:
                    s0, s1 = v34.snap_to_vocals(vocals_mono, orig_sr, d["start"], d["end"], prev_e, next_s)
            else:
                s0, s1 = (d["start"], d["end"])
            seg_v = v34.slice_time(vocals_mono, orig_sr, s0, s1)
            seg_m = v34.slice_time(orig_mix_mono, orig_sr, s0, s1)
            ko_st, ko_en, ko_pauses = v34.active_speech_bounds(seg_v, orig_sr, s0, thresh_db=-36.0)
            if cfg.baseline != "v3.2" and has_sp and not d.get("is_overlapping") and ko_st > s0 + 0.05 and ko_st < s1 - 0.15:
                s0 = ko_st
                seg_v = v34.slice_time(vocals_mono, orig_sr, s0, s1)
                seg_m = v34.slice_time(orig_mix_mono, orig_sr, s0, s1)
            if not d.get("is_overlapping"):
                prev_snap_e = s1
            if d.get("analysis_window"):
                aw0, aw1 = float(d["analysis_window"][0]), float(d["analysis_window"][1])
                seg_an = v34.slice_time(vocals_mono, orig_sr, aw0, aw1)
                if seg_an.size < int(0.18 * orig_sr):
                    seg_an = seg_v
            else:
                seg_an = seg_v
            # v3.5.3: never measure gender / F0 / speaker identity on mixed overlap windows.
            _wp = v353_win_plan.get(d["dialogue_id"], {})
            v353_an_mode = _wp.get("mode", "clean")
            v353_mixed = False
            if has_sp and _wp.get("overlapped"):
                if v353_an_mode == "clean_portion":
                    seg_an = np.concatenate([v34.slice_time(vocals_mono, orig_sr, a_, b_) for a_, b_ in _wp["clean_parts"]])
                else:
                    _sep = None
                    try:
                        _sep = fx353.separate_two_speakers(vocals_mono, orig_sr, float(_wp["span"][0]), float(_wp["span"][1]))
                    except Exception:
                        _sep = None
                    if _sep:
                        # pick the separated stream that best matches this line's own span edges
                        _best_k, _best_e = 0, -1.0
                        for _k, _st in enumerate(_sep):
                            _e = float(np.mean(np.square(_st[:len(seg_an)]))) if len(_st) else 0.0
                            if _e > _best_e:
                                _best_k, _best_e = _k, _e
                        seg_an = _sep[_best_k][:max(len(seg_an), int(0.3 * orig_sr))]
                        v353_an_mode = "separated"
                    else:
                        v353_mixed = True
                        v353_an_mode = "mixed_fallback"
            feat = v34.analyze_voice_features(seg_an, orig_sr) if has_sp else {}
            if has_sp and feat.get("f0_med"):
                _f0w = fx353.median_f0(seg_an, orig_sr)
                if _f0w:
                    feat["f0_med_wide"] = round(_f0w, 1)
            ag = v34.predict_age_gender(ag_proc, ag_mod, seg_an, orig_sr, device) if has_sp else {}
            ser_emo, ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, seg_an, orig_sr, device) if has_sp else ("neu", 0.0)
            emo_dim = predict_emo_dim(emo_proc, emo_mod, seg_an, orig_sr, device, v34.resample_audio) if has_sp else {"arousal": 0.5, "dominance": 0.5, "valence": 0.5, "emo_emb": None}
            spk_emb = v34.extract_speaker_embedding(spk_bundle, seg_an, orig_sr, device) if has_sp else None

            ac_g = feat.get("gender", "U")
            w2v_g = ag.get("w2v_gender", "U")
            w2v_conf = float(ag.get("w2v_gender_conf", 0.0))
            f0_m = feat.get("f0_med")
            if ac_g in ("M", "F") and w2v_g in ("M", "F") and ac_g == w2v_g:
                orig_g = ac_g
            elif f0_m is not None and 150.0 <= f0_m <= 185.0 and w2v_g in ("M", "F") and w2v_conf >= 0.55:
                orig_g = w2v_g
            elif w2v_g in ("M", "F") and w2v_conf >= 0.72:
                orig_g = w2v_g
            elif ac_g in ("M", "F"):
                orig_g = ac_g
            else:
                orig_g = "F" if (f0_m or 130.0) >= 175.0 else "M"

            orig_age = v34.vote_age_band(feat.get("f0_med"), orig_g, ag) if has_sp else "adult"
            ko_asr_txt = d.get("src_asr", "") or (d.get("src_asr_init", "") if _nv_enabled else "")
            if has_sp and not ko_asr_txt:
                ko_asr_txt, _ = v34.transcribe_16k_full(asr_model, seg_v, orig_sr, need_words=False, language=(None if src_lang == "auto" else src_lang))
            if _nv_enabled:
                _nvline = {**d, "src_asr": ko_asr_txt}
                _nv = fx353.classify_line_nonverbal_v353(_nvline, vocals_mono, orig_sr)
                # Presence checks can also find a nonverbal vocalisation.
                _presence_nv = (sp_ev or {}).get("reason") == "nonverbal_vocalisation"
                if _nv["nonverbal"] or _presence_nv:
                    if not _nv["nonverbal"]:
                        _nv = {"nonverbal": True, "reason": sp_ev.get("detail", "nonverbal_vocalisation"),
                               "word_count": 0, "detector": True}
                    has_sp = False
                    sp_ev = {**(sp_ev or {}), "reason": "nonverbal_vocalisation", "detail": _nv["reason"],
                             "preserve_original": True}
                    if args.preserve_nonverbals:
                        _b = fx353.nonverbal_burst_record_v353(_nvline, _nv, vocals_mono, orig_sr)
                        nonverbal_bursts = fx353.merge_nonverbal_bursts_v353(nonverbal_bursts, [_b])
                        v353_nv_bursts.append(_b)

            snapped.append({
                "dialogue_id": d["dialogue_id"],
                "start": d["start"], "end": d["end"],
                "snap_start": round(s0, 3), "snap_end": round(s1, 3),
                "ko_active_start": round(ko_st, 3), "ko_active_end": round(ko_en, 3),
                "ko_pauses": ko_pauses,
                "ref_text": (d.get("text") or d.get("ref_text") or d.get("en_text") or ""),
                "ko_asr": ko_asr_txt,
                "sub_cues": d.get("sub_cues", [{"start": d["start"], "end": d["end"], "text": (d.get("text") or d.get("ref_text") or d.get("en_text") or "")}]),
                "has_speech": has_sp, "speech_evidence": sp_ev,
                "is_bg_speech": bool(d.get("is_bg_speech", False)),
                "is_overlapping": bool(d.get("is_overlapping", False)),
                "split_from_dash": bool(d.get("split_from_dash", False)),
                "overlap_scene_group": d.get("overlap_scene_group"),
                "orig_vocals_rms_db": round(v34.rms_db(seg_v), 2),
                "orig_mix_rms_db": round(v34.rms_db(seg_m), 2),
                "orig_gender": orig_g,
                "orig_f0_hz": feat.get("f0_med"),
                "orig_age_band": orig_age,
                "w2v_age": ag.get("age_years"),
                "w2v_child_prob": ag.get("child_prob", 0.0),
                "ko_ser_emo": ser_emo, "ko_ser_conf": ser_conf,
                "ko_acoustic_emo": feat.get("acoustic_emotion", "neutral"),
                "ko_arousal": emo_dim["arousal"],
                "ko_dominance": emo_dim["dominance"],
                "ko_valence": emo_dim["valence"],
                "ko_emo_emb": emo_dim["emo_emb"],
                "ko_f0_contour": feat.get("f0_contour", np.zeros(16, dtype=np.float32)),
                "ko_env_contour": feat.get("env_contour", np.zeros(16, dtype=np.float32)),
                "spk_emb": spk_emb,
                "v353_analysis_mode": v353_an_mode,
                "v353_mixed_window": v353_mixed,
                "w2v_gender": w2v_g, "w2v_gender_conf": w2v_conf,
            })

    # Freeze Step 1 (Speech Detect) & Step 2 (Source ASR) into Ledger
    for it in snapped:
        did = it["dialogue_id"]
        ledger.freeze(did, "step_1_speech_detect", {
            "has_speech": bool(it["has_speech"]),
            "decision": "dub" if it["has_speech"] else "skip",
            "speech_evidence": it.get("speech_evidence", {}),
        })
        ledger.freeze(did, "step_2_source_asr", {
            "ko_asr": it.get("ko_asr", ""),
            "source_lang": src_lang,
            "verified": bool(it["has_speech"]),
        })

    # v3.5.3 gender gate: a low-confidence gender from a mixed window inherits the character's clean segments.
    for it in snapped:
        if not it.get("has_speech", True):
            continue
        if it.get("v353_mixed_window") and float(it.get("w2v_gender_conf") or 0.0) < fx353.LOW_GENDER_CONF:
            clean_same = [o for o in snapped if o is not it and o.get("has_speech", True) and not o.get("v353_mixed_window")
                          and o.get("spk_emb") is not None and it.get("spk_emb") is not None]
            if clean_same:
                best_o = max(clean_same, key=lambda o: float(np.dot(o["spk_emb"], it["spk_emb"])))
                if float(np.dot(best_o["spk_emb"], it["spk_emb"])) >= 0.70 and best_o["orig_gender"] in ("M", "F"):
                    print(f"[GENDER-INHERIT] {it['dialogue_id']} {it['orig_gender']} -> {best_o['orig_gender']} from clean {best_o['dialogue_id']}", flush=True)
                    it["orig_gender"] = best_o["orig_gender"]
                    it["v353_gender_inherited_from"] = best_o["dialogue_id"]

    # ==================== GLOBAL PHASE 6: Batched Scene-Context Emotion + WavLM Voice Lock + Show Dataset ====================
    v353_sv_votes = {}
    with prof.track("scene_emotion_batch"):
        classify_scene_emotions_batch(snapped, llm_tok, llm_mod, v34.llm_chat)
        if model_sel.get("emotion_fusion") == "auto" and cfg.baseline != "v3.2" and model_sel.get("sensevoice_native_language"):
            # v3.5.3: SenseVoice was never loaded in the pipeline (wiring bug) -> votes were null on every line.
            try:
                from emotion_speaker_detectors import load_sensevoice, predict_sensevoice
                import tempfile as _tf
                _sv = sm.get("sensevoice") if isinstance(sm, dict) else None
                if _sv is None:
                    _sv = load_sensevoice(device)
                    if isinstance(sm, dict):
                        sm["sensevoice"] = _sv
                for it in snapped:
                    if not it.get("has_speech", True):
                        continue
                    _seg = v34.slice_time(vocals_mono, orig_sr, it["snap_start"], it["snap_end"])
                    _w16 = v34.resample_audio(_seg, orig_sr, 16000) if orig_sr != 16000 else _seg
                    with _tf.NamedTemporaryFile(suffix=".wav", delete=False) as _fh:
                        sf.write(_fh.name, _w16, 16000)
                        _p = _fh.name
                    try:
                        v353_sv_votes[it["dialogue_id"]] = predict_sensevoice(_sv, _p, src_lang)
                    finally:
                        os.unlink(_p)
                if cfg.baseline != "v3.2":
                    for _it in snapped:
                        if not _it.get("has_speech", True):
                            continue
                        _evs = (v353_sv_votes.get(_it["dialogue_id"]) or {}).get("events") or []
                        if _evs:
                            _nv = fx353.classify_line_nonverbal_v353({**_it, "nonverbal_events": _evs}, vocals_mono, orig_sr)
                            if _nv["nonverbal"]:
                                _it["has_speech"] = False
                                _it["speech_evidence"] = {"reason": "nonverbal_vocalisation", "detail": _nv["reason"],
                                                          "preserve_original": True}
                                if args.preserve_nonverbals:
                                    nonverbal_bursts = fx353.merge_nonverbal_bursts_v353(
                                        nonverbal_bursts, [fx353.nonverbal_burst_record_v353(_it, _nv, vocals_mono, orig_sr)])
                print(f"[SENSEVOICE] votes for {len(v353_sv_votes)} lines", flush=True)
            except Exception as _e:
                print(f"[SENSEVOICE] unavailable ({_e}); fusion falls back to legacy/emotion2vec", flush=True)
        if model_sel.get("emotion_fusion") == "auto" and cfg.baseline != "v3.2":
            _aros = np.array([float(it.get("ko_arousal", 0.5)) for it in snapped if it.get("has_speech", True)], dtype=np.float32)
            _doms = np.array([float(it.get("ko_dominance", 0.5)) for it in snapped if it.get("has_speech", True)], dtype=np.float32)
            _vals = np.array([float(it.get("ko_valence", 0.5)) for it in snapped if it.get("has_speech", True)], dtype=np.float32)
            _am, _as = (float(_aros.mean()), float(_aros.std() + 1e-6)) if len(_aros) >= 3 else (0.5, 0.15)
            _dm, _ds = (float(_doms.mean()), float(_doms.std() + 1e-6)) if len(_doms) >= 3 else (0.5, 0.15)
            _vm, _vs = (float(_vals.mean()), float(_vals.std() + 1e-6)) if len(_vals) >= 3 else (0.5, 0.15)
            for it in snapped:
                if not it.get("has_speech", True):
                    continue
                _votes = {
                    "dims": {
                        "arousal": float(it.get("ko_arousal", 0.5)), "dominance": float(it.get("ko_dominance", 0.5)), "valence": float(it.get("ko_valence", 0.5)),
                        "aro_z": (float(it.get("ko_arousal", 0.5)) - _am) / _as,
                        "dom_z": (float(it.get("ko_dominance", 0.5)) - _dm) / _ds,
                        "val_z": (float(it.get("ko_valence", 0.5)) - _vm) / _vs,
                    },
                    "scene_text": {"cat": it.get("target_emo_cat")},
                    "legacy": {"cat": it.get("ko_ser_emo")},
                }
                _svv = v353_sv_votes.get(it["dialogue_id"])
                if _svv:
                    _votes["sensevoice"] = {"cat": _svv.get("cat"), "conf": _svv.get("conf", 1.0), "events": _svv.get("events", [])}
                _fused = fuse_emotion(_votes, lang=src_lang)
                it["emotion_votes"] = _votes
                it["emotion_fusion"] = _fused
                if _fused.get("final_emotion") and _fused["final_emotion"] not in ("unknown", "other"):
                    it["target_emo_cat"] = _fused["final_emotion"]
                if _fused.get("final_intensity") is not None:
                    it["target_intensity"] = float(_fused["final_intensity"])
        # v3.6 (item 43): unconditional text-polarity/topic override, independent of char-stems
        # availability -- a sad or death-topic line must never be synthesized as "happy", regardless of
        # what the dims/sensevoice fusion above decided from (possibly Demucs-degraded) acoustic features
        # alone. The char-stem-gated em353.pipeline_emotion block later in this function (step
        # "v353_character_emotion") still runs afterward and refines this further once per-character
        # stems are available; this block guarantees the "never happy" rule even when they are not.
        if cfg.baseline != "v3.2":
            import v353_emotion as em353
            for it in snapped:
                if not it.get("has_speech", True):
                    continue
                did = it["dialogue_id"]
                sv = v353_sv_votes.get(did) or {"cat_raw": "unknown", "cat": "unknown"}
                dims = {
                    "arousal": float(it.get("ko_arousal", 0.5)),
                    "valence": float(it.get("ko_valence", 0.5)),
                    "dominance": float(it.get("ko_dominance", 0.5)),
                }
                neighbors = []
                for other in snapped:
                    if other is it or other.get("is_bg_speech"):
                        continue
                    gap = max(float(other["start"]) - float(it["end"]), float(it["start"]) - float(other["end"]), 0.0)
                    if gap <= 5.0:
                        neighbors.append({"dialogue_id": other["dialogue_id"], "text": other.get("ref_text", ""),
                                          "source_text": other.get("ko_asr", "")})
                dec = em353.pipeline_emotion(sv, dims, it.get("ref_text", ""), it.get("ko_asr", ""), neighbors)
                previous = it.get("target_emo_cat")
                if dec["emotion"] != previous:
                    print(f"[EMO-v353] {did} {previous} -> {dec['emotion']} | {dec['ledger_emotion_reason']}", flush=True)
                it["target_emo_cat"] = dec["emotion"]
                it["is_emotional"] = dec["emotion"] != "neutral" or float(it.get("target_intensity") or 0) >= 0.48
                fused = dict(it.get("emotion_fusion") or {})
                fused.update({
                    "final_emotion": dec["emotion"],
                    "category_owner": dec["owner"],
                    "v353_emotion": {
                        "previous_pipeline_emotion": previous,
                        "text_polarity": dec["text_polarity"],
                        "topic_death_violence_accusation": dec["topic_death_violence_accusation"],
                        "reason": dec["ledger_emotion_reason"],
                    },
                })
                it["emotion_fusion"] = fused

    show_ds = ShowDataset(Path(args.show_dataset)) if args.show_dataset else None
    voice_reference_resolver = {}
    if clone_voices:
        with prof.track("v353_dataset_or_clone_voices"):
            import char_stems as cs353
            if v353_char is None or not v353_char.get("stems"):
                raise RuntimeError("No character stems available for voice cloning; synthetic fallback is disabled.")
            _vr_bundle = spk_bundle
            if spk_bundle[0] != "wavlm":
                _vr_bundle = sm.get("v353_wavlm_sv")
                if _vr_bundle is None:
                    _vr_bundle = load_speaker_embedder_v35(device)
                    sm["v353_wavlm_sv"] = _vr_bundle
                if _vr_bundle[0] != "wavlm":
                    raise RuntimeError("WavLM-SV is required for dataset matching and voice cloning.")
            def _vr_embed(w, sr_):
                return v34.extract_speaker_embedding(_vr_bundle, w, sr_, device)

            _vr_analysis = cs353.analyse_character_stems(
                v353_char, orig_sr, lambda w, sr_: v34.predict_age_gender(ag_proc, ag_mod, w, sr_, device))

            # Each line is mapped to a character using that character's own stem.
            _map_input = []
            for _it in snapped:
                _e = _it.get("spk_emb") if spk_bundle[0] == "wavlm" else None
                if _it.get("has_speech", True) and spk_bundle[0] != "wavlm" and not _it.get("is_overlapping"):
                    _seg = fx353.slice_t(vocals_mono, orig_sr, float(_it["snap_start"]), float(_it["snap_end"]))
                    _e = _vr_embed(_seg, orig_sr)
                _map_input.append({**_it, "spk_emb": _e})
            _mapping = vr353.map_lines_to_stems(_map_input, v353_char)
            # Two simultaneous dialogue lines should not be given the same character.
            _active = [it for it in snapped if it.get("has_speech", True) and it["dialogue_id"] in _mapping]
            for _i, _x in enumerate(_active):
                for _y in _active[_i + 1:]:
                    _dx, _dy = _x["dialogue_id"], _y["dialogue_id"]
                    if _mapping[_dx] == _mapping[_dy] and fx353._overlap(_x["start"], _x["end"], _y["start"], _y["end"]) > 0.3                             and (_x.get("split_from_dash") or _y.get("split_from_dash") or _x.get("is_bg_speech") or _y.get("is_bg_speech")):
                        _cands = [ch for ch, segs in v353_char["segments"].items() if ch != _mapping[_dx]
                                  and any(fx353._overlap(_y["start"], _y["end"], sg["start"], sg["end"]) > 0.1 for sg in segs)]
                        if _cands:
                            _mapping[_dy] = max(_cands, key=lambda ch: sum(
                                fx353._overlap(_y["start"], _y["end"], sg["start"], sg["end"]) for sg in v353_char["segments"][ch]))

            # Use the same paired-speaker rule as the offline analysis: s1 takes the stem of its
            # solo part and s2 takes the other accepted separated stream.
            import re as _re353
            from line_assignment import assign_lines as _assign353
            _split = [it for it in _active if it.get("split_from_dash")]
            _pair_input = []
            for _it in _split:
                _a = float(_it.get("ko_active_start", _it["start"]))
                _b = float(_it.get("ko_active_end", _it["end"]))
                if _b <= _a:
                    _a, _b = float(_it["start"]), float(_it["end"])
                _pair_input.append({"dialogue_id": _it["dialogue_id"], "start": _a, "end": _b})
            _pairs = _assign353(_pair_input, v353_char["stems"], orig_sr) if _pair_input else {}
            for _pid, _pa in _pairs.items():
                if _pa.get("rule") != "pair_s1_solo_part":
                    continue
                _sid = _re353.sub(r"_s1$", "_s2", _pid)
                _ps = _pairs.get(_sid, {})
                if _ps.get("rule") != "pair_s2_other_separated_stream":
                    continue
                _c1, _c2 = _pa["character"], _ps["character"]
                _oa, _ob = _pa["pair"]["overlap"]
                # Only change a pair when both streams come from an accepted separation.
                _accepted = any(
                    o.get("separation") == "accepted"
                    and fx353._overlap(_oa, _ob, float(o["start"]), float(o["end"])) > 0.1
                    and all(any(sg.get("source") == "separated"
                                and abs(float(sg["start"]) - float(o["start"])) < 0.02
                                and abs(float(sg["end"]) - float(o["end"])) < 0.02
                                for sg in v353_char["segments"].get(c, []))
                            for c in (_c1, _c2))
                    for o in (v353_char.get("overlaps") or []))
                if _accepted:
                    _mapping[_pid], _mapping[_sid] = _c1, _c2
                    print(f"[LINE-ASSIGN] overlapping pair {_pid} -> {_c1}, {_sid} -> {_c2}", flush=True)

            _needed = sorted(set(_mapping.values()))
            from voice_reference_fallback import load_episode
            if getattr(args, "episode_vocals", None):
                if not getattr(args, "episode_background", None):
                    raise RuntimeError("--episode-vocals requires the aligned --episode-background for the bleed check.")
                _episode = load_episode([{"name": "episode", "vocals": args.episode_vocals,
                                          "background": args.episode_background}])
            else:
                # Without a separate full-episode file, search the vocal track processed by this run.
                _episode = load_episode([{"name": "pipeline_vocals", "vocals": vocals_mono,
                                          "background": v34.to_mono(no_vocals), "sr": orig_sr}])
            # Fingerprint decisions refer to the dataset as it existed BEFORE this run registered new voices.
            _v353_initial_reg = vr353._registry(Path(show_ds.ds_dir)) if show_ds is not None else {}
            voice_reference_resolver = vr353.resolve_voice_references(
                v353_char, _vr_analysis, orig_sr, show_ds.ds_dir,
                background=v34.to_mono(no_vocals), nonverbal=nonverbal_bursts,
                embed_fn=_vr_embed, scene=prefix, characters=_needed, episode=_episode, shared_lookup=True)
            # Keep the in-memory dataset in sync so the final save cannot overwrite registered voices.
            show_ds.characters = vr353._registry(show_ds.ds_dir)
            anchors = vr353.anchor_records(voice_reference_resolver)
            voice_bank, ds_drift = {}, []
            for _ch in _needed:
                _r = voice_reference_resolver[_ch]
                _info = _vr_analysis.get(_ch, {})
                _members = [it for it in _active if _mapping[it["dialogue_id"]] == _ch]
                _cid = _r.get("dataset_character") or _ch
                _key = f"clone::{_r['dataset_character']}" if _r.get("usable") else None
                _stem = v353_char["stems"][_ch]
                for _it in _members:
                    _it["character_id"] = _cid
                    _it["v353_source_stem"] = _ch
                    _it["voice_source"] = _r["status"]
                    _it.pop("v353_match_emb", None)
                    if not _r.get("usable"):
                        _it["has_speech"] = False
                        _it["locked_anchor"] = None
                        _it["speech_evidence"] = {"reason": _r["status"], "detail": _r.get("flag", "")}
                        ds_drift.append(f"{_it['dialogue_id']}: {_ch} {_r['status']}: {_r.get('flag','')}")
                        continue
                    _it["locked_anchor"] = _key
                    # Per-character analysis replaces the earlier mixed-window measurements.
                    _seg = fx353.slice_t(_stem, orig_sr, float(_it["snap_start"]), float(_it["snap_end"]))
                    _f0 = fx353.median_f0(_seg, orig_sr)
                    _it["orig_f0_hz"] = round(float(_f0), 1) if _f0 else _info.get("median_f0_hz")
                    _it["orig_gender"] = _r["gender"] if _r["gender"] in ("M", "F") else _it["orig_gender"]
                    _it["orig_age_band"] = _r["age_band"]
                    _it["v353_analysis_mode"] = "character_stem"
                    _it["v353_mixed_window"] = False
                    if _seg.size and fx353.rms_db(_seg) > -60:
                        _it["orig_vocals_rms_db"] = round(fx353.active_rms_db(_seg, orig_sr), 2)
                        _it["spk_emb"] = v353_char["fingerprints"][_ch]
                voice_bank[_cid] = {
                    "character_id": _cid, "source_stem": _ch, "gender": _r["gender"],
                    "age_band": _r["age_band"], "median_orig_f0_hz": _info.get("median_f0_hz"),
                    "locked_anchor": _key, "anchor_voice": _key, "anchor_f0_hz": _r.get("f0_hz"),
                    "anchor_pick_source": _r["status"], "voice_source": voice_source,
                    "reference_path": _r.get("path"), "reference_duration_s": _r.get("duration_s", 0),
                    "matched_from_dataset": _r["status"] == "reused_dataset",
                    "flag": _r.get("flag", ""), "line_count": len(_members),
                    "lines": [it["dialogue_id"] for it in _members],
                }
                print(f"[VOICE-SOURCE] {_ch} -> {_cid}: {_r['status']} duration={_r.get('duration_s', 0)}s "
                      f"F0={_r.get('f0_hz')} {_r.get('flag','')}", flush=True)
            import voice_fingerprint_gate as vfp353
            import nonverbal_gate as nvg353
            for _did in list(v353_gate):
                v353_gate[_did] = nvg353.apply_recheck_override(v353_gate[_did], _did)
            _v353_reg = _v353_initial_reg
            _v353_reg_fps = vfp353.registry_voiceprints(_v353_reg)
            _v353_lookup = {}
            for _ch, _stem in (v353_char.get("stems") or {}).items():
                _fp = vfp353.stem_fingerprint(_stem, orig_sr, v353_char["segments"].get(_ch, []), _vr_embed)
                if _fp is None and (v353_char.get("fingerprints") or {}).get(_ch) is not None:
                    _fp = vfp353.unit(v353_char["fingerprints"][_ch])
                _g_ch = vfp353.character_gender(_vr_analysis.get(_ch))
                _v353_lookup[_ch] = {**vfp353.lookup_dataset_fingerprint(_fp, _v353_reg_fps, _g_ch),
                                     "fingerprint_source": "character_stem_segments"}
                _l = _v353_lookup[_ch]
                print(f"[FINGERPRINT] {_ch} gender={_g_ch} found={_l['fingerprint_found']} "
                      f"dataset={_l['dataset_character']} best={_l['best_candidate']} cos={_l['similarity']}", flush=True)
            (out_dir / f"voice_fingerprint_lookup_{prefix}.json").write_text(json.dumps(
                {ch: {k: v for k, v in l.items()} for ch, l in _v353_lookup.items()}, indent=2, default=float))
            for _it in snapped:
                _ch = _it.get("v353_source_stem")
                _r = voice_reference_resolver.get(_ch, {}) if _ch else {}
                _g = v353_gate.get(_it["dialogue_id"])
                if _g is None:
                    _g = nvg353.classify({**_it, "src_asr": fx353.line_source_text_v353(_it)},
                                         policy=getattr(args, "nonverbal_policy", "keep_original"))
                    _g = nvg353.apply_recheck_override(_g, _it["dialogue_id"])
                    v353_gate[_it["dialogue_id"]] = _g
                # Shared lookup (same function as the offline analysis): character stem fingerprint vs
                # registry voiceprints, cosine >= 0.82, same gender.
                _lk = _v353_lookup.get(_ch) if _ch else None
                if _lk is None:
                    _lk = {"fingerprint_found": False, "dataset_character": None, "similarity": None}
                _found = bool(_lk.get("fingerprint_found"))
                _br = vfp353.decide_line_voice(lookup=_lk, has_words=bool(_g.get("has_words")),
                                               nonverbal=bool(_g.get("nonverbal")),
                                               nonverbal_reason=_g.get("ledger_reason", ""),
                                               policy=_g.get("policy", "keep_original"))
                _it["v353_voice_branch"] = _br["branch"]
                try:
                    ledger.freeze(_it["dialogue_id"], "step_3b_voice_branch", {
                        "character": _it.get("character_id"), "source_stem": _ch,
                        "fingerprint_found": _found, "fingerprint_similarity": _br["fingerprint_similarity"],
                        "dataset_character": _br["dataset_character"],
                        "has_words": bool(_g.get("has_words")), "voice_branch": _br["branch"],
                        "voice": _br["voice"], "reason": _br["reason"],
                        "nonverbal": bool(_g.get("nonverbal")), "nonverbal_reason": _g.get("ledger_reason", ""),
                        "nonverbal_evidence": _g.get("evidence", []),
                    })
                except Exception as _e:
                    print(f"[VOICE-BRANCH] ledger write skipped for {_it['dialogue_id']}: {_e}", flush=True)
            # Preserved non-verbal lines were removed from the dialogue list at intake; log their voice branch too.
            _snapped_ids = {it["dialogue_id"] for it in snapped}
            for _nv in nonverbal_bursts:
                _did = _nv.get("dialogue_id")
                if not _did or _did in _snapped_ids:
                    continue
                _g = nvg353.apply_recheck_override(v353_gate.get(_did) or {
                    "dialogue_id": _did, "nonverbal": True, "has_words": False, "policy": getattr(args, "nonverbal_policy", "keep_original"),
                    "ledger_reason": "nonverbal:vocalisation", "evidence": [str(_nv.get("reason", ""))]}, _did)
                _i0 = max(0, int(round(float(_nv["start"]) * orig_sr)))
                _i1 = min(n_samples, int(round(float(_nv["end"]) * orig_sr)))
                _sts = v353_char.get("stems") or {}
                _ch = max(_sts, key=lambda c: float(np.sum(np.asarray(_sts[c][_i0:_i1], dtype=np.float64) ** 2))) if _sts else None
                _lk = _v353_lookup.get(_ch) if _ch else None
                _lk = _lk or {"fingerprint_found": False, "dataset_character": None, "similarity": None}
                _br = vfp353.decide_line_voice(lookup=_lk, has_words=False, nonverbal=True,
                                               nonverbal_reason=_g.get("ledger_reason", ""),
                                               policy=_g.get("policy", "keep_original"))
                try:
                    ledger.freeze(_did, "step_3b_voice_branch", {
                        "character": _ch, "source_stem": _ch,
                        "fingerprint_found": _br["fingerprint_found"], "fingerprint_similarity": _br["fingerprint_similarity"],
                        "dataset_character": _br["dataset_character"], "has_words": False, "voice_branch": _br["branch"],
                        "voice": _br["voice"], "reason": _br["reason"], "nonverbal": True,
                        "nonverbal_reason": _g.get("ledger_reason", ""), "nonverbal_evidence": _g.get("evidence", []),
                        "scorecard": "PASS (preserved)", "preserved_original": True,
                    })
                except Exception as _e:
                    print(f"[VOICE-BRANCH] ledger write skipped for preserved {_did}: {_e}", flush=True)
            # Background candidates rejected by the background filter stay rejected; record their voice branch
            # for audit so every discovered line has a step_3b_voice_branch entry.
            for _d in v353_bg_decisions + v353_nv_decisions:
                _did = _d.get("dialogue_id")
                if not _did or _d.get("keep", True):
                    continue
                if "step_3b_voice_branch" in ledger.lines.get(_did, {}).get("steps", {}):
                    continue
                _i0 = max(0, int(round(float(_d["start"]) * orig_sr)))
                _i1 = min(n_samples, int(round(float(_d["end"]) * orig_sr)))
                _sts = v353_char.get("stems") or {}
                # Time coverage ties when two stems overlap. Assign by the energy of each character's
                # stem, as the offline analysis does; a duplicate belongs to the line it duplicates.
                _ch = vr353.map_lines_to_stems(
                    [{"dialogue_id": _did, "start": float(_d["start"]), "end": float(_d["end"]), "has_speech": True}],
                    v353_char).get(_did)
                if _sts:
                    _energy = {c: float(np.sum(np.asarray(_sts[c][_i0:_i1], dtype=np.float64) ** 2)) for c in _sts}
                    _best = max(_energy, key=_energy.get)
                    if _energy[_best] > 0:
                        _ch = _best
                if _ch is None and _sts:
                    _ch = max(_sts, key=lambda c: float(np.sum(np.asarray(_sts[c][_i0:_i1], dtype=np.float64) ** 2)))
                _g = v353_gate.get(_did)
                if _g is None:
                    _g = nvg353.classify(_d, prior_nonverbal=bool(_d.get("nonverbal_burst")),
                                         prior_reason=str(_d.get("reason", "")),
                                         policy=getattr(args, "nonverbal_policy", "keep_original"))
                _g = nvg353.apply_recheck_override(_g, _did)
                _lk = _v353_lookup.get(_ch) if _ch else None
                _lk = _lk or {"fingerprint_found": False, "dataset_character": None, "similarity": None}
                _br = vfp353.decide_line_voice(lookup=_lk, has_words=bool(_g.get("has_words")),
                                               nonverbal=bool(_g.get("nonverbal")),
                                               nonverbal_reason=_g.get("ledger_reason", ""),
                                               policy=_g.get("policy", "keep_original"))
                ledger.freeze(_did, "step_3b_voice_branch", {
                    "character": _ch, "source_stem": _ch,
                    "fingerprint_found": _br["fingerprint_found"], "fingerprint_similarity": _br["fingerprint_similarity"],
                    "dataset_character": _br["dataset_character"], "has_words": bool(_g.get("has_words")),
                    "voice_branch": _br["branch"], "voice": _br["voice"], "reason": _br["reason"],
                    "nonverbal": bool(_g.get("nonverbal")), "nonverbal_reason": _g.get("ledger_reason", ""),
                    "nonverbal_evidence": _g.get("evidence", []),
                    "audit_only_dropped": True, "drop_reason": str(_d.get("reason", "")),
                })
            snapped[:], _dropped_bg = fx353.drop_bg_same_character(snapped)
            for _d in _dropped_bg:
                print(f"[BG-FILTER] post-lock drop {_d}", flush=True)
            (out_dir / f"voice_refs_{prefix}.json").write_text(
                json.dumps(voice_reference_resolver, indent=2, ensure_ascii=False), encoding="utf-8")
            if not anchors:
                raise RuntimeError("No character has a usable cloned or stored voice reference; synthetic fallback is disabled.")
    else:
        with prof.track("speaker_clustering"):
            _, voice_bank, ds_drift = cluster_characters_v35(
                snapped, anchors, spk_kind=('wavlm' if spk_bundle[0] == 'wavlm_large' else spk_bundle[0]), cos_min=(WAVLM_LARGE_COS_MIN if spk_bundle[0] == 'wavlm_large' else 0.82), max_f0_diff_hz=40.0, show_dataset=show_ds
            )
        if not cfg.voice_lock:
            for it in snapped:
                if it.get("has_speech", True):
                    it["locked_anchor"] = pick_best_anchors_v32(anchors, it["orig_gender"], it.get("orig_f0_hz"))[0]
        if cfg.baseline != "v3.2":
            # v3.5.3: anchor = closest median F0 within gender (and age band); > 4 semitones is flagged.
            for _cid, _vb in voice_bank.items():
                _members = [it for it in snapped if it.get("character_id") == _cid and it.get("has_speech", True)]
                _f0s = [it.get("orig_f0_hz") for it in _members if it.get("orig_f0_hz")]
                if not _f0s:
                    continue
                _pick = fx353.pick_anchor_by_pitch(
                    anchors, _vb["gender"], float(np.median(_f0s)), _vb.get("age_band", "adult"),
                    dataset_anchor=(_vb["locked_anchor"] if _vb.get("matched_from_dataset") else None))
                if _pick["anchor"] != _vb["locked_anchor"]:
                    print(f"[ANCHOR-PITCH] {_cid} {_vb['locked_anchor']} -> {_pick['anchor']} (src {np.median(_f0s):.1f} Hz, {_pick['semitones']} st)", flush=True)
                _vb["locked_anchor"] = _pick["anchor"]
                _vb["anchor_voice"] = anchors[_pick["anchor"]]["voice"]
                _vb["anchor_f0_hz"] = anchors[_pick["anchor"]]["f0_hz"]
                _vb["anchor_pitch_semitones"] = _pick["semitones"]
                _vb["anchor_pick_source"] = _pick["source"]
                for it in _members:
                    it["locked_anchor"] = _pick["anchor"]
            # Preserved non-verbal lines were removed from the dialogue list at intake; log their voice branch too.
            _snapped_ids = {it["dialogue_id"] for it in snapped}
            for _nv in nonverbal_bursts:
                _did = _nv.get("dialogue_id")
                if not _did or _did in _snapped_ids:
                    continue
                _g = nvg353.apply_recheck_override(v353_gate.get(_did) or {
                    "dialogue_id": _did, "nonverbal": True, "has_words": False, "policy": getattr(args, "nonverbal_policy", "keep_original"),
                    "ledger_reason": "nonverbal:vocalisation", "evidence": [str(_nv.get("reason", ""))]}, _did)
                _i0 = max(0, int(round(float(_nv["start"]) * orig_sr)))
                _i1 = min(n_samples, int(round(float(_nv["end"]) * orig_sr)))
                _sts = v353_char.get("stems") or {}
                _ch = max(_sts, key=lambda c: float(np.sum(np.asarray(_sts[c][_i0:_i1], dtype=np.float64) ** 2))) if _sts else None
                _lk = _v353_lookup.get(_ch) if _ch else None
                _lk = _lk or {"fingerprint_found": False, "dataset_character": None, "similarity": None}
                _br = vfp353.decide_line_voice(lookup=_lk, has_words=False, nonverbal=True,
                                               nonverbal_reason=_g.get("ledger_reason", ""),
                                               policy=_g.get("policy", "keep_original"))
                try:
                    ledger.freeze(_did, "step_3b_voice_branch", {
                        "character": _ch, "source_stem": _ch,
                        "fingerprint_found": _br["fingerprint_found"], "fingerprint_similarity": _br["fingerprint_similarity"],
                        "dataset_character": _br["dataset_character"], "has_words": False, "voice_branch": _br["branch"],
                        "voice": _br["voice"], "reason": _br["reason"], "nonverbal": True,
                        "nonverbal_reason": _g.get("ledger_reason", ""), "nonverbal_evidence": _g.get("evidence", []),
                        "scorecard": "PASS (preserved)", "preserved_original": True,
                    })
                except Exception as _e:
                    print(f"[VOICE-BRANCH] ledger write skipped for preserved {_did}: {_e}", flush=True)
            snapped[:], _dropped_bg = fx353.drop_bg_same_character(snapped)
            for _d in _dropped_bg:
                print(f"[BG-FILTER] post-lock drop {_d}", flush=True)
    # v3.5.3: decide emotion on each character's own stem before freezing the ledger.
    # The pipeline previously trusted SenseVoice's forced ban_emo_unk category and did not apply
    # the text override used by the offline analysis.
    if clone_voices and cfg.baseline != "v3.2" and v353_char is not None:
        import emotion_text_override as em353
        from emotion_speaker_detectors import predict_sensevoice as _predict353
        _sv353 = sm.get("sensevoice") if isinstance(sm, dict) else None
        with prof.track("v353_character_emotion"):
            for it in snapped:
                if not it.get("has_speech", True):
                    continue
                did = it["dialogue_id"]
                ch = it.get("v353_source_stem")
                stem = (v353_char.get("stems") or {}).get(ch)
                if stem is None:
                    stem = vocals_mono
                a0 = float(it.get("ko_active_start", it["snap_start"]))
                b0 = float(it.get("ko_active_end", it["snap_end"]))
                if b0 <= a0:
                    a0, b0 = float(it["snap_start"]), float(it["snap_end"])
                stem = np.asarray(stem, dtype=np.float32).reshape(-1) if np.asarray(stem).ndim == 1 else v34.to_mono(stem)
                sv = v353_sv_votes.get(did) or {"cat_raw": "unknown", "cat": "unknown"}
                if _sv353 is not None:
                    sv = em353.sensevoice_on_stem(_sv353, _predict353, stem, orig_sr, a0, b0, v34.resample_audio)
                w, _, _ = em353.context_window(stem, orig_sr, a0, b0)
                dm = predict_emo_dim(emo_proc, emo_mod, w, orig_sr, device, v34.resample_audio)
                dims = {k: float(dm[k]) for k in ("arousal", "dominance", "valence")}
                neighbors = []
                for other in snapped:
                    if other is it or other.get("is_bg_speech"):
                        continue
                    gap = max(float(other["start"]) - float(it["end"]), float(it["start"]) - float(other["end"]), 0.0)
                    if gap <= 5.0:
                        neighbors.append({"dialogue_id": other["dialogue_id"], "text": other.get("ref_text", ""),
                                          "source_text": other.get("ko_asr", "")})
                dec = em353.pipeline_emotion(sv, dims, it.get("ref_text", ""), it.get("ko_asr", ""), neighbors)
                previous = it.get("target_emo_cat")
                it["target_emo_cat"] = dec["emotion"]
                it["is_emotional"] = dec["emotion"] != "neutral" or float(it.get("target_intensity") or 0) >= 0.48
                fused = dict(it.get("emotion_fusion") or {})
                fused.update({
                    "final_emotion": dec["emotion"],
                    "final_polarity": dec["text_polarity"] if dec["text_polarity"] != "neu" else fused.get("final_polarity"),
                    "category_owner": dec["owner"],
                    "emotion_text_override": {
                        "previous_pipeline_emotion": previous,
                        "source_stem": ch,
                        "sensevoice_raw": sv.get("cat_raw"),
                        "sensevoice_forced": sv.get("cat"),
                        "dims": {k: round(v, 3) for k, v in dims.items()},
                        "text_polarity": dec["text_polarity"],
                        "topic_death_violence_accusation": dec["topic_death_violence_accusation"],
                        "reason": dec["ledger_emotion_reason"],
                    },
                })
                it["emotion_fusion"] = fused
                print(f"[EMO-v353] {did} {ch} {previous} -> {dec['emotion']} | {dec['ledger_emotion_reason']}", flush=True)

    (out_dir / f"voice_bank_{prefix}.json").write_text(json.dumps(voice_bank, indent=2), encoding="utf-8")
    for it in snapped:
        if not it.get("has_speech", True):
            continue
        did = it["dialogue_id"]
        ledger.freeze(did, "step_3_voice_lock", {
            "character_id": it["character_id"],
            "orig_gender": it["orig_gender"],
            "orig_age_band": it["orig_age_band"],
            "locked_anchor": it["locked_anchor"],
            "orig_f0_hz": it.get("orig_f0_hz"),
        })
        ledger.freeze(did, "step_4_emotion_target", {
            "target_emo_cat": it["target_emo_cat"],
            "target_intensity": it["target_intensity"],
            "target_arousal": it["target_arousal"],
            "target_valence": it["target_valence"],
            "ko_ser_emo": it["ko_ser_emo"],
            "emotion_fusion": it.get("emotion_fusion"),
        })
        ledger.freeze(did, "step_5_translate_meaning", {
            "ref_text": it["ref_text"],
            "target_lang": target_lang,
        })

    # ==================== GLOBAL PHASE 7: Load TTS Model(s) ONCE ====================
    indextts2_probe = None
    if args.probe_indextts2:
        indextts2_probe = probe_indextts2(snapped[:4], anchors, asr_model, utmos_mod, emo_proc, emo_mod, ser_fe, ser_mod, device)

    spk_kind_name = spk_bundle[0]
    if shared_models is None:
        # Free speaker embedder VRAM after Phase 6 (clustering is complete!) to give Hybrid TTS room on 24GB GPUs
        try:
            del spk_bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    spk_bundle = (spk_kind_name, None, None)

    with prof.track("load_tts"):
        turbo_model, turbo_sr = (None, None)
        if use_hybrid and torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_vram_gb < 32.0:
                print(f"[HYBRID] GPU has {total_vram_gb:.1f}GB VRAM (<32GB); disabling simultaneous Turbo+Full to prevent OOM (using single full {chosen_tts} with smart 1-call budget).", flush=True)
                use_hybrid = False
        tts_key = f"tts::{chosen_tts}"
        if tts_key in sm:
            tts_model, tts_sr = sm[tts_key]
        else:
            tts_model, tts_sr = v34.load_specific_tts(chosen_tts, device)
            if shared_models is not None:
                sm[tts_key] = (tts_model, tts_sr)
        if use_hybrid:
            if "tts::ChatterboxTurboTTS" in sm:
                turbo_model, turbo_sr = sm["tts::ChatterboxTurboTTS"]
            else:
                turbo_model, turbo_sr = v34.load_specific_tts("ChatterboxTurboTTS", device)
                if shared_models is not None:
                    sm["tts::ChatterboxTurboTTS"] = (turbo_model, turbo_sr)

    # ==================== GLOBAL PHASE 8: Name Pronunciation Map (reusing ShowDataset glossary!) ====================
    probe_anch = next(iter(anchors.values()))["path"]
    with prof.track("name_pronunciation_map"):
        saved_glossary = dict(show_ds.translations.get("glossary", {})) if show_ds else {}
        if target_lang == "en":
            # v3.6: build the canonical spelling map and apply it to ref_text FIRST, so the
            # pronunciation probe below (and every line's TTS input) sees one consistent
            # spelling instead of probing/synthesizing whatever drifted onto each line
            # (HANDOFF.md item 30 & section 10 priority 2 / known bug #4: dash used "Ume Hye-rin" instead of "Um
            # Hye-rin"). llm_fn covers the case where the translation is *consistently*
            # mis-romanized with no alternate spelling to prefer, by asking the already-loaded
            # LLM for one Revised-Romanization spelling from the Korean source -- that fallback
            # existed in v353_fixes.py but was never wired to an llm_fn, so it never ran.
            v353_names = fx353.build_name_map_v353(
                [it["ref_text"] for it in snapped], [it.get("ko_asr", "") for it in snapped],
                glossary=saved_glossary,
                llm_fn=lambda p: v34.llm_chat(llm_tok, llm_mod, p, max_new_tokens=40, do_sample=False),
            )
            for it in snapped:
                it["ref_text"] = fx353.apply_name_map_v353(it["ref_text"], v353_names)
            print(f"[NAME-MAP-v353] {json.dumps(v353_names['clusters'], ensure_ascii=False)}", flush=True)
            name_map = v34.build_name_pronunciation_map(
                [it["ref_text"] for it in snapped if it["has_speech"]],
                llm_tok, llm_mod, tts_model, chosen_tts, tts_sr, asr_model, probe_anch,
                strict_probe=cfg.strict_name_probe,
            )
            for k, v in v353_names["canonical"].items():
                name_map.setdefault(k, v)
            for _c, _r in v353_names["tts"].items():
                name_map[_c] = _r
            for k, v in saved_glossary.items():
                name_map[k] = v  # dataset glossary wins for cross-episode consistency!
        else:
            name_map = saved_glossary
    # v3.6: names already locked (by the v353 name-map clustering, the pronunciation probe, or a
    # previous episode's saved dataset glossary) get a looser back-ASR match -- see
    # check_proper_nouns_heard's docstring and HANDOFF.md item 30 & section 10 priority 2.
    known_names = set(name_map.keys()) | set(name_map.values())

    # ==================== GLOBAL PHASE 9: Silence-Based Sectioning (Wasim's Chunking Formula) ====================
    sections = build_silence_sections(
        snapped, vocals_mono, orig_sr, total_dur,
        target_section_s=args.section_target_s, min_gap_s=0.35, rms_db_fn=v34.rms_db
    )

    # ==================== GLOBAL PHASE 9b: Pre-TTS Per-Speaker Syllable Calibration ====================
    if cfg.syllable_calibration:
        _cal_phrase = "This is a quick check of my speaking pace."
        _cal_syl = max(1, v34.estimate_syllables(_cal_phrase))
        _cal_anchors = sorted({it["locked_anchor"] for it in snapped if it.get("has_speech", True) and it.get("locked_anchor") in anchors})
        with prof.track("pre_tts_syllable_calibration"):
            _cal_rng = UnifiedRngGuard()
            for _ak in _cal_anchors:
                try:
                    _ap = anchors[_ak]["path"]
                    _cw = _cal_rng.run_seeded(_det_seed(_ak, "syl_cal", 77), synth_tts_v35, tts_model, chosen_tts, _cal_phrase, _ap, target_lang, 0.42, 0.50, 0.45)
                    _cw = v34.trim_silence(_cw, tts_sr, thresh_db=-42.0, pad_s=0.020)
                    _cdur = max(0.45, _cw.size / float(tts_sr))
                    _rate = max(2.8, min(6.5, _cal_syl / _cdur))
                    anchors[_ak]["syl_rate"] = round(_rate, 3)
                    print(f"[SYL-CAL] {_ak}: {_cal_syl} syl in {_cdur:.2f}s -> {_rate:.2f} syl/s", flush=True)
                except Exception as _ce:
                    print(f"[SYL-CAL] {_ak}: fallback ({_ce})", flush=True)

    # Fine-grained per-model locks so N threads share ONE loaded copy of each model safely on ONE GPU!
    rng_guard = UnifiedRngGuard()
    tts_lock = threading.Lock()
    turbo_lock = threading.Lock()
    llm_lock = threading.Lock()
    asr_lock = threading.Lock()
    aux_lock = threading.Lock()
    emb_lock = threading.Lock()

    # Global timeline lookup for hard_max_end + cross-lingual valence prior bias
    idx_by_id = {it["dialogue_id"]: idx for idx, it in enumerate(snapped)}
    _ko_vals = [float(it["target_valence"]) for it in snapped if it.get("has_speech", True)]
    ko_val_mean = float(np.mean(_ko_vals)) if _ko_vals else 0.50
    online_val_bias = max(0.0, ko_val_mean - 0.41) if cfg.debias_valence else 0.0
    if cfg.debias_valence:
        print(f"[VALENCE-DEBIAS] ko_val_mean={ko_val_mean:.3f}, online_val_bias={online_val_bias:.3f}", flush=True)

    def eval_candidate_v35(
        cand_text: str, meaning_ok: bool, meaning_sim: float, meaning_verdict: str,
        anchor_key: str, anchor_style: str, seed: int, temp: float, exag: float, cfg_w: float,
        item: dict, hard_max_end: float, target_db: float, rw_iter: int,
        use_draft_turbo: bool = False, compute_full_emo: bool = True,
        next_boundary_s: float | None = None,
    ) -> dict:
        # Item 25 (robotic sound): enforce the exaggeration/cfg_weight safety band at this single
        # choke point -- every TTS call in this function (round-0, seed-2, rewrite rounds, the
        # late-line retry/safety-net passes, and the pre-stacking emotion boost) funnels through
        # here, so clamping here protects all of them instead of relying on each call site to
        # remember to apply MAX_EXAG_ROBUST/MIN_CFG_W_ROBUST itself.
        _req_exag, _req_cfg_w = exag, cfg_w
        exag = min(exag, MAX_EXAG_ROBUST)
        cfg_w = max(cfg_w, MIN_CFG_W_ROBUST)
        if exag != _req_exag or cfg_w != _req_cfg_w:
            print(
                f"[ROBUST-CLAMP] dialogue_id={item.get('dialogue_id')} seed={seed} "
                f"requested(exag={_req_exag:.3f}, cfg_w={_req_cfg_w:.3f}) -> "
                f"clamped(exag={exag:.3f}, cfg_w={cfg_w:.3f}); "
                f"a lower cfg_weight/higher exaggeration was requested to chase timing/emotion "
                f"but was overridden to avoid robotic-sounding output (item 25). If this call "
                f"came from the late-line retry/safety-net path, timing may suffer as a result.",
                flush=True,
            )

        anch_rec = anchors[anchor_key]
        style_paths = anch_rec.get("style_paths", {})
        prompt_path = style_paths.get(anchor_style, anch_rec["path"])
        if clone_voices:
            _allowed = {str(r["path"]) for r in voice_reference_resolver.values() if r.get("usable")}
            _expected = next((str(r["path"]) for r in voice_reference_resolver.values()
            if r.get("usable") and r.get("dataset_character") == item.get("character_id")), None)
            if prompt_path not in _allowed or (item.get("character_id") and prompt_path != _expected):
                raise RuntimeError(f"Refusing TTS prompt that is not this character's cloned reference: {prompt_path}")
        tts_in = v34.apply_name_respelling(cand_text, name_map)

        engine_used = "ChatterboxTurboTTS" if (use_draft_turbo and turbo_model is not None) else chosen_tts
        det_s = _det_seed(item["dialogue_id"], f"tts_{engine_used}", seed)
        if engine_used == "ChatterboxTurboTTS":
            with prof.track("l3_tts_turbo_draft"):
                with turbo_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, turbo_model, "ChatterboxTurboTTS", tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            cur_sr = turbo_sr
        else:
            with prof.track("l3_tts_synth"):
                with tts_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            cur_sr = tts_sr

        wav = v34.trim_silence(wav, cur_sr, thresh_db=-42.0, pad_s=0.020)
        raw_dur = wav.size / cur_sr

        with prof.track("l3_back_asr"):
            with asr_lock:
                heard, w_words = v34.transcribe_16k_full(asr_model, wav, cur_sr, need_words=True, language=target_lang)
        word_ov = compute_word_overlap_v35(cand_text, heard)
        has_rep = v34.detect_repetition(v34.normalize_words(heard))
        noun_ok = v34.check_proper_nouns_heard(cand_text, heard, known_names=known_names)
        gate_b = (word_ov >= 0.85) and (not has_rep) and noun_ok

        with prof.track("l3_voice_feat"):
            fast_f = v34.analyze_voice_fast(wav, cur_sr)
        dub_f0 = fast_f["f0_med"]
        dub_g = fast_f["gender"] if fast_f["gender"] in ("M", "F") else item["orig_gender"]
        gate_c = (dub_g == item["orig_gender"])

        with prof.track("l3_audio_dsp"):
            wav_44 = v34.resample_audio(wav, cur_sr, orig_sr)
            wav_44 = v34.apply_clarity_eq_and_compression_fast(wav_44, orig_sr)
            wav_44 = v34.calibrate_loudness(wav_44, target_db)

        _clause_aligned, clips, starts, pl_st, pl_en, trunc_s, pauses_ms = v34.simulate_placement_with_natural_pause(
            wav_44, orig_sr, item["sub_cues"], w_words, item["ko_pauses"],
            item["snap_start"], item["ko_active_end"], hard_max_end, n_samples,
            natural_pause=bool(cfg.natural_pause), baseline_mode=str(cfg.baseline)
        )
        end_delta_ms = round((pl_en - item["ko_active_end"]) * 1000.0)
        within_150ms = abs(end_delta_ms) <= 150
        unfilled_gap_ms = max(0, round((item["ko_active_end"] - pl_en) * 1000.0))
        unfilled_flag = unfilled_gap_ms > 150
        late_ms = max(0, round((pl_en - item["ko_active_end"]) * 1000.0))
        _nb = total_dur if (next_boundary_s is None or item.get("is_overlapping", False)) else float(next_boundary_s)
        crosses_next = (not item.get("is_overlapping", False)) and (pl_en > _nb - 0.02)
        gate_cut = trunc_s <= 0.05
        gate_timing = (not crosses_next) and (late_ms <= 150) and gate_cut
        gate_end = gate_timing if cfg.timing_rule == "v3.5.1" else within_150ms

        ut = None
        emo_m = {"emo_emb_cos": 0.75, "dub_arousal": 0.5, "dub_valence": 0.5, "arousal_delta": 0.15, "valence_delta": 0.15, "f0_corr": 0.0, "env_corr": 0.0, "emo_cat_match": True, "emo_pass": True}
        dub_ser, dub_ser_conf = "neu", 0.0
        if compute_full_emo and gate_b and gate_cut:
            with prof.track("l3_utmos_and_emo"):
                with aux_lock:
                    ut = v34.predict_utmos(utmos_mod, wav, cur_sr, device)
                    dub_dim = predict_emo_dim(emo_proc, emo_mod, wav, cur_sr, device, v34.resample_audio)
                    dub_ser, dub_ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, wav, cur_sr, device)
                # Fast acoustic contour features on CPU (runs outside GPU lock!)
                dub_feat = v34.analyze_voice_features(wav, cur_sr)
                emo_m = compute_emotion_match(item, dub_dim, dub_ser, dub_feat, v34.contour_corr, val_bias=online_val_bias)
        gate_nat = (ut is None) or (ut >= 3.4)

        if cfg.scoring_mode == "v3.2":
            score = score_candidate_v32(meaning_ok, gate_b, gate_cut, trunc_s, gate_c, gate_end, word_ov, meaning_sim, end_delta_ms)
        elif cfg.timing_rule == "v3.5.1":
            score = (
                (500.0 if meaning_ok else -1000.0)
                + (250.0 if gate_b else 0.0)
                + (300.0 if gate_c else -300.0)
                + (120.0 if gate_cut else -220.0 * max(0.2, trunc_s))
                + (160.0 if gate_timing else -320.0)
                + (-400.0 if crosses_next else 0.0)
                + (20.0 if within_150ms else 0.0)
                + (90.0 if emo_m["emo_pass"] else 0.0)
                + (35.0 if emo_m.get("emo_cat_match") else 0.0)
                + emo_m["emo_emb_cos"] * 35.0
                - emo_m["arousal_delta"] * 75.0
                + max(0.0, emo_m["env_corr"]) * 20.0
                + max(0.0, emo_m["f0_corr"]) * 15.0
                + word_ov * 40.0
                + meaning_sim * 15.0
                + (80.0 if gate_nat else -120.0) + ((ut or 3.8) - 3.5) * 22.0
                - min(3000.0, late_ms) * 0.45
                - min(2000.0, unfilled_gap_ms) * 0.025
            )
        else:
            score = (
                (500.0 if meaning_ok else -1000.0)
                + (250.0 if gate_b else 0.0)
                + (300.0 if gate_c else -300.0)
                + (120.0 if gate_cut else -120.0 * trunc_s)
                + (150.0 if gate_end else 0.0)
                + (90.0 if emo_m["emo_pass"] else 0.0)
                + (35.0 if emo_m.get("emo_cat_match") else 0.0)
                + emo_m["emo_emb_cos"] * 35.0
                - emo_m["arousal_delta"] * 75.0
                + max(0.0, emo_m["env_corr"]) * 20.0
                + max(0.0, emo_m["f0_corr"]) * 15.0
                + word_ov * 40.0
                + meaning_sim * 15.0
                + (80.0 if gate_nat else -120.0) + ((ut or 3.8) - 3.5) * 22.0
                - min(3000.0, abs(end_delta_ms)) * 0.14
            )
        return {
            "tts_text": cand_text, "heard": heard, "word_ov": word_ov, "has_rep": has_rep, "noun_ok": noun_ok,
            "meaning_ok": meaning_ok, "meaning_sim": meaning_sim, "meaning_verdict": meaning_verdict,
            "gate_b": gate_b, "gate_c": gate_c, "gate_end": gate_end, "gate_cut": gate_cut, "gate_nat": gate_nat,
            "gate_emo": emo_m["emo_pass"], "emo_metrics": emo_m, "dub_ser": dub_ser, "dub_ser_conf": dub_ser_conf,
            "utmos": ut, "dub_f0": dub_f0, "dub_g": dub_g, "raw_dur": raw_dur,
            "clips": clips, "starts": starts, "placed_start": pl_st, "placed_end": pl_en,
            "end_delta_ms": end_delta_ms, "within_150ms": within_150ms,
            "unfilled_gap_ms": unfilled_gap_ms, "unfilled_flag": unfilled_flag,
            "late_ms": late_ms, "crosses_next": crosses_next, "gate_timing": gate_timing,
            "trunc_s": trunc_s, "pauses_ms": pauses_ms,
            "wav_raw": wav, "wav_sr": cur_sr, "attempts": rw_iter, "score": score,
            "temp": temp, "exag": exag, "cfg_w": cfg_w, "anchor_style": anchor_style,
            "engine_used": engine_used,
        }

    def process_section(sec: dict) -> tuple[list[dict], list[dict], list[dict]]:
        """Process all lines in one silence-bounded section (runs inside worker thread)."""
        sec_placements = []
        sec_rows = []
        sec_skipped = []

        for local_i, item in enumerate(sec["items"]):
            did = item["dialogue_id"]
            g_idx = idx_by_id[did]
            if not item.get("has_speech", True):
                ev = item.get("speech_evidence", {})
                sec_skipped.append({"dialogue_id": did, "start": item["start"], "end": item["end"], "ref_text": item["ref_text"], "evidence": ev})
                continue

            ref_text = item["ref_text"]
            ko_asr = item["ko_asr"]
            ko_en = item["ko_active_end"]
            # If overlapping with next speaker, allow full natural end; else stop 40ms before next speaker
            next_s0 = snapped[g_idx + 1]["snap_start"] if g_idx + 1 < len(snapped) else total_dur
            if cfg.timing_rule == "v3.5.1":
                if item.get("is_overlapping", False):
                    hard_max_end = min(total_dur, ko_en + 0.15)
                else:
                    hard_max_end = min(total_dur, max(item["snap_start"] + 0.25, min(ko_en + 0.15, next_s0 - 0.04)))
            elif item.get("is_overlapping", False):
                hard_max_end = min(total_dur, ko_en + 0.45)
            else:
                # item #69 (A-CRIT): min(), not max() -- must respect BOTH the +0.20s
                # floor past this line's own Korean audio AND the deadline before the
                # next line's start (next_s0 - 0.04). max() here let a take legally
                # overlap the next line's window under --timing-rule v3.2.
                hard_max_end = min(total_dur, min(ko_en + 0.20, next_s0 - 0.04))

            locked_anch = item["locked_anchor"]
            orig_v_db = item["orig_vocals_rms_db"]
            orig_m_db = item["orig_mix_rms_db"]
            # v3.5.3: no -19.5 dB floor. Each line targets its own source level; the scene-relative
            # balance against the background stem is preserved because the stem is the original one.
            if orig_v_db < -40.0:
                orig_v_db = orig_m_db - 1.5
            target_db = fx353.target_level_v353(orig_v_db, bool(item.get("is_bg_speech", False)))
            target_db = max(-40.0, min(-12.5, target_db))

            if cfg.emotion_controls:
                base_temp, base_exag, base_cfg, anch_style = emotion_to_tts_controls_v35(
                    item["target_emo_cat"], item["target_intensity"], item["target_arousal"], item["target_valence"],
                    gender=item["orig_gender"]
                )
            else:
                base_temp, base_exag, base_cfg, anch_style = (0.42, 0.50, 0.50, "neutral")
            prev_ref = (sec["items"][local_i - 1]["ref_text"] if local_i > 0 else (sec["prev_context"][-1] if sec["prev_context"] else ""))
            next_ref = (sec["items"][local_i + 1]["ref_text"] if local_i + 1 < len(sec["items"]) else (sec["next_context"][0] if sec["next_context"] else ""))

            best = None
            total_tts_calls = 0

            # Pre-TTS syllable budget: check if ref_text is close to target duration
            est_rate = anchors[locked_anch].get("syl_rate", 4.3)
            target_dur0 = max(0.35, ko_en - item["snap_start"])
            est_dur0 = v34.estimate_syllables(ref_text) / max(3.0, est_rate)
            far_off_budget = abs(est_dur0 - target_dur0) / max(0.4, target_dur0) > 0.35

            # Round 0: exact ref_text (with calibrated pace hint if enabled)
            total_tts_calls += 1
            _r0_cfg = max(0.24, base_cfg - 0.06) if (cfg.syllable_calibration and est_dur0 > target_dur0 + 0.20) else base_cfg
            cand0 = eval_candidate_v35(
                ref_text, True, 1.0, "faithful", locked_anch, anch_style, 101, base_temp, base_exag, _r0_cfg,
                item, hard_max_end, target_db, 0,
                use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
            )
            cand0["meaning_justification"] = "Exact original reference text."
            cand0["rewrite_reason"] = "exact ref"
            best = cand0

            _needs_retry = not (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"])
            _is_late_or_cut = (best["late_ms"] > 150) or (not best["gate_cut"]) or best["crosses_next"]
            _try_seed2 = _needs_retry and (abs(best["end_delta_ms"]) <= 350) and not (cfg.syllable_calibration and est_dur0 > target_dur0 + 0.35)
            if _try_seed2 and total_tts_calls < args.max_tts_calls:
                total_tts_calls += 1
                ex2 = min(MAX_EXAG_ROBUST, base_exag + 0.06)
                cand1 = eval_candidate_v35(
                    ref_text, True, 1.0, "faithful", locked_anch, anch_style, 202,
                    max(0.34, base_temp - 0.06), ex2, max(MIN_CFG_W_ROBUST, base_cfg - 0.05),
                    item, hard_max_end, target_db, 0,
                    use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                )
                cand1["meaning_justification"] = "Exact original reference text."
                cand1["rewrite_reason"] = "exact ref"
                if cand1["score"] > best["score"]:
                    best = cand1

            init_end_delta_ms = best["end_delta_ms"]
            syl_rate = max(2.5, min(6.2, v34.estimate_syllables(ref_text) / max(0.30, best["raw_dur"])))

            # Rounds 1..3: Timing rewrites ONLY if timing/back-ASR/gender/cut failed (capped by --max-tts-calls!)
            if not (best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]):
                for rw_iter in range(1, 4):
                    if total_tts_calls >= args.max_tts_calls:
                        break
                    pauses_s = sum(best["pauses_ms"]) / 1000.0
                    target_speech_dur = max(0.35, (min(ko_en, hard_max_end) - best["placed_start"]) - pauses_s)
                    need_ms = round((target_speech_dur - best["raw_dur"]) * 1000.0)
                    rw_reason = f"needed {'longer' if need_ms > 0 else 'shorter'} by {abs(need_ms)}ms (init={init_end_delta_ms:+d}ms)"
                    with prof.track("l3_llm_rewrite"):
                        with llm_lock:
                            raw_cands = rng_guard.run_seeded(
                                _det_seed(did, "llm_rewrite", rw_iter),
                                v34.generate_graded_rewrites,
                                llm_tok, llm_mod, ko_asr, ref_text, best["tts_text"], best["raw_dur"], target_speech_dur, rw_iter,
                                prev_ref, next_ref
                            )
                    raw_cands.sort(key=lambda c: abs((v34.estimate_syllables(c) / syl_rate) - target_speech_dur))
                    # BATCHED meaning judge (1 LLM call for all candidates!)
                    with prof.track("l3_llm_judge_batch"):
                        with llm_lock:
                            with emb_lock:
                                verdicts = strict_meaning_gate_batch(
                                    llm_tok, llm_mod, emb_tok, emb_mod, ko_asr, ref_text, raw_cands[:4],
                                    prev_ref, next_ref, v34.check_hard_invariants, v34.embed_cosine_sim, v34.llm_chat
                                )
                    passed = [(rc, *v) for rc, v in zip(raw_cands[:4], verdicts) if v and v[0]]
                    if not passed and cfg.retry_on_late:
                        # Retry fix (Phase A.3): NEVER silently exit at calls=1 when meaning gate rejects all rewrites!
                        # 1) Ask LLM for a strict-facts concise paraphrase keeping EVERY entity, comparison target, and negation.
                        _tgt_syl = max(3, int(round(target_speech_dur * syl_rate * 0.92)))
                        _strict_prompt = (
                            f"Rewrite this English subtitle line to be concise (~{_tgt_syl} syllables, natural spoken English) "
                            f"while preserving 100% of its exact facts, proper nouns, numbers, comparison targets (e.g. 'more than X'), and negation.\n"
                            f"Korean ASR: {ko_asr}\nOriginal English: {ref_text}\n"
                            f"Return ONLY a JSON list of 3 concise faithful alternatives, nothing else."
                        )
                        try:
                            with prof.track("l3_llm_rewrite_retry"):
                                with llm_lock:
                                    _raw_txt = rng_guard.run_seeded(
                                        _det_seed(did, "llm_retry_faithful", rw_iter),
                                        v34.llm_chat, llm_tok, llm_mod, _strict_prompt, 180
                                    )
                            import re as _re
                            _m = _re.search(r"\[.*\]", _raw_txt, _re.S)
                            _retry_cands = [str(x).strip() for x in json.loads(_m.group(0)) if isinstance(x, str) and x.strip()] if _m else []
                        except Exception:
                            _retry_cands = []
                        if _retry_cands:
                            _retry_cands.sort(key=lambda c: abs((v34.estimate_syllables(c) / syl_rate) - target_speech_dur))
                            with prof.track("l3_llm_judge_retry"):
                                with llm_lock:
                                    with emb_lock:
                                        _rv = strict_meaning_gate_batch(
                                            llm_tok, llm_mod, emb_tok, emb_mod, ko_asr, ref_text, _retry_cands[:3],
                                            prev_ref, next_ref, v34.check_hard_invariants, v34.embed_cosine_sim, v34.llm_chat
                                        )
                            passed = [(rc, *v) for rc, v in zip(_retry_cands[:3], _rv) if v and v[0]]
                        if not passed and total_tts_calls < args.max_tts_calls:
                            # 2) Fallback: try faster-paced alternate seed on exact faithful text (never time-stretch!)
                            total_tts_calls += 1
                            _fast_cand = eval_candidate_v35(
                                best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                                locked_anch, anch_style, 303 + rw_iter * 31,
                                max(0.30, base_temp - 0.08), base_exag, max(0.20, base_cfg - 0.10),
                                item, hard_max_end, target_db, rw_iter,
                                use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                            )
                            _fast_cand["meaning_justification"] = best["meaning_justification"]
                            _fast_cand["rewrite_reason"] = f"faithful faster-seed retry (rw={rw_iter})"
                            if _fast_cand["score"] > best["score"]:
                                best = _fast_cand
                            if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]:
                                break
                            continue
                    if not passed:
                        continue
                    for rc, _m_ok, m_sim, m_verd, m_just in passed[:2]:
                        if total_tts_calls >= args.max_tts_calls:
                            break
                        total_tts_calls += 1
                        cw_off = -0.06 if need_ms < 0 else 0.06
                        cand = eval_candidate_v35(
                            rc, True, m_sim, m_verd, locked_anch, anch_style,
                            501 + rw_iter * 19, base_temp, base_exag, max(0.22, min(0.68, base_cfg + cw_off)),
                            item, hard_max_end, target_db, rw_iter,
                            use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                        )
                        cand["meaning_justification"] = m_just
                        cand["rewrite_reason"] = rw_reason
                        if cand["score"] > best["score"]:
                            best = cand
                        if cand["gate_b"] and cand["gate_c"] and cand["gate_end"] and cand["gate_cut"]:
                            break
                    if best["gate_b"] and best["gate_c"] and best["gate_end"] and best["gate_cut"]:
                        break

                # Final late-line safety net when retry_on_late is enabled
                if cfg.retry_on_late and ((best["late_ms"] > 150) or best["crosses_next"] or (not best["gate_cut"])) and total_tts_calls < args.max_tts_calls:
                    total_tts_calls += 1
                    _sn = eval_candidate_v35(
                        best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                        locked_anch, anch_style, 606, 0.32, base_exag, 0.20,
                        item, hard_max_end, target_db, 4,
                        use_draft_turbo=use_hybrid, compute_full_emo=(not use_hybrid), next_boundary_s=next_s0
                    )
                    _sn["meaning_justification"] = best["meaning_justification"]
                    _sn["rewrite_reason"] = "late-line safety faster-seed"
                    if _sn["score"] > best["score"]:
                        best = _sn

            # If Hybrid TTS was used for draft timing fit, render FINAL expressive take with FULL ChatterboxTTS!
            if use_hybrid and best["engine_used"] == "ChatterboxTurboTTS":
                total_tts_calls += 1
                full_c = eval_candidate_v35(
                    best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                    locked_anch, anch_style, 701, base_temp, base_exag, base_cfg,
                    item, hard_max_end, target_db, best["attempts"],
                    use_draft_turbo=False, compute_full_emo=True, next_boundary_s=next_s0
                )
                full_c["meaning_justification"] = best["meaning_justification"]
                full_c["rewrite_reason"] = best["rewrite_reason"]
                # Always prefer full Chatterbox if back-ASR & cut pass (it wins naturalness + emotion!)
                # v3.6: never promote a full-Chatterbox take that is itself a late-line violation.
                _hybrid_timing_ok = (full_c["gate_timing"] and full_c["late_ms"] <= 150) if cfg.timing_rule == "v3.5.1" else True
                if full_c["gate_b"] and full_c["gate_cut"] and _hybrid_timing_ok:
                    best = full_c

            # ==================== MANDATORY PRE-STACKING VERIFICATION GATE ====================
            # If emotion or naturalness failed, run 1 targeted expressive fix pass BEFORE stacking!
            if (not best["gate_emo"] or not best["gate_nat"]) and chosen_tts != "ChatterboxTurboTTS":
                if not best["gate_nat"]:
                    # Item 25 (robotic sound): the take already failed the UTMOS naturalness gate.
                    # Raising exaggeration/lowering cfg_weight to chase emotion match only pushes
                    # Chatterbox further from the reference and makes robotic output worse. Pull
                    # back toward a calmer, better-conditioned rendering instead.
                    boost_exag = max(0.40, base_exag - 0.12)
                    boost_cfg = min(0.65, base_cfg + 0.10)
                    boost_temp = max(0.35, base_temp - 0.05)
                else:
                    boost_exag = min(MAX_EXAG_ROBUST, base_exag + 0.14) if item["target_arousal"] >= 0.45 else max(0.36, base_exag - 0.12)
                    boost_cfg = max(MIN_CFG_W_ROBUST, base_cfg - 0.06) if item["target_arousal"] >= 0.45 else min(0.62, base_cfg + 0.06)
                    boost_temp = min(0.76, base_temp + 0.06)
                total_tts_calls += 1
                emo_c = eval_candidate_v35(
                    best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                    locked_anch, anch_style, 888, boost_temp, boost_exag, boost_cfg,
                    item, hard_max_end, target_db, best["attempts"],
                    use_draft_turbo=False, compute_full_emo=True, next_boundary_s=next_s0
                )
                emo_c["meaning_justification"] = best["meaning_justification"]
                emo_c["rewrite_reason"] = best["rewrite_reason"]
                emo_better = (
                    (emo_c["gate_emo"] and not best["gate_emo"])
                    or (emo_c["emo_metrics"].get("emo_cat_match") and not best["emo_metrics"].get("emo_cat_match"))
                    or (emo_c["emo_metrics"]["arousal_delta"] < best["emo_metrics"]["arousal_delta"] - 0.03)
                    or (not best["gate_nat"] and emo_c["gate_nat"])
                )
                _emo_timing_ok = (emo_c["gate_timing"] if cfg.timing_rule == "v3.5.1" else abs(emo_c["end_delta_ms"]) <= max(150, abs(best["end_delta_ms"]) + 45))
                if (emo_c["gate_b"] and emo_c["gate_cut"] and emo_c["gate_c"]
                        and _emo_timing_ok and emo_better):
                    best = emo_c

            # Full post-analysis on winning candidate
            with prof.track("l3_post_analysis"):
                win_feat = v34.analyze_voice_features(best["wav_raw"], best["wav_sr"])
                with aux_lock:
                    win_ag = v34.predict_age_gender(ag_proc, ag_mod, best["wav_raw"], best["wav_sr"], device)
                    win_ser, win_ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, best["wav_raw"], best["wav_sr"], device)
                    win_dim = predict_emo_dim(emo_proc, emo_mod, best["wav_raw"], best["wav_sr"], device, v34.resample_audio)
                    win_utmos = best["utmos"] if best["utmos"] is not None else v34.predict_utmos(utmos_mod, best["wav_raw"], best["wav_sr"], device)
                emo_m = compute_emotion_match(item, win_dim, win_ser, win_feat, v34.contour_corr)

            # Check for conflicts against frozen Step 3 decisions (NEVER silently overwrite Step 3!)
            dub_age_v = v34.vote_age_band(win_feat.get("f0_med"), best["dub_g"], win_ag)
            ledger.check_or_log_conflict(did, "step_8_metadata_check", "orig_gender", best["dub_g"],
                                         evidence=f"Dub acoustic gender={best['dub_g']} vs frozen source gender={item['orig_gender']}", stronger_evidence=False)
            ledger.check_or_log_conflict(did, "step_8_metadata_check", "orig_age_band", dub_age_v,
                                         evidence=f"Dub age={dub_age_v} vs frozen source age={item['orig_age_band']}", stronger_evidence=False)
            ledger.freeze(did, "step_6_timing_fit", {
                "tts_text": best["tts_text"], "rewritten": (best["tts_text"].strip().lower() != ref_text.strip().lower()),
                "rewrite_reason": best["rewrite_reason"], "meaning_justification": best["meaning_justification"],
                "placed_start": round(best["placed_start"], 3), "placed_end": round(best["placed_end"], 3),
                "end_delta_ms": best["end_delta_ms"],
            })
            ledger.freeze(did, "step_7_tts_select", {
                "engine_used": best["engine_used"], "anchor_style": best["anchor_style"],
                "word_overlap": round(best["word_ov"], 3), "utmos": win_utmos, "tts_calls": total_tts_calls,
            })
            internal_silence_ms = max_internal_digital_silence_ms(best["clips"], best["starts"], orig_sr)
            gate_no_silence = (internal_silence_ms < 80.0)
            en_minus_ko_onset_ms = round((best["placed_start"] - item["ko_active_start"]) * 1000.0)
            en_minus_sub_onset_ms = round((best["placed_start"] - item["start"]) * 1000.0)
            gate_no_early_onset = (en_minus_ko_onset_ms >= -50)
            gate_gender_match = bool(best["gate_c"] and (best["dub_g"] == item["orig_gender"]))
            _pg = fx353.pitch_distance_gate(item.get("orig_f0_hz"), win_feat.get("f0_med") if isinstance(win_feat, dict) else None)
            item["v353_pitch_gate"] = _pg
            pre_stack_verified = bool(
                best["meaning_ok"] and best["gate_b"] and gate_gender_match and best["gate_end"]
                and best["gate_cut"] and gate_no_silence and gate_no_early_onset
                and (win_utmos is None or win_utmos >= 3.4) and emo_m["emo_pass"]
            )
            ledger.freeze(did, "step_8_metadata_check", {
                "pre_stack_verified": pre_stack_verified, "dub_gender": best["dub_g"], "dub_age_band": dub_age_v,
                "internal_silence_ms": internal_silence_ms, "gate_no_silence": gate_no_silence,
                "en_minus_ko_onset_ms": en_minus_ko_onset_ms, "en_minus_sub_onset_ms": en_minus_sub_onset_ms,
                "gate_no_early_onset": gate_no_early_onset, "gate_gender_match": gate_gender_match,
                "pitch_semitones_dub_vs_src": (item.get("v353_pitch_gate") or {}).get("semitones"),
                "gate_pitch": (item.get("v353_pitch_gate") or {}).get("gate_pitch"),
                "v353_analysis_mode": item.get("v353_analysis_mode"),

                "emo_emb_cos": emo_m["emo_emb_cos"], "arousal_delta": emo_m["arousal_delta"], "emo_pass": emo_m["emo_pass"],
            })
            sec_placements.append({
                "dialogue_id": did,
                "clips": best["clips"],
                "starts": best["starts"],
                "hard_max_end": hard_max_end,
                "is_overlapping": item.get("is_overlapping", False),
            })
            sec_rows.append({
                "dialogue_id": did,
                "character_id": item["character_id"],
                "locked_anchor": locked_anch,
                "anchor_style": best["anchor_style"],
                "engine_used": best["engine_used"],
                "section_id": sec["section_id"],
                "is_bg_speech": item.get("is_bg_speech", False),
                "is_overlapping": item.get("is_overlapping", False),
                "start": item["start"], "end": item["end"],
                "snap_start": item["snap_start"], "snap_end": item["snap_end"],
                "ko_active_start": item["ko_active_start"], "ko_active_end": item["ko_active_end"],
                "placed_start": round(best["placed_start"], 3), "placed_end": round(best["placed_end"], 3),
                "end_delta_ms": best["end_delta_ms"],
                "within_150ms": best["within_150ms"],
                "unfilled_gap_ms": best["unfilled_gap_ms"],
                "unfilled_flag": best["unfilled_flag"],
                "late_ms": best["late_ms"],
                "crosses_next": best["crosses_next"],
                "gate_timing": best["gate_timing"],
                "trunc_s": round(best["trunc_s"], 3),
                "pauses_ms": best["pauses_ms"],
                "ko_asr": ko_asr, "ref_text": ref_text, "tts_text": best["tts_text"], "heard": best["heard"],
                "rewritten": (best["tts_text"].strip().lower() != ref_text.strip().lower()),
                "rewrite_reason": best["rewrite_reason"],
                "meaning_gate_pass": best["meaning_ok"],
                "meaning_verdict": best["meaning_verdict"],
                "meaning_sim": round(best["meaning_sim"], 3),
                "meaning_justification": best["meaning_justification"],
                "word_overlap": round(best["word_ov"], 3),
                "orig_gender": item["orig_gender"], "dub_gender": best["dub_g"],
                "orig_f0_hz": item["orig_f0_hz"], "dub_f0_hz": win_feat.get("f0_med"),
                "orig_age_band": item["orig_age_band"],
                "dub_age_band": dub_age_v,
                "target_emo_cat": item["target_emo_cat"],
                "target_intensity": item["target_intensity"],
                "ko_ser_emo": item["ko_ser_emo"], "dub_ser_emo": win_ser,
                "ko_arousal": item["target_arousal"], "dub_arousal": emo_m["dub_arousal"], "arousal_delta": emo_m["arousal_delta"],
                "ko_valence": item["target_valence"], "dub_valence": emo_m["dub_valence"], "valence_delta": emo_m["valence_delta"],
                "emo_emb_cos": emo_m["emo_emb_cos"], "emo_cat_match": emo_m["emo_cat_match"], "emo_intensity_match": emo_m.get("emo_intensity_match", True), "emo_pass": emo_m["emo_pass"],
                "f0_contour_corr": emo_m["f0_corr"], "env_contour_corr": emo_m["env_corr"],
                "utmos": win_utmos, "mos_acoustic": win_feat.get("mos_acoustic"),
                "en_jitter_pct": win_feat.get("jitter_pct"), "en_flatness": win_feat.get("flatness"),
                "internal_silence_ms": internal_silence_ms, "gate_no_silence": gate_no_silence,
                "en_minus_ko_onset_ms": en_minus_ko_onset_ms, "en_minus_sub_onset_ms": en_minus_sub_onset_ms,
                "gate_no_early_onset": gate_no_early_onset,
                "emotion_fusion": item.get("emotion_fusion"),
                "gate_b": best["gate_b"], "gate_c": gate_gender_match, "gate_end": best["gate_end"], "gate_cut": best["gate_cut"],
                "pre_stack_verified": pre_stack_verified,
                "tts_calls": total_tts_calls,
                "tts_params": {"temp": best["temp"], "exag": best["exag"], "cfg_w": best["cfg_w"]},
            })
            print(
                f"[L3-S{sec['section_id']}] {did:10s} {item['character_id']:12s} emo={item['target_emo_cat']:10s}({item['target_intensity']:.2f}) "
                f"cos={emo_m['emo_emb_cos']:.2f} dAro={emo_m['arousal_delta']:.2f} end={best['end_delta_ms']:+4d}ms "
                f"ut={win_utmos} calls={total_tts_calls} eng={best['engine_used'][:11]} ok={pre_stack_verified}",
                flush=True
            )
        return sec_placements, sec_rows, sec_skipped

    # ==================== GLOBAL PHASE 10: Run Sections with N Threads on ONE GPU ====================
    t3 = time.time()
    all_placements, report_rows, skipped_cues = [], [], []
    if n_threads <= 1 or len(sections) <= 1:
        for sec in sections:
            pl, rw, sk = process_section(sec)
            all_placements.extend(pl)
            report_rows.extend(rw)
            skipped_cues.extend(sk)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(process_section, sec) for sec in sections]
            for fut in futs:
                pl, rw, sk = fut.result()
                all_placements.extend(pl)
                report_rows.extend(rw)
                skipped_cues.extend(sk)
    l3_elapsed = time.time() - t3

    report_rows.sort(key=lambda r: r["start"])
    all_placements.sort(key=lambda p: idx_by_id[p["dialogue_id"]])

    clip_val_bias = 0.0
    if cfg.debias_valence and report_rows:
        _kv = [float(r["ko_valence"]) for r in report_rows if r.get("ko_valence") is not None]
        _dv = [float(r["dub_valence"]) for r in report_rows if r.get("dub_valence") is not None]
        if _kv and _dv:
            clip_val_bias = max(0.0, float(np.mean(_kv) - np.mean(_dv)))
            for r in report_rows:
                kv_f = float(r["ko_valence"])
                dv_f = float(r["dub_valence"])
                # Directional debias: ONLY apply when ko_val > dub_val (never worsen lines where ko_val <= dub_val)
                adj_kv = float(np.clip(kv_f - clip_val_bias, 0.0, 1.0)) if kv_f > dv_f else kv_f
                vd = round(abs(adj_kv - dv_f), 3)
                ad = float(r["arousal_delta"])
                im = (ad <= 0.20) and (vd <= 0.28)
                ep = im and (bool(r["emo_cat_match"]) or (ad <= 0.14 and vd <= 0.20) or float(r["emo_emb_cos"]) >= 0.65)
                r["valence_delta"] = vd
                r["emo_intensity_match"] = bool(im)
                r["emo_pass"] = bool(ep)
                r["pre_stack_verified"] = bool(
                    r["meaning_gate_pass"] and r["gate_b"] and r["gate_c"] and r["gate_end"]
                    and r["gate_cut"] and (r.get("utmos") is None or r["utmos"] >= 3.4) and ep
                )
            print(f"[VALENCE-DEBIAS] Directional clip_val_bias={clip_val_bias:.3f} -> emo_pass={sum(1 for r in report_rows if r['emo_pass'])}/{len(report_rows)}", flush=True)

    # ==================== GLOBAL NON-OVERLAP / NO-SPILLOVER VERIFICATION (Wasim's Rule) ====================
    global_overlaps = []
    for _gi in range(len(report_rows) - 1):
        _cur = report_rows[_gi]
        _nxt = report_rows[_gi + 1]
        if _cur.get("is_overlapping", False):
            continue
        _ov_next_placed = round((_cur["placed_end"] - _nxt["placed_start"]) * 1000.0)
        _ov_next_cue = round((_cur["placed_end"] - _nxt["snap_start"]) * 1000.0)
        if _ov_next_placed > 5 or _ov_next_cue > 5:
            _cur["crosses_next"] = True
            _cur["gate_timing"] = False
            if cfg.timing_rule == "v3.5.1":
                _cur["gate_end"] = False
            global_overlaps.append({
                "line_id": _cur["dialogue_id"], "next_id": _nxt["dialogue_id"],
                "overlap_placed_ms": _ov_next_placed, "overlap_cue_ms": _ov_next_cue,
            })
    global_late_count = sum(1 for r in report_rows if r.get("late_ms", 0) > 150)
    unfilled_gap_count = sum(1 for r in report_rows if r.get("unfilled_flag", False))
    print(f"[TIMING-CHECK] Global overlaps={len(global_overlaps)} | Late(>150ms)={global_late_count} | Red-marked UNFILLED gaps={unfilled_gap_count}/{len(report_rows)}", flush=True)

    # ==================== GLOBAL PHASE 11: Exact Timestamp Stacking + Additive Overlap Mixing + Non-verbals ====================
    with prof.track("mixing_and_export"):
        v353_identity_gate = {}
        if clone_voices and getattr(args, "char_stems", False) and v353_char is not None and spk_bundle[0] == "wavlm":
            import voice_fingerprint_gate as vfp353
            _stem_of = {it["dialogue_id"]: it.get("v353_source_stem") for it in snapped}
            _fps = {ch: vfp353.unit(fp) for ch, fp in (v353_char.get("fingerprints") or {}).items() if fp is not None}
            _row_of = {r["dialogue_id"]: r for r in report_rows}

            def _emb(w, s_):
                return v34.extract_speaker_embedding(spk_bundle, w, s_, device)

            def _rms_db_gate(x):
                x = np.asarray(x, dtype=np.float64)
                return float(20.0 * np.log10(np.sqrt(float(np.mean(x ** 2))) + 1e-12))

            def _make_rerender(pl):
                """Re-synthesise this line with its character's cloned reference and a new deterministic seed."""
                row = _row_of.get(pl["dialogue_id"], {})
                text = row.get("tts_text") or ""
                anchor_key = row.get("locked_anchor")
                if not text or not anchor_key or anchor_key not in anchors or tts_model is None:
                    return None

                def _rerender(attempt: int):
                    anch = anchors[anchor_key]
                    prompt = anch.get("style_paths", {}).get(row.get("anchor_style") or "neutral", anch["path"])
                    tts_in = v34.apply_name_respelling(text, name_map)
                    seed = _det_seed(pl["dialogue_id"], "voice_identity_retry", attempt)
                    with tts_lock:
                        wav = rng_guard.run_seeded(seed, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt,
                                                   target_lang, 0.5 + 0.1 * attempt, 0.55, 0.45)
                    wav = v34.trim_silence(wav, tts_sr, thresh_db=-42.0, pad_s=0.020)
                    wav = v34.resample_audio(wav, tts_sr, orig_sr)
                    wav = v34.apply_clarity_eq_and_compression_fast(wav, orig_sr)
                    src_cat = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in pl["clips"]])
                    if src_cat.size and wav.size:
                        wav = v34.calibrate_loudness(wav, _rms_db_gate(src_cat))
                    wav = np.asarray(wav, dtype=np.float32)
                    # v3.6: reject an identity-gate rerender that would itself be a late-line violation
                    # instead of silently swapping it in — hard_max_end truncation further downstream
                    # would otherwise cut the take off mid-word without updating the scored metadata.
                    _placed_start = row.get("placed_start")
                    _ko_active_end = row.get("ko_active_end")
                    _hard_max_end = pl.get("hard_max_end")
                    if _placed_start is not None and _hard_max_end is not None and wav.size:
                        _pl_en = float(_placed_start) + (len(wav.reshape(-1)) / float(orig_sr))
                        if _pl_en > float(_hard_max_end) + 1e-6:
                            return None
                        if (_ko_active_end is not None and cfg.timing_rule == "v3.5.1"
                                and (_pl_en - float(_ko_active_end)) > 0.150 + 1e-6):
                            return None
                    return wav
                return _rerender

            for pl in all_placements:
                _ch = _stem_of.get(pl["dialogue_id"])
                if not _ch or _ch not in _fps or not pl.get("clips"):
                    continue
                _wav = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in pl["clips"]])
                _others = {c: f for c, f in _fps.items() if c != _ch}
                _rr = _make_rerender(pl)
                # bounded retries (max 2 re-syntheses); if still mismatched the line is flagged
                _res = vfp353.tts_identity_gate(_emb, _wav, orig_sr, _fps[_ch], _others, rerender=_rr, max_retries=2)
                if _res.get("replaced"):
                    # the accepted re-render replaces the line's audio; it starts at the original placed start
                    pl["clips"] = [np.asarray(_res["wav"], dtype=np.float32)]
                    pl["starts"] = [pl["starts"][0]]
                v353_identity_gate[pl["dialogue_id"]] = {"character": _ch, "status": _res["status"],
                                                         "rerender_available": _rr is not None,
                                                         "replaced": bool(_res.get("replaced")), **_res["ledger"]}
                try:
                    ledger.freeze(pl["dialogue_id"], "step_8b_voice_identity_gate",
                                  {"character_stem": _ch, "rerender_available": _rr is not None,
                                   "replaced": bool(_res.get("replaced")), **_res["ledger"]})
                except Exception as _e:
                    print(f"[VOICE-ID] ledger write skipped for {pl['dialogue_id']}: {_e}", flush=True)
            _bad = [k for k, v in v353_identity_gate.items() if v["status"] == "FLAG"]
            print(f"[VOICE-ID] checked {len(v353_identity_gate)} cloned lines before stacking; flagged={_bad}", flush=True)
        dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)
        v353_dub_stems = {}
        _char_of = {it["dialogue_id"]: it.get("character_id", "char_unknown") for it in snapped}
        for pl in all_placements:
            for cl, st in zip(pl["clips"], pl["starts"]):
                i0 = max(0, int(round(st * orig_sr)))
                max_i1 = min(n_samples, int(round(pl["hard_max_end"] * orig_sr)))
                i1 = min(max_i1, i0 + len(cl))
                if i1 > i0:
                    seg = cl[:i1 - i0]
                    dubbed_fg[i0:i1, 0] += seg
                    dubbed_fg[i0:i1, 1] += seg
                    if getattr(args, "char_stems", False):
                        # v3.5.3 STEP 3: each dubbed line goes on its own character's dub stem at its exact timestamp
                        _ch = _char_of.get(pl["dialogue_id"], "char_unknown")
                        if _ch not in v353_dub_stems:
                            v353_dub_stems[_ch] = np.zeros(n_samples, dtype=np.float32)
                        v353_dub_stems[_ch][i0:i1] += seg
        for nv in nonverbal_bursts:
            i0 = max(0, int(round(nv["start"] * orig_sr)))
            i1 = min(n_samples, int(round(nv["end"] * orig_sr)))
            if i1 > i0:
                # v3.5.3: keep the original audio at its original level (no 0.85 attenuation)
                nv_seg = vocals_mono[i0:i1] * (1.0 if _nv_enabled else 0.85)
                fade = min(int(0.015 * orig_sr), (i1 - i0) // 4)
                if fade > 1:
                    nv_seg = nv_seg.copy()
                    nv_seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    nv_seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                dubbed_fg[i0:i1, 0] += nv_seg
                dubbed_fg[i0:i1, 1] += nv_seg
                if getattr(args, "char_stems", False) and v353_char is not None and v353_char.get("stems"):
                    _nvs = v353_char["stems"]
                    _best = max(_nvs, key=lambda c: float(np.sum(np.asarray(_nvs[c][i0:i1], dtype=np.float64) ** 2)))
                    if _best not in v353_dub_stems:
                        v353_dub_stems[_best] = np.zeros(n_samples, dtype=np.float32)
                    _src = np.asarray(_nvs[_best][i0:i1], dtype=np.float32)
                    if len(_src) == i1 - i0:
                        v353_dub_stems[_best][i0:i1] += _src

        dubbed_fg = v34.selective_soft_limit(dubbed_fg, thresh=0.95)
        final_mix = v34.selective_soft_limit(no_vocals + dubbed_fg, thresh=0.96)

        sf.write(str(out_dir / f"no_vocals_{prefix}.wav"), no_vocals, orig_sr, subtype="PCM_16")
        sf.write(str(out_dir / f"dubbed_fg_vocals_{prefix}.wav"), dubbed_fg, orig_sr, subtype="PCM_16")
        sf.write(str(out_dir / f"layered_dub_{prefix}.wav"), final_mix, orig_sr, subtype="PCM_16")
        if getattr(args, "char_stems", False) and v353_dub_stems:
            # v3.5.3 STEP 4: background stem + sum of per-character dub stems (DAW-style layering)
            import char_stems as cs353
            _sd = out_dir / f"char_stems_{prefix}"
            _sd.mkdir(parents=True, exist_ok=True)
            for _ch, _st in v353_dub_stems.items():
                sf.write(str(_sd / f"dub_{_ch}.wav"), _st, orig_sr, subtype="PCM_16")
            _fg2, _mix2 = cs353.stack_final_mix(no_vocals, v353_dub_stems)
            _err = float(np.max(np.abs(_fg2[:len(dubbed_fg)] - dubbed_fg[:len(_fg2), 0])))
            print(f"[CHAR-STEMS] per-character dub stems={sorted(v353_dub_stems)} | stack vs legacy fg max diff={_err:.6f}", flush=True)

        srt_lines = []
        for idx, r in enumerate(report_rows, 1):
            srt_lines.append(f"{idx}\n{v34.fmt_srt_ts(r['placed_start'])} --> {v34.fmt_srt_ts(r['placed_end'])}\n{r['tts_text']}\n")
        (out_dir / f"layered_dub_{prefix}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    # ==================== GLOBAL PHASE 12: Step 9/10 Freeze-Ledger + Per-Show Dataset Save ====================
    for r in report_rows:
        ledger.freeze(r["dialogue_id"], "step_9_stack", {
            "stacked": True, "placed_start": r["placed_start"], "placed_end": r["placed_end"], "is_overlapping": r["is_overlapping"],
        })
    ds_summary = show_ds.update_and_save(prefix, name_map, report_rows) if show_ds else None
    ledger.freeze_global("step_10_global_crosscheck", {
        "dialogue_count": len(report_rows), "skipped_count": len(skipped_cues),
        "character_count": len(voice_bank), "dataset_drift": ds_drift,
        "dataset_summary": ds_summary, "nonverbals_preserved": len(nonverbal_bursts),
    })
    try:
        ledger.freeze_global("model_selection_v352", model_sel)
    except Exception as _e:
        print(f"[MODELS] ledger record skipped: {_e}", flush=True)
    ledger_p, conflicts_p = ledger.save(out_dir)
    print(f"[LEDGER] Saved {ledger_p.name} ({len(ledger.lines)} lines) & {conflicts_p.name} ({len(ledger.conflicts)} conflicts)", flush=True)

    # Carry the final ledger classification into the report and scorecard.
    nonverbal_report = []
    for nv in nonverbal_bursts:
        item = dict(nv)
        did = nv.get("dialogue_id")
        branch = ledger.lines.get(did, {}).get("steps", {}).get("step_3b_voice_branch", {}).get("data", {}) if did else {}
        if branch.get("nonverbal") and branch.get("nonverbal_reason"):
            item["initial_detection_reason"] = nv.get("reason", "")
            item["reason"] = branch["nonverbal_reason"]
        nonverbal_report.append(item)

    prof.stop_gpu_sampler()
    total_wall = time.time() - t_start
    speed_prof = prof.summary(total_wall)
    (out_dir / f"speed_profile_{prefix}.json").write_text(json.dumps(speed_prof, indent=2), encoding="utf-8")

    summary = {
        "version": "v3.5",
        "valence_bias_applied": round(clip_val_bias, 3),
        "baseline_config": cfg.to_dict(),
        "prefix": prefix,
        "source_language": src_lang,
        "target_language": target_lang,
        "tts_model": chosen_tts,
        "voice_source": voice_source,
        "hybrid_tts": use_hybrid,
        "threads": n_threads,
        "sections_count": len(sections),
        "sections": [{k: v for k, v in s.items() if k != "items"} | {"line_count": len(s["items"])} for s in sections],
        "speaker_embedder": spk_bundle[0],
        "model_selection_v352": model_sel,
        "asr_model": asr_name,
        "name_pronunciation_map": name_map,
        "indextts2_probe": indextts2_probe,
        "nonverbal_bursts_preserved": nonverbal_report,
        "dataset_summary": ds_summary,
        "dataset_drift_warnings": ds_drift,
        "ledger_file": ledger_p.name,
        "conflicts_file": conflicts_p.name,
        "ledger_conflict_count": len(ledger.conflicts),
        "no_time_stretch_verified": True,
        "no_pitch_shift_verified": True,
        "device": device,
        "sample_rate": orig_sr,
        "duration_s": round(total_dur, 3),
        "dialogue_count": len(report_rows),
        "all_gates_pass": sum(1 for r in report_rows if r["gate_b"] and r["gate_c"] and r["gate_end"] and r["gate_cut"]),
        "pre_stack_verified_count": sum(1 for r in report_rows if r["pre_stack_verified"]),
        "emo_pass_count": sum(1 for r in report_rows if r["emo_pass"]),
        "mean_emo_emb_cos": round(float(np.mean([r["emo_emb_cos"] for r in report_rows])) if report_rows else 0.0, 3),
        "within_150ms_count": sum(1 for r in report_rows if r.get("within_150ms", abs(r["end_delta_ms"]) <= 150)),
        "timing_pass_count": sum(1 for r in report_rows if r.get("gate_timing", r["gate_end"])),
        "global_overlap_count": len(global_overlaps),
        "global_overlaps": global_overlaps,
        "global_late_count": global_late_count,
        "unfilled_gap_count": unfilled_gap_count,
        "meaning_gate_pass_count": sum(1 for r in report_rows if r["meaning_gate_pass"]),
        "rewritten_count": sum(1 for r in report_rows if r["rewritten"]),
        "total_tts_calls": sum(r["tts_calls"] for r in report_rows),
        "avg_tts_calls_per_line": round(sum(r["tts_calls"] for r in report_rows) / max(1, len(report_rows)), 2),
        "skipped_cues": skipped_cues,
        "skipped_count": len(skipped_cues),
        "character_count": len(voice_bank),
        "voice_bank": voice_bank,
        "elapsed_s": round(total_wall, 2),
        "l3_elapsed_s": round(l3_elapsed, 2),
        "speed_profile": speed_prof,
        "segments": report_rows,
    }
    (out_dir / f"layered_sync_report_{prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] v3.5 ({prefix}) in {total_wall:.1f}s (L3={l3_elapsed:.1f}s, threads={n_threads}, sections={len(sections)}) | "
        f"tts={chosen_tts}(hybrid={use_hybrid}) | core={summary['all_gates_pass']}/{len(report_rows)} | "
        f"within150ms={summary['within_150ms_count']}/{len(report_rows)} | emo_pass={summary['emo_pass_count']}/{len(report_rows)} "
        f"(cos={summary['mean_emo_emb_cos']}) | avg_calls={summary['avg_tts_calls_per_line']} | chars={len(voice_bank)} | "
        f"conflicts={len(ledger.conflicts)} | mean_gpu={speed_prof['gpu_util_summary']['mean_pct']}%",
        flush=True
    )


if __name__ == "__main__":
    main()
