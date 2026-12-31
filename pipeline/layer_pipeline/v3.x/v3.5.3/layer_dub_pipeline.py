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
import argparse, concurrent.futures, json, os, re, subprocess, sys, tempfile, threading, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

# Import battle-tested v3.4 DSP / ASR / LLM / Demucs / placement helpers
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Modules shared byte-for-byte with the v3.5.3-dev (D) line live in v3.x/_shared/ (see
# pipeline/layer_pipeline/v3.x/_shared/README.md); add it to the path alongside this line's
# own directory so flat `import baseline_compat` etc. keep resolving after consolidation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_shared"))
import layer_dub_base as v34
import multi_character_fixes as fx353
# v3.6 item 31: real SepFormer-based overlapping-speaker audio separation (analysis-only; does not
# touch timing/placement/mixing, which were already correct -- see overlap_speaker_split.py docstring).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v3.6"))
try:
    import overlap_speaker_split as ovsplit
except Exception:
    ovsplit = None
# v3.6: late_line_fix.py (hard late-line prevention, merged into main) lives one version directory over;
# import it for identity_rerender_fits_window() rather than keeping a second, separately-drifting
# "does this rerender fit the timing window" check in the step_8b voice-identity gate below.
import late_line_fix
# v3.6 item 49: optional alternative TTS backend (IndexTTS-2.5) behind
# --tts-backend. Default pipeline behaviour is untouched; see tts_backends.py
# docstring for what is real vs. stubbed in this environment.
import tts_backends as v36tts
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
    ap.add_argument("--reuse-demucs-dir", default=None, help="Reuse already-separated Demucs stems for N=1/2/4 benchmarks")
    ap.add_argument("--discover-bg-speech", dest="discover_bg_speech", action="store_true", default=None)
    ap.add_argument("--no-bg-speech", dest="discover_bg_speech", action="store_false")
    ap.add_argument("--nonverbal-policy", default="keep_original", choices=["keep_original", "off"], help="v3.5.3: wordless vocalisations keep original audio")
    ap.add_argument("--preserve-nonverbals", dest="preserve_nonverbals", action="store_true", default=None)
    ap.add_argument("--no-nonverbals", dest="preserve_nonverbals", action="store_false")
    ap.add_argument("--probe-indextts2", action="store_true", default=False)
    ap.add_argument("--tts-backend", default="chatterbox", choices=["chatterbox", "indextts25"],
                     help="v3.6 item 49: TTS engine. 'chatterbox' (default) is the unchanged v3.5.3 path. "
                          "'indextts25' requires scripts/install_indextts2.sh on a GPU box; falls back to "
                          "chatterbox with a logged reason if the real package is not importable.")
    ap.add_argument("--indextts-emo-alpha", type=float, default=0.65,
                     help="IndexTTS-2.5 only: weight of the emotion-reference prompt vs. the speaker prompt.")
    ap.add_argument("--rerank-n", type=int, default=3,
                     help="IndexTTS-2.5 only: generate N candidate takes per line and pick the best "
                          "(v36tts.select_best_of_n), before the usual back-ASR/timing gates run.")
    ap.add_argument("--energy-transfer", action="store_true", default=False,
                     help="IndexTTS-2.5 only: duration-preserving RMS envelope transfer from the source "
                          "Korean line onto the winning English take (v36tts.energy_envelope_transfer).")
    ap.add_argument("--energy-transfer-strength", type=float, default=0.65)
    ap.add_argument("--overlap-speaker-split", dest="overlap_speaker_split", action="store_true", default=None,
                    help="v3.6 item 31: separate overlapping-speaker audio (SepFormer) before analysing each line; default on except under --baseline v3.2")
    ap.add_argument("--no-overlap-speaker-split", dest="overlap_speaker_split", action="store_false")
    # v3.5.2 configurable detectors (None = fall back to <show_dataset>/show_config.json, then default)
    ap.add_argument("--emotion-model", dest="emotion_model", default=None,
                    choices=["auto", "wavlm-large-dim", "sensevoice", "emotion2vec", "audeering"])
    ap.add_argument("--speaker-model", dest="speaker_model", default=None,
                    choices=["auto", "wavlm-base-plus-sv", "wavlm-large"])
    ap.add_argument("--emotion-fusion", dest="emotion_fusion", default=None, choices=["auto", "single"])
    ap.add_argument("--instances", default=None, help="K or auto: GPU model instances (multi-instance POC)")
    ap.add_argument("--voice-source", dest="voice_source", choices=["dataset_or_clone", "synthetic"],
                    default="dataset_or_clone",
                    help="v3.5.3 items 41/42: dataset_or_clone (default) applies the voice order rule "
                         "(reuse a per-show character reference, else clone from that character's own "
                         "clean lines) and gates cloned lines with a bounded (<=2 retries) fingerprint "
                         "identity check; synthetic keeps the legacy ready-made anchor voices, only for "
                         "--baseline v3.2 reproduction.")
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
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    cfg = resolve_baseline_config(args)
    args.tts_model = cfg.tts_model
    args.max_tts_calls = cfg.max_tts_calls
    args.discover_bg_speech = cfg.discover_bg_speech
    args.preserve_nonverbals = cfg.preserve_nonverbals

    # ==================== v3.5.3 items 41/42: voice order + fingerprint-gated retries ====================
    # Rule 10 (HANDOFF.md): (1) reuse the per-show dataset voice if this character's fingerprint is
    # already registered; (2) else, if the segment has no words, keep the original audio; (3) else clone
    # from the character's own clean lines and register the new fingerprint. No ready-made synthetic
    # voices except under --baseline v3.2 (golden reproduction), where this stays fully disabled.
    import voice_reference_resolver as vr353
    voice_source = vr353.resolve_voice_source(args)
    clone_voices = (voice_source == "dataset_or_clone") and (cfg.baseline != "v3.2")
    if clone_voices and not getattr(args, "show_dataset", None):
        args.show_dataset = str(Path(args.work_dir) / "show_dataset_v353")
    # v353_char_fps: {character_id: unit WavLM-SV fingerprint}, filled once voices are resolved below.
    # The TTS loop (process_section) uses this for the bounded fingerprint identity-retry gate (item 42).
    v353_char_fps: dict[str, np.ndarray] = {}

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
    import nonverbal_gate as nvgate
    from emotion_fusion import resolve_models, fuse_emotion
    from emotion_speaker_detectors import (
        load_wavlm_large_speaker_bundle,
        install_wavlm_large_speaker_support,
        load_sensevoice,
        predict_sensevoice,
        load_emotion2vec,
        predict_emotion2vec,
    )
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
        # Issue #67: these loaders each silently downgrade quality on a broad `except Exception:`
        # with only a bare print(), never recorded in the pipeline ledger. Record every fallback
        # that actually happened, using the same freeze_global() convention already used for
        # model_selection_v352 below.
        _model_fallbacks = {}
        if ag_mod is None:
            _model_fallbacks["age_gender"] = "unavailable; using F0-only age/gender fallback"
        if ser_mod is None:
            _model_fallbacks["ser"] = "unavailable; using acoustic emotion fallback"
        if utmos_mod is None:
            _model_fallbacks["utmos"] = "unavailable; using acoustic MOS fallback"
        if isinstance(spk_bundle, tuple) and spk_bundle and spk_bundle[0] != "wavlm" and model_sel["speaker_model"] != "wavlm-large":
            _model_fallbacks["speaker_embedder"] = f"primary WavLM unavailable; degraded to '{spk_bundle[0]}'"
        if _model_fallbacks:
            try:
                ledger.freeze_global("model_loader_fallbacks", _model_fallbacks)
            except Exception as _e:
                print(f"[MODELS] fallback ledger record skipped: {_e}", flush=True)
    # v3.6 (closes item 26 "flat emotion"): load SenseVoice (category owner) and emotion2vec+
    # (tie-breaker) only when the fusion path that is actually designed to use them is active.
    # Both are optional -- if either fails to load (no GPU/network/model cache), fall back to the
    # dims/legacy-only fusion that already existed, same broad-except pattern as the other optional
    # detectors in this file (e.g. overlap_speaker_split above).
    sv_model = None
    e2v_model = None
    _detectors_on = model_sel.get("emotion_fusion") == "auto" and cfg.baseline != "v3.2"
    if _detectors_on:
        with prof.track("load_emotion_category_detectors"):
            if "sv" in sm:
                sv_model = sm["sv"]
            else:
                try:
                    sv_model = load_sensevoice(device)
                except Exception as _e:
                    print(f"[DET] SenseVoice unavailable, emotion fusion will skip the sensevoice vote: {_e}", flush=True)
                    sv_model = None
                if shared_models is not None:
                    sm["sv"] = sv_model
            if "e2v" in sm:
                e2v_model = sm["e2v"]
            else:
                try:
                    e2v_model = load_emotion2vec()
                except Exception as _e:
                    print(f"[DET] emotion2vec+ unavailable, emotion fusion will skip the emotion2vec vote: {_e}", flush=True)
                    e2v_model = None
                if shared_models is not None:
                    sm["e2v"] = e2v_model

    # ==================== GLOBAL PHASE 3: Dialogue Discovery / Overlap Split / Unsubtitled BG Speech ====================
    src_lang = args.source_lang
    nonverbal_bursts = []
    _nv_enabled = (cfg.baseline != "v3.2") and (getattr(args, "nonverbal_policy", "keep_original") != "off")
    v353_nv_bursts = []
    if args.dialogues:
        raw_dialogues = json.loads(Path(args.dialogues).read_text(encoding="utf-8"))
        # Issue #79: externally-supplied --dialogues JSON wasn't validated as start-time-sorted.
        # Several places below index neighbors by list position (dialogues[i-1]/dialogues[i+1]) to
        # get prev_e/next_s, which silently corrupts those timing calculations -- especially when
        # combined with --no-bg-speech -- if the input file's ordering doesn't match start time.
        # Sort it here and warn loudly if it wasn't already sorted, so a real ordering bug in the
        # user's input file is visible instead of being silently "fixed" with no trace.
        _unsorted_dialogues = [raw_dialogues[i]["dialogue_id"] for i in range(len(raw_dialogues) - 1)
                               if float(raw_dialogues[i]["start"]) > float(raw_dialogues[i + 1]["start"])]
        if _unsorted_dialogues:
            print(f"[WARNING] --dialogues input was not sorted by start time (out-of-order before: "
                  f"{_unsorted_dialogues[:5]}{'...' if len(_unsorted_dialogues) > 5 else ''}); "
                  f"sorting now. Check the input file -- this may indicate a real ordering bug.", flush=True)
        raw_dialogues = sorted(raw_dialogues, key=lambda d: float(d["start"]))
        dialogues = split_and_tag_overlaps(raw_dialogues, vocals_mono=vocals_mono, sr=orig_sr)
        if cfg.baseline != "v3.2":
            dialogues = split_mixed_speaker_cues(dialogues, vocals_mono, orig_sr, ag_proc, ag_mod, device)
        if src_lang == "auto":
            src_lang = "ko"
        # Optional: discover unsubtitled background speech + non-verbal vocalizations
        if args.discover_bg_speech or args.preserve_nonverbals:
            with prof.track("bg_speech_and_nonverbals"):
                if args.discover_bg_speech:
                    bg_lines = discover_unsubtitled_bg_speech(
                        vocals_mono, orig_sr, dialogues, asr_model, llm_tok, llm_mod,
                        src_lang, target_lang, v34.run_silero_vad_on_vocals, v34.is_tonal_sfx,
                        v34._is_hallucination_text, v34.rms_db, v34.resample_audio, v34.llm_chat
                    )
                    v353_bg_decisions = []
                    if bg_lines and cfg.baseline != "v3.2":
                        # v3.5.3.4: reject duplicates / garbled / unproven overlapping background lines
                        def _emb353(w, s_):
                            return v34.extract_speaker_embedding(spk_bundle, w, s_, device)
                        def _sep353(voc, s_, a_, b_):
                            return fx353.separate_two_speakers(voc, s_, a_, b_)
                        bg_lines, v353_bg_decisions = fx353.filter_bg_candidates(
                            bg_lines, dialogues, vocals_mono, orig_sr, embed_fn=_emb353, separate_fn=_sep353,
                            asr_model=asr_model, lang=src_lang)
                        for _d in v353_bg_decisions:
                            if _nv_enabled and _d.get("nonverbal_burst"):
                                v353_nv_bursts.append(_d["nonverbal_burst"])
                            print(f"[BG-FILTER] {_d['dialogue_id']} keep={_d['keep']} {_d['reason']} | {_d.get('src_asr','')} -> {_d.get('text','')}", flush=True)
                    if bg_lines:
                        dialogues.extend(bg_lines)
                        dialogues.sort(key=lambda d: d["start"])
                if args.preserve_nonverbals:
                    nonverbal_bursts = detect_nonverbal_bursts(
                        vocals_mono, orig_sr, dialogues, asr_model,
                        v34.rms_db, v34.is_tonal_sfx, v34.transcribe_16k_full
                    )
                    if _nv_enabled and v353_nv_bursts:
                        nonverbal_bursts = fx353.merge_nonverbal_bursts_v353(nonverbal_bursts, v353_nv_bursts)
                    print(f"[NONVERBAL] Detected {len(nonverbal_bursts)} zero-word non-verbal vocalizations (incl. {len(v353_nv_bursts)} v3.5.3 gate)", flush=True)
    else:
        with prof.track("source_asr_and_vad"):
            src_asr_model, _ = v34.load_source_whisper("auto")
            try:
                dialogues, src_lang = v34.discover_dialogues_from_vocals(
                    vocals_mono, orig_sr, src_asr_model, llm_tok, llm_mod,
                    source_lang_override=args.source_lang, nonverbal_guard=_nv_enabled)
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
            (out_dir / f"dialogues_auto_{prefix}.json").write_text(json.dumps(dialogues, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==================== GLOBAL PHASE 4: Pre-cached Base + Emotional Anchors ====================
    anchor_dir = Path(args.anchor_dir) if args.anchor_dir else (work_dir / "anchors_v35_cache")
    with prof.track("anchor_load_and_analysis"):
        anchors = load_precached_anchors_v35(anchor_dir, asr_model, ag_proc, ag_mod, utmos_mod, device)

    # ==================== v3.6 item 31: separate overlapping-speaker audio before analysis ====================
    _ovsplit_on = bool(args.overlap_speaker_split) if args.overlap_speaker_split is not None else (cfg.baseline != "v3.2")
    overlap_split_audio: dict = {}
    if _ovsplit_on and ovsplit is not None and any(d.get("is_overlapping") for d in dialogues):
        try:
            overlap_split_audio = ovsplit.split_all_overlap_groups(
                dialogues, vocals_mono, orig_sr, log=lambda m: print(m, flush=True))
        except Exception as _e:
            print(f"[OVERLAP-SPLIT] disabled for this run due to an error: {_e}", flush=True)
            overlap_split_audio = {}
    elif _ovsplit_on and ovsplit is None:
        print("[OVERLAP-SPLIT] overlap_speaker_split module unavailable (v3.6 dir not importable) -- raw mixture kept for overlapping lines", flush=True)

    # ==================== GLOBAL PHASE 5: Source Line Voice + Emotion + Speaker Embedding Analysis ====================
    snapped = []
    with prof.track("voice_analysis_source"):
        prev_snap_e = 0.0
        for i, d in enumerate(dialogues):
            prev_e = prev_snap_e if cfg.snap_mode == "v3.2" else (dialogues[i - 1]["end"] if i > 0 else 0.0)
            next_s = dialogues[i + 1]["start"] if i + 1 < len(dialogues) else total_dur
            has_sp, sp_ev = v34.check_cue_speech_presence(vocals_mono, orig_sr, d["start"], d["end"], asr_model)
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
            # v3.6 item 31: if this line's analysis window overlaps a sibling speaker's, swap in the
            # SepFormer-separated single-speaker stream for THIS line's analysis only (gender/age/
            # emotion/speaker-embedding below). Timing (s0/s1, ko_st/ko_en, seg_v/seg_m) is untouched --
            # the standing rule is never to change timing, only what we measure from the audio.
            ov_res = overlap_split_audio.get(d.get("dialogue_id")) if d.get("is_overlapping") else None
            if ov_res and ov_res.get("accepted") and ov_res.get("audio") is not None and ov_res["audio"].size >= int(0.18 * orig_sr):
                seg_an = ov_res["audio"]
            feat = v34.analyze_voice_features(seg_an, orig_sr) if has_sp else {}
            ag = v34.predict_age_gender(ag_proc, ag_mod, seg_an, orig_sr, device) if has_sp else {}
            ser_emo, ser_conf = v34.predict_ser_emotion(ser_fe, ser_mod, seg_an, orig_sr, device) if has_sp else ("neu", 0.0)
            emo_dim = predict_emo_dim(emo_proc, emo_mod, seg_an, orig_sr, device, v34.resample_audio) if has_sp else {"arousal": 0.5, "dominance": 0.5, "valence": 0.5, "emo_emb": None}
            spk_emb = v34.extract_speaker_embedding(spk_bundle, seg_an, orig_sr, device) if has_sp else None

            # v3.6 (closes item 26 "flat emotion"): actually invoke the sensevoice/emotion2vec category
            # detectors that fuse_emotion() is designed to combine, instead of only ever feeding it
            # dims/legacy votes. Both write their analysis segment to a short-lived temp wav because
            # predict_sensevoice/predict_emotion2vec take a file path, same as every other FunASR call
            # in this codebase; the temp file is removed right after the call either way.
            sv_vote, e2v_vote = None, None
            if has_sp and (sv_model is not None or e2v_model is not None):
                _det_tmp = None
                try:
                    _det_fd, _det_tmp = tempfile.mkstemp(suffix=".wav")
                    os.close(_det_fd)
                    sf.write(_det_tmp, seg_an, orig_sr, subtype="PCM_16")
                    if sv_model is not None:
                        try:
                            sv_vote = predict_sensevoice(sv_model, _det_tmp, lang=src_lang)
                        except Exception as _e:
                            print(f"[DET] sensevoice failed for this line, vote skipped: {_e}", flush=True)
                            sv_vote = None
                    if e2v_model is not None:
                        try:
                            e2v_vote = predict_emotion2vec(e2v_model, _det_tmp)
                        except Exception as _e:
                            print(f"[DET] emotion2vec failed for this line, vote skipped: {_e}", flush=True)
                            e2v_vote = None
                except Exception as _e:
                    print(f"[DET] sensevoice/emotion2vec analysis segment could not be written, both votes skipped: {_e}", flush=True)
                finally:
                    if _det_tmp is not None:
                        try:
                            os.remove(_det_tmp)
                        except OSError:
                            pass

            ac_g = feat.get("gender", "U")
            w2v_g = ag.get("w2v_gender", "U")
            w2v_conf = float(ag.get("w2v_gender_conf", 0.0))
            f0_m = feat.get("f0_med")
            # Issue #78: call the canonical gender_from_signals() ladder instead of duplicating it
            # inline (the two had drifted and disagreed on some inputs).
            orig_g, _orig_g_conf, _orig_g_why = fx353.gender_from_signals(f0_m, w2v_g, w2v_conf, ac_g)

            orig_age = v34.vote_age_band(feat.get("f0_med"), orig_g, ag) if has_sp else "adult"
            ko_asr_txt = d.get("src_asr", "")
            if has_sp and not ko_asr_txt:
                ko_asr_txt, _ = v34.transcribe_16k_full(asr_model, seg_v, orig_sr, need_words=False, language=(None if src_lang == "auto" else src_lang))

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
                "overlap_scene_group": d.get("overlap_scene_group"),
                "overlap_speaker_split_accepted": bool(ov_res.get("accepted")) if ov_res else False,
                "overlap_speaker_split_reason": (ov_res.get("reason") if ov_res else None),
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
                "sensevoice_vote": sv_vote,
                "emotion2vec_vote": e2v_vote,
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

    # ==================== GLOBAL PHASE 6: Batched Scene-Context Emotion + WavLM Voice Lock + Show Dataset ====================
    with prof.track("scene_emotion_batch"):
        classify_scene_emotions_batch(snapped, llm_tok, llm_mod, v34.llm_chat)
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
                if it.get("sensevoice_vote"):
                    _votes["sensevoice"] = it["sensevoice_vote"]
                if it.get("emotion2vec_vote"):
                    _votes["emotion2vec"] = it["emotion2vec_vote"]
                _fused = fuse_emotion(_votes, lang=src_lang)
                it["emotion_votes"] = _votes
                it["emotion_fusion"] = _fused
                if _fused.get("final_emotion") and _fused["final_emotion"] not in ("unknown", "other"):
                    it["target_emo_cat"] = _fused["final_emotion"]
                if _fused.get("final_intensity") is not None:
                    it["target_intensity"] = float(_fused["final_intensity"])
        # v3.6 (item 43): unconditional text-polarity/topic override, independent of SenseVoice/char-stems
        # availability -- a sad or death-topic line must never be synthesized as "happy", regardless of
        # what the dims/legacy fusion above decided from (possibly Demucs-degraded) acoustic features alone.
        if cfg.baseline != "v3.2":
            import v353_emotion as em353
            for it in snapped:
                if not it.get("has_speech", True):
                    continue
                did = it["dialogue_id"]
                sv = {"cat_raw": "unknown", "cat": "unknown"}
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
    with prof.track("speaker_clustering"):
        _, voice_bank, ds_drift = cluster_characters_v35(
            snapped, anchors, spk_kind=('wavlm' if spk_bundle[0] == 'wavlm_large' else spk_bundle[0]), cos_min=(WAVLM_LARGE_COS_MIN if spk_bundle[0] == 'wavlm_large' else 0.82), max_f0_diff_hz=40.0, show_dataset=show_ds
        )
    # v3.6: never stack a background-chatter line on a foreground line of the same character --
    # drop_bg_same_character() was fully written but never actually called anywhere in the real
    # pipeline. character_id is only known after cluster_characters_v35 above, which is exactly
    # the "after voice lock" point its own docstring calls for.
    with prof.track("drop_bg_same_character"):
        _, _bg_same_char_dropped = fx353.drop_bg_same_character(snapped)
        if _bg_same_char_dropped:
            _dropped_ids = {d["dialogue_id"] for d in _bg_same_char_dropped}
            for it in snapped:
                if it["dialogue_id"] in _dropped_ids:
                    # Same convention as every other skip decision in this loop: leave the item
                    # in `snapped` (ledger/step bookkeeping already expects one entry per
                    # dialogue_id) but mark it as not having speech to dub, so every downstream
                    # "if not it.get('has_speech', True): continue" guard skips it.
                    it["has_speech"] = False
                    it["bg_same_character_dropped"] = True
            for _d in _bg_same_char_dropped:
                print(f"[BG-SAME-CHAR] {_d['dialogue_id']} dropped: {_d['reason']}", flush=True)
                try:
                    ledger.freeze(_d["dialogue_id"], "step_1b_bg_same_character_drop", {
                        "dropped": True, "reason": _d["reason"],
                    })
                except Exception as _e:
                    print(f"[BG-SAME-CHAR] ledger write skipped for {_d['dialogue_id']}: {_e}", flush=True)
    if not cfg.voice_lock:
        for it in snapped:
            if it.get("has_speech", True):
                it["locked_anchor"] = pick_best_anchors_v32(anchors, it["orig_gender"], it.get("orig_f0_hz"))[0]

    if clone_voices:
        with prof.track("v353_voice_order"):
            import voice_fingerprint_gate as vfp353

            def _embed_fn(w, s_):
                return v34.extract_speaker_embedding(spk_bundle, w, s_, device)

            _needed = sorted(voice_bank)
            _res, _analysis = vr353.build_line_level_res(snapped, voice_bank, vocals_mono)
            _show_ds_dir = show_ds.ds_dir if show_ds is not None else Path(args.show_dataset)
            _v353_refs = vr353.resolve_voice_references(
                _res, _analysis, orig_sr, _show_ds_dir,
                background=v34.to_mono(no_vocals), nonverbal=nonverbal_bursts, embed_fn=_embed_fn,
                scene=prefix, characters=_needed, episode=None, shared_lookup=True)
            if show_ds is not None:
                # Keep the in-memory dataset in sync so a later save cannot overwrite registered voices.
                show_ds.characters = vr353._registry(show_ds.ds_dir)
            (out_dir / f"voice_refs_{prefix}.json").write_text(
                json.dumps(_v353_refs, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
            _clone_anchors = vr353.anchor_records(_v353_refs)
            anchors.update(_clone_anchors)
            for cid in _needed:
                _r = _v353_refs.get(cid, {})
                if _r.get("usable"):
                    _key = f"clone::{_r['dataset_character']}"
                    for it in snapped:
                        if it.get("character_id") == cid and it.get("has_speech", True):
                            it["locked_anchor"] = _key
                    voice_bank[cid]["locked_anchor"] = _key
                    voice_bank[cid]["anchor_voice"] = _key
                    voice_bank[cid]["voice_source"] = voice_source
                    voice_bank[cid]["reference_status"] = _r.get("status")
                    print(f"[VOICE-ORDER] {cid} -> {_key}: {_r['status']} duration={_r.get('duration_s', 0)}s", flush=True)
                else:
                    # No usable dataset/clone reference could be built for this character (too little
                    # clean single-speaker audio, music bleed, or a detected child voice). Divergence from
                    # the dev monolith, which blocks the character entirely in this case: dropping every
                    # line of a character outright is a bigger behavior change than this port should make
                    # without a GPU listen, so this run keeps that character's existing synthetic anchor
                    # and flags it clearly for review instead of silently losing lines.
                    print(f"[VOICE-ORDER] {cid}: no usable dataset/clone reference "
                          f"({_r.get('status')}: {_r.get('flag', '')}); keeping the synthetic anchor "
                          f"{voice_bank[cid]['locked_anchor']} for this run.", flush=True)

            # Per-line fingerprint lookup + voice-order branch (item 41), frozen into the ledger for audit,
            # mirroring the v3.5.3-dev step_3b decision record.
            _reg_before = vr353._registry(_show_ds_dir)
            _reg_fps = vfp353.registry_voiceprints(_reg_before)
            for cid in _needed:
                _fp = vfp353.stem_fingerprint(vocals_mono, orig_sr, _res["segments"].get(cid, []), _embed_fn)
                if _fp is None:
                    _r = _v353_refs.get(cid, {})
                    if _r.get("usable") and _r.get("path"):
                        try:
                            _wav, _wsr = sf.read(_r["path"], dtype="float32")
                            _fp = vfp353.unit(_embed_fn(v34.to_mono(_wav), _wsr))
                        except Exception:
                            _fp = None
                if _fp is not None:
                    v353_char_fps[cid] = _fp
                _g_ch = voice_bank[cid]["gender"]
                _lk = vfp353.lookup_dataset_fingerprint(_fp, _reg_fps, _g_ch)
                print(f"[FINGERPRINT] {cid} gender={_g_ch} found={_lk['fingerprint_found']} "
                      f"dataset={_lk['dataset_character']} cos={_lk['similarity']}", flush=True)
                for it in snapped:
                    if it.get("character_id") != cid:
                        continue
                    did = it["dialogue_id"]
                    _src_txt = it.get("ko_asr") or it.get("ref_text", "")
                    _nv = fx353.classify_nonverbal_v353(_src_txt, subtitle=it.get("ref_text", ""))
                    # v3.6 (Finding D): nonverbal_gate.py's classify()/split_mixed() implement item
                    # 40's own documented "split a segment that mixes real words with a laugh" case,
                    # but were previously reachable only from preflight_check.py's import-sanity
                    # check and their own test file -- never from a real line decision. Run the
                    # richer classifier here too (same inputs as the v353 one above) so a line that
                    # mixes words and a vocalisation is actually detected as such by the real
                    # pipeline, and compute the word/vocalisation split for the record.
                    _nv_gate = nvgate.classify(
                        {"dialogue_id": did, "start": it["start"], "end": it["end"],
                         "src_asr": _src_txt, "ref_text": it.get("ref_text", "")},
                        sv_events=(it.get("sensevoice_vote") or {}).get("events"),
                        prior_nonverbal=bool(_nv["nonverbal"]), prior_reason=_nv.get("reason", ""),
                        policy=getattr(args, "nonverbal_policy", "keep_original"),
                    )
                    it["nonverbal_gate"] = _nv_gate
                    if _nv_gate.get("mixed_words_and_vocalisation"):
                        _mix_a = float(it.get("snap_start", it["start"]))
                        _mix_b = float(it.get("snap_end", it["end"]))
                        _word_spans = None
                        try:
                            _mix_seg = v34.slice_time(vocals_mono, orig_sr, _mix_a, _mix_b)
                            _, _mix_words = v34.transcribe_16k_full(
                                asr_model, _mix_seg, orig_sr, need_words=True,
                                language=(None if src_lang == "auto" else src_lang))
                            _word_spans = [(_mix_a + w["start"], _mix_a + w["end"]) for w in (_mix_words or [])]
                        except Exception as _e:
                            print(f"[NONVERBAL-GATE] {did}: could not get word timestamps for the mixed "
                                  f"words+vocalisation split, split_mixed will note 'no timestamps': {_e}", flush=True)
                        it["mixed_nonverbal_split"] = nvgate.split_mixed(
                            {"start": _mix_a, "end": _mix_b}, vocals_mono, orig_sr, word_spans=_word_spans)
                        print(f"[NONVERBAL-GATE] {did}: mixed words+{_nv_gate.get('evidence')} detected; "
                              f"vocalisation_spans={it['mixed_nonverbal_split'].get('vocalisation_spans')}", flush=True)
                    _has_words = bool(it.get("has_speech", True)) and bool((it.get("ref_text") or "").strip()) and not _nv["nonverbal"]
                    _br = vfp353.decide_line_voice(lookup=_lk, has_words=_has_words, nonverbal=bool(_nv["nonverbal"]),
                                                   nonverbal_reason=_nv.get("reason", ""),
                                                   policy=getattr(args, "nonverbal_policy", "keep_original"))
                    it["v353_voice_branch"] = _br["branch"]
                    # Enforce the decision, don't just log it (this used to be the critical gap: the
                    # branch was computed and frozen to the ledger, but nothing downstream read it, so a
                    # line classified "keep original" still went through full TTS synthesis, violating
                    # HANDOFF.md standing rule 11). Reuses the same mechanism --preserve-nonverbals /
                    # detect_nonverbal_bursts already uses (splice into `nonverbal_bursts` so GLOBAL PHASE
                    # 11 restores vocals_mono[start:end], and flip has_speech so process_section's existing
                    # has_speech-gated skip path never sends it through TTS) rather than inventing a new,
                    # parallel "keep original" path.
                    nonverbal_bursts, _enforced = fx353.enforce_keep_original_decision_v353(
                        it, _br, nonverbal_bursts, vocals_mono, orig_sr)
                    try:
                        ledger.freeze(did, "step_3b_voice_branch", {
                            "character": cid, "fingerprint_found": _br["fingerprint_found"],
                            "fingerprint_similarity": _br["fingerprint_similarity"],
                            "dataset_character": _br["dataset_character"], "has_words": _has_words,
                            "voice_branch": _br["branch"], "voice": _br["voice"], "reason": _br["reason"],
                            "nonverbal": bool(_nv["nonverbal"]), "nonverbal_reason": _nv.get("reason", ""),
                            "keep_original_enforced": _enforced,
                            "mixed_words_and_vocalisation": bool(_nv_gate.get("mixed_words_and_vocalisation")),
                        })
                    except Exception as _e:
                        print(f"[VOICE-ORDER] ledger write skipped for {did}: {_e}", flush=True)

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

    # ==================== v3.5.3 STEP 1: per-character source stems (item 24) ====================
    # Runs AFTER dialogue discovery / overlap split / unsubtitled bg-speech discovery / non-verbal
    # detection (Phase 3) AND after voice-lock / emotion-target decisions (Phase 6, `step_3_voice_lock`
    # and `step_4_emotion_target` above), so `dialogues`, `bg_lines` (already merged into `dialogues`),
    # `nonverbal_bursts`, and every `snapped[i]["character_id"]`/`locked_anchor`/`target_emo_cat"` are
    # fully finalized and frozen before this step ever touches anything. That ordering is what makes
    # "building stems only ADDS files, never changes existing speech detection OR voice assignment"
    # true by construction, not just by intent (HANDOFF.md item 24 / v3.6/NOTES.md section 6). It also
    # runs on a `.copy()` of `vocals_mono` and under an RNG snapshot/restore, so even a third-party
    # model call this code can't fully audit (SpeechBrain SepFormer, HF feature extractors) cannot leak
    # a stray mutation or RNG draw into the rest of the run.
    v353_char = None
    if getattr(args, "char_stems", False) and cfg.baseline != "v3.2":
        _rng_snapshot = (_random.getstate(), np.random.get_state(), torch.get_rng_state(),
                         torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        try:
            import char_stems as cs353
            with prof.track("v353_character_stems"):
                # Overlap hints: pairwise overlap windows between dash-split sub-cues that share the
                # same original cue (already computed by split_and_tag_overlaps/split_mixed_speaker_cues
                # above -- no need to re-read args.dialogues from disk or re-run the splitter).
                _groups: dict = {}
                for _d in dialogues:
                    _g = _d.get("overlap_scene_group")
                    if _g and _d.get("split_from_dash"):
                        _groups.setdefault(_g, []).append(_d)
                _hints = []
                for _members in _groups.values():
                    for _i in range(len(_members)):
                        for _j in range(_i + 1, len(_members)):
                            _a = max(float(_members[_i]["start"]), float(_members[_j]["start"]))
                            _b = min(float(_members[_i]["end"]), float(_members[_j]["end"]))
                            if _b > _a:
                                _hints.append((round(_a, 3), round(_b, 3)))
                # Line spans: every finalized dialogue/bg-speech span (bg lines are already merged into
                # `dialogues` by this point), used only to detect a speaker change inside one line.
                _spans = [(float(_d["start"]), float(_d["end"])) for _d in dialogues]
                _ds_fp = None
                if args.show_dataset and (Path(args.show_dataset) / "character_registry.json").exists():
                    try:
                        _reg = json.loads((Path(args.show_dataset) / "character_registry.json").read_text(encoding="utf-8"))
                        _ds_fp = {k: np.asarray(v["voiceprint"], dtype=np.float32) for k, v in _reg.items() if v.get("voiceprint")}
                    except Exception:
                        _ds_fp = None
                _voc_for_stems = vocals_mono.copy()
                v353_char = cs353.build_character_stems(
                    _voc_for_stems, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device),
                    lambda w, s_: v34.predict_age_gender(ag_proc, ag_mod, w, s_, device),
                    overlap_hints=_hints, line_spans=_spans, dataset_fingerprints=_ds_fp)
                v353_char = cs353.prune_fragment_stems(
                    v353_char, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device))
                cs353.save_stems(v353_char, orig_sr, out_dir / f"char_stems_{prefix}", prefix)
                print(f"[CHAR-STEMS] {len(v353_char['stems'])} character stems: {sorted(v353_char['stems'])}", flush=True)
        except Exception as _e:
            print(f"[CHAR-STEMS] disabled after error: {_e}", flush=True)
            v353_char = None
        finally:
            # Restore RNG state exactly as it was before this step, regardless of success/failure, so
            # every draw downstream (TTS sampling, etc.) is bit-identical to a --char-stems=0 run.
            _random.setstate(_rng_snapshot[0])
            np.random.set_state(_rng_snapshot[1])
            torch.set_rng_state(_rng_snapshot[2])
            if _rng_snapshot[3] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(_rng_snapshot[3])

    # ==================== GLOBAL PHASE 7: Load TTS Model(s) ONCE ====================
    indextts2_probe = None
    if args.probe_indextts2:
        indextts2_probe = probe_indextts2(snapped[:4], anchors, asr_model, utmos_mod, emo_proc, emo_mod, ser_fe, ser_mod, device)

    spk_kind_name = spk_bundle[0]
    if clone_voices:
        # Items 41/42 need the WavLM-SV embedder again after TTS, for the bounded fingerprint identity-
        # retry gate (step_8b in process_section). Bug fixed while porting these items: this block used
        # to unconditionally drop the local reference to the embedder right here, before any line was
        # synthesized, which would have made that gate silently unable to check anything. Keep the real
        # spk_bundle (not the (kind, None, None) placeholder) whenever clone_voices is active.
        pass
    elif shared_models is None:
        # Free speaker embedder VRAM after Phase 6 (clustering is complete!) to give Hybrid TTS room on 24GB GPUs
        try:
            del spk_bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        spk_bundle = (spk_kind_name, None, None)
    else:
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
            _ref_texts = [it["ref_text"] for it in snapped if it["has_speech"]]
            # v3.6: collapse same-name spelling drift across lines (e.g. a translation typo like
            # "Ume Hye-rin" next to the correct "Um Hye-rin") BEFORE probing pronunciation, so
            # every line probes/synthesizes one canonical spelling (HANDOFF.md item 30 & section 10 priority 2 / known
            # bug #4). fx353.build_name_map_v353 already prefers "Um" over "Ume" when both
            # spellings are seen; passing llm_fn also covers the case where the translation is
            # *consistently* mis-romanized (no "Um Hye-rin" variant ever appears to prefer), by
            # asking the already-loaded LLM for one Revised-Romanization spelling from the
            # Korean source -- that fallback existed in v353_fixes.py but was never wired to an
            # llm_fn, so it never ran.
            v353_names = fx353.build_name_map_v353(
                _ref_texts, [it.get("ko_asr", "") for it in snapped if it["has_speech"]],
                glossary=saved_glossary,
                llm_fn=lambda p: v34.llm_chat(llm_tok, llm_mod, p, max_new_tokens=40, do_sample=False),
            )
            for it in snapped:
                it["ref_text"] = fx353.apply_name_map_v353(it["ref_text"], v353_names)
            print(f"[NAME-MAP-v353] {json.dumps(v353_names['clusters'], ensure_ascii=False)}", flush=True)
            _ref_texts = [it["ref_text"] for it in snapped if it["has_speech"]]
            name_map = v34.build_name_pronunciation_map(
                _ref_texts,
                llm_tok, llm_mod, tts_model, chosen_tts, tts_sr, asr_model, probe_anch,
                strict_probe=cfg.strict_name_probe,
            )
            for k, v in v353_names["canonical"].items():
                name_map.setdefault(k, v)
            for c, r in v353_names["tts"].items():
                name_map[c] = r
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

    # v3.6 item 49: build the IndexTTS-2.5 backend once if requested. Logged
    # fallback happens at most once per run, not once per line.
    _indextts25_backend = None
    _indextts25_unavailable_reason = None
    if getattr(args, "tts_backend", "chatterbox") == "indextts25":
        _indextts25_backend = v36tts.build_backend("indextts25")
        if not _indextts25_backend.is_available():
            _indextts25_unavailable_reason = repr(getattr(_indextts25_backend, "_import_error", "unknown"))
            print(
                f"[TTS-BACKEND] --tts-backend indextts25 requested but the real IndexTTS-2.5 package "
                f"is not importable here ({_indextts25_unavailable_reason}). Every line will fall back "
                f"to {chosen_tts} (Chatterbox). Run scripts/install_indextts2.sh on a GPU box with "
                f"internet access to use the real backend.",
                flush=True,
            )

    def _synth_with_indextts25_or_fallback(tts_in, prompt_path, item, hard_max_end, det_s, temp, exag, cfg_w):
        """Best-of-N IndexTTS-2.5 synthesis with automatic Chatterbox fallback.
        Returns (wav, sample_rate, engine_used_str). Falls back on ANY failure
        -- unavailable package, or every candidate raising -- never leaves a
        line without audio."""
        if _indextts25_backend is None or not _indextts25_backend.is_available():
            with prof.track("l3_tts_synth"):
                with tts_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            return wav, tts_sr, f"{chosen_tts}(fallback_from_indextts25)"

        emo_s = max(0.0, float(item["snap_start"]))
        emo_e = max(emo_s + 0.05, float(item["ko_active_end"]))
        i0, i1 = int(emo_s * orig_sr), min(len(vocals_mono), int(emo_e * orig_sr))
        emo_ref_wav = np.asarray(vocals_mono[i0:i1], dtype=np.float32) if i1 > i0 else None

        n = max(1, int(getattr(args, "rerank_n", 3)))
        candidates: list[v36tts.CandidateMetrics] = []
        wavs: dict[str, tuple] = {}
        with prof.track("l3_tts_synth_indextts25_rerank"):
            for k in range(n):
                cid = f"k{k}"
                seed_k = _det_seed(item["dialogue_id"], "tts_indextts25", det_s + k)
                try:
                    with tts_lock:
                        wav_k, sr_k = _indextts25_backend.synthesize(
                            tts_in, prompt_path, target_lang=target_lang,
                            temperature=temp, exaggeration=exag, cfg_weight=cfg_w,
                            emo_ref_wav=emo_ref_wav, emo_ref_sr=orig_sr,
                            emo_alpha=float(getattr(args, "indextts_emo_alpha", 0.65)),
                            seed=seed_k,
                        )
                except v36tts.BackendUnavailableError as e:
                    print(f"[TTS-BACKEND] indextts25 candidate {cid} for {item['dialogue_id']} failed: {e}; "
                          f"falling back to {chosen_tts} for this line.", flush=True)
                    candidates = []
                    break
                wav_k = v34.trim_silence(wav_k, sr_k, thresh_db=-42.0, pad_s=0.020)
                wavs[cid] = (wav_k, sr_k)
                with asr_lock:
                    heard_k, _ = v34.transcribe_16k_full(asr_model, wav_k, sr_k, need_words=False, language=target_lang)
                word_ov_k = compute_word_overlap_v35(tts_in, heard_k)
                has_rep_k = v34.detect_repetition(v34.normalize_words(heard_k))
                noun_ok_k = v34.check_proper_nouns_heard(tts_in, heard_k)
                dur_k = wav_k.size / sr_k
                window_s = max(0.05, hard_max_end - item["snap_start"])
                late_ms_k = max(0.0, round((dur_k - window_s) * 1000.0))
                candidates.append(v36tts.CandidateMetrics(
                    candidate_id=cid, late_ms=late_ms_k, crosses_next=False,
                    trunc_s=0.0, word_overlap=word_ov_k, noun_ok=noun_ok_k,
                    has_repetition=has_rep_k,
                ))

        if not candidates:
            with prof.track("l3_tts_synth"):
                with tts_lock:
                    wav = rng_guard.run_seeded(det_s, synth_tts_v35, tts_model, chosen_tts, tts_in, prompt_path, target_lang, temp, exag, cfg_w)
            return wav, tts_sr, f"{chosen_tts}(fallback_from_indextts25)"

        winner, reason = v36tts.select_best_of_n(candidates)
        wav, sr = wavs[winner.candidate_id]
        if getattr(args, "energy_transfer", False) and emo_ref_wav is not None and emo_ref_wav.size > 0:
            emo_ref_at_sr = v34.resample_audio(emo_ref_wav, orig_sr, sr) if orig_sr != sr else emo_ref_wav
            wav = v36tts.energy_envelope_transfer(
                emo_ref_at_sr, wav, strength=float(getattr(args, "energy_transfer_strength", 0.65)),
            )
        print(f"[TTS-BACKEND] {item['dialogue_id']}: indextts25 best-of-{n} picked {winner.candidate_id} ({reason})", flush=True)
        return wav, sr, "IndexTTS-2.5"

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
        tts_in = v34.apply_name_respelling(cand_text, name_map)

        engine_used = "ChatterboxTurboTTS" if (use_draft_turbo and turbo_model is not None) else chosen_tts
        det_s = _det_seed(item["dialogue_id"], f"tts_{engine_used}", seed)
        use_indextts25 = (getattr(args, "tts_backend", "chatterbox") == "indextts25") and not (use_draft_turbo and turbo_model is not None)
        if use_indextts25:
            wav, cur_sr, engine_used = _synth_with_indextts25_or_fallback(
                tts_in, prompt_path, item, hard_max_end, det_s, temp, exag, cfg_w,
            )
        elif engine_used == "ChatterboxTurboTTS":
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
            if cfg.baseline == "v3.2":
                if item.get("is_bg_speech", False):
                    target_db = max(-28.0, min(-15.0, orig_v_db))
                else:
                    if orig_v_db < -40.0:
                        orig_v_db = orig_m_db - 1.5
                    target_db = orig_v_db + 1.5 if orig_v_db < -18.0 else orig_v_db
                    target_db = max(-19.5, min(-12.5, target_db))
                    target_db = min(target_db, orig_m_db + 2.8)
            else:
                # v3.5.3.2: no -19.5 dB floor; each line targets its own source level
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

            # ==================== v3.5.3 item 42: fingerprint check, bounded retries ====================
            # Rule (HANDOFF.md item 42 / #6): at most 2 re-renders, and each re-render must still fit the
            # timing window. Only meaningful for a cloned/dataset voice (locked_anch == "clone::..."); a
            # synthetic anchor is shared on purpose and is not checked against a character fingerprint.
            if clone_voices and str(locked_anch).startswith("clone::"):
                import voice_fingerprint_gate as vfp353
                _own_fp = v353_char_fps.get(item["character_id"])
                _other_fps = {k: v for k, v in v353_char_fps.items() if k != item["character_id"]}
                if _own_fp is None:
                    # Fingerprinting failed for this character (e.g. < 0.3s of clean stem audio after
                    # concatenation in stem_fingerprint()), so the gate cannot run at all. Distinct from
                    # the "retries exhausted -> FLAG" case: that one IS recorded below. Without this
                    # branch the gate silently no-ops with zero ledger trace, which looks identical to
                    # "gate ran and passed" to anyone auditing the ledger later.
                    print(f"[VOICE-ID] {did} ({item['character_id']}): identity gate skipped, no own "
                          f"fingerprint could be computed for this character.", flush=True)
                    ledger.freeze(did, "step_8b_voice_identity_gate", {
                        "character_id": item["character_id"], "locked_anchor": locked_anch,
                        "status": "not_measured", "reason": "no_own_fingerprint",
                        "rerenders": 0, "max_retries": 2, "attempts": [],
                    })
                else:
                    _id_attempts = []
                    _id_rerenders = 0
                    _wav_emb = v34.extract_speaker_embedding(spk_bundle, best["wav_raw"], best["wav_sr"], device)
                    _chk = vfp353.line_identity_check(_wav_emb, _own_fp, _other_fps)
                    _id_attempts.append({"attempt": 0, "source": "original_tts", **_chk})
                    while _chk["verdict"] == "MISMATCH" and _id_rerenders < 2:
                        _id_rerenders += 1
                        total_tts_calls += 1
                        _rr = eval_candidate_v35(
                            best["tts_text"], best["meaning_ok"], best["meaning_sim"], best["meaning_verdict"],
                            locked_anch, anch_style, 940 + _id_rerenders, base_temp, base_exag, base_cfg,
                            item, hard_max_end, target_db, best["attempts"],
                            use_draft_turbo=False, compute_full_emo=True, next_boundary_s=next_s0
                        )
                        # "must still fit the timing window": never accept a re-render that is cut, crosses
                        # into the next line, or ends more than 150ms late, no matter its identity check.
                        # v3.6: the late/hard_max_end part of this is late_line_fix.identity_rerender_fits_window()
                        # (merged into main via the late-line-fix PR) -- call it directly instead of a second,
                        # separately-drifting copy of the same bound; crosses_next stays an extra, independent
                        # safety check this gate already had (identity_rerender_fits_window doesn't see the
                        # next line's start at all, so it can't check that on its own).
                        _fits_window = bool(
                            not _rr["crosses_next"]
                            and late_line_fix.identity_rerender_fits_window(
                                wav_len_samples=len(np.asarray(_rr["wav_raw"]).reshape(-1)),
                                sr=_rr["wav_sr"], placed_start=_rr["placed_start"],
                                hard_max_end=hard_max_end, ko_active_end=item["ko_active_end"],
                                timing_rule=cfg.timing_rule,
                            )
                        )
                        if not _fits_window:
                            _id_attempts.append({"attempt": _id_rerenders, "source": f"rerender_{_id_rerenders}",
                                                 "verdict": "rerender_rejected_window", "late_ms": _rr["late_ms"],
                                                 "crosses_next": _rr["crosses_next"], "trunc_s": _rr["trunc_s"]})
                            continue
                        _rr_emb = v34.extract_speaker_embedding(spk_bundle, _rr["wav_raw"], _rr["wav_sr"], device)
                        _chk = vfp353.line_identity_check(_rr_emb, _own_fp, _other_fps)
                        _id_attempts.append({"attempt": _id_rerenders, "source": f"rerender_{_id_rerenders}",
                                             "fits_window": True, **_chk})
                        if _chk["verdict"] != "MISMATCH":
                            _rr["meaning_justification"] = best.get("meaning_justification", "")
                            _rr["rewrite_reason"] = (str(best.get("rewrite_reason", "")) + " + identity rerender").strip()
                            best = _rr
                    _id_status = "PASS" if _chk["verdict"] == "PASS" else ("not_measured" if _chk["verdict"] == "not_measured" else "FLAG")
                    if _id_status == "FLAG":
                        print(f"[VOICE-ID] {did} ({item['character_id']}): identity gate FLAG after "
                              f"{_id_rerenders} rerender(s): {_chk}", flush=True)
                    ledger.freeze(did, "step_8b_voice_identity_gate", {
                        "character_id": item["character_id"], "locked_anchor": locked_anch,
                        "status": _id_status, "rerenders": _id_rerenders, "max_retries": 2,
                        "attempts": _id_attempts,
                    })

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

    # Issue #77: this correction pass can just have flipped gate_end/gate_timing on a line (above),
    # but pre_stack_verified was frozen per-line (step_8_metadata_check) BEFORE this pass ran, so it
    # can go stale -- never re-verified, and the discrepancy never logged as a ledger conflict, even
    # though aggregate pass/fail counts computed fresh from report_rows elsewhere stay accurate.
    if global_overlaps:
        _affected_ids = {go["line_id"] for go in global_overlaps}
        for _r in report_rows:
            if _r["dialogue_id"] not in _affected_ids:
                continue
            _new_psv = bool(
                _r["meaning_gate_pass"] and _r["gate_b"] and _r["gate_c"] and _r["gate_end"] and _r["gate_cut"]
                and _r.get("gate_no_silence", True) and _r.get("gate_no_early_onset", True)
                and (_r.get("utmos") is None or _r["utmos"] >= 3.4) and _r["emo_pass"]
            )
            if _new_psv != _r.get("pre_stack_verified"):
                ledger.check_or_log_conflict(
                    _r["dialogue_id"], "step_10_global_crosscheck", "pre_stack_verified", _new_psv,
                    evidence="global cross-line overlap correction changed gate_end/gate_timing after "
                             "pre_stack_verified was frozen in step_8_metadata_check",
                    stronger_evidence=True,
                )
                _r["pre_stack_verified"] = _new_psv

    # ==================== GLOBAL PHASE 11: Exact Timestamp Stacking + Additive Overlap Mixing + Non-verbals ====================
    with prof.track("mixing_and_export"):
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
                    if getattr(args, "char_stems", False) and cfg.baseline != "v3.2":
                        # v3.5.3 STEP 3: each dubbed line goes on its own character's dub stem at its exact timestamp
                        _ch = _char_of.get(pl["dialogue_id"], "char_unknown")
                        if _ch not in v353_dub_stems:
                            v353_dub_stems[_ch] = np.zeros(n_samples, dtype=np.float32)
                        v353_dub_stems[_ch][i0:i1] += seg
        for nv in nonverbal_bursts:
            i0 = max(0, int(round(nv["start"] * orig_sr)))
            i1 = min(n_samples, int(round(nv["end"] * orig_sr)))
            if i1 > i0:
                nv_seg = vocals_mono[i0:i1] * (1.0 if _nv_enabled else 0.85)
                fade = min(int(0.015 * orig_sr), (i1 - i0) // 4)
                if fade > 1:
                    nv_seg = nv_seg.copy()
                    nv_seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    nv_seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                dubbed_fg[i0:i1, 0] += nv_seg
                dubbed_fg[i0:i1, 1] += nv_seg
                if getattr(args, "char_stems", False) and cfg.baseline != "v3.2" and v353_char is not None and v353_char.get("stems"):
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
        if getattr(args, "char_stems", False) and cfg.baseline != "v3.2" and v353_dub_stems:
            # v3.5.3 STEP 4: background stem + sum of per-character dub stems (DAW-style layering).
            # This is a best-effort export ADDED on top of the already-written main-track files
            # above (no_vocals/dubbed_fg_vocals/layered_dub .wav): if the module re-import or the
            # stem export below fails for any reason, that must never take down a run that already
            # produced its primary deliverable, so it's guarded the same way the item-24 build step
            # near GLOBAL PHASE 6/7 is. `char_stems` is very likely already in `sys.modules`
            # from that earlier step (making this import effectively a cheap no-op lookup), but this
            # path must not assume that: `v353_dub_stems` is populated independently in the loop
            # above from `all_placements`/`_char_of`, so it can be non-empty even on a run where the
            # earlier `cs353` import failed and `v353_char` ended up `None`.
            try:
                import char_stems as cs353
                _sd = out_dir / f"char_stems_{prefix}"
                _sd.mkdir(parents=True, exist_ok=True)
                for _ch, _st in v353_dub_stems.items():
                    sf.write(str(_sd / f"dub_{_ch}.wav"), _st, orig_sr, subtype="PCM_16")
                _fg2, _mix2 = cs353.stack_final_mix(no_vocals, v353_dub_stems)
                _err = float(np.max(np.abs(_fg2[:len(dubbed_fg)] - dubbed_fg[:len(_fg2), 0])))
                print(f"[CHAR-STEMS] per-character dub stems={sorted(v353_dub_stems)} | stack vs legacy fg max diff={_err:.6f}", flush=True)
            except Exception as _e:
                print(f"[CHAR-STEMS] dub-stem export skipped after error (main track already written): {_e}", flush=True)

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
        "hybrid_tts": use_hybrid,
        "threads": n_threads,
        "sections_count": len(sections),
        "sections": [{k: v for k, v in s.items() if k != "items"} | {"line_count": len(s["items"])} for s in sections],
        "speaker_embedder": spk_bundle[0],
        "model_selection_v352": model_sel,
        "asr_model": asr_name,
        "name_pronunciation_map": name_map,
        "indextts2_probe": indextts2_probe,
        "nonverbal_bursts_preserved": nonverbal_bursts,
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
