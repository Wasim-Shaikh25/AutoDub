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

from phases.context import PipelineContext
from phases import (
    phase1_demucs,
    phase2_models,
    phase3_dialogue_discovery,
    phase4_anchors_overlap_split,
    phase5_voice_analysis,
    phase6_scene_emotion_voice_lock,
    phase7_tts_models,
    phase8_name_pronunciation,
    phase9_synthesis,
    phase11_mixing_export,
    phase12_ledger_save,
)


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

    ctx = PipelineContext(
        args=args, shared_models=shared_models, cfg=cfg, voice_source=voice_source,
        clone_voices=clone_voices, v353_char_fps=v353_char_fps, t_start=t_start,
        work_dir=work_dir, out_dir=out_dir, prefix=prefix, device=device,
        target_lang=target_lang, chosen_tts=chosen_tts, use_hybrid=use_hybrid,
        n_threads=n_threads, prof=prof, ledger=ledger, model_sel=model_sel,
    )
    ctx = phase1_demucs.run(ctx)
    ctx = phase2_models.run(ctx)
    ctx = phase3_dialogue_discovery.run(ctx)
    ctx = phase4_anchors_overlap_split.run(ctx)
    ctx = phase5_voice_analysis.run(ctx)
    ctx = phase6_scene_emotion_voice_lock.run(ctx)
    ctx = phase7_tts_models.run(ctx)
    ctx = phase8_name_pronunciation.run(ctx)
    ctx = phase9_synthesis.run(ctx)
    ctx = phase11_mixing_export.run(ctx)
    ctx = phase12_ledger_save.run(ctx)


if __name__ == "__main__":
    main()
