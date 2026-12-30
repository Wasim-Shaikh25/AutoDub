#!/usr/bin/env python3
"""Reusable CPU-only full scorecard runner with REAL ChatterboxTTS synthesis.

Works with any AutoDub v3.5.x code directory (exp-v3.5.2, exp-v3.5.3.N, v3.5.3-dev).
Uses the exact same ChatterboxTTS model & settings as GPU, with Qwen2.5-0.5B-Instruct
as the CPU LLM substitute (Qwen2.5-7B-Instruct OOMs on 15 GiB RAM).
"""
from __future__ import annotations
import argparse, copy, hashlib, random, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf
import torch

ROOT_V35 = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35")
OFFLINE_V353 = ROOT_V35 / "out/v353_offline"
DEFAULT_SCORER = Path("/workspace/gitver/AutoDub/experiments/layer_pipeline/v3.x/v3.5.3-dev/code/compare_metadata_v35.py")
SMALL_LLM_DIR = "/workspace/pbr-poc-qwen/outputs/models/Qwen__Qwen2.5-0.5B-Instruct"

SCENE_CFG = {
    "party": {
        "wav": ROOT_V35 / "bg_search/bg_party_32s.wav",
        "dialogues": ROOT_V35 / "bg_search/dialogues_bg_party_32s.json",
        "demucs": OFFLINE_V353 / "cpu_pipeline_check/demucs_party",
        "discover_bg_speech": True,
    },
    "dash": {
        "wav": ROOT_V35 / "bg_search/dash_22s.wav",
        "dialogues": ROOT_V35 / "bg_search/dialogues_dash_22s.json",
        "demucs": OFFLINE_V353 / "cpu_pipeline_check/demucs_dash",
        "discover_bg_speech": True,
    },
    "2m09s": {
        "wav": Path("/workspace/autodub-k2/user_5min/layer_test/new_clip_2m09s.wav"),
        "dialogues": Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v4/dialogues_merged.json"),
        "demucs": ROOT_V35 / "demucs_reuse",
        "discover_bg_speech": False,
    },
    "clip3": {
        "wav": Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v4/clip3_44k.wav"),
        "dialogues": ROOT_V35 / "out/v352/dialogues_auto_v352_clip3.json",
        "demucs": ROOT_V35 / "demucs_reuse",
        "discover_bg_speech": False,
    },
}


class TimedChatterbox:
    """Thin wrapper around real ChatterboxTTS that records exact CPU synthesis time & call count."""
    def __init__(self, model):
        self._model = model
        self.sr = model.sr
        self.calls = 0
        self.total_s = 0.0
        self.audio_s = 0.0

    def reset_stats(self):
        self.calls = 0
        self.total_s = 0.0
        self.audio_s = 0.0

    def generate(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = self._model.generate(*args, **kwargs)
        dt = time.perf_counter() - t0
        self.calls += 1
        self.total_s += dt
        try:
            self.audio_s += float(out.shape[-1]) / float(self.sr)
        except Exception:
            pass
        return out

    def __getattr__(self, name):
        return getattr(self._model, name)


def rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    return float(20.0 * np.log10(np.sqrt(float(np.mean(x.astype(np.float64) ** 2))) + 1e-12))


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim > 1 else x


def compute_extra_metrics(rep: dict, voc_path: Path, fg_path: Path) -> dict:
    segs = rep.get("segments", [])
    voc, sr = sf.read(str(voc_path), dtype="float32")
    fg, fsr = sf.read(str(fg_path), dtype="float32")
    voc, fg = to_mono(voc), to_mono(fg)
    level_diffs = []
    id_pass, id_total, id_retries = 0, 0, 0
    for s in segs:
        a, b = float(s.get("ko_active_start", 0)), float(s.get("ko_active_end", 0))
        c, d = float(s.get("placed_start", 0)), float(s.get("placed_end", 0))
        src_db = rms_db(voc[max(0, int(a * sr)):max(0, int(b * sr))])
        dub_db = rms_db(fg[max(0, int(c * fsr)):max(0, int(d * fsr))])
        if src_db > -80 and dub_db > -80:
            level_diffs.append(round(dub_db - src_db, 2))
        if "identity_gate_pass" in s or "voice_identity_pass" in s or "speaker_sim" in s:
            id_total += 1
            ok = s.get("identity_gate_pass", s.get("voice_identity_pass", True))
            if ok:
                id_pass += 1
            id_retries += int(s.get("identity_retries", 0) or 0)
    return {
        "mean_abs_level_diff_db": round(float(np.mean(np.abs(level_diffs))), 2) if level_diffs else None,
        "mean_level_diff_db": round(float(np.mean(level_diffs)), 2) if level_diffs else None,
        "max_abs_level_diff_db": round(float(np.max(np.abs(level_diffs))), 2) if level_diffs else None,
        "level_diffs_db": level_diffs,
        "identity_pass": id_pass,
        "identity_total": id_total,
        "identity_retries": id_retries,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True, help="Directory containing layer_dub_v35.py")
    ap.add_argument("--out-dir", required=True, help="Output directory for this run")
    ap.add_argument("--scenes", default="party,dash", help="Comma-separated scenes: party,dash,2m09s,clip3")
    ap.add_argument("--label", default="cpu_run", help="Label prefix for reports/scorecards")
    ap.add_argument("--baseline", default="v3.5", choices=["v3.2", "v3.5"])
    ap.add_argument("--scorer-path", default=str(DEFAULT_SCORER))
    ap.add_argument("--show-dataset-src", default=str(OFFLINE_V353 / "show_dataset_v353"))
    ap.add_argument("--fresh-dataset", action="store_true", help="Do not seed show_dataset from v353")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--max-tts-calls", type=int, default=4, help="Cap TTS calls per line (default 4 on CPU; GPU uses 6)")
    ap.add_argument("--voice-source", default="dataset_or_clone")
    ap.add_argument("--nonverbal-policy", default="keep_original")
    ap.add_argument("--char-stems", type=int, default=1)
    ap.add_argument("--recorded-bg", action="store_true", help="Replay recorded BG candidates for party/dash")
    ap.add_argument("--frozen-text-cache", default=None, help="JSON path to record/replay LLM translation & rewrite outputs per line")
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    code_dir = Path(args.code_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "out").mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(code_dir))
    import layer_dub_v35 as v35
    import layer_dub_v34 as v34_mod

    frozen_cache_path = Path(args.frozen_text_cache).resolve() if args.frozen_text_cache else None
    frozen_cache = {}
    frozen_stats = {"hits": 0, "misses": 0}
    if frozen_cache_path is not None:
        if frozen_cache_path.exists():
            try:
                frozen_cache = json.loads(frozen_cache_path.read_text(encoding="utf-8"))
            except Exception:
                frozen_cache = {}
        _orig_llm_chat = v34_mod.llm_chat
        _orig_graded = v34_mod.generate_graded_rewrites
        _orig_trans = v34_mod.translate_source_line

        def _save_frozen():
            frozen_cache_path.parent.mkdir(parents=True, exist_ok=True)
            frozen_cache_path.write_text(json.dumps(frozen_cache, indent=2, ensure_ascii=False), encoding="utf-8")

        def _hkey(*parts):
            raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

        def _cached_llm_chat(llm_tok, llm_mod, prompt, max_new_tokens=180, do_sample=False, temp=0.0):
            k = "chat:" + _hkey(prompt, int(max_new_tokens), bool(do_sample), round(float(temp), 3))
            if k in frozen_cache:
                frozen_stats["hits"] += 1
                return frozen_cache[k]
            frozen_stats["misses"] += 1
            ans = _orig_llm_chat(llm_tok, llm_mod, prompt, max_new_tokens=max_new_tokens, do_sample=do_sample, temp=temp)
            frozen_cache[k] = ans
            _save_frozen()
            return ans

        def _cached_graded(llm_tok, llm_mod, src_asr, ref_text, cur_text, cur_dur_s, target_dur_s, rw_iter, prev_ref="", next_ref=""):
            direction = "LONGER" if float(target_dur_s) > float(cur_dur_s) else "SHORTER"
            k = "graded:" + _hkey(src_asr, ref_text, int(rw_iter), direction, prev_ref, next_ref)
            if k in frozen_cache:
                frozen_stats["hits"] += 1
                return list(frozen_cache[k])
            frozen_stats["misses"] += 1
            ans = _orig_graded(llm_tok, llm_mod, src_asr, ref_text, cur_text, cur_dur_s, target_dur_s, rw_iter, prev_ref, next_ref)
            frozen_cache[k] = list(ans)
            _save_frozen()
            return ans

        def _cached_trans(llm_tok, llm_mod, src_text, prev_src, next_src, dur_s):
            k = "trans:" + _hkey(src_text, prev_src, next_src)
            if k in frozen_cache:
                frozen_stats["hits"] += 1
                return frozen_cache[k]
            frozen_stats["misses"] += 1
            ans = _orig_trans(llm_tok, llm_mod, src_text, prev_src, next_src, dur_s)
            frozen_cache[k] = ans
            _save_frozen()
            return ans

        v34_mod.llm_chat = _cached_llm_chat
        v34_mod.generate_graded_rewrites = _cached_graded
        v34_mod.translate_source_line = _cached_trans
        print(f"[FROZEN-TEXT] enabled cache={frozen_cache_path} (preloaded={len(frozen_cache)} entries)", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from chatterbox.tts import ChatterboxTTS

    t_load0 = time.perf_counter()
    print(f"[CPU-SCORECARD] Loading Qwen2.5-0.5B-Instruct (CPU substitute for 7B)...", flush=True)
    llm_tok = AutoTokenizer.from_pretrained(SMALL_LLM_DIR)
    llm_mod = AutoModelForCausalLM.from_pretrained(SMALL_LLM_DIR, torch_dtype=torch.float32).eval()

    print(f"[CPU-SCORECARD] Loading REAL ChatterboxTTS on CPU (threads={args.cpu_threads})...", flush=True)
    cb_raw = ChatterboxTTS.from_pretrained(device="cpu")
    cb = TimedChatterbox(cb_raw)
    t_load = round(time.perf_counter() - t_load0, 2)
    print(f"[CPU-SCORECARD] Models loaded in {t_load}s (sr={cb.sr})", flush=True)

    shared = {
        "llm": (llm_tok, llm_mod),
        "tts::ChatterboxTTS": (cb, cb.sr),
    }

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    summary = {
        "label": args.label,
        "code_dir": str(code_dir),
        "baseline": args.baseline,
        "cpu_threads": args.cpu_threads,
        "max_tts_calls": args.max_tts_calls,
        "llm_note": "Qwen2.5-0.5B-Instruct (CPU substitute; 7B OOMs on 15 GiB RAM)",
        "tts_note": "REAL ChatterboxTTS (same model & settings as GPU, device=cpu)",
        "model_load_s": t_load,
        "scenes": {},
    }

    orig_bg_fn = getattr(v35, "discover_unsubtitled_bg_speech", None)

    for sc in scenes:
        cfg = SCENE_CFG[sc]
        prefix = f"{args.label}_{sc}"
        ds_dir = out_dir / f"ds_{sc}"
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        if not args.fresh_dataset and Path(args.show_dataset_src).exists():
            shutil.copytree(args.show_dataset_src, ds_dir)
        else:
            ds_dir.mkdir(parents=True, exist_ok=True)

        if args.recorded_bg and sc in ("party", "dash") and orig_bg_fn is not None:
            def _rec_bg(*a, _sc=sc, **kw):
                d = json.loads((OFFLINE_V353 / "dry_run_v353.json").read_text())
                rows = copy.deepcopy(d[_sc]["bg_candidates_v352"])
                for r in rows:
                    r.pop("retranscribe", None)
                return rows
            v35.discover_unsubtitled_bg_speech = _rec_bg
        elif orig_bg_fn is not None:
            v35.discover_unsubtitled_bg_speech = orig_bg_fn

        pargs = SimpleNamespace(
            work_dir=str(out_dir),
            wav=str(cfg["wav"]),
            dialogues=(str(cfg["dialogues"]) if cfg["dialogues"] else None),
            out_prefix=prefix,
            source_lang="ko",
            target_lang="en",
            baseline=args.baseline,
            tts_model="ChatterboxTTS",
            snap_mode=None,
            scoring_mode=None,
            timing_rule=None,
            emotion_controls=None,
            voice_lock=None,
            natural_pause=False,
            strict_name_probe=None,
            debias_valence=None,
            retry_on_late=None,
            syllable_calibration=None,
            hybrid_tts=False,
            threads=1,
            section_target_s=45.0,
            max_tts_calls=args.max_tts_calls,
            anchor_dir=str(ROOT_V35 / "anchors_v35_cache"),
            show_dataset=str(ds_dir),
            reuse_demucs_dir=str(cfg["demucs"]),
            discover_bg_speech=cfg["discover_bg_speech"] if args.baseline != "v3.2" else False,
            preserve_nonverbals=True if args.baseline != "v3.2" else False,
            probe_indextts2=False,
            emotion_model=None,
            speaker_model=None,
            emotion_fusion=None,
            instances=None,
            voice_source=args.voice_source,
            nonverbal_policy=args.nonverbal_policy,
            char_stems=bool(args.char_stems) if args.baseline != "v3.2" else False,
            episode_vocals=None,
            episode_background=None,
        )

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        cb.reset_stats()
        t0 = time.perf_counter()
        print(f"\n[CPU-SCORECARD] === Running {sc} ({prefix}, baseline={args.baseline}) ===", flush=True)
        try:
            v35.run_pipeline(pargs, shared_models=shared)
            wall_s = round(time.perf_counter() - t0, 2)
            out_sub = out_dir / "out"
            rep_path = out_sub / f"layered_sync_report_{prefix}.json"
            nv_path = out_sub / f"no_vocals_{prefix}.wav"
            mix_path = out_sub / f"layered_dub_{prefix}.wav"
            fg_path = out_sub / f"dubbed_fg_vocals_{prefix}.wav"
            voc_path = cfg["demucs"] / "htdemucs" / cfg["wav"].stem / "vocals.wav"

            sc_csv = out_dir / f"scorecard_{prefix}.csv"
            sc_txt = out_dir / f"scorecard_{prefix}.txt"
            sc_html = out_dir / f"scorecard_{prefix}.html"
            sc_json = out_dir / f"scorecard_{prefix}.scorecard.json"

            subprocess.run([
                sys.executable, str(args.scorer_path),
                "--report-json", str(rep_path),
                "--orig-wav", str(cfg["wav"]),
                "--no-vocals", str(nv_path),
                "--dub-mix", str(mix_path),
                "--dub-fg", str(fg_path),
                "--out-csv", str(sc_csv),
                "--out-txt", str(sc_txt),
                "--out-html", str(sc_html),
                "--label", prefix,
            ], check=True)

            card = json.loads(sc_json.read_text())
            rep = json.loads(rep_path.read_text())
            extra = compute_extra_metrics(rep, voc_path, fg_path)

            summary["scenes"][sc] = {
                "status": "ok",
                "wall_s": wall_s,
                "tts_s": round(cb.total_s, 2),
                "tts_calls": cb.calls,
                "tts_audio_s": round(cb.audio_s, 2),
                "scorecard": card,
                "extra": extra,
                "files": {
                    "report": str(rep_path),
                    "scorecard_json": str(sc_json),
                    "scorecard_txt": str(sc_txt),
                    "scorecard_csv": str(sc_csv),
                },
            }
            if frozen_cache_path is not None:
                print(f"[FROZEN-TEXT] {sc} hits={frozen_stats['hits']} misses={frozen_stats['misses']} entries={len(frozen_cache)}", flush=True)
            print(f"[CPU-SCORECARD] {sc} DONE in {wall_s}s (TTS={cb.total_s:.1f}s, {cb.calls} calls) | "
                  f"n={card['n']} all_col={card['all_col_pass']} core={card['core_pass']} "
                  f"emo={card['emo_pass']} late={card['late_gt_150ms']} ov={card['global_overlaps']} "
                  f"nv_kept={card.get('nonverbal_preserved', 0)} lvl_diff={extra['mean_abs_level_diff_db']}dB",
                  flush=True)
        except Exception as e:
            wall_s = round(time.perf_counter() - t0, 2)
            tb = traceback.format_exc()
            print(f"[CPU-SCORECARD] {sc} FAILED in {wall_s}s: {e}\n{tb}", flush=True)
            summary["scenes"][sc] = {"status": "error", "wall_s": wall_s, "error": str(e), "traceback": tb}

    (out_dir / "cpu_scorecard_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    # Write concise markdown summary
    md = [f"# CPU Scorecard Summary: {args.label}",
          f"- Code: `{code_dir}` | Baseline: `{args.baseline}` | Threads: {args.cpu_threads} | Model load: {t_load}s",
          f"- TTS: REAL ChatterboxTTS (CPU) | LLM: Qwen2.5-0.5B-Instruct (CPU substitute for 7B)",
          "",
          "| Scene | Lines | All-Col | Core | Timing | Emo | Late | Overlaps | Leaks | PitchFail | NV Kept | Mean |LvlDiff| | Wall (s) | TTS (s) | Calls |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sc, r in summary["scenes"].items():
        if r["status"] != "ok":
            md.append(f"| {sc} | ERROR | - | - | - | - | - | - | - | - | - | - | {r['wall_s']} | - | - |")
            continue
        c = r["scorecard"]
        e = r["extra"]
        pf = len(c.get("failing_cells", {}).get("PITCH_DISTANCE", []))
        md.append(f"| {sc} | {c['n']} | {c['all_col_pass']}/{c['n']} | {c['core_pass']}/{c['n']} | "
                  f"{c['timing_pass_no_late_overlap']}/{c['n']} | {c['emo_pass']}/{c['n']} | "
                  f"{c['late_gt_150ms']} | {c['global_overlaps']} | {c['leaks']} | {pf} | "
                  f"{c.get('nonverbal_preserved', 0)} | {e['mean_abs_level_diff_db']} dB | "
                  f"{r['wall_s']} | {r['tts_s']} | {r['tts_calls']} |")
    (out_dir / "cpu_scorecard_summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md), flush=True)


if __name__ == "__main__":
    main()
