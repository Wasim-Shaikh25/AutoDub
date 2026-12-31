#!/usr/bin/env python3
"""v3.5.2 multi-character / overlapping-speaker + background-chatter test.
Scenes from episode_new: party (84-116 s, unsubtitled chatter in the gap) and dash (128-150 s, two-speaker '-' cues)."""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# Test/driver script for the multi-character + background-chatter scenario; differs
# substantially from the M-line copy. Not fully enumerated in this pass -- divergence reason
# not determined, flagging for human review. Not merged in this pass.
# --- end divergence note ---

if __name__ == '__main__':  # safe import
    import json, sys, traceback
    from pathlib import Path
    import numpy as np
    import soundfile as sf
    W = Path("/workspace/layer_test_v35")
    sys.path.insert(0, str(W))
    import layer_dub_pipeline as v35

    from types import SimpleNamespace
    def make_args(wav, dialogues, prefix, threads=4, baseline="v3.5", reuse_demucs=None, show_ds=None, **overrides):
        d = dict(
            work_dir=str(W), wav=str(wav), dialogues=(str(dialogues) if dialogues else None),
            out_prefix=prefix, source_lang="ko", target_lang="en",
            baseline=baseline, tts_model=None, snap_mode=None, scoring_mode=None,
            timing_rule=None, emotion_controls=None, voice_lock=None, natural_pause=None,
            strict_name_probe=None, debias_valence=None, retry_on_late=None,
            syllable_calibration=None, hybrid_tts=False, threads=threads,
            section_target_s=45.0, max_tts_calls=None,
            anchor_dir=str(W / "anchors_v35_cache"),
            show_dataset=(str(show_ds) if show_ds else None),
            reuse_demucs_dir=(str(reuse_demucs) if reuse_demucs else None),
            discover_bg_speech=None, preserve_nonverbals=None, probe_indextts2=False,
            emotion_model=None, speaker_model=None, emotion_fusion=None, instances=None,
        )
        d.update(overrides)
        return SimpleNamespace(**d)

    def rms_db(x):
        return float(20 * np.log10(np.sqrt(float(np.mean(x ** 2))) + 1e-12)) if len(x) else -120.0

    def mono(p):
        y, sr = sf.read(str(p), dtype="float32")
        return (y.mean(1) if y.ndim > 1 else y), sr

    SCENES = [("party", "bg_party_32s.wav", "dialogues_bg_party_32s.json"),
              ("dash", "dash_22s.wav", "dialogues_dash_22s.json")]
    summary = {}
    shared = {}
    for name, wav, dlg in SCENES:
        prefix = f"v352_mc_{name}"
        try:
            v35.run_pipeline(make_args(W / wav, W / dlg, prefix, threads=4, baseline="v3.5",
                                       show_ds=W / f"show_ds_v352_{name}", discover_bg_speech=True), shared_models=shared)
            out = W / "out"
            rep = json.loads((out / f"layered_sync_report_{prefix}.json").read_text())
            voc, sr = mono(W / f"demucs_{prefix}" / "htdemucs" / Path(wav).stem / "vocals.wav")
            fg, _ = mono(out / f"dubbed_fg_vocals_{prefix}.wav")
            rows = []
            for s in rep["segments"]:
                a, b = float(s["ko_active_start"]), float(s["ko_active_end"])
                c, d = float(s["placed_start"]), float(s["placed_end"])
                src_db = rms_db(voc[int(a * sr):int(b * sr)])
                dub_db = rms_db(fg[int(c * sr):int(d * sr)])
                rows.append({
                    "id": s["dialogue_id"], "bg": bool(s.get("is_bg_speech")), "overlapping": bool(s.get("is_overlapping")),
                    "src_start": round(a, 3), "src_end": round(b, 3), "dub_start": round(c, 3), "dub_end": round(d, 3),
                    "start_shift_ms": round((c - float(s["snap_start"])) * 1000), "end_delta_ms": s["end_delta_ms"],
                    "src_level_db": round(src_db, 1), "dub_level_db": round(dub_db, 1), "level_diff_db": round(dub_db - src_db, 1),
                    "character": s["character_id"], "voice": s["locked_anchor"],
                    "src_gender": s["orig_gender"], "dub_gender": s["dub_gender"], "src_age": s["orig_age_band"], "dub_age": s["dub_age_band"],
                    "ko_asr": s.get("ko_asr"), "english": s.get("tts_text"), "heard": s.get("heard"),
                    "gate_b": s["gate_b"], "gate_c": s["gate_c"],
                })
            # Korean bleed: in 0.5 s windows where source vocals are active but no dubbed line is placed, dubbed fg should be silent
            placed = [(float(s["placed_start"]), float(s["placed_end"])) for s in rep["segments"]]
            bleed = []
            n = min(len(voc), len(fg))
            for t in np.arange(0, n / sr - 0.5, 0.5):
                a, b = int(t * sr), int((t + 0.5) * sr)
                covered = any(not (b / sr <= p0 or a / sr >= p1) for p0, p1 in placed)
                if not covered and rms_db(voc[a:b]) > -33 and rms_db(fg[a:b]) > -40:
                    bleed.append({"t": round(float(t), 1), "src_db": round(rms_db(voc[a:b]), 1), "dub_fg_db": round(rms_db(fg[a:b]), 1)})
            summary[name] = {"lines": len(rows), "bg_lines": sum(r["bg"] for r in rows), "overlapping_lines": sum(r["overlapping"] for r in rows),
                             "characters": rep.get("character_count"), "input_dialogues": len(json.loads((W / dlg).read_text())),
                             "korean_bleed_windows": bleed, "rows": rows}
        except Exception:
            summary[name] = {"error": traceback.format_exc()}
        (W / "out" / "mc_v352_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        print("[MC]", name, json.dumps({k: v for k, v in summary[name].items() if k != "rows"}, ensure_ascii=False), flush=True)
        for r in summary[name].get("rows", []):
            print("   ", json.dumps(r, ensure_ascii=False), flush=True)
    print("[MC DONE]", flush=True)
