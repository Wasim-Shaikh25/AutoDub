#!/usr/bin/env python3
"""v3.5.2 background-speech test on a party scene (episode_new 84-116 s) with unsubtitled chatter in the gap."""
import json, sys, traceback
from pathlib import Path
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
try:
    v35.run_pipeline(make_args(W / "bg_party_32s.wav", W / "dialogues_bg_party_32s.json", "v352_bg_party",
                               threads=4, baseline="v3.5", show_ds=W / "show_ds_v352_bg", discover_bg_speech=True), shared_models={})
    rep = json.loads((W / "out" / "layered_sync_report_v352_bg_party.json").read_text())
    rows = [{k: s.get(k) for k in ("dialogue_id", "start", "end", "is_bg_speech", "ko_asr", "tts_text", "heard", "character_id", "locked_anchor", "end_delta_ms")} for s in rep["segments"]]
    bg = [r for r in rows if r["is_bg_speech"]]
    res = {"total_lines": len(rows), "bg_lines_detected": len(bg), "rows": rows}
except Exception:
    res = {"error": traceback.format_exc()}
(W / "out" / "bg_v352_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("[BG RESULT]", json.dumps(res, ensure_ascii=False), flush=True)
