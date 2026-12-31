#!/usr/bin/env python3
"""Non-verbal-only scorecard from the CPU pre-TTS ledger. Does not evaluate dubbed speech or timing."""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT.parents[1]

for sc, wav in (("party", "bg_party_32s.wav"), ("dash", "dash_22s.wav")):
    led = json.loads((HERE / f"ledger_branch_{sc}.json").read_text())["lines"]
    bursts = json.loads((HERE / f"nonverbal_branch_{sc}.json").read_text())
    for b in bursts:
        p = led.get(b.get("dialogue_id"), {}).get("steps", {}).get("step_3b_voice_branch", {}).get("data", {})
        if p.get("nonverbal") and p.get("nonverbal_reason"):
            b["initial_detection_reason"] = b.get("reason", "")
            b["reason"] = p["nonverbal_reason"]
    orig = BASE / "bg_search" / wav
    bg, sr = sf.read(str(ROOT.parent / f"v352/no_vocals_mc352_{sc}.wav"), dtype="float32")
    voc, vsr = sf.read(str(ROOT.parent / f"v352/demucs_{sc}/vocals.wav"), dtype="float32")
    assert sr == vsr
    bg = bg.mean(1) if bg.ndim > 1 else bg
    voc = voc.mean(1) if voc.ndim > 1 else voc
    fg = np.zeros_like(bg)
    for b in bursts:
        if b.get("dialogue_id") == "bg_0004":
            i0, i1 = int(round(b["start"] * sr)), int(round(b["end"] * sr))
            fg[i0:i1] = voc[i0:i1]
    with tempfile.TemporaryDirectory(prefix="scorecard_", dir=HERE) as td:
        t = Path(td)
        report = t / "report.json"
        report.write_text(json.dumps({
            "segments": [], "nonverbal_bursts_preserved": bursts,
            "note": "Pre-TTS CPU check: only preserved non-verbal audio is scored; no dubbed speech rendered."
        }, ensure_ascii=False))
        (HERE / f"scorecard_{sc}_input.json").write_text(report.read_text())
        sf.write(t / "fg.wav", fg, sr)
        sf.write(t / "mix.wav", bg + fg, sr)
        subprocess.run([
            sys.executable, str(ROOT / "code/compare_timing_report.py"),
            "--report-json", str(report), "--orig-wav", str(orig),
            "--no-vocals", str(ROOT.parent / f"v352/no_vocals_mc352_{sc}.wav"),
            "--dub-mix", str(t / "mix.wav"), "--dub-fg", str(t / "fg.wav"),
            "--out-csv", str(HERE / f"scorecard_{sc}.csv"),
            "--out-txt", str(HERE / f"scorecard_{sc}.txt"),
            "--out-html", str(HERE / f"scorecard_{sc}.html"),
            "--label", f"v3.5.3-dev {sc} CPU pre-TTS non-verbal check only"
        ], check=True, stdout=subprocess.DEVNULL)
    card = json.loads((HERE / f"scorecard_{sc}.scorecard.json").read_text())
    print(sc, "dub lines scored:", card["n"], "preserved:", card["nonverbal_preserved"])
    for x in card["nonverbal_preserved_lines"]:
        if not x["line_id"].startswith("nonverbal_"):
            print(json.dumps(x, ensure_ascii=False))
