"""ISSUE-45 spec section 6 — the kill test (falsification harness).

Three-condition synthesis + timestamp-anchored arc-match scoring:

- **(A) flat** — the current pipeline: one ``emo_audio_prompt`` (the line's own
  source vocal) + one line-level ``emo_vector``; no curve.
- **(B) curve-conditioned** — the new mechanism: the §4c target-side affect
  curve as a second FiLM-style channel (``indextts_conditioning.md`` Level 2).
  Requires the upstream IndexTTS-2.5 patch — job specs are generated now, the
  runs are GPU- + patch-gated.
- **(C) phrase-level** — Swiatkowski-style ablation control: split the target
  line into phrases, synthesize each with the curve's mean dims inside that
  phrase's span as its own conditioning, concatenate. Buildable today on the
  existing ``IndexTTS2Backend`` kwargs — no upstream changes
  (``indextts_conditioning.md`` Level 1).

Falsification rule (from the research doc, verbatim intent): **B does not
measurably beat both A and C** on a *timestamp-anchored* judgment — "does the
intensity shift land at the same relative time and direction as the source
line?" — then the mechanism is abandoned, not tuned further.

Subcommands::

    plan       build per-line target curves + the timestamp anchor (t*)
    synthesize emit/run per-line per-condition synthesis jobs (GPU-gated)
    sheet      write a blind rating sheet (CSV + HTML player) for human raters
    autoscore  objective variant: extract the output's own affect curve with
               word_emotion_extract + compare peak position/direction to the
               intended curve (no humans; a first-pass signal, not the verdict)
    score      fold completed rating CSVs into the per-condition arc-match table

Example::

    PYTHONPATH=src python ISSUES/ISSUE-45/kill_test.py plan --manifest manifest.json --out out/plan.json
    PYTHONPATH=src python ISSUES/ISSUE-45/kill_test.py sheet --plan out/plan.json --audio-root out/kt --out out/ratings
    PYTHONPATH=src python ISSUES/ISSUE-45/kill_test.py autoscore --plan out/plan.json --audio-root out/kt
    PYTHONPATH=src python ISSUES/ISSUE-45/kill_test.py --self-test

Manifest shape (``manifest.json``)::

    [{"id": "line01", "src_wav": "ko.wav", "tgt_text": "Get out of here now!",
      "src_words": <words.json path or inline list>,
      "tgt_duration": 1.9, "speaker_ref": "ref.wav", "phrases": ["Get out", "of here now!"]}]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ARC_TOLERANCE_S = 0.35  # |measured peak - intended peak| window for a "hit"


def _load_jsonish(value):
    if isinstance(value, (list, dict)):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _anchor_time(curve: dict, key: str = "arousal") -> float | None:
    """t* — where the intended curve's intensity peak lands on the target
    timeline. This is the timestamp the blind judgment is anchored to."""
    vals = [v for v in (curve.get(key) or []) if v is not None]
    if not vals:
        return None
    t = curve.get("t") or []
    if len(t) != len(vals):
        return None
    return round(float(t[int(np.argmax(vals))]), 3)


def build_plan(manifest: list[dict], *, aligner: str = "simalign", device: str = "cpu") -> list[dict]:
    """Run §4a → §4b → §4c per manifest line: extract source per-word dims,
    align ko->en, reconstruct the target curve, then record t* — the
    timestamp anchor the arc-match judgment keys on."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from curve_reconstruct import reconstruct_curve
    from word_align_poc import align_mini, align_simalign, anchors_for_target
    from word_emotion_extract import WordSpan, extract_word_dims, load_word_spans

    from autodub.audio.io import load_wav, to_mono

    plan = []
    for entry in manifest:
        audio, sr = load_wav(entry["src_wav"])
        mono = to_mono(audio)
        words = entry.get("src_words")
        if isinstance(words, (str, Path)):
            spans = load_word_spans(words)
        else:
            spans = [
                WordSpan(
                    word=str(w.get("word") or w.get("text") or ""),
                    start=float(w.get("start", 0.0)),
                    end=float(w.get("end", 0.0)),
                    index=i,
                )
                for i, w in enumerate(words or [])
                if str(w.get("word") or w.get("text") or "").strip()
                and float(w.get("end", 0.0)) > float(w.get("start", 0.0))
            ]
        dims = extract_word_dims(mono, sr, spans, backend="auto", device=device)
        src_text = entry.get("src_text") or " ".join(w.word for w in spans)
        tgt_text = entry["tgt_text"]
        src_words = src_text.split() if src_text else [w.word for w in spans]
        tgt_words = tgt_text.split()
        align = (
            align_simalign(src_words, tgt_words)
            if aligner == "simalign"
            else align_mini(src_words, tgt_words)
        )
        links = align.get("itermax") or align.get("inter") or []
        duration = float(entry["tgt_duration"])
        tgt_times = _even_word_times(tgt_words, duration)
        anchors = anchors_for_target(links, dims.words, tgt_words, tgt_times)
        curve = reconstruct_curve(anchors, duration=duration)
        t_star = _anchor_time(curve)
        plan.append(
            {
                "id": entry["id"],
                "src_wav": str(entry["src_wav"]),
                "src_text": src_text,
                "tgt_text": tgt_text,
                "tgt_duration": duration,
                "phrases": entry.get("phrases") or _default_phrases(tgt_text),
                "speaker_ref": entry.get("speaker_ref"),
                "n_src_words": len(dims.words),
                "n_aligned_anchors": sum(1 for a in anchors if a.get("src_indices")),
                "t_star": t_star,
                "anchors": anchors,
                "curve": curve,
            }
        )
    return plan


def _even_word_times(words: list[str], duration: float) -> list[tuple[float, float]]:
    if not words:
        return []
    step = duration / len(words)
    return [(i * step, (i + 1) * step) for i in range(len(words))]


def _default_phrases(text: str) -> list[str]:
    """Phrase split for condition C: comma boundaries first, else halves."""
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) >= 2:
        return parts
    words = text.split()
    if len(words) < 2:
        return [text]
    mid = len(words) // 2
    return [" ".join(words[:mid]), " ".join(words[mid:])]


def _phrase_curve_mean(plan_row: dict, phrase: str, phrase_index: int, n_phrases: int) -> dict:
    """Condition C conditioning: mean of the intended curve over the phrase's
    proportional time share — phrase-granular affect, the ablation control."""
    curve = plan_row.get("curve") or {}
    duration = float(plan_row["tgt_duration"])
    a = duration * phrase_index / n_phrases
    b = duration * (phrase_index + 1) / n_phrases
    out = {}
    for key in ("arousal", "valence", "dominance"):
        vals = [v for t, v in zip(curve.get("t") or [], curve.get(key) or []) if v is not None and a <= t <= b]
        out[key] = round(float(np.mean(vals)), 3) if vals else 0.5
    return out


def build_synthesis_jobs(plan: list[dict], *, audio_root: Path) -> list[dict]:
    """Emit the 3-condition job list. A and C are executable on the existing
    backend today (still GPU-gated by IndexTTS2 itself); B emits a spec whose
    ``requires`` field names the missing upstream channel — honest skeleton,
    never a fabricated result."""
    jobs = []
    for row in plan:
        line_dir = audio_root / row["id"]
        jobs.append(
            {
                "line_id": row["id"],
                "condition": "A_flat",
                "status": "pending-gpu",
                "text": row["tgt_text"],
                "output": str(line_dir / "A.wav"),
                "backend_kwargs": {
                    "speaker_ref": row.get("speaker_ref"),
                    "emotion_ref": row["src_wav"],  # line's own vocal, today's behaviour
                    "emotion": "neutral",
                    "emotion_intensity": 0.5,
                    "target_duration": row["tgt_duration"],
                },
            }
        )
        jobs.append(
            {
                "line_id": row["id"],
                "condition": "B_curve",
                "status": "blocked-needs-upstream-patch",
                "requires": "IndexTTS-2.5 infer() patched for `affect_curve` "
                "(indextts_conditioning.md Level 2: FiLM on s2mel latent, or "
                "per-token emovec_t in inference_speech)",
                "text": row["tgt_text"],
                "output": str(line_dir / "B.wav"),
                "backend_kwargs": {
                    "speaker_ref": row.get("speaker_ref"),
                    "emotion_ref": row["src_wav"],
                    "affect_curve": row["curve"],
                },
            }
        )
        n_phrases = len(row["phrases"])
        for pi, phrase in enumerate(row["phrases"]):
            dims = _phrase_curve_mean(row, phrase, pi, n_phrases)
            jobs.append(
                {
                    "line_id": row["id"],
                    "condition": "C_phrase",
                    "status": "pending-gpu",
                    "text": phrase,
                    "output": str(line_dir / f"C_{pi}.wav"),
                    "concat_group": str(line_dir / "C.wav"),
                    "backend_kwargs": {
                        "speaker_ref": row.get("speaker_ref"),
                        "emotion": "neutral",
                        # Per-phrase arousal -> emo_alpha intensity; the curve
                        # only enters at phrase granularity — the ablation.
                        "emotion_intensity": dims["arousal"],
                        "target_duration": row["tgt_duration"] / n_phrases,
                    },
                }
            )
    return jobs


def try_synthesize(jobs: list[dict], settings_hint: dict | None = None) -> dict:
    """Attempt the runnable jobs on a real IndexTTS2 backend; skip honestly.

    Returns {"ran": [...], "skipped": [...]} — a missing backend/GPU produces
    skipped entries with reasons, never fake audio."""
    try:
        from autodub.tts.factory import build_tts
    except Exception as exc:
        return {"ran": [], "skipped": [{"reason": f"no backend factory: {exc}", "jobs": len(jobs)}]}
    try:
        tts = build_tts(settings_hint) if settings_hint else None
    except Exception:
        tts = None
    if tts is None:
        return {"ran": [], "skipped": [{"reason": "IndexTTS2 backend unavailable (needs GPU pod, "
                                                "RUNPOD_GUIDE.md INSTALL_INDEXTTS=true flow)", "jobs": len(jobs)}]}
    ran = []
    for job in jobs:
        if job["status"] != "pending-gpu":
            continue
        try:
            tts.synthesize(job["text"], Path(job["output"]), language="en", **job["backend_kwargs"])
            job["status"] = "synthesized"
            ran.append(job)
        except Exception as exc:  # noqa: BLE001
            job["status"] = f"failed: {exc}"
            ran.append(job)
    return {"ran": ran, "skipped": [j for j in jobs if j["status"] != "synthesized"]}


# ---------------------------------------------------------------------------
def write_rating_sheet(plan: list[dict], *, audio_root: Path, out_prefix: Path, seed: int = 45) -> dict:
    """Blind rating sheet: per line, the three conditions in shuffled order
    (deterministic seed), each asking the same timestamp-anchored binary
    question. Raters never see which letter maps to which condition."""
    rng = random.Random(seed)
    rows = []
    key = {}
    for row in plan:
        t_star = row.get("t_star")
        window = "" if t_star is None else f"{max(0.0, t_star - ARC_TOLERANCE_S):.2f}-{t_star + ARC_TOLERANCE_S:.2f}s"
        order = ["A_flat", "B_curve", "C_phrase"]
        rng.shuffle(order)
        for label, cond in zip(("clip1", "clip2", "clip3"), order):
            audio = audio_root / row["id"] / ("C.wav" if cond == "C_phrase" else f"{cond[0]}.wav")
            rows.append(
                {
                    "line_id": row["id"],
                    "clip": label,
                    "audio": str(audio),
                    "reference_window": window,
                    "q_shift_in_window": "",  # rater fills: Y/N
                    "q_direction_match": "",  # rater fills: Y/N/NA
                    "q_confidence_1_5": "",
                }
            )
            key[f"{row['id']}:{label}"] = cond
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    key_path = out_prefix.with_name(out_prefix.name + "_key.json")
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    html_path = out_prefix.with_suffix(".html")
    html_path.write_text(_rating_html(rows), encoding="utf-8")
    return {"csv": str(csv_path), "html": str(html_path), "key": str(key_path)}


def _rating_html(rows: list[dict]) -> str:
    items = "\n".join(
        f"<tr><td>{r['line_id']}</td><td>{r['clip']}</td>"
        f"<td><audio controls src='file:///{r['audio']}'></audio></td>"
        f"<td>{r['reference_window']}</td>"
        "<td><input size=2></td><td><input size=2></td><td><input size=2></td></tr>"
        for r in rows
    )
    return f"""<html><meta charset="utf-8"><body><h3>ISSUE-45 kill test — blind rating sheet</h3>
<p>For each clip: the marked window is where the SOURCE line's intensity peak
occurs (mapped onto this line's timeline). Listen and answer:<br>
1) Does the clip's clearest intensity shift land inside the marked window? (Y/N)<br>
2) Is the shift direction the same (rise vs drop)? (Y/N/NA)<br>
3) Confidence 1-5.</p>
<table border=1 cellpadding=4><tr><th>line</th><th>clip</th><th>audio</th>
<th>window</th><th>Q1</th><th>Q2</th><th>Q3</th></tr>{items}</table></body></html>"""


def score_ratings(csv_path: Path, key_path: Path) -> dict:
    """Fold completed rating CSVs into the per-condition arc-match table and a
    McNemar-style pairwise comparison of B vs A and B vs C."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    per_condition: dict[str, list[int]] = {}
    pair_votes: dict[tuple, dict] = {}
    for row in rows:
        cond = key.get(f"{row['line_id']}:{row['clip']}")
        if not cond:
            continue
        hit = 1 if str(row.get("q_shift_in_window", "")).strip().upper() == "Y" else 0
        direction = str(row.get("q_direction_match", "")).strip().upper()
        if direction == "N":
            hit = 0
        per_condition.setdefault(cond, []).append(hit)
        pair_votes.setdefault(row["line_id"], {})[cond] = hit
    table = {
        cond: {"n": len(v), "arc_match_rate": round(float(np.mean(v)), 3)}
        for cond, v in sorted(per_condition.items())
    }
    table["mcnemar_B_vs_A"] = _mcnemar(pair_votes, "B_curve", "A_flat")
    table["mcnemar_B_vs_C"] = _mcnemar(pair_votes, "B_curve", "C_phrase")
    table["verdict"] = (
        "B beats both A and C — mechanism survives"
        if table.get("mcnemar_B_vs_A", {}).get("significant")
        and table.get("mcnemar_B_vs_C", {}).get("significant")
        else "falsified or inconclusive — per §6, stop rather than tune further"
    )
    return table


def _mcnemar(votes: dict, cond_b: str, cond_x: str) -> dict:
    """Exact McNemar on per-line hit/miss pairs (b/c discordant counts)."""
    b10 = b01 = 0
    for line in votes.values():
        hb, hx = line.get(cond_b), line.get(cond_x)
        if hb is None or hx is None:
            continue
        b01 += 1 if (hb == 0 and hx == 1) else 0
        b10 += 1 if (hb == 1 and hx == 0) else 0
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "significant": False, "note": "no discordant pairs"}
    # Exact two-sided binomial p under p=0.5.
    from math import comb

    tail = min(b01, b10)
    p = 2.0 * sum(comb(n, k) for k in range(0, tail + 1)) / (2**n)
    p = min(1.0, p)
    return {"b01": b01, "b10": b10, "p": round(p, 4), "significant": bool(p < 0.05) and b10 > b01}


def autoscore(plan: list[dict], *, audio_root: Path, device: str = "cpu") -> dict:
    """Objective first-pass arc-match: re-extract each synthesized output's own
    affect curve (VAD islands as word proxies — the extractor doesn't care) and
    compare peak position + local direction against the intended curve.

    NOT the kill test's verdict — §6 demands blind human judgment. This exists
    to sanity-check that *if* B's audio were produced, the curve measurably
    survived the decoder at all, before humans spend time rating."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from curve_reconstruct import reconstruct_curve
    from word_emotion_extract import WordSpan, extract_word_dims

    from autodub.audio.io import load_wav, to_mono
    from autodub.audio.vad import detect_speech_regions

    results = []
    for row in plan:
        intended_t = row.get("t_star")
        for cond in ("A_flat", "B_curve", "C_phrase"):
            letter = cond[0]
            wav = audio_root / row["id"] / f"{letter}.wav"
            if not Path(wav).exists():
                results.append({"line_id": row["id"], "condition": cond, "status": "missing"})
                continue
            audio, sr = load_wav(wav)
            mono = to_mono(audio)
            duration = mono.size / float(sr)
            regions = detect_speech_regions(mono, sr)
            spans = [
                WordSpan(word=f"r{i}", start=r.start, end=r.end, index=i)
                for i, r in enumerate(regions)
            ]
            dims = extract_word_dims(mono, sr, spans, backend="auto", device=device)
            anchors = [
                {
                    "t_mid": (w["start"] + w["end"]) / 2.0,
                    "arousal": w.get("arousal"),
                    "valence": w.get("valence"),
                    "dominance": w.get("dominance"),
                }
                for w in dims.words
            ]
            measured = reconstruct_curve(anchors, duration=duration)
            measured_t = _anchor_time(measured)
            # Direction: sign of the curve's own trend over the middle half.
            vals = np.array([v for v in measured.get("arousal") or [] if v is not None])
            tgrid = np.array([t for t, v in zip(measured.get("t") or [], measured.get("arousal") or []) if v is not None])
            direction = float(np.polyfit(tgrid, vals, 1)[0]) if vals.size >= 3 else 0.0
            hit = (
                intended_t is not None
                and measured_t is not None
                and abs(measured_t - intended_t) <= ARC_TOLERANCE_S
            )
            results.append(
                {
                    "line_id": row["id"],
                    "condition": cond,
                    "status": "scored",
                    "intended_t_star": intended_t,
                    "measured_peak_t": measured_t,
                    "peak_err_s": round(abs(measured_t - intended_t), 3) if measured_t is not None and intended_t is not None else None,
                    "hit": bool(hit),
                    "direction_slope": round(direction, 4),
                }
            )
    scored = [r for r in results if r.get("status") == "scored"]
    summary = {"conditions": {}, "rows": results}
    for cond in ("A_flat", "B_curve", "C_phrase"):
        rows = [r for r in scored if r["condition"] == cond]
        summary["conditions"][cond] = {
            "n": len(rows),
            "arc_match_rate": round(float(np.mean([r["hit"] for r in rows])), 3) if rows else None,
        }
    return summary


# ---------------------------------------------------------------------------
def _self_test() -> int:
    """End-to-end machinery check with a real wav standing in for 'synthesized'
    audio: intended curve is reconstructed from the audio's own extracted dims
    (degenerate same-audio case — autoscore must report peak_err ≈ 0)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    out_dir = Path(__file__).resolve().parent / "out" / "kt_selftest"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic "synthesized" take: three voiced bursts (quiet, medium, LOUD)
    # separated by silence so VAD finds 3 islands — the peak must land on the
    # last burst (~2.3 s), not collapse to a flat single-region curve.
    sr = 16000
    rng = np.random.default_rng(3)
    mono = np.zeros(int(3.0 * sr), dtype=np.float32)
    for t0, amp in ((0.2, 0.02), (1.3, 0.05), (2.3, 0.14)):
        a, b = int(t0 * sr), int((t0 + 0.5) * sr)
        n = b - a
        tone = 0.6 * np.sin(2 * np.pi * 200 * np.arange(n) / sr)
        noise = rng.standard_normal(n).astype(np.float32) * 0.5
        mono[a:b] = amp * (tone + noise)
    from autodub.audio.io import save_wav
    from autodub.audio.vad import detect_speech_regions

    wav = out_dir / "line" / "B.wav"
    save_wav(wav, mono, sr)

    # Intended curve built from the same audio's own VAD-word dims (degenerate).
    regions = detect_speech_regions(mono, sr)
    from curve_reconstruct import reconstruct_curve
    from word_emotion_extract import WordSpan, extract_word_dims

    spans = [WordSpan(word=f"r{i}", start=r.start, end=r.end, index=i) for i, r in enumerate(regions)]

    dims = extract_word_dims(mono, sr, spans, backend="acoustic", device="cpu")
    anchors = [{"t_mid": (w["start"] + w["end"]) / 2.0, "arousal": w["arousal"], "valence": None, "dominance": None} for w in dims.words]
    curve = reconstruct_curve(anchors, duration=3.0)
    t_star = _anchor_time(curve)
    plan_row = {"id": "line", "t_star": t_star, "tgt_duration": 3.0, "curve": curve, "tgt_text": "x", "src_wav": str(wav), "phrases": ["x"]}
    print(f"[self-test] intended t* = {t_star}s (expect ≈ end of the 3 s rising clip)")

    result = autoscore([plan_row], audio_root=out_dir)
    row = next(r for r in result["rows"] if r["condition"] == "B_curve")
    print(f"[self-test] measured peak {row['measured_peak_t']}s, err {row['peak_err_s']}s, hit={row['hit']}")
    ok = row["status"] == "scored" and row["hit"]
    # Rating-sheet machinery on a 1-line plan.
    sheet = write_rating_sheet([{**plan_row, "phrases": ["x"]}], audio_root=out_dir, out_prefix=out_dir / "ratings")
    print(f"[self-test] rating sheet: {sheet['csv']}")
    print("[self-test]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", nargs="?", choices=["plan", "synthesize", "sheet", "score", "autoscore"])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--plan", type=Path, help="plan JSON from `plan`")
    parser.add_argument("--audio-root", type=Path, default=Path("out/kt"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ratings", type=Path, help="completed rating CSV (score)")
    parser.add_argument("--key", type=Path, help="rating key JSON (score)")
    parser.add_argument("--aligner", choices=["simalign", "mini"], default="simalign")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.cmd:
        parser.error("a subcommand is required (or --self-test)")

    if args.cmd == "plan":
        if not args.manifest:
            parser.error("--manifest required for plan")
        plan = build_plan(_load_jsonish(args.manifest), aligner=args.aligner, device=args.device)
        payload = plan
    elif args.cmd == "synthesize":
        plan = _load_jsonish(args.plan) if args.plan else []
        jobs = build_synthesis_jobs(plan, audio_root=args.audio_root)
        payload = {"jobs": jobs, "attempt": try_synthesize(jobs)}
    elif args.cmd == "sheet":
        plan = _load_jsonish(args.plan) if args.plan else []
        out = args.out or (args.audio_root / "ratings")
        payload = write_rating_sheet(plan, audio_root=args.audio_root, out_prefix=Path(out), seed=args.seed)
    elif args.cmd == "autoscore":
        plan = _load_jsonish(args.plan) if args.plan else []
        payload = autoscore(plan, audio_root=args.audio_root, device=args.device)
    elif args.cmd == "score":
        if not args.ratings or not args.key:
            parser.error("--ratings and --key required for score")
        payload = score_ratings(args.ratings, args.key)

    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if args.out and args.cmd != "sheet":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
