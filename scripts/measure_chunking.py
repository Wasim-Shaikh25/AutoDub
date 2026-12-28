#!/usr/bin/env python
"""One RunPod session that measures what the chunk-mode changes are worth on a real episode.

    python scripts/measure_chunking.py episode.mp4 --out ./measure --chunk-seconds 300 [--cast cast.json]
        [--backend auto] [--tts chatterbox-turbo] [--translator nllb] [--skip-no-reuse]

It dubs the episode three ways and writes ``<out>/measurement.json`` plus a short text summary:

  single      one normal run (stage timings, peak GPU memory)
  chunked     ``--chunks`` with the prepare pass reused (the default)
  chunked-old ``--chunks --no-reuse-prepare`` (every chunk redoes stages 1-3; skip with --skip-no-reuse)

Then it compares them: wall time, peak GPU memory, loudness of each result against the source, the
audio/video gap and level step at every chunk join, the speaker count and the lines whose speaker
changed between the single run and the chunked run. With ``--cast`` it also scores gender and age
against your cast list (same format as ``python -m autodub.audio.speaker_eval``).

Nothing here is estimated: every number comes from the runs it just did, and a step that fails is
recorded with its error instead of being skipped silently.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import traceback
from pathlib import Path

from autodub.audio.loudness import measure_integrated_lufs
from autodub.chunks import run_chunked_episode
from autodub.config import get_settings
from autodub.pipeline import DubPipeline


class GpuSampler:
    """Peak GPU memory (MiB) from nvidia-smi once a second; 0 when there is no NVIDIA GPU."""

    def __init__(self) -> None:
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                ).stdout
                self.peak = max(self.peak, *(float(x) for x in out.split() if x.replace(".", "").isdigit()), 0.0)
            except Exception:  # noqa: BLE001 - no GPU or no nvidia-smi
                pass
            self._stop.wait(1.0)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=3)
        return False


def _timed(label: str, fn):
    started, result = time.time(), {"label": label}
    with GpuSampler() as gpu:
        try:
            result["value"] = fn()
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["traceback"] = traceback.format_exc()
    result["seconds"] = round(time.time() - started, 1)
    result["peak_gpu_mib"] = round(gpu.peak)
    return result


def _final_audio(outputs: dict) -> str:
    for key in ("mixed_wav", "dubbed_audio", "video"):
        if outputs.get(key) and Path(outputs[key]).is_file():
            return outputs[key]
    return ""


def _speaker_by_line(root: Path) -> dict[float, tuple[str, str]]:
    """start time (to 0.1 s) -> (speaker, gender) from every stage-2 file under ``root``."""
    rows: dict[float, tuple[str, str]] = {}
    for seg_file in root.glob("**/stage2/segments.json"):
        evidence = {}
        ev_file = seg_file.parent / "speaker_evidence.json"
        if ev_file.exists():
            evidence = json.loads(ev_file.read_text(encoding="utf-8"))
        for item in json.loads(seg_file.read_text(encoding="utf-8")):
            sp = str(item.get("speaker"))
            rows[round(float(item.get("start", 0.0)), 1)] = (sp, str((evidence.get(sp) or {}).get("gender") or item.get("gender") or ""))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=Path("measure"))
    p.add_argument("--chunk-seconds", type=float, default=300.0)
    p.add_argument("--cast", type=Path, help="cast.json for gender/age scoring (speaker IDs of the SINGLE run)")
    p.add_argument("--skip-no-reuse", action="store_true", help="skip the old per-chunk stages 1-3 run")
    p.add_argument("--backend", default="auto")
    p.add_argument("--tts", default="chatterbox-turbo")
    p.add_argument("--translator", default="nllb")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--tts-workers",
        default=None,
        help='Stage 5 TTS workers: auto or integer >= 1 (default: AUTODUB_TTS_WORKERS or "auto")',
    )
    args = p.parse_args(argv)

    video, out = args.video.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(backend=args.backend, tts=args.tts, translator=args.translator, device=args.device)
    if args.tts_workers is not None:
        kw["tts_workers"] = args.tts_workers
    elif os.environ.get("AUTODUB_TTS_WORKERS"):
        kw["tts_workers"] = os.environ["AUTODUB_TTS_WORKERS"]
    report: dict = {"video": str(video), "chunk_seconds": args.chunk_seconds, "runs": {}}

    stage_times: dict[int, float] = {}
    last = {"stage": 0, "t": time.time()}

    def on_progress(stage, _pct, _msg):
        now = time.time()
        if stage != last["stage"]:
            if last["stage"]:
                stage_times[last["stage"]] = stage_times.get(last["stage"], 0.0) + now - last["t"]
            last.update(stage=stage, t=now)

    single_dir = out / "single"
    single = _timed("single", lambda: DubPipeline(get_settings(**kw), on_progress).run(video, single_dir, resume=False))
    if last["stage"]:
        stage_times[last["stage"]] = stage_times.get(last["stage"], 0.0) + time.time() - last["t"]
    single["stage_seconds"] = {f"stage{k}": round(v, 1) for k, v in sorted(stage_times.items())}
    report["runs"]["single"] = single

    def chunked(name: str, reuse: bool):
        return _timed(name, lambda: run_chunked_episode(
            video, out / name, get_settings(**kw), chunk_seconds=args.chunk_seconds, resume=False, reuse_prepare=reuse))

    report["runs"]["chunked"] = chunked("chunked", True)
    if not args.skip_no_reuse:
        report["runs"]["chunked-old"] = chunked("chunked-old", False)

    source_lufs = measure_integrated_lufs(video)
    report["source_lufs"] = source_lufs
    for name, run in report["runs"].items():
        value = run.pop("value", None) or {}
        merged = value.get("merged") if name != "single" else value
        audio = _final_audio(merged or {})
        run["output"] = audio
        run["lufs"] = measure_integrated_lufs(audio) if audio else None
        if name.startswith("chunked") and (out / name / "joins_report.json").exists():
            run["joins"] = json.loads((out / name / "joins_report.json").read_text(encoding="utf-8"))

    base = _speaker_by_line(single_dir)
    for name in ("chunked", "chunked-old"):
        if name in report["runs"] and (out / name).exists():
            other = _speaker_by_line(out / name)
            shared = [t for t in base if t in other]
            report["runs"][name]["lines_compared_with_single"] = len(shared)
            report["runs"][name]["gender_changed_vs_single"] = sum(1 for t in shared if base[t][1] != other[t][1])
            report["runs"][name]["speaker_ids"] = len({v[0] for v in other.values()})
    report["runs"]["single"]["speaker_ids"] = len({v[0] for v in base.values()})

    if args.cast:
        from autodub.audio.speaker_eval import evaluate

        work = next(single_dir.glob(".work_*"), None)
        ev = work / "stage2" / "speaker_evidence.json" if work else None
        if ev and ev.exists():
            report["speaker_eval"] = evaluate(json.loads(ev.read_text(encoding="utf-8")), json.loads(args.cast.read_text(encoding="utf-8")))
        else:
            report["speaker_eval"] = {"error": "no speaker_evidence.json in the single run"}

    (out / "measurement.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    lines = [f"source loudness: {source_lufs} LUFS"]
    for name, run in report["runs"].items():
        lines.append(
            f"{name:12s} {run['seconds']:>8.1f}s  peak GPU {run['peak_gpu_mib']} MiB  loudness {run.get('lufs')}"
            + (f"  ERROR {run['error']}" if run.get("error") else "")
        )
        for w in (run.get("joins") or {}).get("warnings", []):
            lines.append(f"    join warning: {w}")
    text = "\n".join(lines)
    (out / "measurement.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nFull data: {out / 'measurement.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
