#!/usr/bin/env bash
# ============================================================================
# gpu_batch.sh — ONE batched RunPod GPU session (see ISSUES/GPU_BATCH_RUN.md)
#
# Owner rules enforced here (repo AGENTS.md, "RunPod / GPU usage"):
#   * spend <= $1  -> hard wall-clock cap derived from HOURLY_USD + BUDGET_USD
#   * batch everything -> one pod runs the whole manifest below
#   * video artifact mandatory -> every producing step muxes a downloadable mp4
#
# Runs on the pod over SSH (the image's PID 1 is `sleep infinity`; SSH in and
# launch this). Writes everything under $GPU_BATCH_OUT
# (default /workspace/outputs/gpu_batch — on the network volume).
# Self-terminates the pod at the end when RUNPOD_API_KEY + RUNPOD_POD_ID are
# set (RUNPOD_POD_ID is injected by RunPod into the container env and exported
# to SSH sessions by scripts/start.sh -> /etc/rp_environment).
#
# Usage on the pod:
#   bash ISSUES/gpu_batch.sh                 # from a repo clone, or
#   ISSUES_DIR=/workspace/ISSUES bash /workspace/ISSUES/gpu_batch.sh
#
# ============================================================================
set -uo pipefail   # deliberately NOT -e: a failed step is recorded, the batch continues

# ----------------------------- config (env-overridable) ---------------------
OUT="${GPU_BATCH_OUT:-/workspace/outputs/gpu_batch}"
EPISODE="${EPISODE:-/workspace/data/episode.mp4}"     # upload before launch, or set GDRIVE_ID
GDRIVE_ID="${GDRIVE_ID:-}"                            # optional Google Drive file id
DUB_SECONDS="${DUB_SECONDS:-600}"                     # dense-window dub length (guide's 10-min smoke)
IDX_DUB_SECONDS="${IDX_DUB_SECONDS:-120}"             # IndexTTS pipeline spot-dub length
KILL_LINES="${KILL_LINES:-3}"                         # kill-test lines to synthesize
CAST_JSON="${CAST_JSON:-/workspace/data/cast.json}"   # optional speaker_eval cast list
HOURLY_USD="${HOURLY_USD:-0.22}"                      # RTX 3090 community; set to your real rate
BUDGET_USD="${BUDGET_USD:-0.80}"                      # hard spend ceiling inside the $1 owner cap
RESERVE_S="${RESERVE_S:-300}"                         # always keep 5 min for packaging + stop
RUN_STRETCH="${RUN_STRETCH:-0}"                       # 1 = also run the stretch manifest section
WANT_INDEXTTS="${WANT_INDEXTTS:-1}"                   # 0 = skip all IndexTTS steps (fallback tier)
RUN_SIMALIGN="${RUN_SIMALIGN:-0}"                     # 1 = pip install simalign+LaBSE; 0 = mini aligner
SKIP_PIP="${SKIP_PIP:-0}"                             # 1 = never pip install (degraded tiers only)
GPU_BATCH_STOP_POD="${GPU_BATCH_STOP_POD:-1}"         # 1 = try to stop/terminate pod at the end
GPU_BATCH_TERMINATE="${GPU_BATCH_TERMINATE:-1}"       # 1 = terminate (not stop) — outputs are on the volume
REPO_URL="${REPO_URL:-https://github.com/Wasim-Shaikh25/AutoDub.git}"
REPO_REF="${REPO_REF:-fix/audit-followups}"
REPO_DIR="${REPO_DIR:-/workspace/repo}"
ISSUES_DIR="${ISSUES_DIR:-}"

# Hard wall-clock cap: minutes that burn BUDGET_USD at HOURLY_USD.
# $0.80/$0.22 -> 218 min on a 3090; $0.80/$0.24 -> 200 on 4000 Ada; $0.80/$0.59 -> 81 on A40.
MAX_MINUTES="${GPU_BATCH_MAX_MINUTES:-$(python -c "print(max(20, int(${BUDGET_USD}/${HOURLY_USD}*60)))" 2>/dev/null || echo 120)}"

TOOLS="$OUT/tools"
KT_FIXTURES="$OUT/kt_fixtures"
STEPS_LOG="$OUT/steps.jsonl"
START_TS="$(date +%s)"

mkdir -p "$OUT" "$TOOLS" "$KT_FIXTURES"

# Session-1 lessons (GPU_BATCH_RUN.md §6a): on a 16GB card these env vars cut
# most transient OOMs. Overridable. NOTE: do NOT set HF_HUB_OFFLINE=1 here —
# Chatterbox-Turbo resolves per-line files against the Hub and fails offline
# (speed test 1 produced 0 TTS wavs with it set). It stays available as an
# explicit override for non-TTS steps only.
export AUTODUB_LLM_MODEL="${AUTODUB_LLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log()  { echo "[gpu_batch $(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
warn() { echo "[gpu_batch $(date +%H:%M:%S)] WARN: $*" | tee -a "$OUT/run.log" >&2; }

record() { # name rc seconds note
  python - "$STEPS_LOG" "$1" "$2" "$3" "$4" <<'PY'
import json, sys, time
path, name, rc, secs, note = sys.argv[1:5]
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"step": name, "rc": int(rc), "seconds": int(secs),
                         "note": note, "t": time.strftime("%H:%M:%S")}) + "\n")
PY
}

remaining_s() { echo $(( MAX_MINUTES * 60 - ($(date +%s) - START_TS) )); }

budget_left() { # returns 0 (ok) when > RESERVE_S remain, else 1
  local rem; rem=$(remaining_s)
  if (( rem <= RESERVE_S )); then
    warn "budget watchdog: only ${rem}s of the ${MAX_MINUTES}min cap left — skipping remaining steps"
    return 1
  fi
  return 0
}

run_step() { # <name> <command...>  — wraps every step in `timeout <remaining>`
  local name="$1"; shift
  if ! budget_left; then record "$name" 137 0 "skipped: budget cap"; return 2; fi
  local rem; rem=$(remaining_s)
  log ">>> $name (budget ${rem}s left)"
  local t0; t0=$(date +%s)
  timeout "$rem" "$@" >>"$OUT/run.log" 2>&1
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  if (( rc == 124 )); then
    record "$name" 124 "$dt" "KILLED by budget timeout"
    warn "$name hit the wall-clock cap — jumping to packaging"
    return 124
  fi
  record "$name" "$rc" "$dt" ""
  log "<<< $name rc=$rc (${dt}s)"
  return 0
}

# ----------------------------- S0: environment gate -------------------------
log "gpu_batch start — cap ${MAX_MINUTES} min (~\$${BUDGET_USD} @ \$${HOURLY_USD}/hr); out=$OUT"

run_step "s0_env_gate" bash -c '
  set -e
  nvidia-smi
  python -c "import torch,sys; assert torch.cuda.is_available(), \"no CUDA\"; print(\"torch\", torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), \"GiB\")"
  ffmpeg -hide_banner -version | head -1
  ffmpeg -hide_banner -encoders 2>/dev/null | grep -q h264_nvenc && echo NVENC=yes || echo NVENC=no
  autodub --help >/dev/null && echo autodub=ok
'

# Locate ISSUES/ (not shipped in the docker image — it only has /app/src + /app/scripts)
if [[ -z "$ISSUES_DIR" ]]; then
  _self="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
  for cand in "${_self:-/nonexistent}" "$REPO_DIR/ISSUES" "/workspace/ISSUES" "/app/ISSUES"; do
    if [[ -f "$cand/ISSUE-45/kill_test.py" ]]; then ISSUES_DIR="$cand"; break; fi
  done
fi
if [[ -z "$ISSUES_DIR" || ! -f "$ISSUES_DIR/ISSUE-45/kill_test.py" ]]; then
  log "ISSUES/ not on the pod — cloning $REPO_URL@$REPO_REF into $REPO_DIR"
  run_step "s0_clone_repo" git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$REPO_DIR"
  ISSUES_DIR="$REPO_DIR/ISSUES"
fi
if [[ ! -f "$ISSUES_DIR/ISSUE-45/kill_test.py" ]]; then
  warn "ISSUE-45 scripts still missing — kill-test steps will self-skip. Upload ISSUES/ or set REPO_URL."
fi
export ISSUES_DIR
log "ISSUES_DIR=$ISSUES_DIR"

# ----------------------------- S0b: extra deps ------------------------------
# speechbrain -> ISSUE-102 SepFormer; scikit-learn -> curve_reconstruct 'gp'.
# Pinned by /app/constraints-gpu.txt so torch/transformers cannot drift.
if [[ "$SKIP_PIP" != "1" ]]; then
  run_step "s0_pip_speechbrain" python -m pip install --quiet \
    -c /app/constraints-gpu.txt speechbrain scikit-learn
else
  record "s0_pip_speechbrain" 0 0 "skipped: SKIP_PIP=1"
fi
if [[ "$RUN_SIMALIGN" == "1" && "$SKIP_PIP" != "1" ]]; then
  run_step "s0_pip_simalign" python -m pip install --quiet \
    -c /app/constraints-gpu.txt simalign sentence-transformers
fi

# ----------------------------- S0c: model cache -----------------------------
MODELS="${AUTODUB_MODELS_DIR:-/workspace/models}"
if [[ ! -f "$MODELS/.autodub_cache_ready" ]]; then
  run_step "s0_download_models" bash /app/scripts/download_models.sh
  touch "$MODELS/.autodub_cache_ready" 2>/dev/null || true
else
  record "s0_download_models" 0 0 "skipped: cache marker present (warm volume)"
fi
if [[ "$WANT_INDEXTTS" == "1" && ! -f "$MODELS/indextts2/config.yaml" ]]; then
  # PIP_CONSTRAINT keeps the editable install from drifting the pinned stack
  # (unresolvable pins = a real, recorded "IndexTTS doesn't fit" finding).
  run_step "s0_install_indextts" env PIP_CONSTRAINT=/app/constraints-gpu.txt \
    bash /app/scripts/install_indextts2.sh
fi
if [[ ! -f "$MODELS/indextts2/config.yaml" ]]; then
  warn "IndexTTS2 weights absent — IndexTTS steps will self-skip (see runbook fallback tiers)"
fi

# ----------------------------- S0d: media -----------------------------------
if [[ ! -f "$EPISODE" && -n "$GDRIVE_ID" ]]; then
  run_step "s0_gdown_episode" gdown --fuzzy "https://drive.google.com/file/d/${GDRIVE_ID}/view" -O "$EPISODE"
fi
if [[ ! -f "$EPISODE" ]]; then
  warn "no episode at $EPISODE — set EPISODE=/path.mp4 or GDRIVE_ID=<id>. Dub-dependent steps will self-skip."
fi

# ----------------------------- create-on-pod tools --------------------------
# These are the only pieces of pod logic that don't exist in the repo yet —
# everything else here calls real shipped/tested entry points. Listed in
# GPU_BATCH_RUN.md §"create on pod".

cat > "$TOOLS/mux_compare.py" <<'PY'
#!/usr/bin/env python3
"""Mux a labeled A/B-style comparison mp4 from a JSON spec (create-on-pod).

Spec: {"out": "...mp4", "title": "...", "segments": [
    {"label": "SOURCE (ko)", "video": "in.mp4", "start": 1.0, "end": 3.0},
    {"label": "A flat prompt", "wav": "a.wav"},
    {"label": "B curve FiLM", "note": "blocked-needs-upstream-patch"}]}

Each entry becomes one segment: real video slice (re-encoded 960x540),
a black frame + showwaves waveform for wav entries, or a 2.5 s title card
for note-only entries. Everything is re-encoded to identical params, then
concat-demuxed — no frame-exact edits, this is a watch-and-listen artifact.
"""
import json, subprocess, sys, tempfile
from pathlib import Path

W, H = 960, 540

# One-time probe: if this ffmpeg lacks drawtext (libfreetype), drop labels rather
# than fail every segment — the video artifact is mandatory, labels are not.
_p = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi",
                     "-i", "color=c=black:s=64x64:d=0.1:r=25",
                     "-vf", "drawtext=text='x'", "-f", "null", "-"],
                    capture_output=True, text=True)
HAS_DRAWTEXT = _p.returncode == 0

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("FFMPEG FAIL:", " ".join(cmd[-6:]), p.stderr[-600:], file=sys.stderr)
    return p.returncode == 0

def dur_of(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return max(0.5, float(p.stdout.strip()))
    except ValueError:
        return 3.0

def esc(text):
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")

def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    segs = []
    tmp = Path(tempfile.mkdtemp(prefix="mux_"))
    for i, s in enumerate(spec["segments"]):
        label = esc(s.get("label", f"seg{i}"))
        dst = tmp / f"seg{i:02d}.mp4"
        txt = (f"drawtext=text='{label}':x=20:y=20:fontsize=30:fontcolor=white:"
               "box=1:boxcolor=black@0.5") if HAS_DRAWTEXT else "null"
        if s.get("video"):
            ok = run(["ffmpeg", "-y", "-ss", str(s.get("start", 0)), "-to", str(s.get("end", 0)),
                      "-i", s["video"], "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                      f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,{txt}",
                      "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                      "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "1", str(dst)])
        elif s.get("wav"):
            d = dur_of(s["wav"])
            ok = run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:d={d}:r=25",
                      "-i", s["wav"], "-filter_complex",
                      f"[1:a]showwaves=s={W}x{H-140}:mode=line:colors=0x36c5f0[w];"
                      f"[0:v][w]overlay=0:110,{txt}[v]",
                      "-map", "[v]", "-map", "1:a", "-t", str(d),
                      "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                      "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "1", str(dst)])
        else:
            note = esc(s.get("note", "not produced"))
            ok = run(["ffmpeg", "-y", "-f", "lavfi",
                      "-i", f"color=c=0x202020:s={W}x{H}:d=2.5:r=25",
                      "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                      "-vf", (f"{txt},drawtext=text='{note}':x=20:y=(h/2):fontsize=26:"
                              "fontcolor=0xf0a030" if HAS_DRAWTEXT else "null"),
                      "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                      "-c:a", "aac", "-shortest", str(dst)])
        if ok and dst.exists():
            segs.append(dst)
    if not segs:
        print("no segments produced", file=sys.stderr); return 1
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in segs))
    out = Path(spec["out"]); out.parent.mkdir(parents=True, exist_ok=True)
    ok = run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
              "-c", "copy", "-movflags", "+faststart", str(out)])
    if not ok:  # params should be identical; re-encode as fallback
        ok = run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                  "-c:a", "aac", "-b:a", "160k", str(out)])
    print(("WROTE " if ok else "FAILED ") + str(out))
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
PY

cat > "$TOOLS/kt_build_manifest.py" <<'PY'
#!/usr/bin/env python3
"""Build a kill_test manifest from a finished dub work dir (create-on-pod).

Picks the highest-intensity foreground lines that have translated text +
word timestamps, slices nothing itself — `stage3/lines/<id>.wav` is already
the line's own source vocal, `stage3/<speaker>.wav` its clone ref.
"""
import argparse, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--video", default="", help="sliced mp4 the dub ran on (mux SOURCE segments)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--spec-out", default="", help="also write a mux spec skeleton here")
    ap.add_argument("--lines", type=int, default=3)
    args = ap.parse_args()
    work = args.work_dir
    segs_path = work / "stage5" / "translated_final.json"
    if not segs_path.exists():
        segs_path = work / "stage2" / "segments.json"
    segs = json.loads(segs_path.read_text(encoding="utf-8"))
    refs = {}
    refs_path = work / "stage3" / "refs.json"
    if refs_path.exists():
        refs = json.loads(refs_path.read_text(encoding="utf-8"))
    cands = []
    for seg in segs:
        if (seg.get("layer") or "foreground") != "foreground":
            continue
        if not (seg.get("translated") or "").strip():
            continue
        words = [w for w in (seg.get("words") or []) if (w.get("word") or "").strip()]
        if len(words) < 2:
            continue
        dur = float(seg["end"]) - float(seg["start"])
        if not (0.8 <= dur <= 6.0):
            continue
        line_wav = work / "stage3" / "lines" / f"{seg['id']}.wav"
        if not line_wav.exists():
            continue
        cands.append((float(seg.get("emotion_intensity") or 0.0), seg, line_wav, dur))
    cands.sort(key=lambda c: -c[0])
    picked = cands[: max(1, args.lines)]
    manifest = []
    for _inten, seg, line_wav, dur in picked:
        speaker = seg.get("speaker") or ""
        ref = refs.get(speaker) or str(work / "stage3" / f"{speaker}.wav")
        if not Path(ref).exists():
            ref = str(line_wav)
        tgt = (seg.get("translated") or "").strip()
        phrases = [p.strip() for p in tgt.replace(";", ",").split(",") if p.strip()]
        if len(phrases) < 2:
            w = tgt.split()
            mid = max(1, len(w) // 2)
            phrases = [" ".join(w[:mid]), " ".join(w[mid:])]
        entry = {
            "id": seg["id"],
            "src_wav": str(line_wav),
            "src_words": [{"word": w.get("word"), "start": float(w.get("start", 0)) - float(seg["start"]),
                           "end": float(w.get("end", 0)) - float(seg["start"])}
                          for w in (seg.get("words") or [])],
            "src_text": (seg.get("text") or "").strip(),
            "tgt_text": tgt,
            "tgt_duration": round(dur, 3),
            "speaker_ref": ref,
            "phrases": phrases,
            "emotion": seg.get("emotion") or "neutral",
            "emotion_intensity": float(seg.get("emotion_intensity") or 0.4),
        }
        if args.video:
            entry["video"] = args.video
            entry["video_start"] = float(seg["start"])
            entry["video_end"] = float(seg["end"])
        manifest.append(entry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {len(manifest)} line(s) -> {args.out}")
    for m in manifest:
        print(f"  {m['id']}: '{m['src_text'][:40]}' -> '{m['tgt_text'][:40]}' ({m['tgt_duration']}s, {m['emotion']} {m['emotion_intensity']})")
    return 0 if manifest else 1

if __name__ == "__main__":
    raise SystemExit(main())
PY

cat > "$TOOLS/kt_run_synthesis.py" <<'PY'
#!/usr/bin/env python3
"""Run the ISSUE-45 kill-test synthesis on the real IndexTTS2 backend (create-on-pod).

Why not `kill_test.py synthesize`: that subcommand calls try_synthesize(jobs)
with no settings_hint, so build_tts is never invoked and every job lands in
"skipped: backend unavailable". This driver calls the same real functions —
build_synthesis_jobs + try_synthesize — but hands try_synthesize a real
Settings, so the pending-gpu A/C jobs actually hit IndexTTS-2.5.

Also adds condition D (emo_text instruction channel, the design note's
"first POC"): calls model.infer directly with use_emo_text/emo_text, only
when the loaded upstream signature accepts them (same _accepts gate the
shipped backend uses). B stays blocked-needs-upstream-patch — no fake audio.
"""
import argparse, inspect, json, os, subprocess, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--audio-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    issues45 = Path(os.environ["ISSUES_DIR"]) / "ISSUE-45"
    sys.path.insert(0, str(issues45))
    from kill_test import build_synthesis_jobs, try_synthesize  # noqa: E402

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    jobs = build_synthesis_jobs(plan, audio_root=args.audio_root)
    result = {"attempt": None, "d_jobs": [], "concat": []}
    try:
        from autodub.config import get_settings
        settings = get_settings(tts="indextts2", device=args.device)
        result["attempt"] = try_synthesize(jobs, settings_hint=settings)
    except Exception as exc:  # noqa: BLE001
        result["attempt"] = {"ran": [], "skipped": [{"reason": f"backend build failed: {exc}"}]}
        jobs_all = jobs
    else:
        jobs_all = jobs

        # ---- concat condition-C phrase wavs -> C.wav -----------------------
        groups = {}
        for job in jobs_all:
            grp = job.get("concat_group")
            if grp and job.get("status") == "synthesized":
                groups.setdefault(grp, []).append(str(job["output"]))
        for grp, parts in groups.items():
            parts.sort()
            lst = Path(grp).with_suffix(".concat.txt")
            lst.write_text("".join(f"file '{p}'\n" for p in parts))
            rc = subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                 "-c:a", "pcm_s16le", grp],
                capture_output=True, text=True)
            result["concat"].append({"C": grp, "parts": len(parts), "ok": rc.returncode == 0,
                                     "stderr": rc.stderr[-300:] if rc.returncode else ""})

        # ---- condition D: emo_text instruction channel ---------------------
        try:
            from autodub.tts.factory import build_tts
            from autodub.tts.indextts2 import _accepts, _param_names, build_indextts_infer_kwargs
            tts = build_tts(settings)
            tts._load()  # same lazy load IndexTTS2Backend.synthesize does
            model = tts._model
            params = _param_names(model.infer)
            for row in plan:
                d_wav = args.audio_root / row["id"] / "D.wav"
                emo = row.get("emotion") or "neutral"
                inten = float(row.get("emotion_intensity") or 0.5)
                emo_text = f"speak this line in a {emo} tone, intensity {inten:.1f}"
                status = "skipped"
                if _accepts(params, "emo_text") and _accepts(params, "use_emo_text"):
                    kwargs = build_indextts_infer_kwargs(
                        model.infer, text=row["tgt_text"], output_path=d_wav,
                        speaker_ref=Path(row["speaker_ref"]), emotion="neutral",
                        emotion_intensity=0.5, emotion_ref=None,
                        target_duration=float(row["tgt_duration"]), language="en")
                    kwargs["use_emo_text"] = True
                    kwargs["emo_text"] = emo_text
                    try:
                        d_wav.parent.mkdir(parents=True, exist_ok=True)
                        model.infer(**kwargs)
                        status = "synthesized" if d_wav.exists() else "infer returned, no wav"
                    except Exception as exc:  # noqa: BLE001
                        status = f"failed: {type(exc).__name__}: {exc}"
                else:
                    status = "skipped: upstream infer() lacks use_emo_text/emo_text"
                result["d_jobs"].append({"line_id": row["id"], "emo_text": emo_text,
                                         "output": str(d_wav), "status": status})
            try:
                tts.unload()
            except Exception:
                pass
        except Exception as exc:  # noqa: BLE001
            result["d_jobs"].append({"status": f"skipped: {type(exc).__name__}: {exc}"})

    result["jobs"] = jobs_all
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    ran = result["attempt"].get("ran", [])
    print(f"synthesis: {sum(1 for j in ran if j.get('status') == 'synthesized')} synthesized, "
          f"{len(result['attempt'].get('skipped', []))} skipped/failed, "
          f"{sum(1 for d in result['d_jobs'] if d.get('status') == 'synthesized')} D-clip(s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
PY

cat > "$TOOLS/kt_mux.py" <<'PY'
#!/usr/bin/env python3
"""Emit mux specs for each kill-test line (SOURCE video slice -> A -> B-note -> C -> D)."""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True, type=Path)
ap.add_argument("--audio-root", required=True, type=Path)
ap.add_argument("--out-dir", required=True, type=Path)
args = ap.parse_args()
plan = json.loads(args.plan.read_text(encoding="utf-8"))
for row in plan:
    line_dir = args.audio_root / row["id"]
    segs = []
    if row.get("video"):
        segs.append({"label": f"SOURCE ko — {row['id']}", "video": row["video"],
                     "start": row.get("video_start", 0), "end": row.get("video_end", 0)})
    elif row.get("src_wav"):
        segs.append({"label": f"SOURCE ko — {row['id']}", "wav": row["src_wav"]})
    for cond, letter, note in (
        ("A flat prompt (1 emo_prompt + line vector)", "A", ""),
        ("B curve FiLM", "B", "blocked: needs upstream IndexTTS-2.5 patch (indextts_conditioning.md Level 2)"),
        ("C phrase-level emo sweep", "C", ""),
        ("D emo_text instruction", "D", ""),
    ):
        wav = line_dir / f"{letter}.wav"
        if wav.exists():
            segs.append({"label": cond, "wav": str(wav)})
        elif letter == "B":
            segs.append({"label": cond, "note": note})
        elif letter == "D":
            segs.append({"label": cond, "note": "not produced (see kt_synthesis.json d_jobs status)"})
    spec = {"out": str(args.out_dir / f"{row['id']}_compare.mp4"), "title": f"kill test {row['id']}",
            "segments": segs}
    spec_path = args.out_dir / f"{row['id']}_spec.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2))
    print(spec_path)
PY

cat > "$TOOLS/issue102_ab.py" <<'PY'
#!/usr/bin/env python3
"""ISSUE-102 GPU A/B: char_stems + overlap_audio on a real run's vocals (create-on-pod).

Reads the dub work dir's stage1/vocals.wav + stage2/segments.json, builds
per-character stems with the real WavLM-SV embedder and SepFormer, saves
stem wavs + an ab_report.json (cluster counts, per-stem speech seconds,
per-overlap accept/reject reasons). Then emits a mux spec so the owner can
HEAR mix-vs-separated, which is the A/B verdict that gates wiring.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-lines", type=int, default=200)
    args = ap.parse_args()
    work, out = args.work_dir, args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    report = {"work_dir": str(work), "ok": False, "notes": []}

    from autodub.audio.io import load_wav, to_mono
    vocals_path = work / "stage1" / "vocals.wav"
    audio, sr = load_wav(vocals_path)
    vocals = to_mono(audio)
    segs = json.loads((work / "stage2" / "segments.json").read_text(encoding="utf-8"))[: args.max_lines]

    from autodub.audio.voice_identity import embed_speaker
    from autodub.audio import char_stems, overlap_audio

    sep = overlap_audio.load_sepformer()  # None -> clustering-only partial A/B, still real data
    report["sepformer_loaded"] = sep is not None
    if sep is None:
        report["notes"].append("speechbrain unavailable/failed — stems built without overlap separation")

    line_spans = [(float(s["start"]), float(s["end"])) for s in segs]
    # overlap hints = true time intersections between different speakers' lines
    hints = []
    for i, a in enumerate(segs):
        for b in segs[i + 1 :]:
            if a.get("speaker") == b.get("speaker"):
                continue
            lo, hi = max(float(a["start"]), float(b["start"])), min(float(a["end"]), float(b["end"]))
            if hi - lo >= 0.20:
                hints.append((lo, hi))
    report["overlap_hints"] = hints

    res = char_stems.build_character_stems(
        vocals, sr, embed_speaker,
        overlap_hints=hints, line_spans=line_spans, sep_model_instance=sep)
    paths = char_stems.save_stems(res, sr, out, "stems")
    report["n_window_clusters"] = res.get("n_window_clusters")
    report["stems"] = {
        ch: {"wav": paths[ch], "speech_s": round(sum(s["end"] - s["start"] for s in res["segments"][ch]), 2),
             "n_segments": len(res["segments"][ch])}
        for ch in res["stems"]
    }
    report["overlaps"] = res.get("overlaps")
    report["merges"] = res.get("merges")

    # overlap_audio A/B: first genuine 2-item group, assigned by onset + embedding
    pairs = {}
    for i, a in enumerate(segs):
        for b in segs[i + 1 :]:
            if a.get("speaker") == b.get("speaker"):
                continue
            lo, hi = max(float(a["start"]), float(b["start"])), min(float(a["end"]), float(b["end"]))
            if hi - lo >= 0.25:
                pairs.setdefault("g0", []).append((a, b, lo, hi))
    group_report = []
    stream_wavs = []
    if pairs:
        a, b, lo, hi = pairs["g0"][0]
        items = []
        for it in (a, b):
            item = {"dialogue_id": it["id"], "start": float(it["start"]), "end": float(it["end"]),
                    "analysis_window": [lo, hi], "is_overlapping": True, "overlap_scene_group": "g0"}
            clip = vocals[int(float(it["start"]) * sr): int(float(it["end"]) * sr)]
            try:
                item["spk_emb"] = embed_speaker(clip, sr)
            except Exception:  # noqa: BLE001
                pass
            items.append(item)
        out_g = overlap_audio.split_overlap_group(vocals, sr, items, model=sep, embed_fn=embed_speaker)
        from autodub.audio.io import save_wav
        for did, r in out_g.items():
            row = {"dialogue_id": did, "accepted": r["accepted"], "reason": r["reason"],
                   "window": [lo, hi]}
            if r.get("audio") is not None:
                p = out / f"overlap_{did}_stream.wav"
                save_wav(p, r["audio"], sr)
                row["wav"] = str(p)
                stream_wavs.append(p)
            group_report.append(row)
    report["overlap_group"] = group_report
    report["ok"] = bool(res["stems"])

    # mux spec: full-stem wavs are scene-length, so cut listenable windows
    spec_segs = []
    win = hints[0] if hints else (line_spans[0] if line_spans else (0.0, 8.0))
    a0, b0 = max(0.0, win[0] - 1.0), win[1] + 1.0
    mix_slice = out / "ab_mix_window.wav"
    from autodub.audio.io import save_wav
    save_wav(mix_slice, vocals[int(a0 * sr): int(b0 * sr)], sr)
    spec_segs.append({"label": f"MIX vocals [{a0:.1f}-{b0:.1f}s]", "wav": str(mix_slice)})
    for ch, meta in list(report["stems"].items())[:4]:
        st_path = Path(meta["wav"])
        st_audio, _ = load_wav(st_path)
        cut = out / f"ab_{ch}_window.wav"
        save_wav(cut, to_mono(st_audio)[int(a0 * sr): int(b0 * sr)], sr)
        spec_segs.append({"label": f"{ch} stem same window", "wav": str(cut)})
    for p in stream_wavs:
        spec_segs.append({"label": f"sep stream {p.stem}", "wav": str(p)})
    if not group_report:
        spec_segs.append({"label": "overlap split", "note": "no genuine 2-speaker overlap window found in this clip"})
    (out / "ab_spec.json").write_text(json.dumps(
        {"out": str(out / "ab_char_stems.mp4"), "title": "ISSUE-102 char_stems/overlap_audio A/B",
         "segments": spec_segs}, indent=2))
    (out / "ab_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"stems={len(res['stems'])} clusters={res.get('n_window_clusters')} "
          f"sepformer={sep is not None} overlap_items={len(group_report)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
PY

# ----------------------------- S1: the 10-min dub ---------------------------
DUB_DIR="$OUT/dub_10min"
WORK_DIR=""
if [[ -f "$EPISODE" ]]; then
  run_step "s1_dub_10min" autodub dub "$EPISODE" \
    --source-lang ko --target-lang en \
    --tts chatterbox-turbo --translator nllb \
    --llm-model "$AUTODUB_LLM_MODEL" --one-shot-llm \
    --pick-dense-window "$DUB_SECONDS" \
    --resume --output "$DUB_DIR" -v
  WORK_DIR="$(find "$DUB_DIR" -maxdepth 1 -type d -name '.work_*' | head -1 || true)"
  log "work_dir: ${WORK_DIR:-<none found>}"
else
  record "s1_dub_10min" 2 0 "skipped: no episode media"
fi

# ---------------------------- S2: ISSUE-45 kill test ------------------------
KT_DIR="$OUT/killtest"
mkdir -p "$KT_DIR"
SLICED_VIDEO="$(find "$DUB_DIR" -maxdepth 1 -name '*.dense.mp4' -o -name '*.dense.mkv' 2>/dev/null | head -1 || true)"

if [[ -n "$WORK_DIR" && -d "$WORK_DIR/stage3" && -n "$ISSUES_DIR" && -f "$ISSUES_DIR/ISSUE-45/kill_test.py" ]]; then
  run_step "s2a_kt_manifest" python "$TOOLS/kt_build_manifest.py" \
    --work-dir "$WORK_DIR" --video "$SLICED_VIDEO" \
    --out "$KT_DIR/manifest.json" --lines "$KILL_LINES"

  KT_ALIGNER="mini"; [[ "$RUN_SIMALIGN" == "1" ]] && KT_ALIGNER="simalign"
  run_step "s2b_kt_plan" python "$ISSUES_DIR/ISSUE-45/kill_test.py" plan \
    --manifest "$KT_DIR/manifest.json" --out "$KT_DIR/plan.json" \
    --aligner "$KT_ALIGNER" --device cuda

  if [[ -f "$MODELS/indextts2/config.yaml" && "$WANT_INDEXTTS" == "1" ]]; then
    run_step "s2c_kt_synthesis" env "ISSUES_DIR=$ISSUES_DIR" python "$TOOLS/kt_run_synthesis.py" \
      --plan "$KT_DIR/plan.json" --audio-root "$KT_DIR/audio" --out "$KT_DIR/kt_synthesis.json" \
      --device cuda
  else
    record "s2c_kt_synthesis" 0 0 "skipped: IndexTTS2 weights/code unavailable (fallback tier)"
  fi

  run_step "s2d_kt_autoscore" python "$ISSUES_DIR/ISSUE-45/kill_test.py" autoscore \
    --plan "$KT_DIR/plan.json" --audio-root "$KT_DIR/audio" --out "$KT_DIR/autoscore.json" --device cuda
  run_step "s2e_kt_sheet" python "$ISSUES_DIR/ISSUE-45/kill_test.py" sheet \
    --plan "$KT_DIR/plan.json" --audio-root "$KT_DIR/audio" --out "$KT_DIR/ratings"

  # mux the per-line A/B/C(+D) comparison clips (video artifact, mandatory)
  python "$TOOLS/kt_mux.py" --plan "$KT_DIR/plan.json" --audio-root "$KT_DIR/audio" \
    --out-dir "$KT_DIR" >>"$OUT/run.log" 2>&1 || true
  for spec in "$KT_DIR"/*_spec.json; do
    [[ -f "$spec" ]] || continue
    run_step "s2f_mux_$(basename "$spec" .json)" python "$TOOLS/mux_compare.py" "$spec"
  done
else
  record "s2_killtest" 0 0 "skipped: needs finished dub work dir + ISSUES/ISSUE-45"
fi

# --------------------- S3a: IndexTTS inside the real pipeline ---------------
IDX_DIR="$OUT/dub_indextts"
if [[ -n "$SLICED_VIDEO" && -f "$SLICED_VIDEO" && -f "$MODELS/indextts2/config.yaml" && "$WANT_INDEXTTS" == "1" ]]; then
  run_step "s3a_dub_indextts" autodub dub "$SLICED_VIDEO" \
    --source-lang ko --target-lang en \
    --tts indextts2 --translator nllb \
    --pick-dense-window "$IDX_DUB_SECONDS" \
    --no-resume --output "$IDX_DIR" -v
else
  record "s3a_dub_indextts" 0 0 "skipped: needs sliced clip + IndexTTS2 weights"
fi

# --------------------- S3b: ISSUE-102 char_stems A/B ------------------------
if [[ -n "$WORK_DIR" && -f "$WORK_DIR/stage1/vocals.wav" ]]; then
  run_step "s3b_issue102_ab" env "ISSUES_DIR=$ISSUES_DIR" python "$TOOLS/issue102_ab.py" \
    --work-dir "$WORK_DIR" --out-dir "$OUT/issue102"
  [[ -f "$OUT/issue102/ab_spec.json" ]] && \
    run_step "s3b_issue102_mux" python "$TOOLS/mux_compare.py" "$OUT/issue102/ab_spec.json"
else
  record "s3b_issue102_ab" 0 0 "skipped: no stage1/vocals.wav from S1"
fi

# --------------------- S3c: speaker_eval + resume check ---------------------
if [[ -n "$WORK_DIR" && -f "$CAST_JSON" ]]; then
  run_step "s3c_speaker_eval" python -m autodub.audio.speaker_eval \
    --work-dir "$WORK_DIR" --cast "$CAST_JSON" --json
elif [[ -n "$WORK_DIR" ]]; then
  record "s3c_speaker_eval" 0 0 "skipped: no cast.json (set CAST_JSON)"
fi
if [[ -f "$EPISODE" && -n "$WORK_DIR" ]]; then
  # resume path: identical command must short-circuit every stage
  run_step "s3d_resume_check" autodub dub "$EPISODE" \
    --source-lang ko --target-lang en --tts chatterbox-turbo --translator nllb \
    --llm-model "$AUTODUB_LLM_MODEL" --one-shot-llm \
    --pick-dense-window "$DUB_SECONDS" --resume --output "$DUB_DIR"
fi

# --------------------- stretch (RUN_STRETCH=1) ------------------------------
if [[ "$RUN_STRETCH" == "1" && -n "$SLICED_VIDEO" && -f "$SLICED_VIDEO" ]]; then
  run_step "x1_dub_paralinguistics" autodub dub "$SLICED_VIDEO" \
    --source-lang ko --target-lang en --tts chatterbox-turbo --translator nllb \
    --llm-model "$AUTODUB_LLM_MODEL" \
    --turbo-paralinguistics --no-resume --output "$OUT/dub_turbo_para" -v
  run_step "x2_dub_bg_discovery" env AUTODUB_DISCOVER_BACKGROUND_SPEECH=1 autodub dub "$SLICED_VIDEO" \
    --source-lang ko --target-lang en --tts chatterbox-turbo --translator nllb \
    --llm-model "$AUTODUB_LLM_MODEL" \
    --no-resume --output "$OUT/dub_bgspeech" -v
  run_step "x3_measure_chunking" python /app/scripts/measure_chunking.py "$SLICED_VIDEO" \
    --out "$OUT/measure" --tts chatterbox-turbo --translator nllb \
    --chunk-seconds 120 --skip-no-reuse ${CAST_JSON:+--cast "$CAST_JSON"}
fi

# ----------------------------- package + self-stop --------------------------
log "packaging artifacts"
# phone-friendly copies of the headline videos (guide §6 pattern, <200MB)
for vid in "$DUB_DIR"/*.dubbed.mp4 "$IDX_DIR"/*.dubbed.mp4 "$KT_DIR"/*_compare.mp4 "$OUT/issue102"/ab_char_stems.mp4; do
  [[ -f "$vid" ]] || continue
  ffmpeg -y -i "$vid" -c:v libx264 -preset veryfast -crf 26 -c:a aac -b:a 96k \
    -movflags +faststart "${vid%.mp4}.phone.mp4" >>"$OUT/run.log" 2>&1 || true
done

python - "$OUT" "$STEPS_LOG" "$START_TS" "$HOURLY_USD" <<'PY' | tee "$OUT/batch_summary.json"
import json, sys, time
from pathlib import Path
out, steps_path, t0, hourly = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
steps = [json.loads(x) for x in steps_path.read_text().splitlines() if x.strip()] if steps_path.exists() else []
elapsed = time.time() - t0
files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and "tools" not in p.parts)
print(json.dumps({
    "elapsed_s": round(elapsed, 1),
    "est_cost_usd": round(elapsed / 3600 * hourly, 3),
    "hourly_usd_assumed": hourly,
    "steps": steps,
    "artifacts": files,
}, indent=2))
PY

log "done — artifacts under $OUT ; download this folder, then the pod can die"
if [[ "$GPU_BATCH_STOP_POD" == "1" && -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
  python - "$GPU_BATCH_TERMINATE" <<'PY' || warn "pod self-stop failed — TERMINATE MANUALLY in the RunPod console"
import sys
from autodub.cost import stop_runpod_pod
print(stop_runpod_pod(terminate=(sys.argv[1] == "1")))
PY
else
  warn "RUNPOD_API_KEY/RUNPOD_POD_ID not set (or GPU_BATCH_STOP_POD=0) — TERMINATE THE POD MANUALLY now"
fi
