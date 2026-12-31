#!/usr/bin/env python3
"""Silence-based chunking feasibility analysis on full 64-min episode_new.mkv."""
import json, re, subprocess, time
from pathlib import Path
import numpy as np
import soundfile as sf

MKV = Path("/workspace/autodub-k2/drive_new/episode_new.mkv")
SRT = Path("/workspace/autodub-k2/drive_new/episode_new.eng.srt")
OUT_DIR = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v33/out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WAV16 = OUT_DIR / "episode_new_16k_mono.wav"

t0 = time.time()
if not WAV16.exists():
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(MKV),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(WAV16)
    ], check=True)
print(f"[EXTRACT] 16kHz mono WAV ready in {time.time()-t0:.1f}s")

# Parse SRT cues
def parse_srt(path: Path):
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    cues = []
    pat = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
    for block in re.split(r"\n\s*\n", text.strip()):
        m = pat.search(block)
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        st = g[0]*3600 + g[1]*60 + g[2] + g[3]/1000.0
        en = g[4]*3600 + g[5]*60 + g[6] + g[7]/1000.0
        cues.append((st, en))
    return cues

cues = parse_srt(SRT)
print(f"[SRT] Parsed {len(cues)} subtitle cues (first={cues[0][0]:.2f}s, last={cues[-1][1]:.2f}s)")

# Load audio and run CPU VAD (try Silero VAD via faster_whisper's built-in Silero ONNX first!)
audio, sr = sf.read(str(WAV16), dtype="float32")
dur_s = len(audio) / sr
print(f"[AUDIO] duration={dur_s:.2f}s ({dur_s/60:.2f} min), sr={sr}")

t_vad = time.time()
speech_segs = []
vad_method = "unknown"
try:
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    opts = VadOptions(threshold=0.45, min_speech_duration_ms=150, min_silence_duration_ms=400, speech_pad_ms=100)
    ts = get_speech_timestamps(audio, opts, sampling_rate=sr)
    speech_segs = [(x["start"]/sr, x["end"]/sr) for x in ts]
    vad_method = "faster_whisper_silero_onnx"
except Exception as e:
    print(f"[VAD] Silero ONNX failed ({e}), falling back to RMS energy VAD")
    hop = int(0.02 * sr)
    win = int(0.04 * sr)
    n_f = (len(audio) - win) // hop
    rms = np.array([np.sqrt(np.mean(audio[i*hop:i*hop+win]**2) + 1e-12) for i in range(n_f)])
    db = 20.0 * np.log10(rms + 1e-12)
    act = db > -38.0
    in_s = False
    s0 = 0.0
    for i, a in enumerate(act):
        if a and not in_s:
            s0 = i * 0.02
            in_s = True
        elif not a and in_s:
            speech_segs.append((s0, i * 0.02))
            in_s = False
    if in_s:
        speech_segs.append((s0, dur_s))
    vad_method = "rms_energy_vad"

print(f"[VAD] {vad_method}: {len(speech_segs)} speech segments in {time.time()-t_vad:.1f}s")

# Find silence gaps >= min_gap_s between VAD speech segments
# Target section length: ~120s to ~240s (2-4 min), cutting ONLY at silence midpoints >= 0.8s
def build_sections(speech_segs, dur_s, target_len=180.0, min_len=90.0, max_len=300.0, min_gap=0.8):
    # Compute silence intervals
    silences = []
    prev_end = 0.0
    for s, e in speech_segs:
        if s - prev_end >= min_gap:
            silences.append((prev_end, s, s - prev_end))
        prev_end = max(prev_end, e)
    if dur_s - prev_end >= min_gap:
        silences.append((prev_end, dur_s, dur_s - prev_end))

    cuts = [0.0]
    cur_start = 0.0
    while dur_s - cur_start > max_len:
        # Find silence gaps whose midpoint is in [cur_start + min_len, cur_start + max_len]
        cands = []
        for s0, s1, gl in silences:
            mid = 0.5 * (s0 + s1)
            if cur_start + min_len <= mid <= cur_start + max_len:
                # Score: prefer close to target_len and wider silence gap
                score = abs((mid - cur_start) - target_len) - min(gl, 5.0) * 15.0
                cands.append((score, mid, gl, s0, s1))
        if not cands:
            # Relax min_gap to 0.4s
            cands = []
            prev_e = 0.0
            for s, e in speech_segs:
                if s - prev_e >= 0.35:
                    mid = 0.5 * (prev_e + s)
                    if cur_start + min_len <= mid <= cur_start + max_len + 60.0:
                        cands.append((abs((mid - cur_start) - target_len), mid, s - prev_e, prev_e, s))
                prev_e = max(prev_e, e)
        if not cands:
            break
        cands.sort(key=lambda x: x[0])
        _, best_mid, best_gap, _, _ = cands[0]
        cuts.append(round(best_mid, 3))
        cur_start = best_mid
    cuts.append(round(dur_s, 3))
    return cuts, silences

cuts, silences = build_sections(speech_segs, dur_s)
lengths = [round(cuts[i+1] - cuts[i], 2) for i in range(len(cuts)-1)]

# Check if ANY interior cut falls inside a subtitle cue (even with 50ms margin)
internal_cuts = cuts[1:-1]
cut_cues_exact = []
cut_cues_margin = []
for c in internal_cuts:
    for idx, (cs, ce) in enumerate(cues):
        if cs < c < ce:
            cut_cues_exact.append({"cut_s": c, "cue_idx": idx+1, "cue": [cs, ce]})
        elif cs - 0.05 <= c <= ce + 0.05:
            cut_cues_margin.append({"cut_s": c, "cue_idx": idx+1, "cue": [cs, ce]})

# Also check if we fuse VAD + SRT (never cut inside an SRT cue): guaranteed 0 cuts!
# Check how many SRT cues fall in each section
sec_cues = []
for i in range(len(cuts)-1):
    a, b = cuts[i], cuts[i+1]
    cnt = sum(1 for cs, ce in cues if a <= 0.5*(cs+ce) < b)
    sec_cues.append(cnt)

report = {
    "episode_duration_s": round(dur_s, 2),
    "episode_duration_min": round(dur_s / 60.0, 2),
    "srt_cue_count": len(cues),
    "vad_method": vad_method,
    "vad_wall_s": round(time.time() - t_vad, 2),
    "vad_speech_segments": len(speech_segs),
    "silence_gaps_ge_0_8s": len(silences),
    "section_count": len(lengths),
    "section_lengths_s": {
        "min": min(lengths),
        "p25": round(float(np.percentile(lengths, 25)), 2),
        "median": round(float(np.median(lengths)), 2),
        "mean": round(float(np.mean(lengths)), 2),
        "p75": round(float(np.percentile(lengths, 75)), 2),
        "max": max(lengths),
    },
    "cues_per_section": {"min": min(sec_cues), "median": round(float(np.median(sec_cues)), 1), "max": max(sec_cues)},
    "boundaries_cutting_srt_exact": len(cut_cues_exact),
    "boundaries_cutting_srt_50ms_margin": len(cut_cues_margin),
    "cut_cues_exact_details": cut_cues_exact[:10],
    "cuts_s": cuts,
}
(OUT_DIR / "chunking_feasibility.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != "cuts_s"}, indent=2))
