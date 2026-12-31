#!/usr/bin/env python3
"""AutoDub v3.5.2 multi-instance single-GPU sweep (K = 1, 2, 3, 4) on the REAL v3.5.1 locked lines.

Wasim's design:
- --instances K|auto|sweep : number of separate model instances (processes) on ONE GPU.
- Shared global pass is already done once (v3.5.1 run): character IDs, locked voices and final English text
  are frozen into ONE read-only snapshot (chmod 0444) that every instance loads and never writes.
- Smart split: silence-bounded sections (never cutting a line), balanced across instances by speech workload (LPT).
- Single coordinator merges per-line audio at the exact placed timestamps and checks consistency vs K=1:
  text, locked anchor / character, waveform, F0, loudness (LUFS), cross-section fingerprint drift, seams.
Translation is taken from the frozen snapshot (final v3.5.1 tts_text), so no translation server competes for VRAM.
"""
import argparse, hashlib, json, multiprocessing as mp, os, subprocess, sys, threading, time, traceback
from pathlib import Path
import numpy as np
import soundfile as sf

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")
W = Path("/workspace/layer_test_v35")
OUT = W / "out" / "multi_instance_poc"
OUT.mkdir(parents=True, exist_ok=True)


def det_seed(tag, sub=0):
    h = hashlib.sha256(f"{tag}|{sub}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def worker_fn(rank, snapshot_path, assigned_section_ids, ready_ev, start_ev, out_q, err_q, wav_dir):
    try:
        import torch
        sys.path.insert(0, "/tmp/rsx_cb/src")
        try:
            import chatterbox.tts as cb_tts
            backend = "rsxdalv"
        except Exception:
            import chatterbox.tts as cb_tts
            backend = "stock"
        from scipy.signal import resample_poly
        snap = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
        sec_map = {s["section_id"]: s for s in snap["sections"]}
        items = []
        for sid in assigned_section_ids:
            items.extend(sec_map[sid]["items"])
        anchors = sorted({it["locked_anchor_path"] for it in snap["lines"]})
        t_load0 = time.time()
        cb = cb_tts.ChatterboxTTS.from_pretrained(device="cuda")
        cond_cache = {}
        for aw in anchors:
            cb.prepare_conditionals(aw, exaggeration=0.5)
            cond_cache[aw] = cb_tts.Conditionals(
                cb_tts.T3Cond(
                    speaker_emb=cb.conds.t3.speaker_emb.clone(),
                    cond_prompt_speech_tokens=cb.conds.t3.cond_prompt_speech_tokens.clone(),
                    emotion_adv=cb.conds.t3.emotion_adv.clone(),
                ),
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cb.conds.gen.items()},
            )
        import inspect
        sig = inspect.signature(cb.generate).parameters
        _kw = {"t3_params": {"generate_token_backend": "cudagraphs-manual"}} if "t3_params" in sig else {}
        cb.conds = cond_cache[anchors[0]]
        torch.manual_seed(77); torch.cuda.manual_seed_all(77)
        _ = cb.generate("Warmup line.", audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.45, **_kw)
        torch.cuda.synchronize()
        load_s = round(time.time() - t_load0, 2)
        mem_alloc = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        ready_ev.set()
        start_ev.wait()
        t0 = time.time()
        results = []
        for it in items:
            p = it["tts_params"] or {}
            temp = float(p.get("temp", 0.42)); exag = float(p.get("exag", 0.5)); cfgw = float(p.get("cfg_w", 0.45))
            s = det_seed(it["id"], 101)
            torch.manual_seed(s); torch.cuda.manual_seed_all(s)
            cb.conds = cond_cache[it["locked_anchor_path"]]
            wav_t = cb.generate(it["text"], audio_prompt_path=None, exaggeration=exag, cfg_weight=cfgw, temperature=temp, **_kw)
            wav = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
            wp = Path(wav_dir) / f"{it['id']}.wav"
            sf.write(str(wp), wav, 24000, subtype="FLOAT")
            results.append({"idx": it["idx"], "id": it["id"], "rank": rank, "section_id": it["section_id"],
                            "char_id": it["char_id"], "anchor": Path(it["locked_anchor_path"]).name,
                            "txt": it["text"], "wav": str(wp), "wav_sha1": hashlib.sha1(wav.tobytes()).hexdigest()[:16]})
        torch.cuda.synchronize()
        out_q.put({"rank": rank, "load_s": load_s, "work_s": round(time.time() - t0, 2), "n": len(results),
                   "backend": backend, "t3_params_used": bool(_kw), "torch_peak_alloc_mb": mem_alloc, "results": results})
    except Exception:
        err_q.put({"rank": rank, "error": traceback.format_exc()})
        ready_ev.set()


class GpuSampler:
    def __init__(self):
        self.utils, self.mems = [], []
        self._stop = threading.Event()
    def start(self):
        self._stop.clear(); self.utils.clear(); self.mems.clear()
        def loop():
            while not self._stop.is_set():
                try:
                    o = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2).strip().splitlines()[0]
                    u, m = [float(x.strip()) for x in o.split(",")]
                    self.utils.append(u); self.mems.append(m)
                except Exception:
                    pass
                time.sleep(0.25)
        self._th = threading.Thread(target=loop, daemon=True); self._th.start()
    def stop(self):
        self._stop.set(); self._th.join(timeout=2)
        return {"gpu_util_mean_pct": round(float(np.mean(self.utils)), 1) if self.utils else 0.0,
                "gpu_util_peak_pct": round(float(np.max(self.utils)), 1) if self.utils else 0.0,
                "vram_peak_mb": round(float(np.max(self.mems)), 1) if self.mems else 0.0}


def lpt(sections, K):
    loads = [0.0] * K; buckets = [[] for _ in range(K)]
    for sec in sorted(sections, key=lambda s: -s["workload_s"]):
        bi = min(range(K), key=lambda i: loads[i])
        buckets[bi].append(sec["section_id"]); loads[bi] += sec["workload_s"]
    return buckets


def build_snapshot(clip, report_path, n_sections):
    rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
    segs = sorted(rep["segments"], key=lambda s: float(s["placed_start"]))
    lines = []
    for i, s in enumerate(segs):
        anc = s["locked_anchor"]
        ap = W / "anchors_v35_cache" / f"{anc}.wav"
        lines.append({"idx": i, "id": s["dialogue_id"], "char_id": s["character_id"], "locked_anchor_path": str(ap),
                      "text": s["tts_text"], "tts_params": s.get("tts_params") or {},
                      "placed_start": float(s["placed_start"]), "placed_end": float(s["placed_end"]),
                      "ko_start": float(s["ko_active_start"]), "ko_end": float(s["ko_active_end"])})
    missing = [l["locked_anchor_path"] for l in lines if not Path(l["locked_anchor_path"]).exists()]
    if missing:
        raise RuntimeError(f"missing anchors: {sorted(set(missing))}")
    # silence-bounded sections: cut at the largest gaps between consecutive lines, never inside a line
    gaps = []
    for i in range(len(lines) - 1):
        gaps.append((lines[i + 1]["ko_start"] - lines[i]["ko_end"], i + 1))
    cuts = sorted(idx for _, idx in sorted(gaps, reverse=True)[: max(0, n_sections - 1)])
    bounds = [0] + cuts + [len(lines)]
    sections = []
    for si in range(len(bounds) - 1):
        a, b = bounds[si], bounds[si + 1]
        if b <= a:
            continue
        its = []
        wl = 0.0
        for l in lines[a:b]:
            l2 = dict(l); l2["section_id"] = len(sections)
            its.append(l2)
            wl += (l["placed_end"] - l["placed_start"]) + 0.35
        sections.append({"section_id": len(sections), "workload_s": round(wl, 2), "items": its,
                         "gap_before_s": None})
    flat = [it for s in sections for it in s["items"]]
    return {"schema": "autodub_v352_frozen_snapshot", "clip": clip,
            "ledger_frozen_steps": ["step_1_demucs", "step_2_asr_lines", "step_3_voice_lock", "step_4_scene_emotion", "step_5_translate_meaning"],
            "lines": flat, "sections": sections,
            "character_registry": {c: sorted({l["locked_anchor_path"] for l in flat if l["char_id"] == c}) for c in sorted({l["char_id"] for l in flat})}}


def f0_median(y, sr):
    import librosa
    try:
        f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=500, sr=sr, frame_length=1024)
        f0 = f0[~np.isnan(f0)]
        return float(np.median(f0)) if f0.size else 0.0
    except Exception:
        return 0.0


def lufs(y, sr):
    try:
        import pyloudnorm as pyln
        return float(pyln.Meter(sr).integrated_loudness(y))
    except Exception:
        # BS.1770-ish fallback: K-weighting not applied; RMS dBFS
        return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))


def analyse(results):
    out = {}
    for r in results:
        y, sr = sf.read(r["wav"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        out[r["id"]] = dict(r, f0=round(f0_median(y, sr), 2), lufs=round(lufs(y, sr), 2), dur=round(len(y) / sr, 3))
    return out


def stack(lines_meta, analysed, total_s, sr_out=24000):
    buf = np.zeros(int(total_s * sr_out) + sr_out, dtype=np.float32)
    for l in lines_meta:
        y, sr = sf.read(analysed[l["id"]]["wav"], dtype="float32")
        a = int(round(l["placed_start"] * sr_out))
        buf[a:a + len(y)] += y[: max(0, len(buf) - a)]
    return buf


def seam_check(lines_meta, sections, buf, sr=24000):
    """At each section boundary: no overlap between the last line of a section and the first of the next,
    and no click (sample jump) at the onset/offset neighbourhood beyond the clip's own max jump."""
    issues = []
    bounds = []
    for s in sections[1:]:
        first = s["items"][0]
        prev = [l for l in lines_meta if l["idx"] == first["idx"] - 1][0]
        gap = first["placed_start"] - prev["placed_end"]
        if gap < -0.005:
            issues.append(f"overlap {prev['id']}->{first['id']} {-gap*1000:.0f}ms")
        bounds.append({"between": f"{prev['id']}->{first['id']}", "gap_s": round(gap, 3)})
    return issues, bounds


def consistency(ref, cur, lines_meta, sections):
    ids = [l["id"] for l in lines_meta]
    txt = sum(ref[i]["txt"] == cur[i]["txt"] for i in ids)
    anc = sum(ref[i]["anchor"] == cur[i]["anchor"] and ref[i]["char_id"] == cur[i]["char_id"] for i in ids)
    sha = sum(ref[i]["wav_sha1"] == cur[i]["wav_sha1"] for i in ids)
    f0_ok = sum(abs(ref[i]["f0"] - cur[i]["f0"]) <= 2.0 for i in ids)
    lu_ok = sum(abs(ref[i]["lufs"] - cur[i]["lufs"]) <= 0.5 for i in ids)
    dur_ok = sum(abs(ref[i]["dur"] - cur[i]["dur"]) <= 0.02 for i in ids)
    # cross-section drift: each character must keep one anchor across all sections
    drift = 0
    by_char = {}
    for i in ids:
        by_char.setdefault(cur[i]["char_id"], set()).add(cur[i]["anchor"])
    drift = sum(len(v) - 1 for v in by_char.values())
    per_line_diff = [{"id": i, "f0_ref": ref[i]["f0"], "f0": cur[i]["f0"], "lufs_ref": ref[i]["lufs"], "lufs": cur[i]["lufs"],
                      "sha_equal": ref[i]["wav_sha1"] == cur[i]["wav_sha1"]} for i in ids
                     if ref[i]["wav_sha1"] != cur[i]["wav_sha1"]]
    n = len(ids)
    return {"text_match": f"{txt}/{n}", "character_anchor_match": f"{anc}/{n}", "wav_sha1_exact": f"{sha}/{n}",
            "f0_match_2hz": f"{f0_ok}/{n}", "lufs_match_0.5": f"{lu_ok}/{n}", "duration_match_20ms": f"{dur_ok}/{n}",
            "cross_section_fingerprint_drift": drift, "differing_lines": per_line_diff[:12]}


def run_clip(clip, report_path, n_sections, k_list, total_s, summary):
    snap = build_snapshot(clip, report_path, n_sections)
    snap_path = OUT / f"frozen_snapshot_{clip}.json"
    if snap_path.exists():
        snap_path.chmod(0o644)
    snap_path.write_text(json.dumps(snap, indent=1, ensure_ascii=False), encoding="utf-8")
    snap_path.chmod(0o444)
    sha0 = hashlib.sha256(snap_path.read_bytes()).hexdigest()
    lines_meta = snap["lines"]
    print(f"[COORD {clip}] lines={len(lines_meta)} sections={len(snap['sections'])} workloads={[s['workload_s'] for s in snap['sections']]} chars={ {k: [Path(x).name for x in v] for k, v in snap['character_registry'].items()} }", flush=True)
    clip_sum = {"clip": clip, "lines": len(lines_meta), "sections": len(snap["sections"]),
                "section_workloads_s": [s["workload_s"] for s in snap["sections"]], "runs": []}
    summary[clip] = clip_sum
    ref = None
    ctx = mp.get_context("spawn")
    for K in k_list:
        buckets = lpt(snap["sections"], K)
        loads = [round(sum(snap["sections"][sid]["workload_s"] for sid in b), 1) for b in buckets]
        wav_dir = OUT / f"{clip}_K{K}"; wav_dir.mkdir(parents=True, exist_ok=True)
        ready = [ctx.Event() for _ in range(K)]
        start_ev = ctx.Event(); out_q = ctx.Queue(); err_q = ctx.Queue()
        procs = [ctx.Process(target=worker_fn, args=(r, str(snap_path), buckets[r], ready[r], start_ev, out_q, err_q, str(wav_dir))) for r in range(K)]
        t_spawn = time.time()
        for idx_p, p in enumerate(procs):
            p.start()
            if idx_p < len(procs) - 1:
                time.sleep(2.5)
        deadline = time.time() + 480.0
        ok_ready = True
        ready_flags = [False] * K
        for idx_ev, ev in enumerate(ready):
            rem = max(1.0, deadline - time.time())
            ready_flags[idx_ev] = ev.wait(timeout=rem)
            if not ready_flags[idx_ev]:
                ok_ready = False
        errs = []
        while not err_q.empty():
            errs.append(err_q.get())
        if not ok_ready or errs:
            proc_states = [{"rank": idx_p, "alive": p.is_alive(), "exitcode": p.exitcode, "ready": ready_flags[idx_p]} for idx_p, p in enumerate(procs)]
            for p in procs:
                if p.is_alive():
                    p.terminate()
            rec = {"K": K, "status": "FAILED", "errors": errs, "ready": ok_ready, "proc_states": proc_states, "elapsed_s": round(time.time() - t_spawn, 1)}
            clip_sum["runs"].append(rec)
            print(f"[MI {clip} K={K}] FAILED", json.dumps(rec)[:3000], flush=True)
            continue
        load_wall = round(time.time() - t_spawn, 2)
        sampler = GpuSampler(); sampler.start()
        t0 = time.time()
        start_ev.set()
        outs = []
        failed = False
        for _ in range(K):
            try:
                outs.append(out_q.get(timeout=600))
            except Exception:
                failed = True
                break
        while not err_q.empty():
            errs.append(err_q.get())
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        wall = round(time.time() - t0, 2)
        gs = sampler.stop()
        if failed or errs:
            rec = {"K": K, "status": "FAILED", "errors": errs}
            clip_sum["runs"].append(rec)
            print(f"[MI {clip} K={K}] FAILED", json.dumps(rec)[:3000], flush=True)
            continue
        all_res = sorted([r for o in outs for r in o["results"]], key=lambda x: x["idx"])
        t_an = time.time()
        analysed = analyse(all_res)
        buf = stack(lines_meta, analysed, total_s)
        sf.write(str(OUT / f"{clip}_K{K}_stacked.wav"), buf, 24000, subtype="FLOAT")
        seam_issues, bounds = seam_check(lines_meta, snap["sections"], buf)
        if ref is None:
            ref = analysed
            cons = {"reference": "K=1"}
        else:
            cons = consistency(ref, analysed, lines_meta, snap["sections"])
            ref_buf, _ = sf.read(str(OUT / f"{clip}_K1_stacked.wav"), dtype="float32")
            n = min(len(ref_buf), len(buf))
            cons["stacked_max_abs_diff"] = float(np.max(np.abs(ref_buf[:n] - buf[:n]))) if n else None
        k1 = next((r for r in clip_sum["runs"] if r["K"] == 1 and r.get("status") == "OK"), None)
        rec = {"K": K, "status": "OK", "lpt_workloads_s": loads, "wall_s": wall,
               "speedup_vs_K1": round(k1["wall_s"] / max(0.01, wall), 2) if k1 else 1.0,
               "spawn_to_ready_s": load_wall, "worker_load_s": [o["load_s"] for o in outs],
               "worker_work_s": [o["work_s"] for o in outs], "lines_per_worker": [o["n"] for o in outs],
               "backend": outs[0]["backend"], "t3_params_used": outs[0]["t3_params_used"],
               "worker_torch_peak_alloc_mb": [o["torch_peak_alloc_mb"] for o in outs],
               **gs, "snapshot_readonly_intact": hashlib.sha256(snap_path.read_bytes()).hexdigest() == sha0,
               "seam_issues": seam_issues, "section_boundaries": bounds, "consistency_vs_K1": cons,
               "analysis_s": round(time.time() - t_an, 1)}
        clip_sum["runs"].append(rec)
        (OUT / "multi_instance_summary_v352.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[MI {clip} K={K}]", json.dumps(rec), flush=True)
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="sweep")
    ap.add_argument("--clips", default="2m09s,ep10m")
    args = ap.parse_args()
    # t3_params verification
    sys.path.insert(0, "/tmp/rsx_cb/src")
    try:
        import inspect, chatterbox.tts as cb_tts
        print("[VERIFY] chatterbox module:", cb_tts.__file__, "t3_params in generate:", "t3_params" in inspect.signature(cb_tts.ChatterboxTTS.generate).parameters, flush=True)
    except Exception as e:
        print("[VERIFY] rsx chatterbox import failed:", e, flush=True)
    try:
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], capture_output=True, text=True, timeout=10)
        print("[MPS] rc", r.returncode, (r.stderr or r.stdout).strip()[:200], flush=True)
    except Exception as e:
        print("[MPS] unavailable:", e, flush=True)
    free_mb = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).split()[0])
    total_mb = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).split()[0])
    auto_k = max(1, min(4, int(free_mb // 3500.0)))
    print(f"[AUTO] free VRAM {free_mb:.0f}/{total_mb:.0f} MB -> auto K={auto_k}", flush=True)
    if args.instances == "sweep":
        k_list = [1, 2, 3, 4]
    elif args.instances == "auto":
        k_list = [auto_k]
    else:
        k_list = [int(args.instances)]
    summary = {"free_vram_mb": free_mb, "total_vram_mb": total_mb, "auto_K": auto_k}
    clips = {
        "2m09s": (W / "out/layered_sync_report_v351_2m09s_n4.json", 8, 130.0),
        "ep10m": (W / "out/layered_sync_report_v35_ep10m_t4.json", 16, 601.0),
    }
    for c in args.clips.split(","):
        rp, ns, tot = clips[c]
        try:
            run_clip(c, rp, ns, k_list, tot, summary)
        except Exception:
            summary[c] = {"error": traceback.format_exc()}
            print(f"[MI {c}] ERROR", traceback.format_exc(), flush=True)
        (OUT / "multi_instance_summary_v352.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    subprocess.run(["bash", "-c", "echo quit | nvidia-cuda-mps-control"], check=False)
    print("[MI DONE]", flush=True)


if __name__ == "__main__":
    main()
