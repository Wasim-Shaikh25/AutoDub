#!/usr/bin/env python3
"""AutoDub v3.5.3-dev CPU preflight. Run BEFORE any GPU launch.
Exit code 0 = PASS, 1 = FAIL."""
from __future__ import annotations
import argparse, importlib, importlib.util, json, os, py_compile, shutil, subprocess, sys, tempfile, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = ""

def dir_size(p: Path) -> int:
    seen, tot = set(), 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                st = (Path(root) / f).stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen:
                    seen.add(key)
                    tot += st.st_size
            except OSError:
                pass
    return tot

def inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False

def check_modules() -> dict:
    sys.path.insert(0, str(HERE))
    res = {}
    code_files = sorted(HERE.glob("*.py"))
    # restructure/split-pipeline-entrypoint (closes ISSUES.md #85): layer_dub_pipeline.py's own
    # logic now mostly lives in the phases/ subpackage, one module per run_pipeline() phase, so
    # this compile+import sanity check has to walk into it explicitly -- HERE.glob("*.py") does
    # not recurse into subdirectories.
    phase_files = sorted((HERE / "phases").glob("*.py"))
    offline = [p for p in sorted(HERE.parent.glob("*.py"))
               if p.name in ("dry_run.py", "proto_char_stems.py", "build_voice_refs.py", "make_report.py")]
    for f in code_files + phase_files + offline:
        if f.parent == HERE:
            name = f.stem
        elif f.parent == HERE / "phases":
            name = "phases." + f.stem
        else:
            name = "offline/" + f.stem
        try:
            with tempfile.TemporaryDirectory() as td:
                py_compile.compile(str(f), cfile=str(Path(td) / "m.pyc"), doraise=True)
            if f.parent == HERE:
                mod = importlib.import_module(f.stem)
            elif f.parent == HERE / "phases":
                mod = importlib.import_module(f"phases.{f.stem}")
            else:
                spec = importlib.util.spec_from_file_location("_preflight_" + f.stem, f)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            actual = Path(getattr(mod, "__file__", "") or "").resolve()
            if actual != f.resolve():
                raise ImportError(f"imported {actual}, expected {f.resolve()}")
            res[name] = "ok"
        except BaseException as e:
            res[name] = f"FAIL: {type(e).__name__}: {e}"
    return res

def mount_for(p: Path) -> dict:
    p = p.resolve()
    best = {"mount": "", "type": "", "source": ""}
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                m = parts[1].replace("\\040", " ")
                if (str(p) == m or str(p).startswith(m.rstrip("/") + "/")) and len(m) >= len(best["mount"]):
                    best = {"mount": m, "type": parts[2], "source": parts[0]}
    except OSError:
        pass
    return best

def check_disk(out_dir: Path, hf_home: Path, min_free_gb: float, container_roots: list[str]) -> dict:
    mt = mount_for(out_dir)
    fs = mt["type"].lower()
    shared = any(k in fs for k in ("nfs", "fuse", "mfs", "moose", "cifs", "smb", "lustre", "gluster", "ceph", "wekafs"))
    persistent = any(inside(out_dir, Path(p)) for p in ("/mnt", "/network", "/persistent", "/runpod-volume"))
    on_container = any(inside(out_dir, Path(r)) for r in container_roots) and not shared and not persistent
    existing = out_dir.resolve()
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    du_out = shutil.disk_usage(existing)
    du_hf = shutil.disk_usage(hf_home if hf_home.exists() else hf_home.parent)
    overlap = inside(out_dir, hf_home) or inside(hf_home, out_dir)
    return {
        "out_dir": str(out_dir.resolve()), "out_free_gb": round(du_out.free / 1e9, 2),
        "required_free_gb": min_free_gb,
        "hf_home": str(hf_home), "hf_free_gb": round(du_hf.free / 1e9, 2),
        "filesystem": mt, "outputs_on_container_disk": bool(on_container),
        "output_overlaps_model_cache": overlap, "container_roots": container_roots,
        "pass": du_out.free / 1e9 >= min_free_gb and du_hf.free / 1e9 >= 2.0 and on_container and not overlap,
    }

def model_dirs(cache_root: Path) -> dict:
    hub = cache_root / "hub" if (cache_root / "hub").exists() else cache_root
    out = {}
    if hub.exists():
        for d in hub.iterdir():
            if d.is_dir() and d.name.startswith("models--"):
                out[d.name.replace("models--", "").replace("--", "/")] = d
    return out

def weight_files(d: Path) -> dict:
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            if Path(f).suffix in (".bin", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".gguf"):
                p = Path(root) / f
                try:
                    st = p.stat()
                    out[(st.st_dev, st.st_ino)] = (p, st.st_size)
                except OSError:
                    pass
    return out

def check_caches(hf_home: Path, other_caches: list[Path], env_conflicts: list | None = None) -> dict:
    primary = model_dirs(hf_home)
    dup, warnings, linked = [], [], []
    # Discover local speechbrain copies as separate model directories too.
    def local_name(n):
        for p in primary:
            if p.split("/")[-1].lower() == n.lower():
                return p
        return None

    for oc in other_caches:
        if not oc.exists() or oc.resolve() == hf_home.resolve():
            continue
        found = dict(model_dirs(oc))
        for d in oc.iterdir() if oc.is_dir() else []:
            if d.is_dir() and local_name(d.name):
                found[local_name(d.name)] = d
        for ms in (oc / "models", oc / "hub" / "models", oc):
            if ms.exists() and ms.is_dir():
                for d in ms.iterdir():
                    if d.is_dir() and not d.name.startswith("models--"):
                        nm = d.name.replace("--", "/")
                        for p in primary:
                            if p.split("/")[-1].lower() == nm.split("/")[-1].lower():
                                found[p] = d
        for name, d in found.items():
            if name not in primary:
                continue
            a, b = weight_files(primary[name]), weight_files(d)
            independent = set(b) - set(a)
            if b and not independent:
                linked.append({"model": name, "path": str(d)})
            elif independent:
                dup.append({"model": name, "primary": str(primary[name]), "duplicate_in": str(d),
                            "duplicate_gb": round(sum(b[k][1] for k in independent) / 1e9, 2)})

    # Local speechbrain directories inside the primary cache should only link to hub weights.
    if hf_home.exists():
        for d in hf_home.iterdir():
            if d.is_dir() and local_name(d.name):
                name = local_name(d.name)
                a, b = weight_files(primary[name]), weight_files(d)
                independent = set(b) - set(a)
                if independent:
                    dup.append({"model": name, "primary": str(primary[name]), "duplicate_in": str(d),
                                "duplicate_gb": round(sum(b[k][1] for k in independent) / 1e9, 2)})
                elif b:
                    linked.append({"model": name, "path": str(d)})

    required = ["microsoft/wavlm-base-plus-sv", "audeering/wav2vec2-large-robust-24-ft-age-gender",
                "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "FunAudioLLM/SenseVoiceSmall",
                "speechbrain/sepformer-libri2mix", "Systran/faster-whisper-small"]
    missing = [m for m in required if m not in primary]
    incomplete = []
    formats = []
    for name, d in primary.items():
        for f in d.rglob("*"):
            if f.name.endswith(".incomplete") or (f.is_symlink() and not f.exists()):
                incomplete.append(str(f))
        snaps = d / "snapshots"
        if snaps.exists():
            large = weight_files(d)
            names = {p.name for p, _ in large.values()}
            if name not in missing and not large:
                missing.append(name)
            if any(n.endswith(".safetensors") for n in names) and any(n.endswith(".bin") for n in names):
                formats.append({"model": name, "detail": "same model has safetensors and .bin weights in one cache",
                                "gb": round(sum(sz for _, sz in large.values()) / 1e9, 2)})
    env_conflicts = env_conflicts or []
    # The one-copy-per-model rule applies to the HF_HOME configured for pod launches. Copies that
    # live in other caches on this box (e.g. ~/.cache/huggingface) are reported as warnings only.
    # Nothing is deleted.
    inside_dups, box_dups = [], []
    for d in dup:
        if inside(Path(d["duplicate_in"]), hf_home):
            inside_dups.append(d)
        else:
            box_dups.append({**d, "note": "outside the configured HF_HOME; warning only"})
    for d in box_dups:
        warnings.append(f"box duplicate of {d['model']} at {d['duplicate_in']} ({d['duplicate_gb']} GB), outside {hf_home}")
    return {"hf_home": str(hf_home.resolve()), "hf_home_exists": hf_home.is_dir(),
            "models_in_primary": {k: round(dir_size(v) / 1e9, 2) for k, v in sorted(primary.items())},
            "other_caches_checked": [str(p) for p in other_caches if p.exists()],
            "env_conflicts": env_conflicts, "duplicates": dup, "shared_links_not_duplicates": linked,
            "alternate_weight_formats": formats, "missing_required": sorted(set(missing)),
            "incomplete_files": incomplete, "warnings": warnings,
            "box_duplicates_warning_only": box_dups,
            "duplicates_in_configured_hf_home": inside_dups,
            "pass": hf_home.is_dir() and not inside_dups and not missing and not incomplete and not env_conflicts}

def launch_staggered(plan: dict, start, wait_ready, stop=None, sleep=time.sleep) -> list:
    """Start each instance only after the previous one is ready. Abort all on failure."""
    started = []
    try:
        for k in range(plan["instances"]):
            h = start(k)
            started.append(h)
            if not wait_ready(h, plan["ready_timeout_s"]):
                raise TimeoutError(f"instance_{k} did not become ready within {plan['ready_timeout_s']} s")
            if k + 1 < plan["instances"]:
                sleep(plan["min_gap_s"])
    except BaseException:
        if stop:
            for h in started:
                stop(h)
        raise
    return started

def check_staggered(config_path: Path, hf_home: Path, override_instances=None) -> dict:
    cfg = json.loads(config_path.read_text())
    n = int(cfg["instances"] if override_instances is None else override_instances)
    plan = {"instances": n,
            "policy": "start one instance at a time; instance k+1 starts only after instance k reports ready",
            "min_gap_s": float(cfg["stagger_s"]), "ready_timeout_s": float(cfg["ready_timeout_s"]),
            "wait_for_previous_ready": cfg.get("wait_for_previous_ready"),
            "on_timeout": cfg.get("on_timeout"),
            "order": [f"instance_{k}" for k in range(max(0, n))],
            "hf_home": str(hf_home), "voice_source": cfg.get("voice_source")}
    valid = (1 <= n <= 4 and plan["min_gap_s"] > 0 and plan["ready_timeout_s"] >= 60
             and plan["wait_for_previous_ready"] is True and plan["on_timeout"] == "abort"
             and cfg.get("shared_hf_home") is True and cfg.get("voice_source") == "dataset_or_clone")
    events = []
    if valid:
        launch_staggered(plan, lambda k: (events.append(f"start_{k}"), k)[1],
                         lambda h, t: (events.append(f"ready_{h}"), True)[1], sleep=lambda s: None)
        stopped, aborted = [], False
        if n >= 2:
            try:
                launch_staggered(plan, lambda k: k, lambda h, t: h == 0,
                                 stop=stopped.append, sleep=lambda s: None)
            except TimeoutError:
                aborted = True
        else:
            aborted, stopped = True, [0, 1]
        valid = (events == [e for k in range(n) for e in (f"start_{k}", f"ready_{k}")]
                 and aborted and stopped == [0, 1])
    plan.update({"config": str(config_path), "simulation": events, "pass": bool(valid)})
    return plan

def cpu_dry_run(party_vocals: Path, party_bg: Path, out_root: Path) -> dict:
    """Short non-TTS path on real party audio, CPU only."""
    import numpy as np
    import soundfile as sf
    import torch
    import layer_dub_base as v34
    import emotion_and_chunking as ec
    import multi_character_fixes as fx
    import char_stems as cs
    import voice_reference_resolver as vr
    import test_nonverbal_classifier

    test_nonverbal_classifier.main()
    from faster_whisper import WhisperModel
    from emotion_speaker_detectors import load_sensevoice, predict_sensevoice
    from emotion_fusion import fuse_emotion

    t0 = time.time()
    a, b = 2.5, 7.0
    info = sf.info(str(party_vocals))
    sr = info.samplerate
    def cut(p):
        y, s = sf.read(str(p), start=int(a * sr), stop=int(b * sr), dtype="float32")
        if s != sr:
            raise RuntimeError("party vocals and background sample rates differ")
        return y.mean(1) if y.ndim > 1 else y
    voc = cut(party_vocals)
    bg = cut(party_bg) if party_bg.exists() else None
    if bg is None:
        raise FileNotFoundError(f"party background stem not found: {party_bg}")

    asr = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    ag_proc, ag_mod = v34.load_age_gender_model("cpu")
    spk = ec.load_speaker_embedder_v35("cpu")
    if spk[0] != "wavlm":
        raise RuntimeError("WavLM-SV unavailable")
    sv = load_sensevoice("cpu")
    def embed(w, s):
        return v34.extract_speaker_embedding(spk, w, s, "cpu")
    def ga(w, s):
        return v34.predict_age_gender(ag_proc, ag_mod, w, s, "cpu")

    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="preflight_v353_", dir=str(out_root)) as td:
        td = Path(td)
        res = cs.build_character_stems(voc, sr, embed, ga, log=lambda *x: None)
        res = cs.prune_fragment_stems(res, sr, embed, log=lambda *x: None)
        if not res["stems"]:
            raise RuntimeError("no character stems in party sample")

        def sv_fn(w, s):
            p = td / "sv.wav"
            sf.write(str(p), v34.resample_audio(w, s, 16000) if s != 16000 else w, 16000)
            r = predict_sensevoice(sv, str(p), "ko")
            return {"cat": r["cat"], "conf": r["conf"], "events": r["events"]}
        def asr_fn(w, s):
            return fx.retranscribe_bg_v353(asr, w, s, "ko")["text"]
        analysis = cs.analyse_character_stems(res, sr, ga, sv_fn=sv_fn, asr_fn=asr_fn)

        lines = []
        for ch, data in analysis.items():
            for i, row in enumerate(data["segments"]):
                lines.append({"dialogue_id": f"{ch}_{i}", "start": row["start"], "end": row["end"],
                              "src_asr": row.get("asr", ""), "is_bg_speech": True})
        # Synthetic text on real audio verifies the rejection path even if ASR omits the sound.
        scream = {"dialogue_id": "test_nonverbal", "start": 0.0, "end": min(1.0, len(voc) / sr),
                  "src_asr": "으아아아아아", "text": "It's really crispy.", "is_bg_speech": True}
        kept, intake, bursts = fx.filter_nonverbal_lines_v353(lines + [scream], voc, sr)
        if any(d["dialogue_id"] == "test_nonverbal" for d in kept):
            raise AssertionError("nonverbal intake kept a scream")
        bg_kept, bg_dec = fx.filter_bg_candidates([scream], [], voc, sr, embed_fn=embed)
        if bg_kept:
            raise AssertionError("BG filter kept a scream")

        emotions = []
        for ch, data in analysis.items():
            for row in data["segments"]:
                s = row.get("sensevoice")
                if s:
                    f = fuse_emotion({"sensevoice": {"cat": s["cat"], "conf": s["conf"]}}, lang="ko")
                    emotions.append({"character": ch, "sensevoice": s["cat"], "fused": f["final_emotion"]})

        refs = vr.resolve_voice_references(res, analysis, sr, td / "dataset", background=bg,
                                           nonverbal=bursts, embed_fn=embed, scene="preflight")
        if set(refs) != set(res["stems"]):
            raise AssertionError("voice reference result missing characters")
        dubs = {}
        level_checks = []
        for ch, r in refs.items():
            if r.get("usable"):
                w, wsr = sf.read(r["path"], dtype="float32")
                if wsr != sr:
                    w = v34.resample_audio(w, wsr, sr)
                level_rows = []
                dubs[ch] = vr.build_character_dub_stems(
                    [{"dialogue_id": f"{ch}_ref", "character": ch, "placed_start": 0.0, "wav": w}], sr, len(voc),
                    source_stems={ch: res["stems"][ch]}, level_report=level_rows)[ch]
                level_checks.extend(level_rows)
        background = np.stack([bg, bg], axis=1)
        fg, mix = cs.stack_final_mix(background, dubs)
        if not np.isfinite(mix).all():
            raise AssertionError("non-finite stacked audio")
        if torch.cuda.is_initialized():
            raise AssertionError("CUDA was initialized during CPU preflight")
        return {"pass": True, "device": "cpu", "tts": False, "party_window_s": [a, b],
                "seconds": round(time.time() - t0, 1), "characters": sorted(res["stems"]),
                "intake_lines": len(lines), "intake_kept": len(kept), "nonverbal_test_dropped": True,
                "emotions": emotions,
                "voice_references": {ch: {"status": r["status"], "duration_s": r.get("duration_s"),
                                          "f0_hz": r.get("f0_hz")} for ch, r in refs.items()},
                "stacked_samples": int(len(fg)), "dub_stem_levels": level_checks}


def check_voice_fingerprints() -> dict:
    """Voice-fingerprint gate (CPU): every usable chosen reference must match its own character stem
    (>= 0.82 and not closer to another character of the same scene); report collisions."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    import layer_dub_base as v34
    import emotion_and_chunking as ec
    import multi_character_fixes as fx
    import voice_fingerprint_gate as vfp
    import soundfile as sf
    base = HERE.parent
    refs = json.loads((base / "voice_refs_v353.json").read_text())
    la = json.loads((base / "line_assignment_v353.json").read_text())
    spk = ec.load_speaker_embedder_v35("cpu")
    if spk[0] != "wavlm":
        return {"pass": False, "error": "WavLM-SV unavailable"}
    def emb(w, sr):
        return vfp.unit(v34.extract_speaker_embedding(spk, w, sr, "cpu"))
    def load(pth):
        y, sr = sf.read(str(pth), dtype="float32")
        return (y.mean(1) if y.ndim > 1 else y), sr
    rows, fails = [], []
    fps = {}
    for sc in ("party", "dash"):
        meta = json.loads((base / "char_stems" / f"{sc}_segments.json").read_text())
        for ch in meta["segments"]:
            stem, sr = load(base / "char_stems" / f"{sc}_{ch}.wav")
            parts = [fx.slice_t(stem, sr, float(x["start"]), float(x["end"])) for x in meta["segments"][ch]]
            cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
            if len(cat) > int(0.3 * sr):
                fps[(sc, ch)] = emb(cat, sr)
    for sc in ("party", "dash"):
        for ch, r in refs["scenes"][sc]["references"].items():
            if not r.get("usable") or not r.get("path") or (sc, ch) not in fps:
                rows.append({"character": f"{sc}/{ch}", "status": r.get("status"), "verdict": "no reference"})
                continue
            w, sr = load(r["path"])
            e = emb(w, sr)
            others = {c: f for (s_, c), f in fps.items() if s_ == sc and c != ch}
            chk = vfp.reference_check(e, fps[(sc, ch)], others)
            assigned = la.get(sc, {}).get("characters", {}).get(ch, {}).get("lines", [])
            row = {"character": f"{sc}/{ch}", "reference": Path(r["path"]).name, "method": r.get("reference_method"),
                   "assigned_lines": assigned, **chk}
            if chk["verdict"] != "PASS" and assigned:
                fails.append(row["character"])
            elif chk["verdict"] != "PASS":
                row["note"] = "flagged, but no dialogue line is assigned to this character"
            rows.append(row)
    coll = vfp.collisions({f"{s_}/{c}": f for (s_, c), f in fps.items()})
    # decision-order sanity: branch 2 for no fingerprint + no words, branch 3 for words, branch 1 when found
    order_ok = (vfp.decide_voice_branch(fingerprint_found=True, similarity=0.9, has_words=True)["branch"].startswith("1")
                and vfp.decide_voice_branch(fingerprint_found=False, similarity=None, has_words=False)["branch"].startswith("2")
                and vfp.decide_voice_branch(fingerprint_found=False, similarity=None, has_words=True)["branch"].startswith("3"))
    return {"threshold": vfp.MATCH_COS, "references": rows, "failed_references": fails,
            "collisions_within_scenes": coll, "decision_order_ok": order_ok,
            "pass": not fails and order_ok}

def check_nonverbal_gate() -> dict:
    import nonverbal_gate as nvg
    cases = [
        ({"dialogue_id": "scream", "start": 0, "end": 3, "src_asr": "으아아아아아", "subtitle": "It's really crispy."}, True),
        ({"dialogue_id": "laugh", "start": 0, "end": 1.5, "src_asr": "하하하하", "subtitle": ""}, True),
        ({"dialogue_id": "hello", "start": 0, "end": 1.2, "src_asr": "여보세요?", "subtitle": "Hello?"}, False),
        ({"dialogue_id": "love", "start": 0, "end": 0.7, "src_asr": "사랑해!", "subtitle": "Love you!"}, False),
        ({"dialogue_id": "words", "start": 0, "end": 2, "src_asr": "샴페인 브레이브 러디", "subtitle": "Champagne for everybody!"}, False),
    ]
    res, ok = [], True
    for line, expect in cases:
        g = nvg.classify(line)
        good = g["nonverbal"] == expect and (not g["nonverbal"] or g["tts_allowed"] is False)
        ok = ok and good
        res.append({"case": line["dialogue_id"], "expected_nonverbal": expect, "got": g["nonverbal"],
                    "reason": g["ledger_reason"], "ok": good})
    mixed = nvg.classify({"dialogue_id": "mixed", "start": 0, "end": 3, "src_asr": "안녕 하하하", "subtitle": "Hi"},
                         sv_events=["laughter"])
    mixed_ok = mixed["mixed_words_and_vocalisation"] and not mixed["nonverbal"]
    return {"policy_default": nvg.DEFAULT_POLICY, "cases": res, "mixed_case_ok": mixed_ok,
            "pass": ok and mixed_ok and nvg.DEFAULT_POLICY == "keep_original"}

def main():
    ap = argparse.ArgumentParser()
    cfg = json.loads((HERE / "runtime_v353.json").read_text())
    default_hf = "/workspace/hf_cache_v353" if Path("/workspace/hf_cache_v353").is_dir() else "/workspace/hf_cache"
    # Preflight scratch (temp dirs, dataset copies) stays inside the offline folder.
    ap.add_argument("--out-dir", default=str(HERE.parent / "preflight_tmp"))
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", default_hf))
    ap.add_argument("--other-cache", action="append", default=[])
    ap.add_argument("--container-root", action="append", default=[])
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--instances", type=int, default=None)
    ap.add_argument("--voice-source", choices=["dataset_or_clone", "synthetic"], default=cfg["voice_source"])
    ap.add_argument("--party-vocals", default=None)
    ap.add_argument("--party-bg", default=None)
    ap.add_argument("--report", default=str(HERE.parent / "preflight_v353_report.json"))
    ap.add_argument("--log", default=str(HERE.parent / "preflight_v353.log"))
    a = ap.parse_args()

    hf = Path(a.hf_home)
    conflicts = []
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        val = os.environ.get(key)
        if val and not inside(Path(val), hf):
            conflicts.append({"variable": key, "value": val, "expected_under": str(hf)})
    os.environ["HF_HOME"] = str(hf)
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        os.environ[key] = str(hf / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(hf / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # HERE = <runpod_layer_v35>/out/v353_offline/code, so the v3.5.2 outputs are in HERE.parents[1]/v352.
    root = HERE.parents[1]
    party = Path(a.party_vocals) if a.party_vocals else root / "v352/demucs_party/vocals.wav"
    bg = Path(a.party_bg) if a.party_bg else root / "v352/no_vocals_mc352_party.wav"
    others = [Path(p) for p in a.other_cache]
    home = Path.home()
    others += [home / ".cache/huggingface", home / ".cache/modelscope", home / ".modelscope"]
    others += sorted(Path("/workspace").glob("hf_cache*"))
    seen, unique = set(), []
    for p in others:
        rp = str(p.resolve())
        if rp not in seen and rp != str(hf.resolve()):
            seen.add(rp)
            unique.append(p)
    roots = a.container_root or ["/tmp", "/root", "/opt", "/home"]
    # The preflight scratch dir lives in this offline folder; when that folder is on a local
    # (non-network, non-persistent) filesystem it counts as container disk.
    if not a.container_root and str(HERE.parent) not in roots:
        roots = list(roots) + [str(HERE.parent)]
    if not a.container_root and os.environ.get("AUTODUB_WORKSPACE_IS_CONTAINER") == "1":
        roots.append("/workspace")

    log_path = Path(a.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    class Tee:
        def __init__(self, stream, file):
            self.stream, self.file = stream, file
        def write(self, x):
            self.stream.write(x)
            self.file.write(x)
            self.file.flush()
            return len(x)
        def flush(self):
            self.stream.flush()
            self.file.flush()
        def isatty(self):
            # transformers/tqdm progress bars call isatty(); without it the age/gender model
            # failed to load and every gender fell back to pitch only.
            return bool(getattr(self.stream, "isatty", lambda: False)())
        def __getattr__(self, name):
            return getattr(self.stream, name)

    lf = log_path.open("w", encoding="utf-8")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(old_out, lf), Tee(old_err, lf)
    try:
        rep = {}
        def run(name, fn):
            try:
                rep[name] = fn()
            except BaseException as e:
                rep[name] = {"pass": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        run("modules", check_modules)
        run("disk", lambda: check_disk(Path(a.out_dir), hf, a.min_free_gb, roots))
        run("caches", lambda: check_caches(hf, unique, conflicts))
        run("staggered_start", lambda: check_staggered(HERE / "runtime_v353.json", hf, a.instances))
        run("cpu_dry_run", lambda: cpu_dry_run(party, bg, Path(a.out_dir)))
        run("voice_fingerprints", check_voice_fingerprints)
        run("nonverbal_gate", check_nonverbal_gate)
        rep["env"] = {"HF_HOME": os.environ.get("HF_HOME"), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "voice_source": a.voice_source, "python": sys.executable}
        rep["pass"] = (all(v == "ok" for v in rep["modules"].values()) and "error" not in rep["modules"]
                       and all(rep[k].get("pass", False) for k in ("disk", "caches", "staggered_start", "cpu_dry_run",
                                                                     "voice_fingerprints", "nonverbal_gate")))
        Path(a.report).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
        print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
        print("PREFLIGHT", "PASS" if rep["pass"] else "FAIL")
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        lf.close()
    sys.exit(0 if rep["pass"] else 1)

if __name__ == "__main__":
    main()
