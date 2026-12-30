#!/usr/bin/env python3
"""CPU: select, clean and save per-character cloned voice references for party and dash."""
import argparse, json, os, pickle, shutil, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import layer_dub_v34 as v34
import v35_emotion_and_chunking as ec
import v353_voice_refs as vr
import v353_voice_fallback as fb

def load(p):
    y, sr = sf.read(str(p), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr

def load_episode_sources(spk, proto, dry):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-vocals", default=None)
    ap.add_argument("--episode-background", default=None)
    a = ap.parse_args()
    if a.episode_vocals:
        if not a.episode_background:
            ap.error("--episode-vocals requires --episode-background")
        sources = [{"name": "episode", "vocals": a.episode_vocals,
                    "background": a.episode_background, "offset_s": 0.0}]
    else:
        sources = [
            {"name": "party", "vocals": ROOT / "out/v352/demucs_party/vocals.wav",
             "background": ROOT / "out/v352/no_vocals_mc352_party.wav", "offset_s": 84.0},
            {"name": "dash", "vocals": ROOT / "out/v352/demucs_dash/vocals.wav",
             "background": ROOT / "out/v352/no_vocals_mc352_dash.wav", "offset_s": 128.0},
        ]
        for name, off in (("ep10m", 600.0), ("clip3_44k", 487.7), ("new_clip_2m09s", 2131.02)):
            d = ROOT / "demucs_reuse/htdemucs" / name
            if (d / "vocals.wav").is_file() and (d / "no_vocals.wav").is_file():
                sources.append({"name": name, "vocals": d / "vocals.wav",
                                "background": d / "no_vocals.wav", "offset_s": off})

    offsets = {"party": 84.0, "dash": 128.0}
    exclusions = []
    for sc in ("party", "dash"):
        for b in dry[sc].get("nonverbal_bursts_v353", []):
            if b.get("preserve_original"):
                exclusions.append((offsets[sc] + b["start"], offsets[sc] + b["end"]))
        for info in proto[sc]["characters"].values():
            for f in fb.find_misassigned(info["segments"], info):
                exclusions.append((offsets[sc] + f["start"], offsets[sc] + f["end"]))
    for src in sources:
        off = src["offset_s"]
        src["exclude"] = [(a0 - off, b0 - off) for a0, b0 in exclusions if b0 > off]

    def batch(waves, sr):
        _, mod, fe = spk
        torch.set_num_threads(8)
        inp = fe(waves, sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.inference_mode():
            em = mod(**inp).embeddings.cpu().numpy()
        return [vr.unit(e) for e in em]

    ep = fb.load_episode(sources, batch_embed_fn=batch)
    ep["scene_spans"] = {"party": (84.0, 116.0), "dash": (128.0, 150.0)}
    cache_path = HERE / "episode_voice_index_v353.pkl"
    signature = [(str(s["vocals"]), Path(s["vocals"]).stat().st_size, s.get("exclude")) for s in sources]
    original_index = fb._index

    def cached_index(episode, embed_fn):
        cache = episode.setdefault("_cache", {})
        if "index" in cache:
            return cache["index"]
        if cache_path.exists():
            with cache_path.open("rb") as f:
                saved = pickle.load(f)
            if saved.get("signature") == signature:
                cache["index"] = saved["index"]
                cache["audio"] = [(fb._Audio(s["vocals"]), fb._Audio(s["background"])) for s in sources]
                return cache["index"]
        t = time.time()
        result = original_index(episode, embed_fn)
        with cache_path.open("wb") as f:
            pickle.dump({"signature": signature, "index": result}, f)
        print(f"[REF-EPISODE] indexed in {time.time() - t:.1f} s", flush=True)
        return result

    fb._index = cached_index
    return ep

def main():
    proto = json.loads((HERE / "char_stems_proto.json").read_text())
    dry = json.loads((HERE / "dry_run_v353.json").read_text())
    final_ds = HERE / "show_dataset_v353"
    ds = HERE / "show_dataset_v353_next"
    if ds.exists():
        shutil.rmtree(ds)
    spk = ec.load_speaker_embedder_v35("cpu")
    if spk[0] != "wavlm":
        raise RuntimeError("WavLM-SV unavailable")
    def embed(w, sr):
        return v34.extract_speaker_embedding(spk, w, sr, "cpu")

    episode = load_episode_sources(spk, proto, dry)
    result = {"voice_source": vr.DEFAULT_VOICE_SOURCE, "scenes": {},
              "episode_search": {
                  "full_episode_vocals_available": any(s["name"] == "episode" for s in episode["sources"]),
                  "sources": [{"name": s["name"], "vocals": str(s["vocals"]), "offset_s": s["offset_s"],
                               "duration_s": round(sf.info(str(s["vocals"])).duration, 2)}
                              for s in episode["sources"]]}}
    for scene in ("party", "dash"):
        meta = json.loads((HERE / "char_stems" / f"{scene}_segments.json").read_text())
        stems, sr = {}, None
        for ch in meta["segments"]:
            stems[ch], sr = load(HERE / "char_stems" / f"{scene}_{ch}.wav")
        fps = {}
        for ch in stems:
            info = proto[scene]["characters"].get(ch, {})
            flags = fb.find_misassigned(info.get("segments", []), info)
            parts = [vr.fx.slice_t(stems[ch], sr, s["start"], s["end"])
                     for s in meta["segments"][ch] if not fb.excluded(s, flags)]
            cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
            fps[ch] = embed(cat, sr)
        res = {"stems": stems, "segments": meta["segments"], "fingerprints": fps, "overlaps": meta["overlaps"]}
        bg, bsr = load(ROOT / f"out/v352/no_vocals_mc352_{scene}.wav")
        assert bsr == sr
        nv = [b for b in dry[scene].get("nonverbal_bursts_v353", []) if b.get("preserve_original")]
        kwargs = dict(background=bg, nonverbal=nv, embed_fn=embed, scene=scene, episode=episode)
        refs = vr.resolve_voice_references(res, proto[scene]["characters"], sr, ds, **kwargs)
        again = vr.resolve_voice_references(res, proto[scene]["characters"], sr, ds, **kwargs)
        reuse = {}
        for ch, r in refs.items():
            reuse[ch] = again[ch]["status"]
            if r.get("usable"):
                assert again[ch]["status"] == "reused_dataset", (scene, ch, again[ch])
                assert again[ch]["path"] == r["path"]
            print(f"[REF] {scene}/{ch}: {r['status']} method={r.get('reference_method')} "
                  f"duration={r.get('duration_s')}s F0={r.get('f0_hz')} gender={r.get('gender')} "
                  f"dataset={r.get('dataset_character')} {r.get('flag','')}", flush=True)
            if r.get("fallback_attempts"):
                print("   fallback:", json.dumps(r["fallback_attempts"]), flush=True)
        result["scenes"][scene] = {"references": refs, "second_pass": reuse}

    if final_ds.exists():
        shutil.rmtree(final_ds)
    ds.rename(final_ds)
    for scene_data in result["scenes"].values():
        for r in scene_data["references"].values():
            if r.get("path"):
                r["path"] = str(final_ds / Path(r["path"]).relative_to(ds))
    (HERE / "voice_refs_v353.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
