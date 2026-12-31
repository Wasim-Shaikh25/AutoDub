#!/usr/bin/env python3
"""CPU test of the post-TTS voice identity gate with a stub TTS.
Uses real audio: the character's own stem lines as fingerprints and real WavLM-SV embeddings.
Stub TTS: attempt 0 returns another character's voice (mismatch), retry 1 returns the own character's voice (match).
Also checks: always-wrong stub ends in FLAG after 2 retries; no rerender callable ends in FLAG without retry."""
import json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code")); os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
import layer_dub_base as v34, emotion_and_chunking as ec, multi_character_fixes as fx, voice_fingerprint_gate as vfp

spk = ec.load_speaker_embedder_v35("cpu")
assert spk[0] == "wavlm"
def load(p):
    y, sr = sf.read(str(p), dtype="float32"); return (y.mean(1) if y.ndim > 1 else y), sr
def emb(w, sr): return v34.extract_speaker_embedding(spk, w, sr, "cpu")

meta = json.loads((HERE / "char_stems/party_segments.json").read_text())
stems, fps = {}, {}
for ch in meta["segments"]:
    st, sr = load(HERE / "char_stems" / f"party_{ch}.wav")
    stems[ch] = (st, sr)
    fps[ch] = vfp.stem_fingerprint(st, sr, meta["segments"][ch], emb)
sr = stems["char_01"][1]
# own voice: party char_01 segment 9.15-11.78; other voice: party char_02 segment 2.83-4.70
own_wav = fx.slice_t(stems["char_01"][0], sr, 9.15, 11.78)
other_wav = fx.slice_t(stems["char_02"][0], sr, 29.14, 30.47)
others = {c: f for c, f in fps.items() if c != "char_01"}
results = {}

# placement like the pipeline: clips + starts
pl = {"dialogue_id": "stub_line", "clips": [other_wav.copy()], "starts": [9.15]}
calls = []
def stub_mismatch_then_match(attempt):
    calls.append(attempt)
    return own_wav.copy() if attempt == 1 else other_wav.copy()
wav0 = np.concatenate(pl["clips"])
res = vfp.tts_identity_gate(emb, wav0, sr, fps["char_01"], others, rerender=stub_mismatch_then_match, max_retries=2)
if res.get("replaced"):
    pl["clips"] = [np.asarray(res["wav"], dtype=np.float32)]
    pl["starts"] = [pl["starts"][0]]
swapped = len(pl["clips"][0]) == len(own_wav) and np.allclose(pl["clips"][0], own_wav, atol=1e-6)
results["mismatch_then_match"] = {"status": res["status"], "rerender_calls": calls, "replaced": res.get("replaced"),
                                  "placement_swapped_to_matched_audio": bool(swapped), "start_kept": pl["starts"][0] == 9.15,
                                  "history": res["ledger"]["history"]}
ok1 = (res["status"] == "PASS" and calls == [1] and swapped and res["attempts"][0]["verdict"] == "MISMATCH")

calls2 = []
def stub_always_wrong(attempt):
    calls2.append(attempt)
    return other_wav.copy()
res2 = vfp.tts_identity_gate(emb, other_wav, sr, fps["char_01"], others, rerender=stub_always_wrong, max_retries=2)
results["always_mismatch"] = {"status": res2["status"], "rerender_calls": calls2, "history": res2["ledger"]["history"]}
ok2 = res2["status"] == "FLAG" and calls2 == [1, 2]

res3 = vfp.tts_identity_gate(emb, other_wav, sr, fps["char_01"], others, rerender=None, max_retries=2)
results["no_rerender_hook"] = {"status": res3["status"], "attempts": len(res3["attempts"])}
ok3 = res3["status"] == "FLAG" and len(res3["attempts"]) == 1

res4 = vfp.tts_identity_gate(emb, own_wav, sr, fps["char_01"], others, rerender=stub_always_wrong, max_retries=2)
results["matched_first_time"] = {"status": res4["status"], "replaced": res4.get("replaced")}
ok4 = res4["status"] == "PASS" and not res4.get("replaced")

results["pass"] = bool(ok1 and ok2 and ok3 and ok4)
(HERE / "identity_gate_retry_test.json").write_text(json.dumps(results, indent=1, default=float))
print(json.dumps(results, indent=1, default=float))
print("IDENTITY GATE RETRY TEST", "PASS" if results["pass"] else "FAIL")
