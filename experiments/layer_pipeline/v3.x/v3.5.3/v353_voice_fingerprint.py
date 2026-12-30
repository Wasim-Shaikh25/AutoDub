#!/usr/bin/env python3
"""v3.5.3-dev voice-fingerprint rules (WavLM-base-plus-sv).

Per-line voice decision order (Wasim):
  1. The line's character already has a voice fingerprint in the show dataset (voice-lock registry,
     matched by WavLM-SV embedding) -> dub in that stored voice.
  2. No fingerprint AND the segment has no words (non-verbal or no text) -> keep the original audio exactly.
  3. No fingerprint but the segment has words -> clone from the character's own clean Korean lines and
     auto-register the new fingerprint.
  Never a ready-made synthetic voice.

Threshold: MATCH_COS = 0.82, the cosine threshold already used by the show-dataset matcher and the
episode voice search (reference_fallbacks threshold_cos 0.82). In the party/dash separation data the
two streams of an accepted overlap (different speakers) have stream_cos 0.48-0.63, and different
characters' stem fingerprints correlate at 0.38-0.79 (median about 0.5), while a character's own
reference correlates 0.81-1.00 with its stem. 0.82 sits above the different-speaker range for clean
references; single short lines are noisier, so a line below 0.82 is only flagged when another
character's fingerprint is closer (margin rule), not on the absolute value alone.
"""
from __future__ import annotations
import numpy as np

MATCH_COS = 0.82
LINE_MARGIN = 0.10
COLLISION_COS = 0.82


def unit(v):
    v = np.asarray(v, dtype=np.float32).ravel()
    return v / (float(np.linalg.norm(v)) + 1e-9)


def cos(a, b) -> float | None:
    if a is None or b is None:
        return None
    a, b = unit(a), unit(b)
    if a.size != b.size or a.size == 0:
        return None
    return round(float(np.dot(a, b)), 3)


def decide_voice_branch(*, fingerprint_found: bool, similarity: float | None, has_words: bool,
                        dataset_character: str | None = None) -> dict:
    if fingerprint_found:
        return {"branch": "1_dataset_fingerprint", "voice": f"stored:{dataset_character}",
                "reason": f"character fingerprint found in show dataset ({dataset_character}, cos {similarity})"}
    if not has_words:
        return {"branch": "2_no_fingerprint_no_words_keep_original", "voice": "original_audio",
                "reason": "no fingerprint and no words: original audio kept exactly"}
    return {"branch": "3_no_fingerprint_words_clone_and_register", "voice": "clone_from_own_clean_lines",
            "reason": "no fingerprint, segment has words: clone from the character's own clean Korean lines and register"}


def line_identity_check(line_emb, own_fp, other_fps: dict, threshold: float = MATCH_COS) -> dict:
    own = cos(line_emb, own_fp)
    others = {ch: cos(line_emb, fp) for ch, fp in other_fps.items()}
    others = {k: v for k, v in others.items() if v is not None}
    best_other = max(others, key=others.get) if others else None
    best_val = others[best_other] if best_other else None
    mismatch = (own is not None and best_val is not None and best_val >= threshold and best_val - own >= LINE_MARGIN)
    return {"cos_own": own, "best_other": best_other, "cos_best_other": best_val,
            "verdict": "MISMATCH" if mismatch else ("PASS" if own is not None else "not_measured"),
            "rule": f"mismatch if another character >= {threshold} and closer by >= {LINE_MARGIN}"}


def reference_check(ref_emb, own_fp, other_fps: dict, threshold: float = MATCH_COS) -> dict:
    own = cos(ref_emb, own_fp)
    others = {ch: cos(ref_emb, fp) for ch, fp in other_fps.items()}
    others = {k: v for k, v in others.items() if v is not None}
    best_other = max(others, key=others.get) if others else None
    best_val = others[best_other] if best_other else None
    ok = own is not None and own >= threshold and (best_val is None or own >= best_val)
    return {"cos_own_stem": own, "best_other": best_other, "cos_best_other": best_val,
            "verdict": "PASS" if ok else "FLAG", "threshold": threshold}


def collisions(fps: dict, threshold: float = COLLISION_COS) -> list[dict]:
    keys = sorted(fps)
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            c = cos(fps[a], fps[b])
            if c is not None and c >= threshold:
                out.append({"a": a, "b": b, "cos": c})
    return out


def tts_identity_gate(embed_fn, dub_wav, sr: int, own_fp, other_fps: dict, rerender=None,
                      max_retries: int = 2, threshold: float = MATCH_COS) -> dict:
    """GPU-time gate, run after TTS and before stacking. Checks the cloned line against its character's
    fingerprint; re-renders with bounded retries; otherwise flags the line. Returns audio + ledger record."""
    attempts = []
    wav = dub_wav
    replaced = False
    for k in range(max_retries + 1):
        chk = line_identity_check(embed_fn(wav, sr), own_fp, other_fps, threshold)
        attempts.append({"attempt": k, "source": "original_tts" if k == 0 else f"rerender_{k}", **chk})
        if chk["verdict"] != "MISMATCH":
            status = "PASS" if chk["verdict"] == "PASS" else "not_measured"
            return {"wav": wav, "status": status, "attempts": attempts, "replaced": replaced,
                    "ledger": {"voice_identity_gate": status, "attempts": len(attempts),
                               "rerenders": k, "history": attempts, **chk}}
        if rerender is None or k == max_retries:
            break
        new_wav = rerender(k + 1)
        if new_wav is None or len(np.asarray(new_wav).reshape(-1)) == 0:
            attempts.append({"attempt": k + 1, "source": f"rerender_{k + 1}", "verdict": "rerender_failed"})
            break
        wav = np.asarray(new_wav, dtype=np.float32).reshape(-1)
        replaced = True
    return {"wav": wav, "status": "FLAG", "attempts": attempts, "replaced": replaced,
            "ledger": {"voice_identity_gate": "FLAG", "attempts": len(attempts),
                       "rerenders": sum(1 for a in attempts if a["attempt"] > 0), "history": attempts,
                       **{k_: v for k_, v in attempts[-1].items() if k_ not in ("attempt", "source")}}}


# ---------------- shared dataset fingerprint lookup (pipeline ledger and offline analysis) ----------------
def registry_voiceprints(registry: dict) -> dict:
    out = {}
    for cid, rec in (registry or {}).items():
        vp = rec.get("voiceprint") if isinstance(rec, dict) else None
        if vp:
            out[cid] = unit(vp)
    return out


def character_gender(info: dict | None = None, label: str | None = None) -> str:
    """Gender used for the fingerprint match. The segment majority wins over the single 'gender' field
    (dash/char_03 and party/char_03: 'gender' M, segment majority F, registry F)."""
    info = info or {}
    for key in ("gender_segment_majority", "gender"):
        if info.get(key) in ("M", "F"):
            return info[key]
    if label and label[-1:] in ("M", "F"):
        return label[-1]
    return "U"


def stem_fingerprint(stem, sr: int, segments: list, embed_fn):
    """Character fingerprint = WavLM-SV embedding of the character's own stem speech segments concatenated."""
    parts = [np.asarray(stem[max(0, int(round(float(s["start"]) * sr))):min(len(stem), int(round(float(s["end"]) * sr)))], dtype=np.float32)
             for s in segments]
    cat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    if len(cat) <= int(0.3 * sr):
        return None
    return unit(embed_fn(cat, sr))


def lookup_dataset_fingerprint(char_fp, registry_fps: dict, gender: str | None = None,
                               threshold: float = MATCH_COS) -> dict:
    """Is this character's voice fingerprint already in the show dataset (voice-lock registry)?
    Match = best cosine between the character fingerprint and the registry voiceprints, same gender only
    (registry ids carry the gender suffix), and cosine >= threshold."""
    if char_fp is None or not registry_fps:
        return {"fingerprint_found": False, "dataset_character": None, "similarity": None,
                "best_candidate": None, "similarities": {}, "gender": gender}
    sims = {cid: cos(char_fp, vp) for cid, vp in registry_fps.items()}
    if gender in ("M", "F"):
        sims = {cid: c for cid, c in sims.items() if cid[-1:] not in ("M", "F") or cid[-1] == gender}
    best = max(sims, key=lambda k: sims[k] if sims[k] is not None else -1) if sims else None
    found = bool(best is not None and sims[best] is not None and sims[best] >= threshold)
    return {"fingerprint_found": found, "dataset_character": best if found else None,
            "similarity": sims.get(best) if best else None, "best_candidate": best,
            "similarities": sims, "gender": gender, "threshold": threshold}


def decide_line_voice(*, lookup: dict, has_words: bool, nonverbal: bool = False, nonverbal_reason: str = "",
                      policy: str = "keep_original") -> dict:
    """Per-line voice decision (Wasim):
      1. character fingerprint found in the show dataset -> dub in that stored voice
      2. no fingerprint and no words -> keep the original audio exactly
      3. no fingerprint but words -> clone from the character's own clean Korean lines and register
    A wordless non-verbal vocalisation is never turned into TTS words (non-verbal rule), even when the
    character has a fingerprint; it is kept as the original audio."""
    found = bool(lookup.get("fingerprint_found"))
    sim = lookup.get("similarity")
    if nonverbal:
        br = {"branch": "nonverbal_gate_keep_original", "voice": "original_audio",
              "reason": (nonverbal_reason or "nonverbal") + f"; policy {policy}"
                        + ("" if found else "; no fingerprint and no words (branch 2)")}
    else:
        br = decide_voice_branch(fingerprint_found=found, similarity=sim, has_words=bool(has_words),
                                 dataset_character=lookup.get("dataset_character"))
    return {**br, "fingerprint_found": found, "fingerprint_similarity": sim,
            "dataset_character": lookup.get("dataset_character"), "has_words": bool(has_words)}
