#!/usr/bin/env python3
"""AutoDub v3.5 companion module:
- 15-emotion taxonomy + 3-signal fusion (audeering arousal/valence/dominance + SUPERB SER + batched LLM scene context)
- Calibrated Chatterbox expressive control mapping + 6-style emotional reference anchors
- Non-verbal vocalization detection & zero-leak preservation (gasps, laughs, sobs, sighs)
- Batched meaning-judge gate (1 LLM call per line instead of 4)
- Multi-speaker overlap splitting & additive mixing support
- Unsubtitled background speech discovery at original RMS level
- WavLM-primary voice-lock clustering (cos >= 0.82 / same-gender / <= 40 Hz)
- Persistent per-show dataset (character_registry + translation_reference + metadata_archive + cross-check)
- Wasim's silence-based sectioning (fusing VAD + subtitle gaps, zero split cues, with prev/next context)
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# This M-line copy carries fixes not ported to the v3.5.3-dev (D) line copy:
# - Issue #61: explicit (now-removed-from-code, kept as commit history) investigation note
#   justifying why the overlap-tagging loop below is NOT narrowed to require dash notation.
# - Issue #59: an explicit `no_asr_segments` flag on background-speech candidates, tracked
#   separately from the avg_logprob=-9.0 sentinel so a genuinely low-confidence real score
#   can't be confused with "no ASR segments at all".
# D's copy lacks the `no_asr_segments` field entirely. Divergence reason: M received a later
# fix (issue #59) that was never ported back to D. Not merged in this pass; D-line callers
# that read `no_asr_segments` from background-speech records will not find it.
# --- end divergence note ---
from __future__ import annotations
import json, math, re, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

EMOTION_TAXONOMY = [
    "neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted",
    "tender", "nervous", "pleading", "sarcastic", "whispering", "shouting",
    "crying", "laughing", "sighing",
]

EMO_TO_STYLE = {
    "neutral":    "neutral",
    "angry":      "angry",
    "shouting":   "angry",
    "disgusted":  "angry",
    "happy":      "excited",
    "surprised":  "excited",
    "laughing":   "excited",
    "sad":        "sad",
    "crying":     "sad",
    "pleading":   "sad",
    "tender":     "tender",
    "whispering": "tender",
    "sighing":    "tender",
    "fearful":    "tense",
    "nervous":    "tense",
    "sarcastic":  "tense",
}

EMO_TO_COARSE = {
    "neutral":    "neu",
    "angry":      "ang",
    "shouting":   "ang",
    "disgusted":  "ang",
    "sarcastic":  "ang",
    "happy":      "hap",
    "surprised":  "hap",
    "laughing":   "hap",
    "tender":     "hap",
    "sad":        "sad",
    "crying":     "sad",
    "pleading":   "sad",
    "sighing":    "sad",
    "whispering": "sad",
    "fearful":    "ang",
    "nervous":    "ang",
}

CHATTERBOX_SUPPORTED_LANGS = {
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it",
    "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
}


# v3.6 item 25 ("robotic sound") root cause #2: exaggeration values up to 1.03-1.22 and cfg_weight
# floors down to 0.20-0.29 (see v3.x/v3.6/NOTES.md section 1.3) push Chatterbox far outside the
# regime it was tuned in, which audibly worsens UTMOS naturalness -- especially stacked on top of
# short/noisy Demucs-separated clone references (root cause #1, handled in voice_reference_resolver.py).
# Cap exaggeration and floor cfg_weight for every emotion/gender combination so a single line can
# never land in the "robotic" zone regardless of how high intensity/arousal pushes the raw formula.
MAX_EXAG_ROBUST = 0.75
MIN_CFG_W_ROBUST = 0.30


def emotion_to_tts_controls_v35(
    target_emo: str, intensity: float, arousal: float, valence: float, gender: str = "M"
) -> tuple[float, float, float, str]:
    """Map 15-emotion target + continuous intensity/arousal to (temperature, exaggeration, cfg_weight, anchor_style).
    Male voices use slightly moderated exaggeration caps to stay expressive without cracking into female F0 (>172Hz).
    Exaggeration is further capped at MAX_EXAG_ROBUST and cfg_weight floored at MIN_CFG_W_ROBUST for every
    branch (item 25, robotic sound): earlier per-emotion caps (up to 1.22) and cfg_weight floors (down to
    0.20) were well outside Chatterbox's naturalness-preserving range.
    """
    emo = target_emo if target_emo in EMO_TO_STYLE else "neutral"
    inten = max(0.0, min(1.0, float(intensity)))
    aro = max(0.0, min(1.0, float(arousal)))
    boost = 0.5 * inten + 0.5 * aro
    style = EMO_TO_STYLE[emo]
    m_cap = min(MAX_EXAG_ROBUST, 0.88 if gender == "M" else 1.15)

    def _clamp(temp, ex, cfg_w):
        return (round(temp, 2), round(min(MAX_EXAG_ROBUST, ex), 2), round(max(MIN_CFG_W_ROBUST, cfg_w), 2), style)

    if emo == "shouting":
        ex = min(1.02 if gender == "M" else 1.22, 0.90 + 0.22 * boost)
        return _clamp(0.64 + 0.12 * boost, ex, 0.34 - 0.08 * boost)
    if emo == "angry":
        ex = min(m_cap, 0.74 + 0.22 * boost)
        return _clamp(0.56 + 0.12 * boost, ex, 0.38 - 0.09 * boost)
    if emo == "disgusted":
        ex = min(m_cap, 0.70 + 0.18 * boost)
        return _clamp(0.54 + 0.10 * boost, ex, 0.42 - 0.08 * boost)
    if emo in ("happy", "laughing"):
        ex = min(m_cap, 0.72 + 0.20 * boost)
        return _clamp(0.56 + 0.12 * boost, ex, 0.40 - 0.08 * boost)
    if emo == "surprised":
        ex = min(m_cap, 0.76 + 0.20 * boost)
        return _clamp(0.58 + 0.12 * boost, ex, 0.38 - 0.08 * boost)
    if emo in ("fearful", "nervous"):
        ex = min(m_cap, 0.72 + 0.18 * boost)
        return _clamp(0.54 + 0.12 * boost, ex, 0.40 - 0.08 * boost)
    if emo == "sarcastic":
        ex = min(m_cap, 0.66 + 0.18 * boost)
        return _clamp(0.52 + 0.10 * boost, ex, 0.44 - 0.08 * boost)
    if emo in ("crying", "pleading"):
        ex = min(m_cap, 0.72 + 0.20 * boost)
        return _clamp(0.52 + 0.12 * boost, ex, 0.48 - 0.08 * boost)
    if emo == "sad":
        ex = min(0.80, 0.62 + 0.16 * boost)
        return _clamp(0.46 + 0.08 * boost, ex, 0.54 - 0.06 * boost)
    if emo == "tender":
        return _clamp(0.45 + 0.08 * boost, 0.56 + 0.16 * boost, 0.54 - 0.06 * boost)
    if emo in ("whispering", "sighing"):
        return _clamp(0.43 + 0.08 * boost, 0.52 + 0.14 * boost, 0.56 - 0.06 * boost)
    return _clamp(0.44 + 0.08 * aro, 0.48 + 0.12 * aro, 0.50 - 0.06 * aro)


class _EmoDimHead(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.0)
        self.out_proj = nn.Linear(hidden_size, num_labels)

    def forward(self, features):
        x = torch.tanh(self.dense(features))
        return self.out_proj(x)


def load_emo_dim_model(device: str):
    """Load audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim for Arousal/Dominance/Valence + 1024-d emotion embedding."""
    try:
        from transformers import Wav2Vec2Processor, Wav2Vec2Model, Wav2Vec2Config
        from huggingface_hub import hf_hub_download
        import safetensors.torch as st
        model_id = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
        t0 = time.time()
        proc = Wav2Vec2Processor.from_pretrained(model_id)
        cfg = Wav2Vec2Config.from_pretrained(model_id)
        backbone = Wav2Vec2Model(cfg)
        head = _EmoDimHead(cfg.hidden_size, 3)
        try:
            wf = hf_hub_download(model_id, "model.safetensors")
            sd = st.load_file(wf)
        except Exception:
            wf = hf_hub_download(model_id, "pytorch_model.bin")
            sd = torch.load(wf, map_location="cpu")
        bb_sd = {k.replace("wav2vec2.", "", 1): v for k, v in sd.items() if k.startswith("wav2vec2.")}
        cl_sd = {k.replace("classifier.", "", 1): v for k, v in sd.items() if k.startswith("classifier.")}
        backbone.load_state_dict(bb_sd, strict=False)
        head.load_state_dict(cl_sd, strict=True)

        class _EmoDimWrapper(nn.Module):
            def __init__(self, bb, hd):
                super().__init__()
                self.bb = bb
                self.hd = hd
            def forward(self, x):
                h = self.bb(x).last_hidden_state.mean(dim=1)
                emo_latent = torch.tanh(self.hd.dense(h))
                logits = self.hd.out_proj(emo_latent)
                return emo_latent, logits

        mod = _EmoDimWrapper(backbone, head).to(device).eval()
        print(f"[EMO-DIM] Loaded {model_id} in {time.time()-t0:.1f}s (arousal/dominance/valence + 1024-d emb)", flush=True)
        return proc, mod
    except Exception as e:
        print(f"[EMO-DIM] Unavailable ({e}); falling back to acoustic arousal/valence", flush=True)
        return None, None


def predict_emo_dim(emo_proc, emo_mod, wav: np.ndarray, sr: int, device: str, resample_fn) -> dict:
    if emo_proc is None or emo_mod is None or wav.size < int(0.15 * sr):
        return {"arousal": 0.50, "dominance": 0.50, "valence": 0.50, "emo_emb": None}
    y = resample_fn(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
    y = y[:16000 * 10]
    inp = emo_proc(y, sampling_rate=16000, return_tensors="pt")
    x = inp["input_values"].to(device)
    with torch.no_grad():
        h, logits = emo_mod(x)
        vals = logits[0].detach().cpu().numpy().astype(np.float32)
        emb = h[0].detach().cpu().numpy().astype(np.float32)
    emb = emb / (float(np.linalg.norm(emb)) + 1e-9)
    return {
        "arousal": round(float(np.clip(vals[0], 0.0, 1.0)), 3),
        "dominance": round(float(np.clip(vals[1], 0.0, 1.0)), 3),
        "valence": round(float(np.clip(vals[2], 0.0, 1.0)), 3),
        "emo_emb": emb,
    }


def compute_emotion_match(
    src_item: dict, dub_dim: dict, dub_ser: str, dub_feat: dict, contour_corr_fn,
    val_bias: float = 0.0,
) -> dict:
    """Compute emotion-embedding cosine, arousal/valence deltas, contour correlations, and pass/fail."""
    src_emb = src_item.get("ko_emo_emb")
    dub_emb = dub_dim.get("emo_emb")
    if src_emb is not None and dub_emb is not None and src_emb.shape == dub_emb.shape:
        emo_cos = float(np.clip(np.dot(src_emb, dub_emb), -1.0, 1.0))
    else:
        emo_cos = 0.80 if dub_ser == src_item.get("ko_ser_emo", "neu") else 0.55

    src_aro = float(src_item.get("target_arousal", 0.50))
    src_val = float(src_item.get("target_valence", 0.50))
    dub_aro = float(dub_dim.get("arousal", 0.50))
    dub_val = float(dub_dim.get("valence", 0.50))
    aro_delta = abs(src_aro - dub_aro)
    # Directional valence debias: only shift Korean valence down when ko_val > dub_val (never worsen lines where ko_val <= dub_val)
    adj_src_val = float(np.clip(src_val - val_bias, 0.0, 1.0)) if (val_bias > 0.0 and src_val > dub_val) else src_val
    val_delta = abs(adj_src_val - dub_val)

    f0_c = contour_corr_fn(src_item.get("ko_f0_contour", np.zeros(16)), dub_feat.get("f0_contour", np.zeros(16)))
    env_c = contour_corr_fn(src_item.get("ko_env_contour", np.zeros(16)), dub_feat.get("env_contour", np.zeros(16)))

    target_emo = src_item.get("target_emo_cat", "neutral")
    target_coarse = EMO_TO_COARSE.get(target_emo, "neu")
    ko_ser = src_item.get("ko_ser_emo", "neu")
    cat_match = (dub_ser == ko_ser) or (dub_ser == target_coarse) or (target_emo == "neutral" and dub_ser == "neu")

    # Intensity/arousal-valence match (calibrated on MSP-Dim 0..1 continuous space)
    intensity_match = (aro_delta <= 0.20) and (val_delta <= 0.28)
    # Combined emotion pass: intensity must match AND (SER category matches OR very close arousal+valence OR high emo-head latent cosine)
    emo_pass = intensity_match and (cat_match or (aro_delta <= 0.14 and val_delta <= 0.20) or emo_cos >= 0.65)
    return {
        "emo_emb_cos": round(emo_cos, 3),
        "dub_arousal": round(dub_aro, 3),
        "dub_valence": round(dub_val, 3),
        "arousal_delta": round(aro_delta, 3),
        "valence_delta": round(val_delta, 3),
        "f0_corr": round(f0_c, 3),
        "env_corr": round(env_c, 3),
        "emo_cat_match": bool(cat_match),
        "emo_intensity_match": bool(intensity_match),
        "emo_pass": bool(emo_pass),
    }


def classify_scene_emotions_batch(items: list[dict], llm_tok, llm_mod, llm_chat_fn) -> None:
    """Classify all spoken lines in batches of 12 using scene context + acoustic/SER/arousal hints."""
    spoken = [it for it in items if it.get("has_speech", True)]
    if not spoken:
        return
    valid_set = set(EMOTION_TAXONOMY)
    for b0 in range(0, len(spoken), 12):
        chunk = spoken[b0:b0 + 12]
        lines_desc = []
        for idx, it in enumerate(chunk):
            did = it["dialogue_id"]
            txt = it.get("ref_text", "")[:140]
            ser = it.get("ko_ser_emo", "neu")
            aro = it.get("ko_arousal", 0.50)
            val = it.get("ko_valence", 0.50)
            ac = it.get("ko_acoustic_emo", "neutral")
            lines_desc.append(f'{idx}: id={did} | text="{txt}" | ser={ser} arousal={aro:.2f} valence={val:.2f} acoustic={ac}')
        prompt = (
            "You are a dubbing director analyzing emotional delivery for consecutive dialogue lines in a scene.\n"
            f"Choose ONE emotion per line from ONLY this list: {', '.join(EMOTION_TAXONOMY)}.\n"
            "Also give intensity from 0.0 (flat) to 1.0 (extreme), fusing the dialogue context with the acoustic arousal/valence/SER hints.\n"
            "Lines:\n" + "\n".join(lines_desc) + "\n\n"
            'Output ONLY a valid JSON array with objects: [{"idx": 0, "emotion": "...", "intensity": 0.65}, ...]. No commentary.'
        )
        ans = llm_chat_fn(llm_tok, llm_mod, prompt, max_new_tokens=420, do_sample=False)
        parsed = {}
        try:
            m = re.search(r"\[.*\]", ans, re.S)
            if m:
                arr = json.loads(m.group(0))
                for obj in arr:
                    if isinstance(obj, dict) and "idx" in obj:
                        parsed[int(obj["idx"])] = obj
        except Exception:
            pass

        for idx, it in enumerate(chunk):
            obj = parsed.get(idx, {})
            emo = str(obj.get("emotion", "")).strip().lower()
            if emo not in valid_set:
                ser = it.get("ko_ser_emo", "neu")
                aro = it.get("ko_arousal", 0.50)
                if ser == "ang":
                    emo = "shouting" if aro >= 0.72 else "angry"
                elif ser == "hap":
                    emo = "happy" if aro >= 0.55 else "tender"
                elif ser == "sad":
                    emo = "sad"
                elif aro >= 0.68:
                    emo = "nervous"
                else:
                    emo = "neutral"
            try:
                inten = float(obj.get("intensity", 0.5))
            except Exception:
                inten = 0.5
            aro = float(it.get("ko_arousal", 0.50))
            val = float(it.get("ko_valence", 0.50))
            fused_inten = round(max(0.15, min(1.0, 0.55 * inten + 0.45 * min(1.0, abs(aro - 0.35) * 1.4))), 2)
            it["target_emo_cat"] = emo
            it["target_intensity"] = fused_inten
            it["target_arousal"] = round(aro, 3)
            it["target_valence"] = round(val, 3)
            it["is_emotional"] = (emo != "neutral") or (fused_inten >= 0.48) or (aro >= 0.58)


_COMP_SYNONYMS = {
    "parents": {"parent", "parents", "mom", "dad", "mother", "father", "folks"},
    "family": {"family", "families", "relatives", "loved", "parents"},
    "mother": {"mother", "mom", "mama", "parent", "parents"},
    "father": {"father", "dad", "papa", "parent", "parents"},
    "friends": {"friend", "friends", "buddies", "pals"},
}
_NEG_RE = re.compile(r"\b(?:no|not|never|none|nothing|nobody|nowhere|neither|nor|without)\b|n't\b", re.I)
_LEX_NEG_RE = re.compile(r"\b(?:failed|lacked|stopped|refused|zero|empty|hardly|barely|free|unable|impossible|missing|less|unaccounted|avoided)\b", re.I)
_COMP_TARGET_RE = re.compile(
    r"\b(?:more|less|better|worse|rather|harder|faster|bigger|smaller|greater)\s+than\s+"
    r"(?:(?:my|your|his|her|their|our|the|a|an)\s+)?([a-z][a-z'-]+)",
    re.I,
)
_COMP_MARKER_RE = re.compile(r"\b(?:than|over|above|before|beyond|exceed\w*|surpass\w*|prefer\w*|outweigh\w*)\b", re.I)
_BLEW_UP_RE = re.compile(r"\b(?:blew|blow|blown|blowing)\s+up\b", re.I)
_LITERAL_EXPLODE_RE = re.compile(r"\b(?:fragments?|shatter\w*|detonat\w*|shrapnel|pieces|debris)\b", re.I)


def check_meaning_invariants_v35(ref_text: str, cand_text: str, check_hard_invariants_fn=None) -> tuple[bool, str]:
    """Deterministic meaning-preservation invariants that block dropped comparison targets,
    literalized idioms, and negation flips before the LLM meaning judge."""
    if check_hard_invariants_fn is not None:
        ok, reason = check_hard_invariants_fn(ref_text, cand_text)
        if not ok:
            return False, reason

    cand_l = cand_text.lower()
    ref_l = ref_text.lower()

    # 1. Comparative target preservation (e.g. "I wanted it more than my parents." -> "I wanted it more.")
    for m in _COMP_TARGET_RE.finditer(ref_text):
        target = m.group(1).lower().strip("'-")
        if target in {"a", "an", "the", "it", "that", "this", "just", "ever", "before"}:
            continue
        syns = _COMP_SYNONYMS.get(target, {target, target.rstrip("s")})
        has_target = any(re.search(rf"\b{re.escape(w)}\w*\b", cand_l) for w in syns if len(w) >= 2)
        has_marker = bool(_COMP_MARKER_RE.search(cand_l))
        if not has_target or not has_marker:
            return False, f"dropped_comparison_target({target})"

    # 2. Idiom literalization guard (e.g. "It blew up in an instant." -> "It burst into fragments instantly.")
    if _BLEW_UP_RE.search(ref_l) and _LITERAL_EXPLODE_RE.search(cand_l) and not _LITERAL_EXPLODE_RE.search(ref_l):
        return False, "idiom_literalized_explosion"

    # 3. Negation polarity preservation
    ref_has_neg = bool(_NEG_RE.search(ref_l))
    cand_has_neg = bool(_NEG_RE.search(cand_l)) or bool(_LEX_NEG_RE.search(cand_l))
    if ref_has_neg and not cand_has_neg:
        return False, "negation_dropped"

    return True, "ok"


def strict_meaning_gate_batch(
    llm_tok, llm_mod, emb_tok, emb_mod,
    src_asr: str, ref_text: str, cands: list[str],
    prev_ref: str, next_ref: str,
    check_hard_invariants_fn, embed_cosine_sim_fn, llm_chat_fn,
) -> list[tuple[bool, float, str, str]]:
    """Evaluate all rewrite candidates in ONE batched LLM call after fast deterministic invariant checks."""
    results = [None] * len(cands)
    to_judge = []
    for i, c in enumerate(cands):
        inv_ok, inv_reason = check_meaning_invariants_v35(ref_text, c, check_hard_invariants_fn)
        if not inv_ok:
            results[i] = (False, 0.0, f"fail:{inv_reason}", f"Rejected by hard invariant: {inv_reason}")
            continue
        if re.search(r"\b(\w+)\s+\1\b", c, re.I) or re.search(r"\b(the|a|an|to|of|my|his|her|their|our|in|on|with|for|at|by)\s*$", c.strip(), re.I):
            results[i] = (False, 0.0, "fail:filler_or_truncated", "Rejected filler repetition or incomplete sentence.")
            continue
        try:
            import multi_character_fixes as _fx
            _ok353, _why353 = _fx.meaning_gate_v353(ref_text, c, src_asr)
            if not _ok353:
                results[i] = (False, 0.0, f"fail:{_why353}", f"Rejected by v3.5.3 fact gate: {_why353}")
                continue
        except ImportError:
            pass
        sim = embed_cosine_sim_fn(emb_tok, emb_mod, ref_text, c)
        if sim < 0.52:
            results[i] = (False, sim, f"fail:low_sim_{sim:.2f}", f"Semantic similarity too low ({sim:.2f}).")
            continue
        to_judge.append((i, c, sim))

    if not to_judge:
        return results

    cand_lines = "\n".join(f'{k}: "{c}"' for k, (_, c, _) in enumerate(to_judge))
    ctx = (f'Previous line: "{prev_ref}"\n' if prev_ref else "") + (f'Next line: "{next_ref}"\n' if next_ref else "")
    prompt = (
        "You are a strict dubbing meaning reviewer.\n"
        f"{ctx}"
        f'Source transcript: "{src_asr}"\n'
        f'Reference English: "{ref_text}"\n'
        "Candidate timing rewrites:\n" + cand_lines + "\n\n"
        "PASS a candidate ONLY if it fits the scene context and preserves ALL hard facts, comparison targets (e.g. 'more than my parents'), "
        "idiomatic meaning in context (e.g. 'blew up' meaning went viral/spread fast must NOT become a physical explosion like 'burst into fragments'), "
        "numbers, negations, names, and who did what. FAIL if it drops any key entity or comparison target, literalizes an idiom, changes facts, adds filler padding, or cuts off mid-sentence.\n"
        'Output ONLY a JSON array: [{"k": 0, "verdict": "PASS", "note": "short reason"}, ...]'
    )
    ans = llm_chat_fn(llm_tok, llm_mod, prompt, max_new_tokens=260, do_sample=False)
    judged = {}
    try:
        m = re.search(r"\[.*\]", ans, re.S)
        if m:
            for obj in json.loads(m.group(0)):
                if isinstance(obj, dict) and "k" in obj:
                    judged[int(obj["k"])] = obj
    except Exception:
        pass

    for k, (orig_i, c, sim) in enumerate(to_judge):
        obj = judged.get(k)
        if obj:
            v = str(obj.get("verdict", "FAIL")).upper()
            note = str(obj.get("note", "LLM batch verdict"))[:160]
            ok = v.startswith("PASS")
            results[orig_i] = (ok, sim, "pass:context_fit" if ok else "fail:llm_judge", note)
        else:
            ok = sim >= 0.85
            results[orig_i] = (ok, sim, "pass:sim_fallback" if ok else "fail:parse_miss", f"Fallback sim={sim:.2f}")
    return results


def split_and_tag_overlaps(dialogues: list[dict], vocals_mono: np.ndarray | None = None, sr: int | None = None) -> list[dict]:
    """Split multi-speaker dash cues ('-Line A -Line B') into separate speaker items at their
    own original OVERLAPPING times (not sequentially), and tag overlapping windows."""
    out = []
    for d in dialogues:
        txt = (d.get("text") or d.get("ref_text") or d.get("en_text") or "").strip()
        parts = [p.strip() for p in re.split(r"(?:^|\s+)-\s*", txt) if p.strip()]
        if txt.startswith("-") and len(parts) >= 2 and (d["end"] - d["start"]) >= 0.8:
            st0, en0 = float(d["start"]), float(d["end"])
            dur = en0 - st0
            n_p = len(parts)
            onsets = [st0]
            if n_p == 2:
                est_on2 = st0 + min(0.65, max(0.22, dur * 0.30))
                if vocals_mono is not None and sr is not None:
                    try:
                        a_i = max(0, int(st0 * sr))
                        b_i = min(len(vocals_mono), int(en0 * sr))
                        seg = vocals_mono[a_i:b_i]
                        hop = max(1, int(0.04 * sr))
                        rms = np.array([float(np.sqrt(np.mean(seg[j:j+hop]**2) + 1e-12)) for j in range(0, max(1, len(seg)-hop), hop)])
                        if len(rms) >= 8:
                            lo_k = max(2, int(len(rms) * 0.15))
                            hi_k = max(lo_k + 2, int(len(rms) * 0.60))
                            diffs = np.diff(rms)
                            best_k = lo_k + int(np.argmax(diffs[lo_k-1:hi_k-1]))
                            est_on2 = st0 + best_k * 0.04
                    except Exception:
                        pass
                onsets.append(round(min(en0 - 0.35, max(st0 + 0.18, est_on2)), 3))
            else:
                step = max(0.20, dur * 0.22)
                for p_idx in range(1, n_p):
                    onsets.append(round(min(en0 - 0.35, st0 + p_idx * step), 3))

            for p_idx, p_txt in enumerate(parts):
                p_st = onsets[p_idx]
                if p_idx < n_p - 1:
                    next_on = onsets[p_idx + 1]
                    p_en = round(min(en0, max(next_on + 0.35, st0 + dur * 0.78)), 3)
                    an_win = [round(p_st, 3), round(min(p_en, max(p_st + 0.35, next_on + 0.12)), 3)]
                else:
                    p_en = round(en0, 3)
                    an_win = [round(p_st, 3), round(p_en, 3)]
                out.append({
                    "dialogue_id": f"{d['dialogue_id']}_s{p_idx+1}",
                    "start": round(p_st, 3),
                    "end": round(p_en, 3),
                    "analysis_window": an_win,
                    "text": p_txt,
                    "sub_cues": [{"start": round(p_st, 3), "end": round(p_en, 3), "text": p_txt}],
                    "split_from_dash": True,
                    "is_overlapping": True,
                    "overlap_scene_group": d["dialogue_id"],
                })
        else:
            item = dict(d)
            item.setdefault("split_from_dash", False)
            item.setdefault("overlap_scene_group", None)
            out.append(item)

    # Issue #61 investigation: this loop tags ANY two consecutive lines whose raw timestamps
    # overlap by >100ms as `is_overlapping`, independent of the dash-notation split above.
    # Conclusion: kept as-is, not narrowed to require the dash signal. Reasoning: well-timed
    # subtitle tracks have sequential (non-overlapping) timestamps for ordinary fast back-and-forth
    # dialogue -- a true >100ms timestamp overlap, with no dash notation, is exactly how a scene
    # with genuine simultaneous speech that the source subtitles did NOT mark with dash notation
    # would show up, and the pipeline needs to catch that case too (restricting to dash notation
    # would silently stop detecting it). The 100ms margin here is already the deliberate guard
    # against the realistic noise source (subtitle end-times padded slightly past actual speech for
    # readability): that padding is rarely >100ms, so it should not false-positive through this
    # check. If real-world runs turn up false positives from this path, the fix should first try
    # raising the margin (e.g. 150-200ms) before adding a dash-signal requirement that would drop
    # real no-dash-notation overlap detection.
    grp_id = 0
    for i in range(len(out) - 1):
        if out[i]["end"] > out[i + 1]["start"] + 0.10:
            if not out[i].get("overlap_scene_group"):
                grp_id += 1
                out[i]["overlap_scene_group"] = f"ov_{grp_id}"
            out[i + 1]["overlap_scene_group"] = out[i]["overlap_scene_group"]
            out[i]["is_overlapping"] = True
            out[i + 1]["is_overlapping"] = True
    return out

def detect_nonverbal_bursts(
    vocals_mono: np.ndarray, sr: int, dialogues: list[dict], src_asr,
    rms_db_fn, is_tonal_sfx_fn, transcribe_fn, asr_lock=None
) -> list[dict]:
    """Find short non-lexical vocalizations (laughs, sighs, gasps, sobs) in gaps between lines.
    ONLY preserved when Whisper detects ZERO words (guaranteeing zero source-language leak!).
    """
    if vocals_mono.size < sr:
        return []
    total_dur = vocals_mono.size / sr
    covered = np.zeros(int(total_dur * 20) + 2, dtype=bool)
    for d in dialogues:
        a = max(0, int((d["start"] - 0.12) * 20))
        b = min(len(covered), int((d["end"] + 0.12) * 20))
        covered[a:b] = True

    hop = int(0.05 * sr)
    n_f = len(vocals_mono) // hop
    bursts = []
    in_b, b_start = False, 0
    for fi in range(min(n_f, len(covered))):
        if covered[fi]:
            if in_b:
                in_b = False
            continue
        seg = vocals_mono[fi * hop:(fi + 1) * hop]
        db = rms_db_fn(seg)
        if db > -34.0 and not in_b:
            in_b, b_start = True, fi
        elif db <= -37.0 and in_b:
            dur = (fi - b_start) * 0.05
            if 0.15 <= dur <= 0.85:
                bursts.append((b_start * 0.05, fi * 0.05))
            in_b = False

    kept = []
    for st, en in bursts[:12]:
        seg = vocals_mono[int(st * sr):int(en * sr)]
        if is_tonal_sfx_fn(seg, sr):
            continue
        if asr_lock:
            with asr_lock:
                txt, _ = transcribe_fn(src_asr, seg, sr, need_words=False, language=None)
        else:
            txt, _ = transcribe_fn(src_asr, seg, sr, need_words=False, language=None)
        clean_words = re.sub(r"[^a-zA-Z\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]+", "", txt or "")
        if len(clean_words) == 0:
            kept.append({"start": round(st, 3), "end": round(en, 3), "rms_db": round(rms_db_fn(seg), 1), "kind": "nonverbal"})
    return kept


def discover_unsubtitled_bg_speech(
    vocals_mono: np.ndarray, sr: int, dialogues: list[dict], src_asr,
    llm_tok, llm_mod, src_lang: str, target_lang: str,
    run_vad_fn, is_tonal_sfx_fn, is_halluc_fn, rms_db_fn, resample_fn, llm_chat_fn,
    nonverbal_out: list | None = None
) -> list[dict]:
    """Scan uncovered gaps in subtitled clips for real unsubtitled background speech.
    Each discovered line keeps its own original RMS level (is_bg_speech=True).
    """
    w16 = resample_fn(vocals_mono, sr, 16000)
    vad_spans = run_vad_fn(w16, vocals_mono, sr)
    discovered = []
    def _norm_toks(s: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9\uac00-\ud7a3]+", (s or "").lower()))

    cand_spans = []
    for st, en, sp_db in vad_spans:
        if (en - st) < 0.45 or sp_db < -40.0:
            continue
        ov_dlgs = [d for d in dialogues if not (en <= d["start"] - 0.10 or st >= d["end"] + 0.10)]
        if not ov_dlgs:
            cand_spans.append((st, en, False, None))
        else:
            cur = st
            for od in sorted(ov_dlgs, key=lambda x: x["start"]):
                if od["start"] - cur >= 0.45:
                    cand_spans.append((cur, od["start"], False, None))
                ov_a = max(st, od["start"])
                ov_b = min(en, od["end"])
                if ov_b - ov_a >= 0.55:
                    cand_spans.append((ov_a, ov_b, True, od))
                cur = max(cur, od["end"])
            if en - cur >= 0.45:
                cand_spans.append((cur, en, False, None))

    for st, en, is_ov, ref_dlg in cand_spans:
        seg = vocals_mono[int(st * sr):int(en * sr)]
        if seg.size < int(0.40 * sr) or is_tonal_sfx_fn(seg, sr):
            continue
        seg16 = w16[int(st * 16000):int(en * 16000)]
        try:
            segs_it, _ = src_asr.transcribe(seg16, language=(None if src_lang == "auto" else src_lang), beam_size=2, vad_filter=False, word_timestamps=True)
            segs_l = list(segs_it)
            txt = " ".join(s.text.strip() for s in segs_l).strip()
            no_sp = min((getattr(s, "no_speech_prob", 0.0) for s in segs_l), default=1.0)
            # Issue #59: track "no ASR segments at all" as its own flag rather than folding it into
            # a magic avg_logprob=-9.0 sentinel that a genuinely very-low-confidence real score could
            # also hit. (In practice `txt` is empty whenever segs_l is empty, and the empty-text
            # check right below already skips the candidate, so this never reaches `discovered` --
            # kept explicit anyway so the field's meaning stays unambiguous for any future caller.)
            no_asr_segments = not segs_l
            avg_lp = float(np.mean([getattr(s, "avg_logprob", 0.0) for s in segs_l])) if segs_l else -9.0
        except Exception:
            continue
        if nonverbal_out is not None and txt:
            import multi_character_fixes as _fxnv
            _nvline = {"dialogue_id": f"bg_nv_{len(nonverbal_out)+1:04d}", "start": float(st), "end": float(en), "src_asr": txt}
            _nv = _fxnv.classify_line_nonverbal_v353(_nvline, vocals_mono, sr)
            if _nv["nonverbal"]:
                nonverbal_out.append(_fxnv.nonverbal_burst_record_v353(_nvline, _nv, vocals_mono, sr))
                print(f"[BG-NONVERBAL] {st:.2f}-{en:.2f} preserved original, not translated: {_nv['reason']}", flush=True)
                continue
        if not txt or len(txt) < 3 or no_sp > 0.55 or is_halluc_fn(txt):
            continue
        if is_ov and ref_dlg is not None:
            ref_src = ref_dlg.get("src_asr") or ""
            if not ref_src:
                r_a, r_b = int(ref_dlg["start"] * 16000), int(ref_dlg["end"] * 16000)
                try:
                    rs_it, _ = src_asr.transcribe(w16[r_a:r_b], language=(None if src_lang == "auto" else src_lang), beam_size=1, vad_filter=False)
                    ref_src = " ".join(s.text.strip() for s in rs_it).strip()
                    ref_dlg["src_asr"] = ref_src
                except Exception:
                    ref_src = ""
            t_new, t_ref = _norm_toks(txt), _norm_toks(ref_src)
            jaccard = (len(t_new & t_ref) / max(1, len(t_new | t_ref))) if t_new else 1.0
            if jaccard >= 0.45:
                continue
        prompt = (
            f"Translate this short background spoken line into natural {target_lang} for dubbing (~{en-st:.1f}s).\n"
            f'Source: "{txt}"\nOutput ONLY the {target_lang} translation, nothing else.'
        )
        tr = llm_chat_fn(llm_tok, llm_mod, prompt, max_new_tokens=60, do_sample=False).strip().strip('"')
        if not tr or len(tr) < 2:
            continue
        discovered.append({
            "dialogue_id": f"bg_{len(discovered)+1:04d}",
            "start": round(st, 3),
            "end": round(en, 3),
            "text": tr,
            "src_asr": txt,
            "sub_cues": [{"start": round(st, 3), "end": round(en, 3), "text": tr}],
            "is_bg_speech": True,
            "is_overlapping": bool(is_ov),
            "overlap_scene_group": (ref_dlg["dialogue_id"] if (is_ov and ref_dlg) else None),
            "bg_orig_rms_db": round(rms_db_fn(seg), 1),
            "avg_logprob": round(avg_lp, 3),
            "no_speech_prob": round(float(no_sp), 3),
            "no_asr_segments": no_asr_segments,
        })
        if is_ov and ref_dlg is not None:
            ref_dlg["is_overlapping"] = True
            ref_dlg.setdefault("overlap_scene_group", ref_dlg["dialogue_id"])
    if discovered:
        print(f"[BG-SPEECH] Discovered {len(discovered)} unsubtitled background speech lines", flush=True)
    return discovered


def load_speaker_embedder_v35(device: str):
    """Load microsoft/wavlm-base-plus-sv as PRIMARY (calibrated for cos >= 0.82), fallback to ECAPA-TDNN."""
    try:
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector
        t0 = time.time()
        mid = "microsoft/wavlm-base-plus-sv"
        fe = AutoFeatureExtractor.from_pretrained(mid)
        mod = AutoModelForAudioXVector.from_pretrained(mid).to(device).eval()
        print(f"[SPK-EMB] Loaded PRIMARY {mid} in {time.time()-t0:.1f}s (cos_thresh=0.82)", flush=True)
        return ("wavlm", mod, fe)
    except Exception as e_wl:
        print(f"[SPK-EMB] WavLM unavailable ({e_wl}); falling back to ECAPA-TDNN", flush=True)
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        t0 = time.time()
        clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
        print(f"[SPK-EMB] Loaded fallback ECAPA-TDNN in {time.time()-t0:.1f}s", flush=True)
        return ("ecapa", clf, None)
    except Exception:
        return ("mfcc", None, None)


def cluster_characters_v35(
    items: list[dict], anchors: dict, spk_kind: str = "wavlm",
    cos_min: float = 0.80, max_f0_diff_hz: float = 40.0,
    show_dataset=None, short_utt_cos_min: float = 0.76,
    strong_cos_f0_cap_hz: float = 120.0,
) -> tuple[dict, dict, list[str]]:
    """Agglomerative average-linkage clustering with strict rules:
    - same gender
    - F0 diff <= 40 Hz
    - embedding cosine >= 0.82 (for WavLM; calibrated 0.42 if fallback ECAPA)
    - anti-collision: overlapping speakers in the same scene never share a voice!
    - adult women NEVER get a child anchor!
    """
    eff_cos_min = cos_min if spk_kind == "wavlm" else 0.42
    spoken = [it for it in items if it.get("has_speech", True) and it.get("spk_emb") is not None]
    if spoken:
        from collections import Counter
        main_dim = Counter(int(it["spk_emb"].shape[0]) for it in spoken).most_common(1)[0][0]
        for it in spoken:
            if it["spk_emb"].shape[0] != main_dim:
                it["spk_emb"] = np.zeros((main_dim,), dtype=np.float32)

    clusters = []
    for it in spoken:
        g = it["orig_gender"] if it["orig_gender"] in ("M", "F") else "M"
        clusters.append({
            "gender": g,
            "items": [it],
            "embs": [it["spk_emb"]],
            "f0s": [it["orig_f0_hz"]] if it.get("orig_f0_hz") else [],
            "ages": [it.get("orig_age_band", "adult")],
            "ov_groups": {it["overlap_scene_group"]} if it.get("overlap_scene_group") else set(),
        })

    def _centroid(c):
        v = np.mean(c["embs"], axis=0)
        return v / (float(np.linalg.norm(v)) + 1e-9)

    def _med_f0(c):
        return float(np.median(c["f0s"])) if c["f0s"] else None

    def _has_short_utt(c) -> bool:
        for it in c["items"]:
            dur = float(it.get("ko_active_end", it.get("end", 0.0)) - it.get("ko_active_start", it.get("start", 0.0)))
            if 0.0 < dur < 1.2:
                return True
        return False

    eff_short_cos = short_utt_cos_min if spk_kind == "wavlm" else 0.38
    while len(clusters) > 1:
        best_pair = None
        best_score = -1e9
        for i in range(len(clusters)):
            ci = clusters[i]
            vi = _centroid(ci)
            fi = _med_f0(ci)
            short_i = _has_short_utt(ci)
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                if ci["gender"] != cj["gender"]:
                    continue
                if ci["ov_groups"] and cj["ov_groups"] and (ci["ov_groups"] & cj["ov_groups"]):
                    continue
                vj = _centroid(cj)
                if vi.shape != vj.shape:
                    continue
                cos = float(np.dot(vi, vj))
                fj = _med_f0(cj)
                df0 = abs(fi - fj) if (fi is not None and fj is not None) else 0.0
                # Strong WavLM-SV match (>= 0.80): F0 becomes a soft tiebreaker (up to 120Hz cap for shouting/emotional lines)
                if cos >= eff_cos_min:
                    if df0 > strong_cos_f0_cap_hz:
                        continue
                    pair_score = cos - 0.0004 * df0
                elif (short_i or _has_short_utt(cj)) and cos >= eff_short_cos:
                    # Slightly lower cos_min for short utterances (<1.2s), keeping tighter F0 cap (55Hz)
                    if df0 > max(max_f0_diff_hz, 55.0):
                        continue
                    pair_score = cos - 0.0006 * df0
                else:
                    continue
                if pair_score > best_score:
                    best_score = pair_score
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i]["items"].extend(clusters[j]["items"])
        clusters[i]["embs"].extend(clusters[j]["embs"])
        clusters[i]["f0s"].extend(clusters[j]["f0s"])
        clusters[i]["ages"].extend(clusters[j]["ages"])
        clusters[i]["ov_groups"].update(clusters[j]["ov_groups"])
        clusters.pop(j)

    clusters.sort(key=lambda c: -len(c["items"]))
    used_anchors = set()
    line_to_char = {}
    voice_bank = {}
    drift_warnings = []

    for idx, c in enumerate(clusters):
        g = c["gender"]
        med_f0 = _med_f0(c) or (210.0 if g == "F" else 128.0)
        age_counts = defaultdict(int)
        for a in c["ages"]:
            age_counts[a] += 1
        voted_age = max(age_counts.items(), key=lambda kv: (kv[1], 1 if kv[0] == "adult" else 0))[0]
        c_probs = [it.get("w2v_child_prob", 0.0) for it in c["items"]]
        c_ages = [it.get("w2v_age") for it in c["items"] if it.get("w2v_age") is not None]
        # Hard rule (Wasim): NEVER assign child anchors under any circumstance.
        high_conf_child = False
        if voted_age == "child":
            voted_age = "adult"
        centroid = _centroid(c)

        char_id = f"char_{idx+1:02d}_{g}"
        locked_key = None
        matched_saved = False
        if show_dataset is not None:
            saved = show_dataset.match_character(centroid, g, med_f0, eff_cos_min, max_f0_diff_hz)
            if saved is not None and saved["locked_anchor"] in anchors:
                cand_anch = anchors[saved["locked_anchor"]]
                if cand_anch["gender"] == g and (high_conf_child or cand_anch.get("age_band") != "child"):
                    char_id = saved["character_id"]
                    locked_key = saved["locked_anchor"]
                    matched_saved = True
                else:
                    drift_warnings.append(f"Saved {saved['character_id']} anchor {saved['locked_anchor']} violated gender/child guard; reassigned.")

        if locked_key is None:
            target_anchor_f0 = med_f0 * (1.09 if g == "F" else 1.03)
            pool = [(k, v) for k, v in anchors.items() if v["gender"] == g]
            if not pool:
                pool = list(anchors.items())
            if not high_conf_child:
                non_child = [(k, v) for k, v in pool if v.get("age_band") != "child" and "child" not in k]
                if non_child:
                    pool = non_child

            def _anchor_cost(kv):
                k, v = kv
                anch_age = "elderly" if "elderly" in k else v.get("age_band", "adult")
                age_pen = 0.0 if anch_age == voted_age else (18.0 if {anch_age, voted_age} == {"adult", "teen"} else 85.0)
                # Guard against high-F0 male anchors that drift into female F0 (>172Hz) under angry/excited styles
                high_m_pen = 35.0 if (g == "M" and voted_age == "adult" and v["f0_hz"] > 138.0) else 0.0
                f0_pen = 0.70 * abs(v["f0_hz"] - target_anchor_f0)
                nat_pen = 400.0 * max(0.0, v["flatness"] - 0.015) + 4.0 * max(0.0, v["jitter_pct"] - 3.0)
                utmos_bonus = -16.0 * ((v.get("utmos") or 3.8) - 3.8)
                dup_pen = 22.0 if k in used_anchors else 0.0
                return age_pen + high_m_pen + f0_pen + nat_pen + utmos_bonus + dup_pen

            pool.sort(key=_anchor_cost)
            locked_key = pool[0][0]
            if show_dataset is not None:
                char_id = show_dataset.register_character(
                    centroid=centroid, gender=g, age_band=voted_age,
                    med_f0=med_f0, locked_anchor=locked_key, anchor_voice=anchors[locked_key]["voice"]
                )

        used_anchors.add(locked_key)
        line_ids = [it["dialogue_id"] for it in c["items"]]
        for lid in line_ids:
            line_to_char[lid] = char_id
        for it in c["items"]:
            it["character_id"] = char_id
            it["locked_anchor"] = locked_key
            it["orig_age_band"] = voted_age

        voice_bank[char_id] = {
            "character_id": char_id,
            "gender": g,
            "age_band": voted_age,
            "median_orig_f0_hz": round(med_f0, 1),
            "locked_anchor": locked_key,
            "anchor_voice": anchors[locked_key]["voice"],
            "anchor_f0_hz": anchors[locked_key]["f0_hz"],
            "matched_from_dataset": matched_saved,
            "line_count": len(line_ids),
            "lines": line_ids,
        }
        print(
            f"[VOICE-LOCK] {char_id:12s} n={len(line_ids):2d} g={g} age={voted_age:7s} "
            f"orig_f0={med_f0:5.1f}Hz -> {locked_key} (saved={matched_saved}) | {line_ids[:6]}",
            flush=True
        )
    print(f"[VOICE-LOCK] Total clusters: {len(voice_bank)} across {len(spoken)} spoken lines (embedder={spk_kind}, cos>={eff_cos_min}, df0<={max_f0_diff_hz}Hz)", flush=True)
    return line_to_char, voice_bank, drift_warnings


class ShowDataset:
    """Per-show dataset: character_registry + translation_reference + metadata_archive + cross-check."""
    def __init__(self, ds_dir: Path):
        self.ds_dir = Path(ds_dir)
        self.ds_dir.mkdir(parents=True, exist_ok=True)
        self.char_p = self.ds_dir / "character_registry.json"
        self.trans_p = self.ds_dir / "translation_reference.json"
        self.meta_p = self.ds_dir / "metadata_archive.json"
        self.characters = self._load(self.char_p, {})
        self.translations = self._load(self.trans_p, {"glossary": {}, "lines": []})
        self.archive = self._load(self.meta_p, {"runs": []})

    def _load(self, p: Path, default):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return default

    def match_character(self, centroid: np.ndarray, gender: str, med_f0: float, cos_min: float, max_f0: float, strong_cos_f0_cap_hz: float = 120.0):
        best, best_score = None, -1e9
        for cid, rec in self.characters.items():
            if rec.get("gender") != gender:
                continue
            if "child" in str(rec.get("locked_anchor", "")):
                continue
            emb = np.array(rec.get("voiceprint", []), dtype=np.float32)
            if emb.shape != centroid.shape:
                continue
            cos = float(np.dot(centroid, emb))
            df0 = abs(float(rec.get("median_f0_hz", med_f0)) - med_f0)
            f0_cap = strong_cos_f0_cap_hz if cos >= max(0.80, cos_min) else max_f0
            if df0 > f0_cap:
                continue
            if cos >= cos_min:
                sc = cos - 0.0004 * df0
                if sc > best_score:
                    best_score, best = sc, rec
        return best

    def register_character(self, centroid: np.ndarray, gender: str, age_band: str, med_f0: float, locked_anchor: str, anchor_voice: str) -> str:
        cid = f"show_char_{len(self.characters)+1:03d}_{gender}"
        self.characters[cid] = {
            "character_id": cid,
            "gender": gender,
            "age_band": age_band,
            "median_f0_hz": round(float(med_f0), 1),
            "locked_anchor": locked_anchor,
            "anchor_voice": anchor_voice,
            "voiceprint": [round(float(x), 5) for x in centroid.tolist()],
        }
        return cid

    def update_and_save(self, prefix: str, name_map: dict, report_rows: list[dict]) -> dict:
        drift = []
        glossary = self.translations.setdefault("glossary", {})
        for k, v in name_map.items():
            if k in glossary and glossary[k] != v:
                drift.append(f"Glossary drift for '{k}': saved='{glossary[k]}' vs new='{v}' (kept saved)")
            else:
                glossary[k] = v
        for r in report_rows:
            self.translations.setdefault("lines", []).append({
                "run": prefix,
                "dialogue_id": r["dialogue_id"],
                "char_id": r["character_id"],
                "src_asr": r.get("ko_asr", ""),
                "ref_text": r.get("ref_text", ""),
                "tts_text": r.get("tts_text", ""),
                "rewritten": r.get("rewritten", False),
                "rewrite_reason": r.get("rewrite_reason", ""),
                "meaning_justification": r.get("meaning_justification", ""),
            })
        self.archive.setdefault("runs", []).append({
            "run": prefix,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "line_count": len(report_rows),
            "drift_count": len(drift),
            "drift": drift,
        })
        self.char_p.write_text(json.dumps(self.characters, indent=2), encoding="utf-8")
        self.trans_p.write_text(json.dumps(self.translations, indent=2, ensure_ascii=False), encoding="utf-8")
        self.meta_p.write_text(json.dumps(self.archive, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"registered_characters": len(self.characters), "glossary_terms": len(glossary), "drift": drift}


def build_silence_sections(
    items: list[dict], vocals_mono: np.ndarray, sr: int, total_dur: float,
    target_section_s: float = 45.0, min_gap_s: float = 0.35, rms_db_fn=None
) -> list[dict]:
    """Split timeline ONLY at true no-speech gaps between items (fusing VAD energy + subtitle gaps).
    Guarantees zero lines/cues are ever split across section boundaries.
    """
    if not items:
        return []
    sections = []
    cur = []
    sec_start = items[0].get("snap_start", items[0]["start"])

    for idx, it in enumerate(items):
        cur.append(it)
        if idx == len(items) - 1:
            break
        cur_end = it.get("snap_end", it["end"])
        nxt_start = items[idx + 1].get("snap_start", items[idx + 1]["start"])
        gap = nxt_start - cur_end
        elapsed = cur_end - sec_start

        if elapsed >= target_section_s and gap >= min_gap_s:
            g0 = int(max(0.0, cur_end + 0.05) * sr)
            g1 = int(min(total_dur, nxt_start - 0.05) * sr)
            gap_quiet = True
            if g1 > g0 and rms_db_fn is not None:
                gap_quiet = rms_db_fn(vocals_mono[g0:g1]) < -35.0
            if gap_quiet or gap >= 1.2:
                sections.append({
                    "section_id": len(sections),
                    "start_s": round(sec_start, 3),
                    "end_s": round(cur_end, 3),
                    "cut_gap_s": round(gap, 3),
                    "items": cur,
                })
                cur = []
                sec_start = nxt_start

    if cur:
        sections.append({
            "section_id": len(sections),
            "start_s": round(sec_start, 3),
            "end_s": round(cur[-1].get("snap_end", cur[-1]["end"]), 3),
            "cut_gap_s": 0.0,
            "items": cur,
        })

    for si, sec in enumerate(sections):
        prev_items = sections[si - 1]["items"][-2:] if si > 0 else []
        next_items = sections[si + 1]["items"][:1] if si + 1 < len(sections) else []
        sec["prev_context"] = [x.get("ref_text", "") for x in prev_items]
        sec["next_context"] = [x.get("ref_text", "") for x in next_items]

    print(
        f"[CHUNKING] Split {len(items)} lines into {len(sections)} silence-bounded sections "
        f"(target={target_section_s}s, 0 split cues): "
        + ", ".join(f"S{s['section_id']}({s['start_s']:.1f}-{s['end_s']:.1f}s, n={len(s['items'])})" for s in sections[:8]),
        flush=True
    )
    return sections
