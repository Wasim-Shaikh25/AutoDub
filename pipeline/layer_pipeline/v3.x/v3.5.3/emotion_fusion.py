#!/usr/bin/env python3
"""AutoDub v3.5.2 configurable emotion / speaker detectors + emotion fusion.

Wasim's rules:
- Detectors must never conflict: each detector has ONE job, and one fused decision is made per line.
  * WavLM-Large dims (tiantiaf/wavlm-large-msp-podcast-emotion-dim): owns INTENSITY
    (arousal + dominance) and valence magnitude/polarity. Language-agnostic, per-show z-score calibration.
  * SenseVoice (iic/SenseVoiceSmall): owns the CATEGORY label, only for languages it supports natively
    (zh, en, yue, ja, ko).
  * emotion2vec_plus_large: TIE-BREAKER only, used when the category confidence is low.
  * Text/LLM scene context: sanity check on POLARITY only.
- fuse_emotion() applies a fixed priority and agreement rules and returns ONE final emotion + intensity.
- The fused decision is written to the frozen ledger (step_4_emotion_target) so no later step overrides it.

CLI / config:
  --emotion-model  {auto,wavlm-large-dim,sensevoice,emotion2vec,audeering}
  --speaker-model  {auto,wavlm-base-plus-sv,wavlm-large}
  --emotion-fusion {auto,single}
Per-show override: <show_dataset>/show_config.json {"emotion_model": ..., "speaker_model": ..., "emotion_fusion": ...}
Priority: explicit CLI > show_config.json > default.
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# This M-line copy carries a fix not ported to the v3.5.3-dev (D) line copy:
# - Issues #65/#76: added DIMS_OVERRIDE_MIN_VAL_Z (0.55), a stricter confidence threshold that
#   gates the dims-vs-category override separately from dims_polarity()'s own 0.35 sign margin,
#   so a low-magnitude val_z can no longer flip a confident category label.
# D's copy still uses the old behaviour (any dims_polarity() sign disagreement overrides,
# regardless of magnitude). Divergence reason: M received a later fix (issues #65/#76) that
# was never ported back to D. Not merged in this pass.
# --- end divergence note ---
from __future__ import annotations
import json
from pathlib import Path

SENSEVOICE_LANGS = {"zh", "en", "yue", "ja", "ko"}
EMOTION_CHOICES = ["auto", "wavlm-large-dim", "sensevoice", "emotion2vec", "audeering"]
SPEAKER_CHOICES = ["auto", "wavlm-base-plus-sv", "wavlm-large"]
FUSION_CHOICES = ["auto", "single"]

# Filled from the v3.5.2 GPU measurements (see CHANGELOG). Defaults keep v3.5.1 behaviour until measured.
MEASURED = {
    "emotion_auto_supported_lang": "sensevoice",   # may become fused/wavlm after measurement
    "speaker_auto": "wavlm-base-plus-sv",
}


def _show_cfg(show_dataset) -> dict:
    if not show_dataset:
        return {}
    p = Path(show_dataset) / "show_config.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def resolve_models(args, baseline: str = "v3.5") -> dict:
    sc = _show_cfg(getattr(args, "show_dataset", None))
    lang = (getattr(args, "source_lang", "auto") or "auto").lower()

    def pick(name, choices, default):
        v = getattr(args, name, None)
        src = "cli"
        if v is None and sc.get(name) in choices:
            v, src = sc.get(name), "show_config"
        if v is None:
            v, src = default, "default"
        return v, src

    # v3.2 golden baseline keeps the v3.2/v3.5.1 detectors unless explicitly overridden.
    default_e = "audeering" if baseline == "v3.2" else "auto"
    default_s = "wavlm-base-plus-sv"
    default_f = "single" if baseline == "v3.2" else "auto"
    e_req, e_src = pick("emotion_model", EMOTION_CHOICES, default_e)
    s_req, s_src = pick("speaker_model", SPEAKER_CHOICES, default_s)
    f_req, f_src = pick("emotion_fusion", FUSION_CHOICES, default_f)

    if e_req == "auto":
        if lang in SENSEVOICE_LANGS or lang == "auto":
            e_cat = MEASURED["emotion_auto_supported_lang"]
        else:
            e_cat = "wavlm-large-dim"
    else:
        e_cat = e_req
    s_used = MEASURED["speaker_auto"] if s_req == "auto" else s_req
    fusion_on = (f_req == "auto") and baseline != "v3.2"
    return {
        "source_language": lang,
        "emotion_model_requested": e_req, "emotion_model_source": e_src,
        "emotion_category_model": e_cat,
        "emotion_intensity_model": "wavlm-large-dim" if (fusion_on or e_cat == "wavlm-large-dim") else "audeering",
        "speaker_model_requested": s_req, "speaker_model_source": s_src, "speaker_model": s_used,
        "emotion_fusion_requested": f_req, "emotion_fusion_source": f_src,
        "emotion_fusion": "auto" if fusion_on else "single",
        "sensevoice_native_language": (lang in SENSEVOICE_LANGS) or lang == "auto",
    }


# ---------------------------------------------------------------- categories / polarity
CAT_POLARITY = {
    "angry": "neg", "ang": "neg", "fearful": "neg", "fea": "neg", "disgusted": "neg", "dis": "neg",
    "sad": "neg", "happy": "pos", "hap": "pos", "surprised": "pos", "sur": "pos",
    "neutral": "neu", "neu": "neu", "other": "neu", "unknown": "neu", "emo_unknown": "neu",
}
CAT_CANON = {
    "ang": "angry", "hap": "happy", "neu": "neutral", "sad": "sad", "fea": "fearful", "dis": "disgusted",
    "sur": "surprised", "angry": "angry", "happy": "happy", "neutral": "neutral", "fearful": "fearful",
    "disgusted": "disgusted", "surprised": "surprised", "other": "other", "unknown": "unknown",
    "emo_unknown": "unknown", "<unk>": "unknown",
}
# category -> typical (valence, arousal) prototype in 0..1 (for re-picking closest category)
CAT_PROTO = {
    "angry": (0.25, 0.80), "fearful": (0.25, 0.75), "disgusted": (0.25, 0.60), "sad": (0.25, 0.30),
    "happy": (0.80, 0.70), "surprised": (0.60, 0.80), "neutral": (0.50, 0.40),
}


def canon(c) -> str:
    c = str(c or "unknown").lower().replace("<|", "").replace("|>", "").strip()
    return CAT_CANON.get(c, c if c in CAT_PROTO else "unknown")


def polarity_of(cat) -> str:
    return CAT_POLARITY.get(canon(cat), "neu")


# Issue #65/#76: the dims-vs-category override used to flip a confident category label purely on
# dims_polarity()'s own margin (0.35), which only decides the *sign* of val_z, not whether it's
# confident enough to override another signal's category outright. This separate, stricter
# threshold gates the override itself.
DIMS_OVERRIDE_MIN_VAL_Z = 0.55


def dims_polarity(val_z: float, margin: float = 0.35) -> str:
    if val_z <= -margin:
        return "neg"
    if val_z >= margin:
        return "pos"
    return "neu"


def closest_category(pol: str, val_z: float, aro_z: float) -> str:
    cands = [c for c, p in (("angry", "neg"), ("fearful", "neg"), ("disgusted", "neg"), ("sad", "neg"),
                            ("happy", "pos"), ("surprised", "pos"), ("neutral", "neu")) if p == pol]
    # map z (~[-2,2]) to 0..1
    v = max(0.0, min(1.0, 0.5 + val_z / 4.0))
    a = max(0.0, min(1.0, 0.5 + aro_z / 4.0))
    return min(cands, key=lambda c: (CAT_PROTO[c][0] - v) ** 2 + (CAT_PROTO[c][1] - a) ** 2)


def fuse_emotion(votes: dict, lang: str = "ko", low_conf: float = 0.55) -> dict:
    """Fixed-priority fusion. votes keys (all optional):
      sensevoice: {"cat": str, "conf": float}
      emotion2vec: {"cat": str, "conf": float, "top2": [str, str]}
      dims: {"aro_z": float, "dom_z": float, "val_z": float, "arousal": float, "dominance": float, "valence": float}
      scene_text: {"cat": str}   (LLM scene-context label; polarity sanity check only)
      legacy: {"cat": str}       (current superb/audeering category, used by single mode / fallback)
    Returns one final emotion + intensity plus the reason.
    """
    reasons = []
    sv = votes.get("sensevoice") or {}
    e2 = votes.get("emotion2vec") or {}
    dm = votes.get("dims") or {}
    tx = votes.get("scene_text") or {}
    lg = votes.get("legacy") or {}
    sv_native = (lang in SENSEVOICE_LANGS) or lang in ("auto", None)

    # 1. Category owner
    cat, conf, owner = None, 0.0, None
    if sv_native and sv.get("cat") is not None:
        cat, conf, owner = canon(sv["cat"]), float(sv.get("conf", 1.0)), "sensevoice"
        if cat in ("unknown", "other"):
            # v3.5.3: SenseVoice 'unknown' is treated as neutral (it heard speech but no clear emotion)
            reasons.append("sensevoice_unknown_as_neutral")
            cat, conf = "neutral", 0.0
    if cat is None:
        if e2.get("cat") is not None:
            cat, conf, owner = canon(e2["cat"]), float(e2.get("conf", 0.5)), "emotion2vec(no-sensevoice)"
        elif lg.get("cat") is not None:
            cat, conf, owner = canon(lg["cat"]), 0.5, "legacy"
        else:
            cat, conf, owner = "neutral", 0.0, "default"

    # 2. Tie-breaker: emotion2vec only when category confidence is low
    if owner == "sensevoice" and conf < low_conf and e2.get("cat") is not None:
        e2c = canon(e2["cat"])
        top2 = [canon(x) for x in (e2.get("top2") or [])]
        if e2c not in ("unknown", "other") and (cat in ("unknown", "other") or polarity_of(e2c) == polarity_of(cat) or cat in top2):
            if cat in ("unknown", "other"):
                cat = e2c
                reasons.append(f"tiebreak_emotion2vec:{e2c}")
            elif e2c != cat and float(e2.get("conf", 0)) >= conf:
                reasons.append(f"tiebreak_emotion2vec_keeps_polarity:{cat}->{e2c}")
                cat = e2c
        else:
            reasons.append("tiebreak_emotion2vec_rejected")

    # 3. Dims polarity check (dims own valence polarity)
    if dm:
        dp = dims_polarity(float(dm.get("val_z", 0.0)))
        cp = polarity_of(cat)
        if dp != "neu" and cp != "neu" and dp != cp:
            new_cat = closest_category(dp, float(dm.get("val_z", 0.0)), float(dm.get("aro_z", 0.0)))
            _inten_proxy = 0.5 + (0.7 * float(dm.get("aro_z", 0.0)) + 0.3 * float(dm.get("dom_z", 0.0))) / 4.0
            if dp == "pos" and (cat in ("angry", "fearful", "disgusted") or _inten_proxy >= 0.75):
                # v3.5.3: the dims override may never turn an angry / shouting / high-arousal negative line into happy
                reasons.append(f"dims_polarity_override_blocked:{cat}({cp})->{new_cat}({dp})")
            elif owner == "sensevoice" and conf >= low_conf:
                reasons.append(f"dims_polarity_disagree_logged:{cat}({cp}) vs dims({dp}); confident sensevoice kept")
            elif abs(float(dm.get("val_z", 0.0))) < DIMS_OVERRIDE_MIN_VAL_Z:
                reasons.append(f"dims_polarity_override_blocked_low_magnitude:{cat}({cp}) "
                                f"val_z={float(dm.get('val_z', 0.0)):.2f}<{DIMS_OVERRIDE_MIN_VAL_Z}")
            else:
                reasons.append(f"dims_polarity_override:{cat}({cp})->{new_cat}({dp})")
                cat = new_cat
        elif dp != "neu" and cp == "neu" and owner != "sensevoice":
            if abs(float(dm.get("val_z", 0.0))) < DIMS_OVERRIDE_MIN_VAL_Z:
                reasons.append(f"dims_polarity_from_neutral_blocked_low_magnitude:"
                                f"val_z={float(dm.get('val_z', 0.0)):.2f}<{DIMS_OVERRIDE_MIN_VAL_Z}")
            else:
                new_cat = closest_category(dp, float(dm.get("val_z", 0.0)), float(dm.get("aro_z", 0.0)))
                reasons.append(f"dims_polarity_from_neutral:{cat}->{new_cat}")
                cat = new_cat

    # 4. Text/LLM scene context: polarity sanity check only (logged; overrides only if dims unavailable)
    if tx.get("cat") is not None:
        tp = polarity_of(tx["cat"])
        cp = polarity_of(cat)
        if tp != "neu" and cp != "neu" and tp != cp:
            if not dm:
                new_cat = canon(tx["cat"])
                reasons.append(f"scene_polarity_override_no_dims:{cat}->{new_cat}")
                cat = new_cat
            else:
                reasons.append(f"scene_polarity_disagree_logged:{canon(tx['cat'])}({tp}) vs {cat}({cp}); dims kept")
        else:
            reasons.append("scene_polarity_agrees_or_neutral")

    # 5. Intensity from dims (language-agnostic, per-show z-calibrated)
    if dm:
        inten = 0.5 + (0.7 * float(dm.get("aro_z", 0.0)) + 0.3 * float(dm.get("dom_z", 0.0))) / 4.0
        inten = round(max(0.0, min(1.0, inten)), 3)
        inten_src = "wavlm-large-dim(arousal,dominance)"
    else:
        inten = None
        inten_src = "none"
    if not reasons:
        reasons.append("category_owner_accepted")
    return {
        "final_emotion": cat,
        "final_polarity": polarity_of(cat),
        "final_intensity": inten,
        "intensity_source": inten_src,
        "category_owner": owner,
        "fusion_reason": "; ".join(reasons),
        "raw_votes": {"sensevoice": sv or None, "emotion2vec": e2 or None, "dims": dm or None,
                      "scene_text": tx or None, "legacy": lg or None},
    }

WAVLM_LARGE_COS_MIN = 0.82  # recalibrated by the v3.5.2 speaker comparison
