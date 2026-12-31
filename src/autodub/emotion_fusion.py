"""Multi-model priority-chain emotion fusion.

Ported from the deleted ``layer_pipeline`` tree's ``v3.x/v3.5.3/emotion_fusion.py`` (ISSUES.md items
65/76), per the unification plan's section 1.6. That module's ``fuse_emotion()`` combines up to
four independent per-line emotion signals under a fixed priority order, rather than averaging or
letting any one signal silently clobber another:

* SenseVoice owns the discrete CATEGORY label, for languages it supports natively.
* emotion2vec is a TIE-BREAKER only, used when the category signal's own confidence is low.
* WavLM-dims (arousal/dominance/valence) owns INTENSITY, and may override category polarity, but
  only past a confidence-gated threshold (``DIMS_OVERRIDE_MIN_VAL_Z``, the item 65/76 fix: a
  previous version let a low-magnitude valence z-score silently flip a confident category label).
* Text/LLM scene context is a polarity sanity check only, never an outright override when an
  acoustic-dims vote already disagreed.

**What this module is not.** This is a port of the fusion *architecture* (the priority chain and
its confidence gates), not a replacement for :mod:`autodub.emotion`. ``autodub.emotion``'s
15-label taxonomy (:data:`autodub.emotion.EMOTIONS`) is already wired to this repo's actual TTS
backends (``chatterbox``'s exaggeration/cfg-weight table, IndexTTS2's 8-dim emotion vector) via
:func:`autodub.emotion.classify_line_emotion`, which this module does not touch or call. Nothing
in Phase C wires :func:`fuse_emotion` into the pipeline; that is explicitly Phase D's job ("wire
everything from Phases A-C into pipeline.py's stage sequence end-to-end"), once real
SenseVoice/emotion2vec/WavLM-dims model adapters exist in this repo (see
:mod:`autodub.audio.emotion_dims` for the one acoustic model Phase C does add).

**Why this lives at ``src/autodub/emotion_fusion.py`` and not a ``src/autodub/emotion/`` package**
(a genuine deviation from the unification plan's literal section 2 tree diagram, flagged here
rather than silently "fixed"): the plan's diagram lists both ``emotion.py`` (unchanged) and a new
``emotion/fusion.py`` as siblings under ``src/autodub/``. That is not something Python's import
system can represent -- a module and a package cannot share one name in the same parent package.
``src/autodub/emotion.py`` is imported as a flat module from well over a dozen call sites across
``stages/``, ``translate/`` and ``tts/`` (confirmed by grep); renaming it into a package to make
room for the literal ``emotion/`` layout would touch all of those sites for no functional reason
and risks real breakage for a purely cosmetic path change. The conservative choice made here is a
new, flat, sibling module instead -- same tree position in spirit (next to ``emotion.py``,
clearly the fusion counterpart to it), zero changes to any existing import.

**Taxonomy reconciliation (the "explicit alias/normalization mapping" the plan calls for).**
Despite the plan's own correct warning that ``src/autodub.emotion.EMOTIONS`` and layer_pipeline's
label set are not the same list (e.g. "sarcastic"/"determined"/"playful" vs.
"pleading"/"laughing"/"sighing"), that mismatch turns out to belong to a *different*
layer_pipeline module than this one: layer_pipeline's fuller 16-item ``EMOTION_TAXONOMY`` (used by
its scene-level LLM classifier and non-verbal gate, both Phase D scope) is not the domain
``fuse_emotion()`` itself actually returns. ``fuse_emotion()``'s real output category domain is
the plain 7-category SER set its three acoustic/category models operate over -- ``angry``,
``happy``, ``neutral``, ``sad``, ``fearful``, ``disgusted``, ``surprised`` -- plus the sentinels
``other``/``unknown``. Every one of those 7 real categories is already an identical, identity
member of :data:`autodub.emotion.EMOTIONS`; only ``other``/``unknown`` have no autodub equivalent.
:func:`autodub.emotion.normalize_emotion` already falls back unmapped strings to ``"neutral"``, so
mapping ``fuse_emotion()``'s output through it (see :func:`to_autodub_emotion` below) is a
faithful, already-existing normalization, not a new ad-hoc table -- this is intentional reuse, not
an oversight. The plan's own cited mismatch examples remain real and relevant for whoever picks up
Phase D's scene-level/non-verbal taxonomy work; they just do not apply to this module.
"""

from __future__ import annotations

from autodub.emotion import normalize_emotion

SENSEVOICE_LANGS = {"zh", "en", "yue", "ja", "ko"}
EMOTION_CHOICES = ["auto", "wavlm-large-dim", "sensevoice", "emotion2vec", "audeering"]
SPEAKER_CHOICES = ["auto", "wavlm-base-plus-sv", "wavlm-large"]
FUSION_CHOICES = ["auto", "single"]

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

# Issue #65/#76: the dims-vs-category override used to flip a confident category label purely on
# dims_polarity()'s own margin (0.35), which only decides the *sign* of val_z, not whether it's
# confident enough to override another signal's category outright. This separate, stricter
# threshold gates the override itself. Kept as a DISTINCT constant from dims_polarity()'s own
# `margin` parameter below -- collapsing the two back into one threshold silently reintroduces
# the item 65/76 bug this fix was for (see the unification plan's section 1.6 risk note).
DIMS_OVERRIDE_MIN_VAL_Z = 0.55

# NOT YET RECALIBRATED (same caveat as audio/voice_identity.py's voice_identity_match_cos):
# calibrated against layer_pipeline's specific WavLM-large model and specific show data. Kept
# here only as a ported reference constant; no code in this repo currently consumes it, since no
# real WavLM speaker-verification model wrapper exists here yet.
WAVLM_LARGE_COS_MIN = 0.82


def canon(cat) -> str:
    c = str(cat or "unknown").lower().replace("<|", "").replace("|>", "").strip()
    return CAT_CANON.get(c, c if c in CAT_PROTO else "unknown")


def polarity_of(cat) -> str:
    return CAT_POLARITY.get(canon(cat), "neu")


def dims_polarity(val_z: float, margin: float = 0.35) -> str:
    """Decide the SIGN of a WavLM-dims valence z-score. `margin` is a separate, looser threshold
    from DIMS_OVERRIDE_MIN_VAL_Z above -- this one only picks pos/neg/neu, it does not by itself
    decide whether that polarity is confident enough to override another signal's category."""
    if val_z <= -margin:
        return "neg"
    if val_z >= margin:
        return "pos"
    return "neu"


def closest_category(pol: str, val_z: float, aro_z: float) -> str:
    cands = [c for c, p in (("angry", "neg"), ("fearful", "neg"), ("disgusted", "neg"), ("sad", "neg"),
                            ("happy", "pos"), ("surprised", "pos"), ("neutral", "neu")) if p == pol]
    v = max(0.0, min(1.0, 0.5 + val_z / 4.0))
    a = max(0.0, min(1.0, 0.5 + aro_z / 4.0))
    return min(cands, key=lambda c: (CAT_PROTO[c][0] - v) ** 2 + (CAT_PROTO[c][1] - a) ** 2)


def to_autodub_emotion(fused_category: str) -> str:
    """Map fuse_emotion()'s canonical category output onto autodub.emotion.EMOTIONS.

    Every real category fuse_emotion can return (angry/happy/neutral/sad/fearful/disgusted/
    surprised) is already an identical member of EMOTIONS; this just routes the sentinels
    (other/unknown) and anything else unrecognized through the existing normalize_emotion()
    fallback to "neutral", rather than inventing a second, parallel fallback rule.
    """
    return normalize_emotion(canon(fused_category))


def fuse_emotion(votes: dict, lang: str = "ko", low_conf: float = 0.55) -> dict:
    """Fixed-priority fusion, ported verbatim (semantics unchanged) from
    ``v3.x/v3.5.3/emotion_fusion.py:fuse_emotion``. ``votes`` keys (all optional):

      sensevoice: {"cat": str, "conf": float}
      emotion2vec: {"cat": str, "conf": float, "top2": [str, str]}
      dims: {"aro_z": float, "dom_z": float, "val_z": float, "arousal": float, "dominance": float, "valence": float}
      scene_text: {"cat": str}   (LLM scene-context label; polarity sanity check only)
      legacy: {"cat": str}       (fallback single-model category, used when no SenseVoice/emotion2vec)

    Returns one final emotion + intensity plus the reason, with `raw_votes` echoed back for
    audit/ledger purposes. See `to_autodub_emotion()` to map `final_emotion` onto this repo's own
    taxonomy.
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


__all__ = [
    "SENSEVOICE_LANGS",
    "EMOTION_CHOICES",
    "SPEAKER_CHOICES",
    "FUSION_CHOICES",
    "CAT_POLARITY",
    "CAT_CANON",
    "CAT_PROTO",
    "DIMS_OVERRIDE_MIN_VAL_Z",
    "WAVLM_LARGE_COS_MIN",
    "canon",
    "polarity_of",
    "dims_polarity",
    "closest_category",
    "to_autodub_emotion",
    "fuse_emotion",
]
