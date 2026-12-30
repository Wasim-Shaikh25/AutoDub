#!/usr/bin/env python3
"""v3.5.3-dev per-line emotion on the line's own character stem.

SenseVoice input: the per-character stem, 16 kHz mono, extended to >= 2 s with the surrounding audio
of the SAME stem. ban_emo_unk=True is requested, but the unconstrained answer (cat_raw) is what says
whether SenseVoice really recognised an emotion. When cat_raw is emo_unknown/unknown, the forced
ban_emo_unk label is not trusted: the category comes from the dimensional model (arousal/valence,
audeering wav2vec2 emotion-dim, stored as wavlm_dims) plus the text/scene-context label, with the
rule that high arousal + negative valence is angry or fearful, never happy.
"""
from __future__ import annotations
import os, re, tempfile
import numpy as np
import soundfile as sf

MIN_SV_S = 2.0
HIGH_AROUSAL = 0.75
NEG_VALENCE = 0.50
POS_VALENCE = 0.65

TEXT_RULES = [
    (r"step aside|get out|shut up|stop it|how dare", "angry"),
    (r"kill(ed|s)? (herself|himself|yourself)|cause of death|died|death|suicide|murder", "sad"),
    (r"what happened|who are you|\?$", "surprised"),
    (r"champagne|cheers|happy birthday|congratulations", "happy"),
]


def text_emotion(text: str) -> str | None:
    t = (text or "").strip().lower()
    for pat, cat in TEXT_RULES:
        if re.search(pat, t):
            return cat
    return None


def context_window(stem: np.ndarray, sr: int, a: float, b: float, min_s: float = MIN_SV_S):
    """Extend [a, b] symmetrically with the same stem's surrounding audio until >= min_s."""
    n = len(stem)
    need = int(round(min_s * sr))
    i0, i1 = max(0, int(round(a * sr))), min(n, int(round(b * sr)))
    while i1 - i0 < need and (i0 > 0 or i1 < n):
        pad = need - (i1 - i0)
        left = min(i0, (pad + 1) // 2)
        i0 -= left
        right = min(n - i1, need - (i1 - i0))
        i1 += right
        if left == 0 and right == 0:
            break
    return stem[i0:i1], i0 / sr, i1 / sr


def sensevoice_on_stem(model, predict_sensevoice, stem, sr, a, b, resample) -> dict:
    w, c0, c1 = context_window(stem, sr, a, b)
    w16 = resample(w, sr, 16000) if sr != 16000 else w
    if w16.ndim > 1:
        w16 = w16.mean(1)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        sf.write(fh.name, w16.astype(np.float32), 16000)
        p = fh.name
    try:
        r = predict_sensevoice(model, p, "ko")
    finally:
        os.unlink(p)
    return {**r, "input": {"sr": 16000, "channels": 1, "context_start": round(c0, 3), "context_end": round(c1, 3),
                           "context_s": round(c1 - c0, 3), "ban_emo_unk": True}}


def decide(sv: dict, dims: dict | None, text: str) -> dict:
    raw = str(sv.get("cat_raw", "unknown")).lower()
    forced = sv.get("cat")
    tx = text_emotion(text)
    votes = {"sensevoice_raw": raw, "sensevoice_ban_emo_unk": forced, "dims": dims, "text_scene": tx}
    if raw not in ("unknown", "emo_unknown", ""):
        return {"emotion": raw, "owner": "sensevoice", "votes": votes,
                "reason": f"SenseVoice unconstrained answer {raw}"}
    if not dims:
        emo = tx or "neutral"
        return {"emotion": emo, "owner": "text_scene", "votes": votes,
                "reason": "SenseVoice raw unknown; no dims; text/scene context" if tx else "SenseVoice raw unknown; no dims; neutral"}
    aro, val, dom = float(dims["arousal"]), float(dims["valence"]), float(dims.get("dominance", 0.5))
    if aro >= HIGH_AROUSAL and val < NEG_VALENCE:
        emo = "angry" if dom >= 0.65 or tx == "angry" else "fearful"
        why = f"high arousal {aro:.2f} + negative valence {val:.2f} -> {emo} (never happy)"
    elif tx == "angry":
        # an imperative shout ("Step aside!") is angry even when the dimensional valence reads positive
        emo, why = "angry", f"text/scene context angry (arousal {aro:.2f}, valence {val:.2f})"
    elif tx in ("fearful", "sad") and val < 0.6 and aro >= 0.7:
        emo = tx
        why = f"text/scene context {tx} with arousal {aro:.2f}, valence {val:.2f}"
    elif aro >= HIGH_AROUSAL and val >= POS_VALENCE:
        emo = "surprised" if tx == "surprised" else "happy"
        why = f"high arousal {aro:.2f} + positive valence {val:.2f} -> {emo}"
    elif tx == "surprised" and aro >= 0.7:
        emo, why = "surprised", f"text/scene context surprised, arousal {aro:.2f}"
    elif val < 0.40:
        emo, why = "sad", f"low valence {val:.2f} -> sad"
    else:
        emo, why = "neutral", f"moderate arousal {aro:.2f}, valence {val:.2f} -> neutral"
    if emo == "happy" and aro >= HIGH_AROUSAL and val < NEG_VALENCE:
        emo = "angry"
    return {"emotion": emo, "owner": "dims+text (SenseVoice raw unknown)", "votes": votes,
            "reason": "SenseVoice raw unknown; forced label '" + str(forced) + "' ignored; " + why}


# ---------------------------------------------------------------- text polarity + topic override
NEGATIVE_WORDS = re.compile(r"\b(kill(ed|s)?|death|died|die|suicide|murder(ed)?|dead|destroy(ed)?|regret|"
                            r"shock(ed)?|accountable|consequences|no way|unacceptable|monster|hit it|"
                            r"never|not acceptable|afraid|scared|cry(ing)?|sorry|lost|pain)\b", re.I)
POSITIVE_WORDS = re.compile(r"\b(champagne|cheers|love you|happy|congratulations|great|thank(s)?|well done)\b", re.I)
TOPIC_WORDS = re.compile(r"\b(kill(ed|s)?|death|died|suicide|murder(ed)?|dead|cause of death|blood|"
                         r"stab|shoot|shot|attack(ed)?|accus\w*|blame[d]?|guilty|culprit)\b", re.I)


def text_polarity(text: str) -> str:
    t = text or ""
    neg = bool(NEGATIVE_WORDS.search(t)) or bool(TOPIC_WORDS.search(t))
    pos = bool(POSITIVE_WORDS.search(t))
    if neg:
        return "neg"
    if pos:
        return "pos"
    return "neu"


def apply_text_override(dec: dict, text: str, source_text: str = "") -> dict:
    """Principled override on top of decide():
    - Negative/sad text polarity or a death/violence/accusation topic can never end up happy.
    - When the dimensional valence and the text polarity disagree, text + scene context wins the
      category; the dims model keeps intensity (arousal).
    Returns the decision with ledger fields emotion_decision / emotion_reason."""
    out = dict(dec)
    full = f"{text or ''} {source_text or ''}".strip()
    pol = text_polarity(full)
    topic = bool(TOPIC_WORDS.search(full))
    tx = text_emotion(text) or text_emotion(full)
    dims = (dec.get("votes") or {}).get("dims") or {}
    val = dims.get("valence")
    dims_pol = None
    if val is not None:
        dims_pol = "neg" if float(val) < NEG_VALENCE else ("pos" if float(val) >= POS_VALENCE else "neu")
    emo = dec["emotion"]
    reasons = [dec.get("reason", "")]
    disagree = (pol == "neg" and dims_pol == "pos") or (pol == "pos" and dims_pol == "neg")
    if disagree:
        if pol == "neg":
            new = tx if tx in ("angry", "fearful", "sad") else ("surprised" if tx == "surprised" else "sad")
        else:
            new = tx if tx in ("happy", "surprised") else "happy"
        reasons.append(f"dims valence {float(val):.2f} ({dims_pol}) disagrees with text polarity {pol}: "
                       f"text+scene context wins category {emo}->{new}; dims keep intensity")
        emo = new
    if (pol == "neg" or topic) and emo == "happy":
        new = tx if tx in ("angry", "fearful", "sad", "surprised") else "sad"
        reasons.append(f"{'death/violence/accusation topic' if topic else 'negative text polarity'} can never be happy: happy->{new}")
        emo = new
    if topic and emo in ("angry", "fearful") and tx not in ("angry", "fearful"):
        # a death/violence topic stated as a question or statement (not a threat) is sad/shocked, not angry
        reasons.append(f"death/violence/accusation topic without angry wording: {emo}->sad; dims keep intensity")
        emo = "sad"
    if topic and emo in ("happy", "neutral"):
        reasons.append("topic guard")
        emo = "sad"
    out["emotion"] = emo
    out["text_polarity"] = pol
    out["topic_death_violence_accusation"] = topic
    out["dims_polarity"] = dims_pol
    out["intensity_owner"] = "dims_arousal" if dims else None
    out["intensity"] = dims.get("arousal")
    out["ledger_emotion_decision"] = emo
    out["ledger_emotion_reason"] = "; ".join(r for r in reasons if r)
    return out


KOREAN_DEATH = re.compile(r"자살|사망|죽었|죽은|죽음|살해")


def pipeline_emotion(sv: dict, dims: dict | None, text: str, source_text: str = "",
                     neighbors: list[dict] | None = None) -> dict:
    """Same decision as the offline analysis, plus nearby-scene context, for use before ledger freeze."""
    source_text = source_text or ""
    decision_text = text or ""
    if KOREAN_DEATH.search(source_text) and not TOPIC_WORDS.search(decision_text):
        decision_text = (decision_text + " death").strip()
    dec = apply_text_override(decide(sv or {"cat_raw": "unknown"}, dims, decision_text), decision_text, source_text)
    emo = dec["emotion"]
    d = dims or {}
    negative_audio = float(d.get("valence", 0.5)) < NEG_VALENCE
    death_neighbors = [n for n in (neighbors or [])
                       if TOPIC_WORDS.search(str(n.get("text", ""))) or KOREAN_DEATH.search(str(n.get("source_text", "")))]
    own_tx = text_emotion(decision_text)
    context = ""
    if death_neighbors and negative_audio and own_tx not in ("angry",) and emo in ("angry", "fearful", "happy", "neutral"):
        context = "; nearby death-topic line(s) " + ", ".join(str(n["dialogue_id"]) for n in death_neighbors)
        context += f" with negative audio valence: {emo}->sad"
        emo = "sad"
    if emo in ("happy", "laughing") and (dec["text_polarity"] == "neg" or dec["topic_death_violence_accusation"]):
        context += f"; negative or death-topic text can never be {emo}: {emo}->sad"
        emo = "sad"
    dec["emotion"] = dec["ledger_emotion_decision"] = emo
    dec["ledger_emotion_reason"] += context
    return dec
