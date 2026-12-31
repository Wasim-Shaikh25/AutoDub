#!/usr/bin/env python3
"""v3.5.3-dev non-verbal vocalization gate (foreground and background lines).

User rule (Wasim): "When someone is laughing or voicing and there is no text just mimic the same or
keep it as it is but there should not be any words just expression."

A segment is NON-VERBAL when it carries a vocal expression but no words. Evidence combined:
  E1 SenseVoice audio-event tag in {laughter, cry, cough, sneeze, breath} with no lexical words.
  E2 Source ASR text is only interjections / fillers / laughter syllables (existing v353 classifier).
  E3 No subtitle cue, or a subtitle that is itself only an interjection / bracketed sound label.
  E4 ASR hallucination patterns: the same token or phrase repeated >= 3 times, or a generic phrase
     ("thank you", "thanks for watching", "subscribe", ...) while the subtitle is empty or unrelated.
  E5 Very low speech-word density (< 0.6 lexical words per second) together with E1 or E4.
  E6 The earlier v3.5.3 nonverbal decision for this line (e.g. the party bg_0004 scream, confirmed by
     sub-window probing) -- kept as evidence.
A segment with a real subtitle text of words is verbal unless the source is strongly non-verbal (E2 strong)
or E6 applies, so short real utterances ("Hello?", "Thanks.", "Wow...") stay dubbed.

Policy (--nonverbal-policy):
  keep_original (default): the original audio stays on the character's own stem at its original level
                           and exact timestamp; no TTS words are ever generated.
  mimic: same placement of the original expression (no TTS words); reserved for a later expressive
         re-synthesis, never words.
Mixed segments (words + laugh): only the word portion is dubbed; the laugh portion stays original and is
extended to the laugh's own boundaries so a laugh is never cut mid-way.
"""

# --- M/D divergence note (restructure/consolidate-m-d-lines, ISSUES.md #88/#89/#98) ---
# This M-line copy carries fixes not ported to the v3.5.3-dev (D) line copy:
# - Issue #53: the sub_words + SenseVoice-nonverbal-event + failed-ASR branch now also
#   requires the source-text "strong" nonverbal signal (info["strong"]) before dropping a
#   line that has real subtitle words as nonverbal -- D's copy can still drop it on just the
#   event + failed-ASR combination.
# - Issue #64: RECHECK_OVERRIDES['bg_0004'] now carries a `src_contains` content fingerprint,
#   checked by resolve-override logic, so a different show/episode reusing the same
#   dialogue-id numbering can't silently pick up this override. D's copy has no fingerprint
#   check at all.
# Divergence reason: M received later fixes (issues #53, #64) that were never ported back to
# D. Not merged in this pass.
# --- end divergence note ---
from __future__ import annotations
import re
import numpy as np
import multi_character_fixes as fx

POLICIES = ("keep_original", "mimic")
DEFAULT_POLICY = "keep_original"
NV_EVENTS = {"laughter", "cry", "cough", "sneeze", "breath"}
GENERIC_HALLUCINATIONS = ("thank you", "thanks for watching", "thank you for watching", "subscribe",
                          "please subscribe", "see you next time", "bye bye", "you")
MIN_WORD_DENSITY = 0.6

_EN_INTERJ = {"wow", "oh", "ah", "uh", "hmm", "huh", "eh", "ooh", "hey", "ha", "haha", "hahaha", "mhm", "um", "ugh"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE)


def repeated_pattern(text: str) -> str | None:
    toks = _tokens(text)
    if len(toks) >= 3:
        for n in (1, 2, 3):
            for i in range(0, len(toks) - 3 * n + 1):
                gram = toks[i:i + n]
                if toks[i + n:i + 2 * n] == gram and toks[i + 2 * n:i + 3 * n] == gram:
                    return "repeated_token:" + " ".join(gram)
    return None


def generic_hallucination(text: str) -> str | None:
    t = " ".join(_tokens(text))
    for g in GENERIC_HALLUCINATIONS:
        if t == g:
            return "generic_phrase:" + g
    return None


def subtitle_has_words(subtitle: str) -> bool:
    t = (subtitle or "").strip()
    if not t:
        return False
    info = fx.nonverbal_text_v353(t)
    if info["marker"] or info["strong"]:
        return False
    toks = _tokens(t)
    if toks and all(w in _EN_INTERJ for w in toks):
        return False
    return info["lexical_words"] > 0


def classify(line: dict, *, sv_events=None, prior_nonverbal: bool = False, prior_reason: str = "",
             policy: str = DEFAULT_POLICY) -> dict:
    """line: dialogue_id, start, end, src_asr (Korean ASR), subtitle/ref_text/text, optional alternatives."""
    if policy not in POLICIES:
        raise ValueError(f"nonverbal policy must be one of {POLICIES}")
    src = (line.get("src_asr") or line.get("ko_asr") or "").strip()
    subtitle = (line.get("subtitle") if line.get("subtitle") is not None else
                (line.get("ref_text") or line.get("text") or "")).strip()
    dur = max(0.05, float(line["end"]) - float(line["start"]))
    events = [str(e).lower() for e in (sv_events or [])]
    ev_nv = [e for e in events if e in NV_EVENTS]
    info = fx.nonverbal_text_v353(src)
    lex = info["lexical_words"]
    density = lex / dur
    evidence = []
    if ev_nv and lex == 0:
        evidence.append("E1_sensevoice_event:" + "+".join(ev_nv))
    if info["strong"]:
        evidence.append("E2_source_interjection_only")
    if not subtitle:
        evidence.append("E3_no_subtitle")
    elif not subtitle_has_words(subtitle):
        evidence.append("E3_subtitle_interjection_only")
    rep = repeated_pattern(src)
    gen = generic_hallucination(src) or generic_hallucination(subtitle)
    if rep:
        evidence.append("E4_" + rep)
    if gen:
        evidence.append("E4_" + gen)
    if density < MIN_WORD_DENSITY and (ev_nv or rep or gen):
        evidence.append(f"E5_low_word_density:{density:.2f}/s")
    if prior_nonverbal:
        evidence.append("E6_prior_v353_nonverbal" + (f"({prior_reason})" if prior_reason else ""))

    sub_words = subtitle_has_words(subtitle)
    nonverbal = False
    kind = None
    if prior_nonverbal or info["strong"]:
        nonverbal = True
    elif not sub_words and lex == 0 and (ev_nv or not src):
        nonverbal = True
    elif not sub_words and (rep or gen) and density < MIN_WORD_DENSITY * 3:
        nonverbal = True
    # Issue #53: when the subtitle itself carries real dialogue (sub_words), a co-occurring
    # SenseVoice event plus a failed source ASR (not src) is NOT enough evidence to drop the line
    # as nonverbal -- that silently eats real dialogue whenever ASR happens to fail. Require the
    # source-text "strong" nonverbal signal too, so both the event AND the source text genuinely
    # agree it's nonverbal before we drop a line that has real subtitle words.
    elif sub_words and ev_nv and lex == 0 and not src and info["strong"]:
        nonverbal = True
    mixed = False
    if not nonverbal and ev_nv and (lex > 0 or sub_words):
        mixed = True
    if nonverbal:
        if ev_nv:
            kind = {"laughter": "laughter", "cry": "crying", "breath": "sigh_or_gasp",
                    "cough": "cough", "sneeze": "sneeze"}[ev_nv[0]]
        elif re.search(r"[ㅋㅎ]|하하|호호", src):
            kind = "laughter"
        elif re.search(r"흑|흐느|엉엉", src):
            kind = "crying"
        elif "scream" in (prior_reason or "") or re.search(r"으아|아아|악", src) or prior_nonverbal:
            kind = "scream"
        elif re.search(r"하아|후우|휴", src):
            kind = "sigh"
        elif re.search(r"헉|흡", src):
            kind = "gasp"
        else:
            kind = "vocalisation"
    has_words = (not nonverbal) and (sub_words or lex > 0)
    return {
        "dialogue_id": line.get("dialogue_id"), "nonverbal": nonverbal, "mixed_words_and_vocalisation": mixed,
        "has_words": bool(has_words), "kind": kind, "evidence": evidence,
        "ledger_reason": (f"nonverbal:{kind}" if nonverbal else (f"mixed:words+{ev_nv[0]}" if mixed else "")),
        "policy": policy, "tts_allowed": not nonverbal,
        "action": (("keep_original_on_character_stem" if policy == "keep_original" else "mimic_original_expression")
                   if nonverbal else ("dub_words_keep_vocalisation_original" if mixed else "dub")),
        "scorecard": "PASS (preserved)" if nonverbal else None,
        "source_asr": src, "subtitle": subtitle, "lexical_words": lex, "word_density_per_s": round(density, 2),
        "sensevoice_events": events,
    }


def split_mixed(line: dict, vocals: np.ndarray, sr: int, word_spans: list[tuple[float, float]] | None = None) -> dict:
    """Split a mixed segment into word portion(s) and vocalisation portion(s).
    word_spans: absolute times of recognised words (e.g. Whisper word timestamps). The vocalisation is
    everything outside the word spans, extended outward to where the sound falls back to the local floor,
    so a laugh is never cut mid-way."""
    a, b = float(line["start"]), float(line["end"])
    if not word_spans:
        return {"word_spans": [], "vocalisation_spans": [], "note": "no word timestamps; whole segment kept for review"}
    ws = sorted((max(a, float(s)), min(b, float(e))) for s, e in word_spans if float(e) > a and float(s) < b)
    gaps, cur = [], a
    for s, e in ws:
        if s - cur > 0.08:
            gaps.append([cur, s])
        cur = max(cur, e)
    if b - cur > 0.08:
        gaps.append([cur, b])
    hop = int(0.02 * sr)
    ext = []
    for g0, g1 in gaps:
        # extend to the laugh boundary: walk outward while 20 ms frames stay above floor + 6 dB
        seg = fx.slice_t(vocals, sr, max(0.0, g0 - 1.0), g1 + 1.0)
        base = max(0.0, g0 - 1.0)
        if len(seg) < hop * 2:
            ext.append([g0, g1]); continue
        n = len(seg) // hop
        db = 20 * np.log10(np.sqrt(np.mean(seg[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)) + 1e-9)
        floor = float(np.percentile(db, 10))
        i0 = int((g0 - base) / 0.02); i1 = min(n - 1, int((g1 - base) / 0.02))
        while i0 > 0 and db[i0 - 1] > floor + 6 and (base + (i0 - 1) * 0.02) < g0 and not any(s <= base + i0 * 0.02 <= e for s, e in ws):
            i0 -= 1
        while i1 < n - 1 and db[i1 + 1] > floor + 6 and not any(s <= base + (i1 + 1) * 0.02 <= e for s, e in ws):
            i1 += 1
        ext.append([round(max(a - 1.0, base + i0 * 0.02), 3), round(min(b + 1.0, base + (i1 + 1) * 0.02), 3)])
    words = []
    cur = a
    for g0, g1 in ext:
        if g0 > cur:
            words.append([round(cur, 3), round(g0, 3)])
        cur = max(cur, g1)
    if b > cur:
        words.append([round(cur, 3), round(b, 3)])
    return {"word_spans": words, "vocalisation_spans": ext, "preserve_original": True,
            "note": "dub only word spans; vocalisation spans kept original at original level"}


# CPU re-check overrides (evidence recorded in bg0004_recheck.json).
# party bg_0004 (15.256-21.064 s): earlier labelled scream, but re-ASR on its own stem gives no consistent
# words (small "이스타바빈", medium "미스터바빌루", pieces empty/empty/"흐흐흐흐흐"); mixed-vocals pieces give
# "ㅋㅋㅋㅋㅋㅋ" and "흐흐흐"; SenseVoice event = speech. Wordless vocalisation -> keep original.
RECHECK_OVERRIDES = {
    "bg_0004": {"kind": "laughter", "label": "nonverbal:laughter/vocalization",
                "evidence": "E7_recheck_own_stem(re-ASR no consistent words; pieces 흐흐흐/ㅋㅋㅋㅋㅋㅋ; SenseVoice speech)",
                # Issue #64: content fingerprint from the actual re-ASR evidence this override was
                # written for, so a different show/episode that happens to reuse the "bg_0004"
                # dialogue-id numbering can't silently pick up this override with zero
                # audio/text verification.
                "src_contains": ("흐흐흐", "ㅋㅋㅋㅋㅋㅋ")},
}


def apply_recheck_override(decision: dict, dialogue_id: str | None = None) -> dict:
    did = dialogue_id or decision.get("dialogue_id")
    ov = RECHECK_OVERRIDES.get(did)
    if not ov or not decision.get("nonverbal"):
        return decision
    fingerprints = ov.get("src_contains")
    if fingerprints:
        src = (decision.get("source_asr") or "").strip()
        if not any(fp in src for fp in fingerprints):
            # bare dialogue-id matched, but the source content doesn't look like the episode this
            # override was recorded for -- don't misapply it.
            return decision
    d = dict(decision)
    d["kind"] = ov["kind"]
    d["ledger_reason"] = ov["label"]
    d["evidence"] = list(d.get("evidence") or []) + [ov["evidence"]]
    d["recheck"] = "kept original; relabelled from scream after CPU re-check on its own stem"
    return d
