from pathlib import Path
p=Path('code/v353_char_stems.py'); s=p.read_text()
fn = '''

MIN_STEM_SPEECH_S = 0.5     # stems with less speech than this are fragments


def prune_fragment_stems(res: dict, sr: int, embed_fn=None, min_s: float = MIN_STEM_SPEECH_S, log=print) -> dict:
    """Stems holding < min_s of speech are fragments (e.g. party char_03 = 0.1 s). Merge each into the
    nearest character in time when that character's fingerprint agrees (cos >= 0.60) or the fragment is
    too short to fingerprint (< 0.3 s); otherwise drop it (audio returns to no stem -> logged)."""
    stems, segments = res["stems"], res["segments"]
    fps = res.get("fingerprints") or {}
    def speech(ch):
        return sum(sg["end"] - sg["start"] for sg in segments[ch])
    frag_log = []
    frags = [ch for ch in stems if speech(ch) < min_s]
    keep = [ch for ch in stems if speech(ch) >= min_s]
    for f in frags:
        fsegs = segments[f]
        if not keep:
            frag_log.append({"stem": f, "speech_s": round(speech(f), 3), "action": "kept (no other stem)"})
            continue
        def dist(ch):
            return min(min(abs(a["start"] - b["end"]), abs(b["start"] - a["end"]),
                           0.0 if fx._overlap(a["start"], a["end"], b["start"], b["end"]) > 0 else 9e9)
                       for a in fsegs for b in segments[ch])
        near = min(keep, key=dist)
        cos = None
        if embed_fn is not None and speech(f) >= 0.3 and f in fps and near in fps:
            cos = fx.cosine(fps[f], fps[near])
        if cos is not None and cos < 0.60:
            action = "dropped"
        else:
            action = "merged_into_" + near
            stems[near] = stems[near] + stems[f]
            for sg in fsegs:
                sg = dict(sg); sg["merged_from_fragment"] = f
                segments[near].append(sg)
            segments[near].sort(key=lambda x: x["start"])
        if action == "dropped":
            pass
        stems.pop(f); segments.pop(f); fps.pop(f, None)
        frag_log.append({"stem": f, "speech_s": round(speech_before := sum(sg["end"] - sg["start"] for sg in fsegs), 3),
                         "nearest": near, "gap_s": round(dist(near), 3), "cos": None if cos is None else round(cos, 3),
                         "action": action})
        log(f"[STEMS] fragment {f}: {action}")
    # rename sequentially
    names = {c: f"char_{i+1:02d}" for i, c in enumerate(sorted(stems))}
    res["stems"] = {names[c]: stems[c] for c in stems}
    res["segments"] = {names[c]: segments[c] for c in segments}
    if fps:
        res["fingerprints"] = {names[c]: fps[c] for c in fps if c in stems}
    for o in res.get("overlaps", []):
        for st_ in o.get("streams", []):
            a = st_.get("assigned")
    res["fragment_log"] = frag_log
    res["rename_after_prune"] = names
    return res
'''
anchor = "\n\n# ------------------------------------------------------------------ per-stem analysis"
assert anchor in s
s = s.replace(anchor, fn + anchor, 1)

# age inheritance in analysis
old = '''    out = {}
    for ch, stem in res["stems"].items():
        rows = []'''
new = '''    out = {}
    for ch, stem in res["stems"].items():
        rows = []'''
assert old in s
old2 = '''        f0s = [r["f0_hz"] for r in rows if r["f0_hz"]]
        genders = [r["gender"] for r in rows if r["gender"] in ("M", "F")]'''
new2 = '''        # Age on separated streams is not trusted: libri2mix output makes the age/gender model say
        # "child" (child_prob up to 0.99) although the same speaker's clean audio says adult.
        # Inherit age from this character's clean (single-speaker) segments.
        clean = [r for r in rows if r.get("source") == "single" and r.get("age_years") is not None
                 and float(r.get("child_prob") or 0) < 0.5]
        clean_age = float(np.median([r["age_years"] for r in clean])) if clean else None
        clean_child = float(np.median([float(r.get("child_prob") or 0) for r in clean])) if clean else None
        for r in rows:
            r["age_years_raw"] = r.get("age_years")
            r["child_prob_raw"] = r.get("child_prob")
            r["w2v_gender_raw"] = r.get("w2v_gender")
            if r.get("source") in ("separated", "overlap_unseparated"):
                if clean_age is not None:
                    r["age_years"] = round(clean_age, 1)
                    r["child_prob"] = round(clean_child, 3)
                    r["age_source"] = "inherited_from_clean_segments"
                else:
                    r["age_years"] = None
                    r["age_source"] = "untrusted_separated_no_clean_segments"
                if r.get("w2v_gender") == "child":
                    # gender from pitch + male/female probabilities only (child label is the artefact)
                    mp, fp_ = float(r.get("male_prob") or 0), float(r.get("female_prob") or 0)
                    if r["f0_hz"] is not None:
                        r["gender"] = "F" if r["f0_hz"] >= 175.0 else "M"
                    else:
                        r["gender"] = "F" if fp_ >= mp else "M"
                    r["gender_why"] = "separated_stream_child_label_ignored"
            else:
                r["age_source"] = "measured"
        f0s = [r["f0_hz"] for r in rows if r["f0_hz"]]
        genders = [r["gender"] for r in rows if r["gender"] in ("M", "F")]'''
assert old2 in s
s = s.replace(old2, new2, 1)
old3 = '''                   "gender": max(set(genders), key=genders.count) if genders else "U",
                   "speech_s": round(sum(r["end"] - r["start"] for r in rows), 2)}'''
new3 = '''                   "gender": max(set(genders), key=genders.count) if genders else "U",
                   "age_years": round(clean_age, 1) if clean_age is not None else None,
                   "age_band": ("child" if (clean_age is not None and clean_age < 13) else "adult") if clean_age is not None else "adult",
                   "speech_s": round(sum(r["end"] - r["start"] for r in rows), 2)}'''
assert old3 in s
s = s.replace(old3, new3, 1)
p.write_text(s)
print("ok")
