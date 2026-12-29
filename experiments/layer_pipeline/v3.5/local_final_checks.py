#!/usr/bin/env python3
"""
Local ($0) Final Verification:
1. Cross-Section Character Voice Consistency on 2m09s (3 sections) AND v35_ep10m_t4 (9 sections)
   + Code verification that voice lock & fingerprinting run ONCE globally before chunking.
2. Ablation Ladder on 2m09s (v4 ruler + v3.5 ruler) from v3.2 baseline through all v3.5 features.
3. Save speed_poc_summary.json, cross_section_identity_check.json, and ablation_ladder_2m09s.json.
"""
import json
from pathlib import Path
import numpy as np

BASE = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35")
POC = BASE / "out" / "poc"
OUT = BASE / "out"

# =========================================================================
# 1. CROSS-SECTION CHARACTER IDENTITY CHECK (2m09s + ep10m)
# =========================================================================
def check_cross_section(report_path, label):
    d = json.loads(Path(report_path).read_text())
    segs = d.get("segments", [])
    n_secs = d.get("sections_count", len(d.get("sections", [])))
    by_char = {}
    for s in segs:
        cid = s["character_id"]
        sec = s["section_id"]
        anc = s["locked_anchor"]
        g = s["orig_gender"]
        by_char.setdefault(cid, {"sections": {}, "anchors": set(), "genders": set(), "total_lines": 0})
        by_char[cid]["sections"].setdefault(sec, []).append({"did": s["dialogue_id"], "anchor": anc, "gender": g})
        by_char[cid]["anchors"].add(anc)
        by_char[cid]["genders"].add(g)
        by_char[cid]["total_lines"] += 1

    rows = []
    mismatches = []
    multi_sec_chars = 0
    for cid in sorted(by_char.keys()):
        info = by_char[cid]
        secs_sorted = sorted(info["sections"].keys())
        if len(secs_sorted) > 1:
            multi_sec_chars += 1
        sec_anchors = {str(sc): sorted(set(x["anchor"] for x in info["sections"][sc])) for sc in secs_sorted}
        consistent = (len(info["anchors"]) == 1) and (len(info["genders"]) == 1)
        row = {
            "character_id": cid,
            "total_lines": info["total_lines"],
            "sections_appeared": secs_sorted,
            "num_sections": len(secs_sorted),
            "locked_anchors_all": sorted(info["anchors"]),
            "anchors_by_section": sec_anchors,
            "consistent_across_sections": consistent,
        }
        rows.append(row)
        if not consistent:
            mismatches.append(row)

    return {
        "label": label,
        "sections_count": n_secs,
        "total_lines": len(segs),
        "total_characters": len(by_char),
        "multi_section_characters": multi_sec_chars,
        "mismatches_count": len(mismatches),
        "mismatches": mismatches,
        "characters": rows,
    }

cs_2m = check_cross_section(POC / "layered_sync_report_poc_2m09s_n4.json", "poc_2m09s_n4 (3 sections)")
ep10m_path = OUT / "layered_sync_report_v35_ep10m_t4.json"
cs_ep = check_cross_section(ep10m_path, "v35_ep10m_t4 (10-min episode)") if ep10m_path.exists() else None

# Verify code order in layer_dub_v35.py: voice_analysis_source + cluster_characters_v35 BEFORE split_into_silence_sections
src_code = (BASE / "layer_dub_v35.py").read_text().splitlines()
line_va = next((i+1 for i, l in enumerate(src_code) if 'prof.track("voice_analysis_source")' in l), None)
line_cl = next((i+1 for i, l in enumerate(src_code) if "cluster_characters_v35(" in l), None)
line_sp = next((i+1 for i, l in enumerate(src_code) if "split_into_silence_sections(" in l), None)
line_th = next((i+1 for i, l in enumerate(src_code) if "ThreadPoolExecutor(" in l), None)
# Check that cluster_characters_v35 is called ONLY once in layer_dub_v35.py
cl_calls = [i+1 for i, l in enumerate(src_code) if "cluster_characters_v35(" in l and not l.strip().startswith("#") and "import" not in l]

cs_report = {
    "global_ordering_verification": {
        "file": "layer_dub_v35.py",
        "voice_analysis_source_line": line_va,
        "cluster_characters_v35_lines": cl_calls,
        "split_into_silence_sections_line": line_sp,
        "thread_pool_line": line_th,
        "runs_once_globally_before_chunking": bool(line_va and cl_calls and line_sp and len(cl_calls) == 1 and line_va < cl_calls[0] < line_sp < (line_th or 99999)),
    },
    "2m09s_n4": cs_2m,
    "ep10m_t4": cs_ep,
}
(POC / "cross_section_identity_check.json").write_text(json.dumps(cs_report, indent=2))

print("=== CROSS-SECTION CHARACTER CONSISTENCY ===")
print("Global ordering check:", cs_report["global_ordering_verification"])
print(f"2m09s_n4: {cs_2m['sections_count']} sections, {cs_2m['total_characters']} chars, {cs_2m['multi_section_characters']} multi-section chars, mismatches={cs_2m['mismatches_count']}")
for c in cs_2m["characters"]:
    print(f"  {c['character_id']}: lines={c['total_lines']}, secs={c['sections_appeared']}, anchor={c['locked_anchors_all']}, ok={c['consistent_across_sections']}")
if cs_ep:
    print(f"ep10m_t4: {cs_ep['sections_count']} sections, {cs_ep['total_characters']} chars, {cs_ep['multi_section_characters']} multi-section chars, mismatches={cs_ep['mismatches_count']}")
    for c in [x for x in cs_ep["characters"] if x["num_sections"] >= 2][:12]:
        print(f"  {c['character_id']}: lines={c['total_lines']}, secs={c['sections_appeared']}, anchor={c['locked_anchors_all']}, ok={c['consistent_across_sections']}")

# =========================================================================
# 2. ABLATION LADDER ON 2m09s (v4 RULER + v3.5 RULER)
# =========================================================================
print("\n=== ABLATION LADDER DATA (2m09s) ===")
# Check existing v3.2 baseline report on box
v32_cands = list(Path("/workspace/autodub-k2/user_5min/layer_test").rglob("*v32*report*.json")) + list(Path("/workspace/autodub-k2/user_5min/layer_test").rglob("*same_ruler*.json"))
print("Found v3.2/ruler files:", [str(p) for p in v32_cands[:10]])

r_n1 = json.loads((POC / "layered_sync_report_poc_2m09s_n1.json").read_text())
r_n4 = json.loads((POC / "layered_sync_report_poc_2m09s_n4.json").read_text())
r_bg = json.loads((POC / "layered_sync_report_poc_2m09s_bg.json").read_text())
r_prev = json.loads((OUT / "layered_sync_report_v35_2m09s_t4.json").read_text())

# Exact counterfactual on valence debias:
# (a) Raw (no debias)
# (b) Current v3.5 uniform subtraction (adj_kv = kv - 0.163) -> 16/24
# (c) Directional/bounded debias (only shift ko_val down toward dub_val by at most clip_val_bias when ko_val > dub_val)
segs = r_n1["segments"]
bias = float(r_n1["valence_bias_applied"])
raw_pass, unif_pass, dir_pass = 0, 0, 0
arousal_fails = []
val_fails_dir = []
for s in segs:
    kv, dv, ad = float(s["ko_valence"]), float(s["dub_valence"]), float(s["arousal_delta"])
    cat, cos_e = bool(s["emo_cat_match"]), float(s["emo_emb_cos"])
    vd_raw = abs(kv - dv)
    vd_unif = abs(np.clip(kv - bias, 0, 1) - dv)
    # Directional debias: correct positive Korean valence prior bias ONLY when kv > dv
    adj_kv_dir = max(dv, kv - bias) if kv > dv else kv
    vd_dir = abs(adj_kv_dir - dv)

    def chk(vd):
        im = (ad <= 0.20) and (vd <= 0.28)
        return im and (cat or (ad <= 0.14 and vd <= 0.20) or cos_e >= 0.65)

    if chk(vd_raw): raw_pass += 1
    if chk(vd_unif): unif_pass += 1
    if chk(vd_dir): dir_pass += 1
    else:
        if ad > 0.20: arousal_fails.append((s["dialogue_id"], ad, vd_dir))
        else: val_fails_dir.append((s["dialogue_id"], ad, round(vd_dir, 3), cat, cos_e))

print(f"Valence debias counterfactual on poc_2m09s_n1: raw={raw_pass}/24, uniform_sub(-{bias})={unif_pass}/24, directional_debias={dir_pass}/24")
print("  Remaining fails even after directional debias:")
print("    arousal_delta > 0.20:", arousal_fails)
print("    valence/cat fails:", val_fails_dir)

# Timing & strict counterfactual: which 10 lines miss ±150ms in poc_2m09s_n1?
miss_150 = [s for s in segs if abs(s["end_delta_ms"]) > 150]
print(f"\nTiming misses (>150ms) in poc_2m09s_n1: {len(miss_150)}/24")
for s in miss_150:
    print(f"  {s['dialogue_id']}: end_delta={s['end_delta_ms']:+d}ms, calls={s['tts_calls']}, rw={s['rewritten']}, dur={s['snap_end']-s['snap_start']:.2f}s, reason='{s.get('rewrite_reason','')}', text='{s['tts_text'][:50]}'")
