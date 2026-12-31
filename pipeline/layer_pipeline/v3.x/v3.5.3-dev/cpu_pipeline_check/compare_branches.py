#!/usr/bin/env python3
"""Compare offline analysis voice decisions with the pipeline ledger and the actual voice references."""
import csv, hashlib, json, sys
from pathlib import Path
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    full = len(sys.argv) > 1 and sys.argv[1] == "full"
    an = load(ROOT / "analysis_v353b.json")
    rows = []
    for sc in ("party", "dash"):
        lp = HERE / (f"out/ledger_cpu_{sc}.json" if full else f"ledger_branch_{sc}.json")
        led = load(lp)["lines"] if lp.exists() else {}
        def opt(name):
            p = HERE / "out" / name
            return load(p) if p.exists() else {}
        refs = opt(f"voice_refs_cpu_{sc}.json")
        bank = opt(f"voice_bank_cpu_{sc}.json")
        report = opt(f"layered_sync_report_cpu_{sc}.json") if full else {}
        rp = HERE / f"ds_{sc}/character_registry.json"
        reg = load(rp) if rp.exists() else {}
        segs = {s["dialogue_id"]: s for s in report.get("segments", [])}
        ar = {r["line"]: r for r in an["voice_branch"] if r["scene"] == sc}
        for lid in list(ar) + [k for k in led if k not in ar]:
            a = ar.get(lid, {})
            st = {k: v.get("data", {}) for k, v in led.get(lid, {}).get("steps", {}).items()}
            p = st.get("step_3b_voice_branch", {})
            ch = p.get("source_stem")
            ref = refs.get(ch, {}) if ch else {}
            dropped = bool(p.get("audit_only_dropped"))
            actual = "missing"
            actual_path = None
            usable = False
            f0 = None
            duration = None
            if dropped:
                actual = "dropped (not dubbed)"
            elif p.get("voice") == "original_audio":
                actual = "original_audio"
                usable = True
            elif ref and ref.get("usable") and ref.get("path") and Path(ref["path"]).is_file():
                actual_path = ref["path"]
                cid = ref.get("dataset_character")
                actual = ("stored:" if ref.get("status") == "reused_dataset" else "clone:") + str(cid)
                f0 = ref.get("f0_hz")
                duration = round(sf.info(actual_path).duration, 3)
                usable = duration > 0
                if cid in reg and reg[cid].get("reference_sha256"):
                    usable = usable and sha(actual_path) == reg[cid]["reference_sha256"]
            elif p:
                actual = "no usable voice: " + str(ref.get("status", "unassigned"))
            seg = segs.get(lid)
            branch_equal = bool(a and p and a.get("branch") == p.get("voice_branch"))
            ledger_voice_equal = bool(a and p and a.get("voice") == p.get("voice"))
            av = a.get("voice")
            if dropped:
                actual_equal = True  # filtered before TTS; no voice is used
                if full and seg is not None:
                    actual_equal = False
            elif av == "original_audio":
                actual_equal = actual == "original_audio"
            elif av == "clone_from_own_clean_lines":
                actual_equal = usable and actual.startswith("clone:")
            else:
                actual_equal = usable and actual == av
            bank_entries = [v for v in bank.values() if lid in v.get("lines", [])]
            bank_path = bank_entries[0].get("reference_path") if bank_entries else None
            bank_ok = True
            if p and not dropped and p.get("voice") != "original_audio":
                bank_ok = bool(bank_path and actual_path and bank_path == actual_path)
            emo = st.get("step_4_emotion_target", {})
            row = {
                "scene": sc, "line": lid,
                "analysis_character": a.get("character"),
                "analysis_branch": a.get("branch"),
                "analysis_voice": av,
                "pipeline_stem": ch,
                "pipeline_character": p.get("character"),
                "pipeline_branch": p.get("voice_branch"),
                "pipeline_voice": p.get("voice"),
                "fingerprint_similarity": p.get("fingerprint_similarity"),
                "actual_voice": actual,
                "reference_path": actual_path,
                "reference_f0_hz": f0,
                "reference_duration_s": duration,
                "usable": usable,
                "dropped": dropped,
                "drop_reason": p.get("drop_reason"),
                "nonverbal_reason": p.get("nonverbal_reason"),
                "branch_equal": branch_equal,
                "ledger_voice_equal": ledger_voice_equal,
                "actual_voice_equal": bool(actual_equal),
                "voice_bank_consistent": bank_ok,
                "emotion": (seg or {}).get("target_emotion") or (seg or {}).get("emotion"),
                "emotion_ledger": emo,
            }
            if full:
                row["rendered"] = seg is not None
                if seg:
                    row["rendered_anchor"] = seg.get("locked_anchor")
                    row["rendered_character"] = seg.get("character_id")
                    row["tts_text"] = seg.get("tts_text")
            row["equal"] = all([branch_equal, ledger_voice_equal, bool(actual_equal), bank_ok])
            rows.append(row)
    mode = "full" if full else "branch"
    if "--save" in sys.argv:
        (HERE / f"branch_comparison_{mode}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        flat = [{k: v for k, v in r.items() if k != "emotion_ledger"} for r in rows]
        keys = list(dict.fromkeys(k for r in flat for k in r))
        with open(HERE / f"branch_comparison_{mode}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(flat)
        md = [f"# Voice branch comparison ({mode} CPU run)", "",
              "| Scene | Line | Analysis branch | Pipeline branch | Analysis voice | Actual voice | Equal |",
              "|---|---|---|---|---|---|---|"]
        for r in rows:
            voice = r["actual_voice"]
            if r["reference_f0_hz"]:
                voice += f" ({r['reference_f0_hz']} Hz)"
            if r["dropped"]:
                voice += f": {r['drop_reason']}"
            md.append("| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in
                      [r["scene"], r["line"], r["analysis_branch"], r["pipeline_branch"],
                       r["analysis_voice"], voice, "yes" if r["equal"] else "NO"]) + " |")
        (HERE / f"branch_comparison_{mode}.md").write_text("\n".join(md) + "\n")
    for r in rows:
        print(("OK " if r["equal"] else "XX ") + " | ".join(str(x) for x in [
            r["scene"], r["line"], r["pipeline_stem"], r["analysis_branch"], r["pipeline_branch"],
            r["analysis_voice"], r["pipeline_voice"], r["actual_voice"], r["reference_f0_hz"],
            "" if r["voice_bank_consistent"] else "BANK MISMATCH"]))
    print("total", len(rows), "branch equal", sum(r["branch_equal"] for r in rows),
          "all equal", sum(r["equal"] for r in rows))

if __name__ == "__main__":
    main()
