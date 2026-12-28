"""Score speaker gender/age labels against a cast list you wrote down.

    python -m autodub.audio.speaker_eval --work-dir .work_ep01__... --cast cast.json

``cast.json`` maps the speaker IDs of that run to the truth:
``{"SPEAKER_00": {"gender": "female", "age": "young_adult"}, ...}``. The report
shows per-speaker results, accuracy, whether the review flags caught the mistakes,
and how often each voter (f0, formant, text, neural, face, ...) agreed with the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from autodub.audio.speaker_age import AGE_GROUPS, norm_age_group

EVIDENCE_REL = Path("stage2") / "speaker_evidence.json"


def _norm_gender(value) -> str:
    v = str(value or "").strip().lower()
    return {"m": "male", "f": "female", "man": "male", "woman": "female", "boy": "child", "girl": "child"}.get(v, v)


def _adult_class(g: str) -> str:
    return "female" if g == "child" else g


def evaluate(evidence: dict, cast: dict) -> dict:
    rows = []
    voter_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    gender_ok = gender_n = age_ok = age_n = age_near = 0
    wrong_flagged = wrong_total = 0
    for speaker, truth in sorted(cast.items()):
        info = evidence.get(speaker)
        if info is None:
            rows.append({"speaker": speaker, "missing": True})
            continue
        row: dict = {"speaker": speaker}
        t_gender = _norm_gender(truth.get("gender"))
        if t_gender:
            gender_n += 1
            got = _norm_gender(info.get("gender"))
            exact = got == t_gender
            row.update(gender_truth=t_gender, gender=got, gender_ok=exact, gender_review=bool(info.get("review")))
            gender_ok += int(exact)
            if not exact:
                wrong_total += 1
                wrong_flagged += int(bool(info.get("review")))
            for vote in info.get("votes") or []:
                name = str(vote.get("name"))
                voter_hits[name][1] += 1
                voter_hits[name][0] += int(_adult_class(_norm_gender(vote.get("gender"))) == _adult_class(t_gender))
        t_age = norm_age_group(truth.get("age") or truth.get("age_group"))
        if t_age != "unknown":
            age_n += 1
            age_info = info.get("age") or {}
            got_age = norm_age_group(age_info.get("group"))
            exact = got_age == t_age
            near = got_age != "unknown" and abs(AGE_GROUPS.index(got_age) - AGE_GROUPS.index(t_age)) <= 1
            row.update(age_truth=t_age, age=got_age, age_ok=exact, age_near=near, age_review=bool(age_info.get("review")))
            age_ok += int(exact)
            age_near += int(near)
            for vote in age_info.get("votes") or []:
                name = "age:" + str(vote.get("name"))
                voter_hits[name][1] += 1
                voter_hits[name][0] += int(norm_age_group(vote.get("group")) == t_age)
        rows.append(row)
    return {
        "speakers": rows,
        "gender_accuracy": (gender_ok / gender_n) if gender_n else None,
        "gender_n": gender_n,
        "age_accuracy": (age_ok / age_n) if age_n else None,
        "age_within_one_group": (age_near / age_n) if age_n else None,
        "age_n": age_n,
        "wrong_gender_flagged_for_review": f"{wrong_flagged}/{wrong_total}",
        "voter_agreement": {k: {"agree": v[0], "votes": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(voter_hits.items()) if v[1]},
    }


def format_report(result: dict) -> str:
    lines = ["speaker        gender (truth)   age (truth)          flags"]
    for r in result["speakers"]:
        if r.get("missing"):
            lines.append(f"{r['speaker']:<14} not found in evidence")
            continue
        g = f"{r.get('gender', '-')} ({r.get('gender_truth', '-')})" + ("" if r.get("gender_ok", True) else " X")
        a = f"{r.get('age', '-')} ({r.get('age_truth', '-')})" + ("" if r.get("age_ok", True) else " X")
        flags = ",".join(f for f, on in (("gender_review", r.get("gender_review")), ("age_review", r.get("age_review"))) if on)
        lines.append(f"{r['speaker']:<14} {g:<16} {a:<20} {flags}")
    def pct(x):
        return "n/a" if x is None else f"{x * 100:.0f}%"
    lines.append("")
    lines.append(f"gender accuracy: {pct(result['gender_accuracy'])} of {result['gender_n']}")
    lines.append(f"age accuracy: {pct(result['age_accuracy'])} exact, {pct(result['age_within_one_group'])} within one group, of {result['age_n']}")
    lines.append(f"wrong genders that were flagged for review: {result['wrong_gender_flagged_for_review']}")
    for name, v in result["voter_agreement"].items():
        lines.append(f"voter {name}: {v['agree']}/{v['votes']} agreed with the truth ({v['rate'] * 100:.0f}%)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score speaker gender/age labels against a cast list")
    p.add_argument("--work-dir", type=Path, help="work folder of a finished Stage 2 run")
    p.add_argument("--evidence", type=Path, help="speaker_evidence.json (default: <work-dir>/stage2/...)")
    p.add_argument("--cast", type=Path, required=True)
    p.add_argument("--json", action="store_true", help="print the raw result as JSON")
    args = p.parse_args(argv)
    evidence_path = args.evidence or (args.work_dir / EVIDENCE_REL if args.work_dir else None)
    if evidence_path is None or not Path(evidence_path).exists():
        print("speaker_evidence.json not found; pass --work-dir or --evidence", file=sys.stderr)
        return 2
    evidence = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    cast = json.loads(args.cast.read_text(encoding="utf-8"))
    result = evaluate(evidence, cast)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
