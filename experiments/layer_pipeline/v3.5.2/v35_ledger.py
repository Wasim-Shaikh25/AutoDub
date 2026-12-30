#!/usr/bin/env python3
"""AutoDub v3.5 Strict 10-Step Freeze-Ledger & Conflict Resolver.

Each pipeline step writes its decisions per line_id into the ledger and FREEZES them.
Later steps read frozen fields as read-only and may NEVER silently overwrite an earlier decision.
If a later check disagrees with a frozen field, it logs a conflict with evidence and resolves it
via an explicit priority rule (earlier evidence-based decision wins unless new evidence is strictly stronger).
"""
from __future__ import annotations
import json, threading, time
from pathlib import Path

ORDERED_STEPS = [
    "step_1_speech_detect",
    "step_2_source_asr",
    "step_3_voice_lock",
    "step_4_emotion_target",
    "step_5_translate_meaning",
    "step_6_timing_fit",
    "step_7_tts_select",
    "step_8_metadata_check",
    "step_9_stack",
    "step_10_global_crosscheck",
]


class PipelineLedger:
    def __init__(self, prefix: str):
        self.prefix = prefix
        self._lock = threading.Lock()
        self.lines: dict[str, dict] = {}
        self.global_checks: dict = {}
        self.conflicts: list[dict] = []

    def _ensure_line(self, line_id: str) -> dict:
        if line_id not in self.lines:
            self.lines[line_id] = {"line_id": line_id, "frozen_fields": {}, "steps": {}}
        return self.lines[line_id]

    def freeze(self, line_id: str, step_name: str, fields: dict) -> None:
        """Write and freeze fields produced by step_name. Refuses silent overwrite of already-frozen fields."""
        with self._lock:
            rec = self._ensure_line(line_id)
            frozen = rec["frozen_fields"]
            step_data = {}
            for k, v in fields.items():
                if k in frozen and frozen[k]["value"] != v:
                    # Do NOT silently overwrite! Log conflict and keep earlier frozen decision.
                    self.conflicts.append({
                        "timestamp": time.strftime("%H:%M:%S"),
                        "line_id": line_id,
                        "field": k,
                        "frozen_by": frozen[k]["step"],
                        "frozen_value": frozen[k]["value"],
                        "challenged_by": step_name,
                        "proposed_value": v,
                        "evidence": "Attempted overwrite during freeze",
                        "resolution": "KEEP_EARLIER_FROZEN",
                    })
                    step_data[k] = frozen[k]["value"]
                else:
                    frozen[k] = {"value": v, "step": step_name}
                    step_data[k] = v
            rec["steps"][step_name] = {"frozen": True, "ts": time.strftime("%H:%M:%S"), "data": step_data}

    def get_frozen(self, line_id: str, field: str, default=None):
        with self._lock:
            rec = self.lines.get(line_id)
            if not rec or field not in rec["frozen_fields"]:
                return default
            return rec["frozen_fields"][field]["value"]

    def check_or_log_conflict(
        self, line_id: str, step_name: str, field: str, observed_value,
        evidence: str, stronger_evidence: bool = False
    ) -> dict | None:
        """Compare a later step's observation against an earlier frozen decision.
        Earlier evidence-based decision wins unless stronger_evidence is True.
        """
        with self._lock:
            rec = self._ensure_line(line_id)
            frozen = rec["frozen_fields"].get(field)
            if frozen is None or frozen["value"] == observed_value:
                return None
            resolution = "REOPEN_DEPENDENT_STEPS" if stronger_evidence else "KEEP_EARLIER_FROZEN"
            conflict = {
                "timestamp": time.strftime("%H:%M:%S"),
                "line_id": line_id,
                "field": field,
                "frozen_by": frozen["step"],
                "frozen_value": frozen["value"],
                "challenged_by": step_name,
                "proposed_value": observed_value,
                "evidence": evidence,
                "resolution": resolution,
            }
            self.conflicts.append(conflict)
            if stronger_evidence:
                rec["frozen_fields"][field] = {"value": observed_value, "step": f"{step_name}(reopened)"}
            return conflict

    def freeze_global(self, step_name: str, data: dict) -> None:
        with self._lock:
            self.global_checks[step_name] = {"frozen": True, "ts": time.strftime("%H:%M:%S"), "data": data}

    def save(self, out_dir: Path) -> tuple[Path, Path]:
        with self._lock:
            ledger_p = out_dir / f"ledger_{self.prefix}.json"
            conflicts_p = out_dir / f"conflicts_{self.prefix}.json"
            payload = {
                "prefix": self.prefix,
                "ordered_steps": ORDERED_STEPS,
                "line_count": len(self.lines),
                "conflict_count": len(self.conflicts),
                "global_checks": self.global_checks,
                "lines": self.lines,
            }
            ledger_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            conflicts_p.write_text(json.dumps({"prefix": self.prefix, "conflict_count": len(self.conflicts), "conflicts": self.conflicts}, indent=2, ensure_ascii=False), encoding="utf-8")
            return ledger_p, conflicts_p
