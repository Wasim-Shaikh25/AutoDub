"""Per-line decision ledger — ISSUE-105 replacement for the deleted ``pipeline_ledger``.

The problem it solves (unchanged since layer_pipeline): later pipeline stages
silently overwrote decisions earlier stages had already made — a speaker lock made
at diarization could be silently re-decided by synthesis, a keep-original flag set
by discovery could vanish by mix time. The owner calls this "changes always
override existing" — the single biggest drift complaint.

Design (deliberately small — this is architecture, not a model):

- Every decision is ``(line_id, field, value, stage, frozen)`` — one row per
  pipeline line, fields are the decision slots (``speaker_id``, ``emotion``,
  ``keep_original``, ``target_text``, ...).
- ``decide()`` records a decision. ``freeze()`` locks a field. A ``decide()``
  against a frozen field does **not** overwrite — it records a *conflict* and
  keeps the frozen value, so no decision is ever silently lost.
- ``conflicts()`` returns every attempted override — that list IS the audit
  trail that used to require reading a whole run's logs.
- JSON-serializable: ``to_dict()``/``from_dict()`` so it can ride alongside
  ``sync_report.json``/``qa_report.json`` as ``decision_ledger.json``.

Port plan (after GPU-run validation): instantiate one ledger in the pipeline
runner, pass to stages; each stage calls ``decide()`` where it currently writes
its decision fields; freeze at the points where a decision is final (speaker
lock, keep-original, human overrides). No heuristics, no language data.

Self-test: ``python ISSUES/ISSUE-105/decision_ledger.py``
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


@dataclass
class _Decision:
    value: object
    stage: str
    frozen: bool = False
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"value": self.value, "stage": self.stage, "frozen": self.frozen, "ts": self.ts}


@dataclass
class Conflict:
    line_id: str
    field: str
    kept: object
    attempted: object
    stage: str
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "line_id": self.line_id,
            "field": self.field,
            "kept": self.kept,
            "attempted": self.attempted,
            "stage": self.stage,
            "ts": self.ts,
        }


class DecisionLedger:
    """Frozen-decision register: later stages may attempt, never silently overwrite."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, _Decision]] = {}
        self._conflicts: list[Conflict] = []

    def decide(self, line_id: str, field: str, value, *, stage: str, frozen: bool = False) -> bool:
        """Record a decision. Returns True when it took effect, False when the
        field was already frozen (attempt is then logged as a conflict instead)."""
        row = self._rows.setdefault(line_id, {})
        existing = row.get(field)
        if existing is not None and existing.frozen:
            self._conflicts.append(
                Conflict(line_id, field, existing.value, value, stage)
            )
            return False
        row[field] = _Decision(value, stage, frozen or (existing.frozen if existing else False))
        return True

    def freeze(self, line_id: str, field: str) -> bool:
        """Lock a field on a line — subsequent ``decide`` calls conflict out."""
        decision = self._rows.get(line_id, {}).get(field)
        if decision is None:
            return False
        decision.frozen = True
        return True

    def get(self, line_id: str, field: str, default=None):
        decision = self._rows.get(line_id, {}).get(field)
        return decision.value if decision is not None else default

    def is_frozen(self, line_id: str, field: str) -> bool:
        decision = self._rows.get(line_id, {}).get(field)
        return bool(decision and decision.frozen)

    def conflicts(self) -> list[Conflict]:
        return list(self._conflicts)

    def line(self, line_id: str) -> dict:
        return {f: d.to_dict() for f, d in self._rows.get(line_id, {}).items()}

    def to_dict(self) -> dict:
        return {
            "lines": {lid: self.line(lid) for lid in sorted(self._rows)},
            "conflicts": [c.to_dict() for c in self._conflicts],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DecisionLedger":
        ledger = cls()
        for lid, fields in (data.get("lines") or {}).items():
            for name, d in fields.items():
                ledger._rows.setdefault(lid, {})[name] = _Decision(
                    d.get("value"), d.get("stage", ""), bool(d.get("frozen")), float(d.get("ts", 0))
                )
        for c in data.get("conflicts") or []:
            ledger._conflicts.append(
                Conflict(c["line_id"], c["field"], c.get("kept"), c.get("attempted"), c.get("stage", ""), float(c.get("ts", 0)))
            )
        return ledger

    def save(self, path) -> None:
        from pathlib import Path

        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ledger = DecisionLedger()
    assert ledger.decide("seg_0001", "speaker_id", "SPEAKER_00", stage="diarize") is True
    assert ledger.decide("seg_0001", "emotion", "angry", stage="context") is True
    assert ledger.freeze("seg_0001", "speaker_id") is True
    # Later stage tries to override the frozen speaker — kept, logged as conflict.
    assert ledger.decide("seg_0001", "speaker_id", "SPEAKER_03", stage="synthesize") is False
    assert ledger.get("seg_0001", "speaker_id") == "SPEAKER_00"
    # Unfrozen field still updates.
    assert ledger.decide("seg_0001", "emotion", "furious", stage="repair") is True
    assert ledger.get("seg_0001", "emotion") == "furious"
    # Conflict register shows the attempted override.
    conflicts = ledger.conflicts()
    assert len(conflicts) == 1
    assert conflicts[0].attempted == "SPEAKER_03" and conflicts[0].stage == "synthesize"
    # Round-trip through JSON keeps frozen state.
    restored = DecisionLedger.from_dict(json.loads(json.dumps(ledger.to_dict())))
    assert restored.is_frozen("seg_0001", "speaker_id")
    assert restored.get("seg_0001", "speaker_id") == "SPEAKER_00"
    assert len(restored.conflicts()) == 1
    print("decision_ledger self-test OK")
