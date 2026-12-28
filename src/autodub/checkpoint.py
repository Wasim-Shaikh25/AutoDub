"""Stage-level checkpointing so long episodes and season batches can resume."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from autodub.models import STAGE_NAMES


CHECKPOINT_NAME = "checkpoint.json"


class CheckpointStore:
    def __init__(self, work_dir: Path) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.work_dir / CHECKPOINT_NAME

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "version": 1,
                "completed_stages": [],
                "current_stage": 0,
                "artifacts": {},
                "updated_at": 0.0,
            }
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, state: dict[str, Any]) -> None:
        state["updated_at"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def completed_stages(self) -> list[int]:
        return list(self.load().get("completed_stages") or [])

    def is_complete(self, stage: int) -> bool:
        return stage in self.completed_stages()

    def mark_complete(self, stage: int, artifacts: dict[str, Any] | None = None) -> dict[str, Any]:
        state = self.load()
        completed = set(state.get("completed_stages") or [])
        completed.add(stage)
        state["completed_stages"] = sorted(completed)
        state["current_stage"] = stage
        state["stage_name"] = STAGE_NAMES.get(stage, str(stage))
        if artifacts:
            merged = dict(state.get("artifacts") or {})
            merged.update(artifacts)
            state["artifacts"] = merged
        self.save(state)
        return state

    def artifact(self, key: str, default: Any = None) -> Any:
        return (self.load().get("artifacts") or {}).get(key, default)

    def reset_from(self, stage: int) -> None:
        """Drop this stage and later stages so a failed step can be retried."""
        state = self.load()
        state["completed_stages"] = [s for s in state.get("completed_stages") or [] if s < stage]
        state["current_stage"] = max(state["completed_stages"] or [0])
        self.save(state)

    def next_stage(self) -> int:
        completed = self.completed_stages()
        for stage in range(1, len(STAGE_NAMES) + 1):
            if stage not in completed:
                return stage
        return len(STAGE_NAMES) + 1
