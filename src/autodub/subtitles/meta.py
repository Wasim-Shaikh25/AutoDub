"""Persist subtitle routing metadata between stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def meta_path(work_dir: Path) -> Path:
    return Path(work_dir) / "stage2" / "subtitle_meta.json"


def save_subtitle_meta(work_dir: Path, payload: dict[str, Any]) -> Path:
    path = meta_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_subtitle_meta(work_dir: Path) -> dict[str, Any]:
    path = meta_path(work_dir)
    if not path.exists():
        return {"subtitle_mode": "none", "cue_count": 0}
    return json.loads(path.read_text(encoding="utf-8"))
