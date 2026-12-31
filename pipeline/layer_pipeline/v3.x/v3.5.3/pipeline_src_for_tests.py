#!/usr/bin/env python3
"""Test-only helper (restructure/split-pipeline-entrypoint, closes ISSUES.md #85): several
existing regression tests do a static/structural check against "the real pipeline source" --
e.g. "does layer_dub_pipeline.py still call nvgate.classify(...)" or "does the per-character
stems step still run after the GLOBAL PHASE 6 marker". Before this restructuring pass, all of
that lived in one file (layer_dub_pipeline.py) so `Path(...).read_text()` was enough. It is now
split across layer_dub_pipeline.py (the thin orchestrator) and one module per phase under
phases/, so those tests need the same text, concatenated in the same order run_pipeline() itself
calls the phases -- not alphabetical glob order, which would put phase11/phase12 before phase2
and break every ordering-sensitive assertion.

Import `PIPELINE_SRC` from here instead of re-reading layer_dub_pipeline.py directly.
"""
from __future__ import annotations

from pathlib import Path

_V353_DIR = Path(__file__).resolve().parent
_PHASES_DIR = _V353_DIR / "phases"

# Canonical run_pipeline() execution order -- must match the phase calls in
# layer_dub_pipeline.run_pipeline() exactly, so substring-index-based "X happens before Y"
# assertions over the concatenated text stay meaningful.
_PHASE_MODULE_ORDER = [
    "helpers.py",
    "phase1_demucs.py",
    "phase2_models.py",
    "phase3_dialogue_discovery.py",
    "phase4_anchors_overlap_split.py",
    "phase5_voice_analysis.py",
    "phase6_scene_emotion_voice_lock.py",
    "phase7_tts_models.py",
    "phase8_name_pronunciation.py",
    "phase9_synthesis.py",
    "phase11_mixing_export.py",
    "phase12_ledger_save.py",
]


def _load_pipeline_src() -> str:
    parts = [(_V353_DIR / "layer_dub_pipeline.py").read_text(encoding="utf-8")]
    for name in _PHASE_MODULE_ORDER:
        parts.append((_PHASES_DIR / name).read_text(encoding="utf-8"))
    return "\n".join(parts)


PIPELINE_SRC = _load_pipeline_src()
