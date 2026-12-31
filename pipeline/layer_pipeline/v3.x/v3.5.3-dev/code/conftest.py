"""Pytest path setup for the v3.5.3-dev (D) line.

Some test/analysis modules in this directory import modules that were consolidated into
v3.x/_shared/ because they were byte-identical to their v3.5.3 (M) line counterparts
(issues #88/#89). Pytest auto-inserts this directory into sys.path when collecting tests here,
but not v3.x/_shared/, so add it explicitly.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "_shared"))
