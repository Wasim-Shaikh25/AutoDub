"""Pytest path setup for the v3.5.3 (M) line.

Some test modules in this directory (e.g. test_v353_voice_order.py) import modules that were
consolidated into v3.x/_shared/ because they were byte-identical to their v3.5.3-dev (D) line
counterparts (issues #88/#89). Pytest auto-inserts this directory into sys.path when collecting
tests here, but not v3.x/_shared/, so add it explicitly.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_shared"))
