"""Shared mutable state threaded through every run_pipeline() phase (phase1..phase12).

`PipelineContext` is intentionally a plain attribute bag (a `types.SimpleNamespace`), not a
dataclass with a fixed field list: before this split, every one of these values was just a local
variable in one big `run_pipeline()` function, and a fixed-schema class would force every phase
boundary to pre-declare every field up front -- exactly the kind of rigidity that isn't worth
adding in a pure refactor. Each phase module's own docstring documents which `ctx.*` attributes it
reads and which it (re)writes; use `ast`/grep over `ctx\\.` in a given phase module to see its
exact contract.
"""
from __future__ import annotations

from types import SimpleNamespace


class PipelineContext(SimpleNamespace):
    """Mutable state shared across phase1..phase12 of run_pipeline()."""
