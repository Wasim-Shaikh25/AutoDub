"""run_pipeline() phase modules (restructure/split-pipeline-entrypoint, closes ISSUES.md #85).

layer_dub_pipeline.py's `run_pipeline()` used to be a single ~1,800-line function whose only
structure was a series of "GLOBAL PHASE N" comment markers; every feature added since kept
inserting another "GLOBAL PHASE N.5" block by line position. This package splits it into one
module per phase (phase9 bundles the old phases 9/9b/10, which are ~740 lines of closures that
all close over the same shared locks/model handles -- see that module's own docstring for why).

Each phase module exposes a single `run(ctx) -> ctx` function. `ctx` is a `PipelineContext`
(see `phases.context`): the same plain mutable namespace that used to be `run_pipeline()`'s own
local variables, now threaded explicitly from phase to phase instead of being closed over
implicitly. The orchestrator in `layer_dub_pipeline.run_pipeline()` builds the initial `ctx` and
calls each phase's `run(ctx)` in the original order; nothing about phase order, the data each
phase reads/writes, or any individual phase's own logic was changed by this split.
"""
