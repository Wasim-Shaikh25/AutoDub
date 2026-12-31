# ISSUE-7 — GPU speed & single-GPU threading research

Status: **research complete, acted on in part, reference only.** This folder exists so the
research document ISSUES.md item 7 ("Speed research") refers to has somewhere to live now
that `pipeline/layer_pipeline/` has been deleted (Phase E of
`pipeline/layer_pipeline/UNIFICATION_PLAN.md`, now itself gone — see `VERSIONS.md`'s 1.16.0
entry for the summary of all 5 phases).

## What this is

`SPEED_RESEARCH.md` (moved here verbatim from
`pipeline/layer_pipeline/v3.5/SPEED_RESEARCH.md`) is a code-audit + external-benchmark pass
on why a full Korean->English episode took ~161 min on `layer_pipeline`'s v3.5 code, and what
would need to change (vLLM continuous batching, `chatterbox-vllm`, 4-bit AWQ Qwen2.5-7B,
cached speaker conditionals, reduced per-line take count) to hit a < 30 min / < $2-per-episode
target on one GPU.

## Why it is reference-only, not live code

None of the vLLM / `chatterbox-vllm` / AWQ-quantization recommendations in this document were
ever implemented on either `pipeline/layer_pipeline` or `src/autodub`. ISSUES.md item 7 is
marked "done" because the *research itself* (the audit and the benchmark comparison) was
completed and delivered as this document — not because its recommendations were built.
Related, already-*built* capabilities it fed into:

- Multi-threaded/multi-process GPU execution (item 14, `ISSUES/ISSUE-14/`) did get built,
  independently of this document's most aggressive vLLM-batching proposal.
- `src/autodub`'s existing 4-bit (NF4) quantized Qwen2.5-7B load (`v3.6` item from this
  session, already merged into `feature/clean-versioning` before Phase E) implements this
  document's "4-bit AWQ Qwen2.5-7B" idea in spirit (NF4 rather than AWQ, but the same VRAM
  argument), independently arrived at.

The specific numbers in this document (measured call latencies, VRAM figures, RunPod pricing)
are tied to `pipeline/layer_pipeline`'s v3.5 code and a specific A40/RTX-4090 benchmark run —
they do not directly describe `src/autodub`'s current performance profile and should not be
quoted as if they do.
