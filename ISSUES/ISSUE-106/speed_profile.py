"""VRAM-probe-driven CLI flag recommendation — ISSUE-106 draft.

Session-1 finding: the "which flags fit this card" decision was made by hand
(and wrong: 7B on 16GB → 280 transient OOMs). Every primitive needed to make
it already exists in ``autodub.gpu`` — ``probe_gpus``, ``gpu_vram_pair``,
``can_run_local_llm``, ``tts_workers_for_gpu``,
``effective_tts_workers_with_llm`` — this module just composes them into a
concrete ``autodub dub`` flag set plus a human-readable reason per choice, so
``gpu_batch.sh`` (or a user) consumes the probe instead of a guess.

No content heuristics: only mechanical capacity facts (model footprints,
worker budgets). Thresholds live in ``autodub.gpu`` — this module reads them.

Outputs::

    {"llm_model": "Qwen/Qwen2.5-3B-Instruct", "one_shot_llm": True,
     "llm_verify": False, "tts_workers": 2, "resident_llm": True,
     "chunks": 4, "notes": ["...reasons..."]}

``format_cli`` renders it as ``--llm-model X --tts-workers N ...`` for direct
interpolation into a dub command.

Run the self-test: ``PYTHONPATH=src python ISSUES/ISSUE-106/speed_profile.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

# Registry-folder scaffolding: make `import autodub` work standalone (dropped on port).
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autodub.gpu import (  # noqa: E402
    can_run_local_llm,
    effective_tts_workers_with_llm,
    gpu_vram_pair,
    probe_gpus,
)

LLM_7B = "Qwen/Qwen2.5-7B-Instruct"
LLM_3B = "Qwen/Qwen2.5-3B-Instruct"
# Pod-measured capacity facts (session 1, A4000): 4-bit footprints and the
# resident model set already holding VRAM when the LLM phases run (whisper +
# chatterbox + speaker embeddings ≈ 7GiB at stage 5). Launch-time free VRAM
# is a lie for residency decisions — the profile must subtract it.
_FOOTPRINT_7B_GIB = 5.0
_FOOTPRINT_3B_GIB = 2.0
_PIPELINE_RESIDENT_GIB = 7.0
# Activation + fragmentation margin: session 1 OOM'd when margin fell below
# ~1GiB (PYTORCH_CUDA_ALLOC_CONF=expandable_segments reduces this further).
_MIN_FREE_HEADROOM_GIB = 3.0


def recommend_profile(
    *,
    total_vram_gib: float,
    free_vram_gib: float,
    backend: str = "chatterbox",
    lines: int = 0,
) -> dict:
    """Pick LLM model size + TTS workers + residency for this card's free VRAM.

    Rule (all thresholds from ``autodub.gpu``): prefer the 7B when it can stay
    resident *and* the card still satisfies ``can_run_local_llm`` afterwards;
    else the 3B when it leaves the same floor; else NLLB-only (no local LLM
    flags — the VRAM guard would strip them anyway). ``resident_llm`` is True
    only when the chosen model survives alongside the TTS worker budget.
    """
    notes: list[str] = []
    profile = {
        "llm_model": "",
        "one_shot_llm": False,
        "llm_verify": False,
        "tts_workers": 1,
        "resident_llm": False,
        "chunks": 1,
        "notes": notes,
    }

    if not can_run_local_llm(total_vram_gib, free_vram_gib):
        profile["tts_workers"] = max(1, int(
            effective_tts_workers_with_llm(total_vram_gib, backend=backend)))
        notes.append(
            f"VRAM {free_vram_gib:.1f}/{total_vram_gib:.1f}GiB below local-LLM "
            f"floor — NLLB-only flags (gpu.py guard would strip LLM flags anyway)")
        return profile

    # Residency decision vs *stage-time* free VRAM: subtract the resident
    # pipeline set the LLM phases coexist with, then require activation margin.
    real_free = free_vram_gib - _PIPELINE_RESIDENT_GIB
    after_7b = real_free - _FOOTPRINT_7B_GIB
    after_3b = real_free - _FOOTPRINT_3B_GIB
    if after_7b >= _MIN_FREE_HEADROOM_GIB:
        profile["llm_model"] = LLM_7B
        profile["resident_llm"] = True
        notes.append(f"7B-4bit resident: {free_vram_gib:.1f}GiB free − "
                     f"{_PIPELINE_RESIDENT_GIB:.1f}GiB pipeline − "
                     f"{_FOOTPRINT_7B_GIB:.1f}GiB model = {after_7b:.1f}GiB margin")
    elif after_3b >= _MIN_FREE_HEADROOM_GIB:
        profile["llm_model"] = LLM_3B
        profile["resident_llm"] = True
        notes.append(f"3B-4bit resident: {after_3b:.1f}GiB margin after pipeline; "
                     f"7B would leave only {after_7b:.1f}GiB (OOM territory)")
    else:
        profile["llm_model"] = LLM_3B
        notes.append(f"3B allowed by the launch gate but stage-time margin is "
                     f"{after_3b:.1f}GiB — expect load/unload cycles")

    profile["one_shot_llm"] = True
    profile["llm_verify"] = False  # one-shot already covers the LLM pass
    profile["tts_workers"] = max(1, int(effective_tts_workers_with_llm(
        total_vram_gib, backend=backend,
        llm_loaded=profile["resident_llm"],
        llm_footprint_gb=_FOOTPRINT_7B_GIB if profile["llm_model"] == LLM_7B
        else _FOOTPRINT_3B_GIB,
    )))
    # Chunking: ~40 lines per chunk keeps each piece short enough to pipeline;
    # --chunks is wired in src but runs stages sequentially per chunk today.
    if lines > 80:
        profile["chunks"] = max(1, lines // 40)
        notes.append(f"{lines} lines -> {profile['chunks']} chunks (~40 lines each)")
    return profile


def recommend_for_host(backend: str = "chatterbox", lines: int = 0) -> dict:
    """Probe this host's GPU and recommend. Abstains honestly on CPU hosts."""
    total, free = gpu_vram_pair(probe_gpus())
    return recommend_profile(
        total_vram_gib=total, free_vram_gib=free, backend=backend, lines=lines)


def format_cli(profile: dict) -> str:
    """Render a ``recommend_profile`` result as dub-CLI flags."""
    flags: list[str] = []
    if profile.get("llm_model"):
        flags += ["--llm-model", profile["llm_model"]]
    if profile.get("one_shot_llm"):
        flags.append("--one-shot-llm")
    if profile.get("llm_verify") is False and profile.get("one_shot_llm"):
        flags.append("--no-llm-verify")
    if profile.get("tts_workers"):
        flags += ["--tts-workers", str(profile["tts_workers"])]
    if profile.get("chunks", 1) > 1:
        flags += ["--chunks", str(profile["chunks"])]
    return " ".join(flags)


if __name__ == "__main__":
    # Deterministic self-test on synthetic VRAM — no GPU needed.
    p16 = recommend_profile(total_vram_gib=16.0, free_vram_gib=14.0, lines=175)
    assert p16["llm_model"] == LLM_3B and p16["resident_llm"] is True
    assert p16["chunks"] == 4
    p24 = recommend_profile(total_vram_gib=24.0, free_vram_gib=22.0, lines=40)
    assert p24["llm_model"] == LLM_7B and p24["chunks"] == 1
    p8 = recommend_profile(total_vram_gib=8.0, free_vram_gib=7.0)
    assert p8["llm_model"] == "" and p8["one_shot_llm"] is False
    cli = format_cli(p16)
    assert "--llm-model Qwen/Qwen2.5-3B-Instruct" in cli and "--chunks 4" in cli
    print("speed_profile self-test OK")
    print("16GB profile:", p16)
    print("CLI:", cli)
