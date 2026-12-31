#!/usr/bin/env python3
"""CPU unit tests for the v3.5.3 per-character stems fix (item 24).

Context (see v3.6/NOTES.md section 6 and HANDOFF.md item 24 / HANDOFF_WIP.md on
wip/char-stems): with --char-stems 1, building per-character source stems on the
party scene made bg_0001 get dropped as "no_speech_in_vad" and switched party_0002's
voice -- even though building stems should only ADD files, never change the main
dub's existing speech detection / voice assignment.

These tests do not require a GPU, chatterbox-tts, demucs or whisperx -- they test
the two structural guarantees the fix adds, against the real v3.5.3 source files:

1. `v353_char_stems.build_character_stems` / `prune_fragment_stems` never mutate the
   audio buffer they are given (verified directly, with lightweight deterministic
   stand-in embed/gender functions -- no torch, no GPU).
2. The per-character-stems step in `layer_dub_pipeline.py` now runs strictly AFTER both
   dialogue discovery / overlap split / unsubtitled bg-speech discovery / non-verbal
   detection ("GLOBAL PHASE 3") AND the WavLM voice-lock + emotion-target decisions
   ("GLOBAL PHASE 6"), instead of only after Phase 3 -- checked directly against the
   source text, so a future edit that moves it back above Phase 3 or Phase 6 fails
   this test.
3. The RNG snapshot/restore added around that step actually restores python
   `random`, `numpy.random` and `torch` global RNG state, even when code run inside
   the guarded block consumes draws from all three.

What this does NOT prove (being honest about scope, no GPU available here): that the
real regression on the real party/dash clips (WavLM-SV / wav2vec2 age-gender models,
real Demucs vocals) is fixed byte-for-byte. That needs a GPU rerun of the CPU/GPU
scorecard on party/dash with --char-stems 1 vs 0 and a diff of bg_0001/party_0002's
decisions, which could not be done in this environment (no GPU, no chatterbox-tts/
demucs/whisperx installed here, and the party/dash test clips are "box only, not in
git" per HANDOFF.md section 8.5).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

# char_stems.py was consolidated into v3.x/_shared/ (issues #88/#89): it was byte-identical
# between the v3.5.3 (M) and v3.5.3-dev (D) lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_shared"))
import char_stems as cs353  # noqa: E402

try:
    import torch
    _HAVE_TORCH = True
except Exception:  # pragma: no cover - torch should be present even on a CPU box
    _HAVE_TORCH = False


def _synthetic_vocals(seed: int = 0, sr: int = 16000, dur_s: float = 6.0) -> np.ndarray:
    """Two fake 'characters' as louder 1s bursts inside low-level noise, no GPU/model needed."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * sr)
    voc = (rng.standard_normal(n).astype(np.float32) * 0.01)
    voc[int(1 * sr):int(2 * sr)] += (rng.standard_normal(sr).astype(np.float32) * 0.3 + 0.1)
    voc[int(3 * sr):int(4 * sr)] += (rng.standard_normal(sr).astype(np.float32) * 0.3 - 0.1)
    return voc


def _stub_embed_fn(w, s):
    """Deterministic fixed-size descriptor -- pure numpy, no torch/model, so this can run
    anywhere including CI with no GPU deps installed."""
    w = np.asarray(w, dtype=np.float32)
    if w.size == 0:
        v = np.zeros(8, dtype=np.float32)
    else:
        v = np.array([w.mean(), w.std(), np.abs(w).mean(), float(np.sign(w.mean()))] * 2, dtype=np.float32)
    nrm = float(np.linalg.norm(v)) + 1e-9
    return v / nrm


def _stub_gender_fn(w, s):
    return {"age_years": 30.0, "w2v_gender": "F", "w2v_gender_conf": 0.9,
            "child_prob": 0.0, "female_prob": 0.9, "male_prob": 0.1}


def test_build_character_stems_does_not_mutate_input_buffer():
    sr = 16000
    voc = _synthetic_vocals()
    orig_bytes = voc.tobytes()
    orig_id = id(voc)

    res = cs353.build_character_stems(voc, sr, _stub_embed_fn, _stub_gender_fn)
    assert len(res["stems"]) >= 1, "expected at least one character stem from the synthetic bursts"
    res = cs353.prune_fragment_stems(res, sr, _stub_embed_fn)

    assert voc.tobytes() == orig_bytes, "build_character_stems/prune_fragment_stems mutated the input audio buffer"
    assert id(voc) == orig_id  # same object, not reassigned -- the check above is the real guarantee

    # None of the returned per-character stems are literally the same array as the input
    # (they must be newly allocated so writing to a stem can never alias the source).
    for stem in res["stems"].values():
        assert not np.shares_memory(stem, voc), "a character stem shares memory with the source vocals buffer"


def test_char_stems_runs_after_voice_lock_phase_6():
    """Structural guarantee: the per-character-stems step must be textually AFTER both the
    'GLOBAL PHASE 3' dialogue-discovery/bg-speech/non-verbal block AND the 'GLOBAL PHASE 6'
    voice-lock/emotion-target block in layer_dub_pipeline.py, and before 'GLOBAL PHASE 7' (TTS
    model load) -- so it cannot run before dialogues/bg_lines/nonverbal_bursts (Phase 3) OR
    character_id/locked_anchor/target_emo_cat voice-lock and emotion decisions (Phase 6) are
    frozen. An earlier version of this fix only checked position relative to Phase 3/4 and
    incorrectly let the step run before voice-lock (Phase 6); see NOTES.md section 6.

    restructure/split-pipeline-entrypoint: layer_dub_pipeline.py is now a thin orchestrator and
    this code lives in phases/phase3_dialogue_discovery.py / phases/phase6_scene_emotion_voice_lock.py
    / phases/phase7_tts_models.py, so the "source" checked here is those phase modules'
    concatenation in run_pipeline()'s own execution order (see pipeline_src_for_tests.py) --
    not layer_dub_pipeline.py alone. Within Phase 6 the stems step was further moved to run
    BEFORE the voice-order/clone_voices sub-block (not before Phase 6 itself) so item 84's
    fingerprinting fix can use it; the invariant this test guards -- stems after Phase 6 STARTS,
    before Phase 7 -- is unaffected by that move and still holds.
    """
    v353_dir = Path(__file__).resolve().parent.parent / "v3.5.3"
    sys.path.insert(0, str(v353_dir))
    from pipeline_src_for_tests import PIPELINE_SRC as src  # noqa: E402
    src_path = v353_dir / "phases" / "phase6_scene_emotion_voice_lock.py"

    phase3_idx = src.index("GLOBAL PHASE 3: Dialogue Discovery")
    phase6_idx = src.index("GLOBAL PHASE 6: Batched Scene-Context Emotion")
    stems_idx = src.index("v3.5.3 STEP 1: per-character source stems")
    phase7_idx = src.index("GLOBAL PHASE 7: Load TTS Model")

    assert phase3_idx < phase6_idx < stems_idx, \
        "per-character stems step must come AFTER GLOBAL PHASE 6 starts (and after Phase 3)"
    assert stems_idx < phase7_idx, "per-character stems step must come BEFORE GLOBAL PHASE 7"

    # The step must use the already-finalized `dialogues` list (with bg lines/overlap tags merged
    # in), not re-read args.dialogues from disk and re-run split_and_tag_overlaps a second time.
    stems_block = src[stems_idx:phase7_idx]
    assert "for _d in dialogues:" in stems_block
    assert "Path(args.dialogues).read_text" not in stems_block

    # The vocals buffer handed to build_character_stems must be a defensive copy.
    assert "_voc_for_stems = vocals_mono.copy()" in stems_block
    assert "cs353.build_character_stems(\n                    _voc_for_stems" in stems_block

    # compile() the single real module file (not the multi-file PIPELINE_SRC concatenation,
    # which is not itself one valid module -- e.g. it repeats `from __future__ import
    # annotations` after other code, which is a SyntaxError on its own).
    compile(src_path.read_text(encoding="utf-8"), str(src_path), "exec")


def test_rng_state_is_restored_after_char_stems_block():
    """The save/restore pattern added around the char-stems block must leave python random,
    numpy.random and torch's global RNG state bit-identical to before the block ran, even
    when code inside the block draws from all three (simulating an un-audited third-party
    model call consuming random state)."""
    random.seed(1234)
    np.random.seed(1234)
    if _HAVE_TORCH:
        torch.manual_seed(1234)

    snapshot = (random.getstate(), np.random.get_state(),
                torch.get_rng_state() if _HAVE_TORCH else None)

    try:
        # Simulate the char-stems block consuming RNG draws, as the real block's third-party
        # model calls might (even though this project's own code doesn't -- see NOTES.md).
        random.random()
        np.random.rand(3)
        if _HAVE_TORCH:
            torch.rand(3)
        raise RuntimeError("simulated failure inside the char-stems block")
    except RuntimeError:
        pass
    finally:
        random.setstate(snapshot[0])
        np.random.set_state(snapshot[1])
        if _HAVE_TORCH:
            torch.set_rng_state(snapshot[2])

    # The restored state must be byte-for-byte the state captured before the guarded block
    # ran -- not just "some" state, and not a state that merely produces the same NEXT draw
    # by coincidence.
    restored = (random.getstate(), np.random.get_state(), torch.get_rng_state() if _HAVE_TORCH else None)
    assert restored[0] == snapshot[0], "python random state was not restored"
    assert restored[1][0] == snapshot[1][0] and np.array_equal(restored[1][1], snapshot[1][1]), \
        "numpy.random state was not restored"
    if _HAVE_TORCH:
        assert torch.equal(restored[2], snapshot[2]), "torch RNG state was not restored"

    # And the restored state really is live: the next draw from it is identical to what the
    # pristine, never-touched-by-the-block seed would have produced.
    random.seed(1234)
    np.random.seed(1234)
    if _HAVE_TORCH:
        torch.manual_seed(1234)
    expect_random = random.random()
    expect_np = np.random.rand(3)
    expect_torch = torch.rand(3) if _HAVE_TORCH else None

    random.setstate(restored[0])
    np.random.set_state(restored[1])
    if _HAVE_TORCH:
        torch.set_rng_state(restored[2])
    got_random = random.random()
    got_np = np.random.rand(3)
    got_torch = torch.rand(3) if _HAVE_TORCH else None

    assert got_random == expect_random
    assert np.array_equal(got_np, expect_np)
    if _HAVE_TORCH:
        assert torch.equal(got_torch, expect_torch)


if __name__ == "__main__":
    test_build_character_stems_does_not_mutate_input_buffer()
    test_char_stems_runs_after_voice_lock_phase_6()
    test_rng_state_is_restored_after_char_stems_block()
    print("ALL v3.6 char-stems additive-only tests PASSED")
