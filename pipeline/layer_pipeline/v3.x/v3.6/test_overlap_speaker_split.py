#!/usr/bin/env python3
"""Pure-Python tests for v3.6 item 31 (overlap_speaker_split.py). No GPU, no SpeechBrain install
required: the SepFormer backend is mocked with a fake `model.separate_batch` that returns two known
synthetic tones, so the orchestration logic (acceptance/rejection, onset-based assignment, graceful
fallback) is exercised deterministically.
"""
from __future__ import annotations

import sys
import py_compile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlap_speaker_split as ovsplit

SR = 16000


class _SkipTest(Exception):
    """Raised by `_skip()` when a test genuinely cannot run in this environment (missing optional
    dependency). Must be visible as a distinct, explicit outcome in BOTH test runners this file
    supports -- never silently counted as a pass:
      - under pytest: delegates to `pytest.skip()`, which reports it as "skipped", not "passed".
      - under the `python test_overlap_speaker_split.py` runner (see __main__ below): caught
        separately from both PASS and FAIL and reported as "SKIP <name>: <reason>"."""


def _skip(reason: str) -> None:
    import os
    # Only defer to pytest.skip() when actually executing INSIDE a pytest run (pytest sets this env
    # var for the duration of each test) -- not merely because the `pytest` package happens to be
    # importable, which would otherwise make this raise `Skipped` even under the plain
    # `python test_overlap_speaker_split.py` runner below, where nothing catches it.
    if "PYTEST_CURRENT_TEST" in os.environ:
        import pytest
        pytest.skip(reason)
    raise _SkipTest(reason)


def tone(freq, dur_s, sr=SR, amp=0.3, phase=0.0):
    t = np.arange(int(dur_s * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


class _FakeTensor:
    """Minimal stand-in so separate_region's torch/librosa calls don't need real torch tensors
    beyond what our monkeypatched separate_region actually touches."""


def _make_two_speaker_mix(dur_s=2.0, f_a=150.0, f_b=400.0, onset_a=0.0, onset_b=0.4, sr=SR):
    n = int(dur_s * sr)
    full = np.zeros(n, dtype=np.float32)
    a = tone(f_a, dur_s, sr)
    b = tone(f_b, dur_s, sr)
    ia0 = int(onset_a * sr)
    ib0 = int(onset_b * sr)
    full[ia0:] += a[: n - ia0]
    full[ib0:] += b[: n - ib0]
    return full, a, b


def test_load_sepformer_missing_dependency_returns_none():
    # speechbrain is not expected to be installed in this CPU dev environment; if it somehow is,
    # this still just confirms load_sepformer never raises.
    ovsplit._SEP_CACHE.clear()
    try:
        m = ovsplit.load_sepformer("speechbrain/this-model-does-not-exist-xyz")
    except Exception as e:
        raise AssertionError(f"load_sepformer must never raise, got {e!r}")
    assert m is None


def test_separate_region_returns_none_when_backend_unavailable():
    voc = tone(150.0, 1.0)
    out = ovsplit.separate_region(voc, SR, 0.0, 1.0, model=None)
    # with model=None and no real speechbrain installed, load_sepformer(...) inside will also be None
    assert out is None or isinstance(out, list)  # never raises; None is the expected path here


def test_split_overlap_group_falls_back_when_separation_unavailable():
    full, a, b = _make_two_speaker_mix()
    items = [
        {"dialogue_id": "d1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "d1"},
        {"dialogue_id": "d1_s2", "start": 0.4, "end": 2.0, "analysis_window": [0.4, 2.0], "is_overlapping": True, "overlap_scene_group": "d1"},
    ]
    res = ovsplit.split_overlap_group(full, SR, items, model=None, log=lambda m: None)
    assert set(res) == {"d1_s1", "d1_s2"}
    for did, r in res.items():
        assert r["accepted"] is False
        assert r["audio"] is None
        assert isinstance(r["reason"], str) and r["reason"]


class _FakeSepModel:
    """Fakes SpeechBrain's SepformerSeparation.separate_batch: returns the two known clean tones
    (resampled to 8kHz by the real librosa.resample call inside separate_region) as two channels."""
    def separate_batch(self, x8k):
        import torch
        n = x8k.shape[-1]
        # Two distinguishable synthetic 8kHz streams: a low tone and a high tone, independent of
        # the actual input content -- good enough to exercise assignment/acceptance logic.
        t = np.arange(n) / 8000.0
        s0 = (0.3 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
        s1 = (0.3 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
        s1[: int(0.4 * 8000)] = 0.0  # speaker B's stream starts later, like onset_b above
        est = np.stack([s0, s1], axis=-1)[None, :, :]
        return torch.from_numpy(est)


def _speechbrain_available():
    try:
        import speechbrain  # noqa: F401
        import torch  # noqa: F401
        import librosa  # noqa: F401
        return True
    except Exception:
        return False


def test_split_overlap_group_accepts_and_assigns_when_backend_mocked():
    if not _speechbrain_available():
        # separate_region needs torch+librosa (SpeechBrain's own deps) even with a mocked model;
        # if this CPU dev box lacks them, this specific test is explicitly SKIPPED (not silently
        # counted as a pass) -- the fallback-path tests above already cover the no-backend behaviour
        # this environment hits, but the real-SepFormer-shaped assignment path genuinely isn't
        # exercised here and that gap must stay visible in the test output.
        _skip("speechbrain/torch/librosa not installed; cannot exercise the real SepFormer backend")
    full, a, b = _make_two_speaker_mix()
    items = [
        {"dialogue_id": "d1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "d1"},
        {"dialogue_id": "d1_s2", "start": 0.4, "end": 2.0, "analysis_window": [0.4, 2.0], "is_overlapping": True, "overlap_scene_group": "d1"},
    ]
    res = ovsplit.split_overlap_group(full, SR, items, model=_FakeSepModel(), log=lambda m: None)
    assert res["d1_s1"]["accepted"] is True
    assert res["d1_s2"]["accepted"] is True
    assert res["d1_s1"]["audio"] is not None and res["d1_s1"]["audio"].size > 0
    assert res["d1_s2"]["audio"] is not None and res["d1_s2"]["audio"].size > 0
    # the earlier-onset item (d1_s1) should get the stream with the stronger early-window energy
    assert not np.array_equal(res["d1_s1"]["audio"][: len(res["d1_s1"]["audio"])],
                               res["d1_s2"]["audio"][: len(res["d1_s1"]["audio"])])


def test_split_overlap_group_with_single_item_is_a_noop():
    full, _, _ = _make_two_speaker_mix()
    items = [{"dialogue_id": "solo", "start": 0.0, "end": 1.0, "is_overlapping": True, "overlap_scene_group": None}]
    res = ovsplit.split_overlap_group(full, SR, items, model=None, log=lambda m: None)
    assert res["solo"]["accepted"] is False
    assert "not a group" in res["solo"]["reason"]


class _FakeSepModelTwoStreamsOnly:
    """Same fake backend as `_FakeSepModel`, used to exercise the 3+-speaker guard: SepFormer-
    libri2mix always returns exactly 2 output channels, however many real speakers are actually
    talking, so this mock is intentionally identical regardless of how many `group_items` are passed
    in -- the point of the test is that `split_overlap_group` must reject the whole group rather than
    silently keep only 2 of 3 (or more) items' assignments."""
    def separate_batch(self, x8k):
        import torch
        n = x8k.shape[-1]
        t = np.arange(n) / 8000.0
        s0 = (0.3 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
        s1 = (0.3 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
        est = np.stack([s0, s1], axis=-1)[None, :, :]
        return torch.from_numpy(est)


def test_split_overlap_group_rejects_3plus_speakers_as_unsupported():
    if not _speechbrain_available():
        _skip("speechbrain/torch/librosa not installed; cannot exercise the real SepFormer backend")
    n = int(2.0 * SR)
    full = np.zeros(n, dtype=np.float32)
    full += tone(150.0, 2.0)
    full += tone(400.0, 2.0)
    full += tone(650.0, 2.0)
    # 3 simultaneous speakers sharing one overlap_scene_group -- SepFormer-libri2mix (mocked here)
    # only ever produces 2 streams, so this must be rejected outright, not silently split 2-of-3.
    items = [
        {"dialogue_id": "d3_s1", "start": 0.0, "end": 2.0, "analysis_window": [0.0, 2.0], "is_overlapping": True, "overlap_scene_group": "d3"},
        {"dialogue_id": "d3_s2", "start": 0.1, "end": 2.0, "analysis_window": [0.1, 2.0], "is_overlapping": True, "overlap_scene_group": "d3"},
        {"dialogue_id": "d3_s3", "start": 0.2, "end": 2.0, "analysis_window": [0.2, 2.0], "is_overlapping": True, "overlap_scene_group": "d3"},
    ]
    res = ovsplit.split_overlap_group(full, SR, items, model=_FakeSepModelTwoStreamsOnly(), log=lambda m: None)
    assert set(res) == {"d3_s1", "d3_s2", "d3_s3"}
    for did, r in res.items():
        assert r["accepted"] is False, f"{did} should not be accepted when group size != stream count"
        assert r["audio"] is None
        assert r["reason"] == "3plus_speakers_unsupported"


def test_split_overlap_group_embedding_refinement_no_double_assignment():
    if not _speechbrain_available():
        _skip("speechbrain/torch/librosa not installed; cannot exercise the real SepFormer backend")
    full, a, b = _make_two_speaker_mix()
    # Both items' supplied fingerprints score closest to the SAME stream under a naive independent
    # argmax -- the mutual-exclusion assignment must still give each item a DIFFERENT stream rather
    # than double-assigning one stream and dropping the other.
    shared_fp = [1.0, 0.0, 0.0]

    def embed_fn(stream_audio, sr):
        # Deterministic fake embedding: every stream embeds identically close to shared_fp, forcing
        # a tie that only mutual exclusion (not naive independent argmax) resolves correctly.
        return shared_fp

    items = [
        {"dialogue_id": "d1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "d1", "spk_emb": shared_fp},
        {"dialogue_id": "d1_s2", "start": 0.4, "end": 2.0, "analysis_window": [0.4, 2.0], "is_overlapping": True, "overlap_scene_group": "d1", "spk_emb": shared_fp},
    ]
    res = ovsplit.split_overlap_group(full, SR, items, model=_FakeSepModel(), embed_fn=embed_fn, log=lambda m: None)
    assert res["d1_s1"]["accepted"] is True and res["d1_s2"]["accepted"] is True
    a1, a2 = res["d1_s1"]["audio"], res["d1_s2"]["audio"]
    L = min(len(a1), len(a2))
    assert not np.array_equal(a1[:L], a2[:L]), "both items were assigned the same separated stream"


def test_split_all_overlap_groups_groups_by_scene_and_by_raw_timestamp_overlap():
    full, _, _ = _make_two_speaker_mix(dur_s=4.0)
    dialogues = [
        # a dash-tagged group (has overlap_scene_group)
        {"dialogue_id": "g1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "g1"},
        {"dialogue_id": "g1_s2", "start": 0.4, "end": 1.4, "analysis_window": [0.4, 1.4], "is_overlapping": True, "overlap_scene_group": "g1"},
        # a non-overlapping ordinary line -- must be ignored entirely
        {"dialogue_id": "normal", "start": 2.0, "end": 2.5, "is_overlapping": False},
        # two genuinely-overlapping lines with no dash tag / no overlap_scene_group
        {"dialogue_id": "ts1", "start": 3.0, "end": 3.6, "analysis_window": [3.0, 3.6], "is_overlapping": True, "overlap_scene_group": None},
        {"dialogue_id": "ts2", "start": 3.3, "end": 3.9, "analysis_window": [3.3, 3.9], "is_overlapping": True, "overlap_scene_group": None},
    ]
    res = ovsplit.split_all_overlap_groups(dialogues, full, SR, model=None, log=lambda m: None)
    assert set(res) == {"g1_s1", "g1_s2", "ts1", "ts2"}
    assert "normal" not in res


def test_module_is_importable_and_pipeline_file_still_compiles():
    # Compile-check the module itself and the pipeline files that wire it in (regression guard
    # for the wiring in layer_dub_v35.py -- mirrors test_late_line_fix.py's style).
    #
    # restructure/split-pipeline-entrypoint: layer_dub_pipeline.py is now a thin orchestrator;
    # `main()`'s --overlap-speaker-split flag still lives there, but the actual
    # overlap_split_audio wiring (and the item-83 shared-model/cache fix) now lives in
    # phases/phase4_anchors_overlap_split.py.
    here = Path(__file__).resolve().parent
    py_compile.compile(str(here / "overlap_speaker_split.py"), doraise=True)
    pipeline_file = here.parent / "v3.5.3" / "layer_dub_pipeline.py"
    phase4_file = here.parent / "v3.5.3" / "phases" / "phase4_anchors_overlap_split.py"
    py_compile.compile(str(pipeline_file), doraise=True)
    py_compile.compile(str(phase4_file), doraise=True)
    src = pipeline_file.read_text(encoding="utf-8") + phase4_file.read_text(encoding="utf-8")
    assert "overlap_speaker_split" in src
    assert "overlap_split_audio" in src
    assert "--overlap-speaker-split" in src


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    skipped = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except _SkipTest as e:
            print(f"SKIP {t.__name__}: {e}")
            skipped += 1
        except Exception:
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    failed = len(tests) - passed - skipped
    print(f"{passed}/{len(tests)} passed, {skipped} skipped, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
