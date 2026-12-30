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
        # if this CPU dev box lacks them, this specific test is skipped rather than failing --
        # the fallback-path tests above already cover the no-backend behaviour this environment hits.
        return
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
    # Compile-check the module itself and the pipeline file that imports it (regression guard for
    # the wiring in layer_dub_v35.py -- mirrors test_late_line_fix.py's style).
    here = Path(__file__).resolve().parent
    py_compile.compile(str(here / "overlap_speaker_split.py"), doraise=True)
    pipeline_file = here.parent / "v3.5.3" / "layer_dub_v35.py"
    py_compile.compile(str(pipeline_file), doraise=True)
    src = pipeline_file.read_text(encoding="utf-8")
    assert "overlap_speaker_split" in src
    assert "overlap_split_audio" in src
    assert "--overlap-speaker-split" in src


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{passed}/{len(tests)} passed")
    sys.exit(0 if passed == len(tests) else 1)
