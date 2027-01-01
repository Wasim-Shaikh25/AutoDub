"""Tests for autodub.audio.overlap_audio, ported from the deleted layer_pipeline tree's
v3.x/v3.6/overlap_speaker_split.py and its own test_overlap_speaker_split.py (ISSUES.md item
31), adapted to this module's reuse of audio.char_stems's shared SepFormer loader/cache instead
of a second, independent one.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import autodub.audio.char_stems as char_stems
import autodub.audio.overlap_audio as overlap_audio

SR = 16000


def tone(freq: float, dur_s: float, sr: int = SR, amp: float = 0.3, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(dur_s * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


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


def _speechbrain_available() -> bool:
    try:
        import librosa  # noqa: F401
        import speechbrain  # noqa: F401
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def test_load_sepformer_missing_dependency_returns_none():
    char_stems._SEPARATOR_CACHE.clear()
    try:
        model = overlap_audio.load_sepformer("speechbrain/this-model-does-not-exist-xyz")
    except Exception as exc:  # pragma: no cover - this is exactly what must never happen
        raise AssertionError(f"load_sepformer must never raise, got {exc!r}")
    assert model is None or _speechbrain_available()


def test_separate_region_returns_none_or_list_never_raises():
    voc = tone(150.0, 1.0)
    out = overlap_audio.separate_region(voc, SR, 0.0, 1.0, model=None)
    assert out is None or isinstance(out, list)


def test_separate_region_rejects_region_shorter_than_min_region_s():
    voc = tone(150.0, 1.0)
    out = overlap_audio.separate_region(voc, SR, 0.0, 0.05, model=None)
    assert out is None


def test_split_overlap_group_falls_back_when_separation_unavailable():
    full, _a, _b = _make_two_speaker_mix()
    items = [
        {"dialogue_id": "d1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "d1"},
        {"dialogue_id": "d1_s2", "start": 0.4, "end": 2.0, "analysis_window": [0.4, 2.0], "is_overlapping": True, "overlap_scene_group": "d1"},
    ]
    res = overlap_audio.split_overlap_group(full, SR, items, model=None, log=lambda m: None)
    assert set(res) == {"d1_s1", "d1_s2"}
    for _did, r in res.items():
        assert r["accepted"] is False
        assert r["audio"] is None
        assert isinstance(r["reason"], str) and r["reason"]


class _FakeSepModel:
    """Fakes SpeechBrain's SepformerSeparation.separate_batch: returns two known, distinguishable
    synthetic tones regardless of input content -- enough to exercise assignment/acceptance
    logic deterministically without a real model."""

    def separate_batch(self, x8k):
        import torch

        n = x8k.shape[-1]
        t = np.arange(n) / 8000.0
        s0 = (0.3 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
        s1 = (0.3 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
        s1[: int(0.4 * 8000)] = 0.0  # speaker B's stream starts later, like onset_b above
        est = np.stack([s0, s1], axis=-1)[None, :, :]
        return torch.from_numpy(est)


class _FakeSepModelTwoStreamsOnly:
    """Same fake backend, used to exercise the 3+-speaker guard: SepFormer-libri2mix always
    returns exactly 2 channels, however many real speakers are actually talking."""

    def separate_batch(self, x8k):
        import torch

        n = x8k.shape[-1]
        t = np.arange(n) / 8000.0
        s0 = (0.3 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
        s1 = (0.3 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
        est = np.stack([s0, s1], axis=-1)[None, :, :]
        return torch.from_numpy(est)


def _skip_without_speechbrain():
    if not _speechbrain_available():
        pytest.skip("speechbrain/torch/librosa not installed; cannot exercise the real SepFormer backend")


def test_split_overlap_group_accepts_and_assigns_when_backend_mocked():
    _skip_without_speechbrain()
    full, _a, _b = _make_two_speaker_mix()
    items = [
        {"dialogue_id": "d1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "d1"},
        {"dialogue_id": "d1_s2", "start": 0.4, "end": 2.0, "analysis_window": [0.4, 2.0], "is_overlapping": True, "overlap_scene_group": "d1"},
    ]
    res = overlap_audio.split_overlap_group(full, SR, items, model=_FakeSepModel(), log=lambda m: None)
    assert res["d1_s1"]["accepted"] is True
    assert res["d1_s2"]["accepted"] is True
    assert res["d1_s1"]["audio"] is not None and res["d1_s1"]["audio"].size > 0
    assert res["d1_s2"]["audio"] is not None and res["d1_s2"]["audio"].size > 0
    length = min(len(res["d1_s1"]["audio"]), len(res["d1_s2"]["audio"]))
    assert not np.array_equal(res["d1_s1"]["audio"][:length], res["d1_s2"]["audio"][:length])


def test_split_overlap_group_with_single_item_is_a_noop():
    full, _a, _b = _make_two_speaker_mix()
    items = [{"dialogue_id": "solo", "start": 0.0, "end": 1.0, "is_overlapping": True, "overlap_scene_group": None}]
    res = overlap_audio.split_overlap_group(full, SR, items, model=None, log=lambda m: None)
    assert res["solo"]["accepted"] is False
    assert "not a group" in res["solo"]["reason"]


def test_split_overlap_group_rejects_3plus_speakers_as_unsupported():
    _skip_without_speechbrain()
    n = int(2.0 * SR)
    full = np.zeros(n, dtype=np.float32)
    full += tone(150.0, 2.0)
    full += tone(400.0, 2.0)
    full += tone(650.0, 2.0)
    items = [
        {"dialogue_id": "d3_s1", "start": 0.0, "end": 2.0, "analysis_window": [0.0, 2.0], "is_overlapping": True, "overlap_scene_group": "d3"},
        {"dialogue_id": "d3_s2", "start": 0.1, "end": 2.0, "analysis_window": [0.1, 2.0], "is_overlapping": True, "overlap_scene_group": "d3"},
        {"dialogue_id": "d3_s3", "start": 0.2, "end": 2.0, "analysis_window": [0.2, 2.0], "is_overlapping": True, "overlap_scene_group": "d3"},
    ]
    res = overlap_audio.split_overlap_group(full, SR, items, model=_FakeSepModelTwoStreamsOnly(), log=lambda m: None)
    assert set(res) == {"d3_s1", "d3_s2", "d3_s3"}
    for did, r in res.items():
        assert r["accepted"] is False, f"{did} should not be accepted when group size != stream count"
        assert r["audio"] is None
        assert r["reason"] == "3plus_speakers_unsupported"


def test_split_overlap_group_embedding_refinement_no_double_assignment():
    _skip_without_speechbrain()
    full, _a, _b = _make_two_speaker_mix()
    shared_fp = [1.0, 0.0, 0.0]

    def embed_fn(stream_audio, sr):
        return shared_fp

    items = [
        {"dialogue_id": "d1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "d1", "spk_emb": shared_fp},
        {"dialogue_id": "d1_s2", "start": 0.4, "end": 2.0, "analysis_window": [0.4, 2.0], "is_overlapping": True, "overlap_scene_group": "d1", "spk_emb": shared_fp},
    ]
    res = overlap_audio.split_overlap_group(full, SR, items, model=_FakeSepModel(), embed_fn=embed_fn, log=lambda m: None)
    assert res["d1_s1"]["accepted"] is True and res["d1_s2"]["accepted"] is True
    a1, a2 = res["d1_s1"]["audio"], res["d1_s2"]["audio"]
    length = min(len(a1), len(a2))
    assert not np.array_equal(a1[:length], a2[:length]), "both items were assigned the same separated stream"


def test_split_all_overlap_groups_groups_by_scene_and_by_raw_timestamp_overlap():
    full, _a, _b = _make_two_speaker_mix(dur_s=4.0)
    dialogues = [
        {"dialogue_id": "g1_s1", "start": 0.0, "end": 1.0, "analysis_window": [0.0, 1.0], "is_overlapping": True, "overlap_scene_group": "g1"},
        {"dialogue_id": "g1_s2", "start": 0.4, "end": 1.4, "analysis_window": [0.4, 1.4], "is_overlapping": True, "overlap_scene_group": "g1"},
        {"dialogue_id": "normal", "start": 2.0, "end": 2.5, "is_overlapping": False},
        {"dialogue_id": "ts1", "start": 3.0, "end": 3.6, "analysis_window": [3.0, 3.6], "is_overlapping": True, "overlap_scene_group": None},
        {"dialogue_id": "ts2", "start": 3.3, "end": 3.9, "analysis_window": [3.3, 3.9], "is_overlapping": True, "overlap_scene_group": None},
    ]
    res = overlap_audio.split_all_overlap_groups(dialogues, full, SR, model=None, log=lambda m: None)
    assert set(res) == {"g1_s1", "g1_s2", "ts1", "ts2"}
    assert "normal" not in res


def test_overlap_audio_shares_char_stems_sepformer_cache():
    """This module must reuse audio.char_stems's SepFormer loader/cache rather than loading a
    second, independent separator instance (per this phase's brief: both modules do SepFormer-
    based separation, and only one shared model/cache should exist)."""
    assert overlap_audio._load_sepformer is char_stems.load_sepformer
    assert overlap_audio._char_stems_separate_region is char_stems.separate_region
