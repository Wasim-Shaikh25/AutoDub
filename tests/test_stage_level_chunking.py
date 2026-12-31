"""Chunk mode shares one translation and one loudness target, cuts on keyframes, and reports its joins."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from autodub import chunks as chunks_mod
from autodub import pipeline as pipeline_mod
from autodub.audio.ffmpeg import run_ffmpeg
from autodub.audio.io import load_wav, save_wav
from autodub.chunks import (
    check_joins,
    chunk_offsets,
    merge_chunks,
    prepare_shared_voice_bank,
    run_chunk,
    snap_cuts_to_keyframes,
)
from autodub.config import get_settings
from tests.test_chunk_reuse import _settings, gop_video  # noqa: F401  (fixture)


def _prepare_shared(tmp_path: Path, video: Path):
    settings = _settings()
    prep, bank = tmp_path / "out" / "_prepare", tmp_path / "out" / "voice_bank"
    meta = prepare_shared_voice_bank(video, prep, settings, voice_bank_dir=bank, translate=True)
    return settings, prep, bank, meta


# ---- C4: Demucs input stays on the CPU -------------------------------------------------------------


def test_demucs_input_is_not_moved_to_the_gpu(tmp_path, monkeypatch):
    from autodub.stages import extract as extract_mod

    moved: list = []

    class T:
        def __init__(self, a): self.a = a
        def unsqueeze(self, _): return T(self.a[None])
        def to(self, device): moved.append(device); return self
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self.a

    class Model:
        samplerate = 16000
        sources = ["drums", "bass", "other", "vocals"]
        def to(self, _): return self
        def eval(self): return self
        def cpu(self): return self

    seen = {}

    def apply_model(model, tensor, device=None, split=None, overlap=None):
        seen["tensor"], seen["device"] = tensor, device
        return [[T(np.full((2, 1600), 0.1, dtype=np.float32)) for _ in range(4)]]

    class NoGrad:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    torch = types.SimpleNamespace(
        from_numpy=lambda a: T(a), no_grad=NoGrad, cuda=types.SimpleNamespace(empty_cache=lambda: None)
    )
    demucs = types.ModuleType("demucs")
    apply_mod, pre_mod = types.ModuleType("demucs.apply"), types.ModuleType("demucs.pretrained")
    apply_mod.apply_model = apply_model
    pre_mod.get_model = lambda name: Model()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "demucs", demucs)
    monkeypatch.setitem(sys.modules, "demucs.apply", apply_mod)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", pre_mod)
    monkeypatch.setattr(extract_mod, "resolve_device", lambda _: "cuda")
    monkeypatch.setattr(extract_mod, "unload", lambda: None)

    wav = tmp_path / "a.wav"
    save_wav(wav, np.full((1600, 2), 0.1, dtype=np.float32), 16000)
    extract_mod._demucs_separate(wav, tmp_path / "v.wav", tmp_path / "b.wav", get_settings(device="cuda"))
    assert seen["device"] == "cuda"
    assert moved == [], "the episode-wide mix must stay on the CPU; apply_model moves segments itself"


# ---- C3: cuts on keyframes, audio placed where the video is, join report ---------------------------


@pytest.fixture()
def long_video(tmp_path: Path) -> Path:
    """40 s, a keyframe every second: room for the 8 s minimum chunk length."""
    video = tmp_path / "long.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=black:s=160x120:d=40:r=24", "-c:v", "libx264", "-g", "24",
                "-keyint_min", "24", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(video)])
    return video


def _two_chunks():
    return [{"index": 0, "start": 0.0, "end": 20.5, "count": 2}, {"index": 1, "start": 20.5, "end": 40.0, "count": 2}]


def test_cut_moves_to_the_nearest_keyframe_that_is_outside_every_line(long_video):
    chunks = _two_chunks()
    # Keyframes 20, 21 and 22 fall inside a line; 19 (1.5 s away) and 23 (2.5 s away) do not.
    snapped = snap_cuts_to_keyframes(long_video, chunks, speech_spans=[(19.5, 22.5)])
    assert snapped[1]["start"] == pytest.approx(19.0, abs=0.01) and snapped[0]["end"] == snapped[1]["start"]
    assert snapped[1]["keyframe_cut"] is True
    assert chunks == _two_chunks(), "the input is not modified"


def test_without_speech_info_the_nearest_keyframe_wins(long_video):
    snapped = snap_cuts_to_keyframes(long_video, _two_chunks())
    assert snapped[1]["start"] in (pytest.approx(20.0, abs=0.01), pytest.approx(21.0, abs=0.01))
    assert snapped[1]["start"] >= round(snapped[1]["start"]) - 1e-9, "never round below the keyframe"


def test_a_cut_stays_put_and_is_flagged_when_no_keyframe_is_in_a_gap(long_video, monkeypatch):
    snapped = snap_cuts_to_keyframes(long_video, _two_chunks(), speech_spans=[(0.0, 40.0)])
    assert snapped[1]["start"] == 20.5 and snapped[0]["end"] == 20.5 and snapped[1]["keyframe_cut"] is False
    monkeypatch.setattr(chunks_mod, "keyframes_between", lambda *a, **k: [])
    assert snap_cuts_to_keyframes(long_video, _two_chunks())[1]["keyframe_cut"] is False


def test_join_report_lists_cuts_that_are_not_on_a_keyframe(tmp_path):
    sr = 16000
    wav = tmp_path / "m.wav"
    save_wav(wav, np.full((4 * sr, 2), 0.1, dtype=np.float32), sr)
    (tmp_path / "chunks.json").write_text(json.dumps(
        [{"index": 0}, {"index": 1, "keyframe_cut": False}]), encoding="utf-8")
    report = json.loads(check_joins(tmp_path, [{"index": 0, "outputs": {}}, {"index": 1, "outputs": {}}],
                                    {0: 0.0, 1: 2.0}, wav, None).read_text(encoding="utf-8"))
    assert report["cuts_not_on_keyframe"] == [1]
    assert any("not on a keyframe" in w for w in report["warnings"])


def test_chunk_offsets_follow_the_footage_the_merged_video_holds(tmp_path, monkeypatch):
    files = {}
    for name, length in (("a", 3.0), ("b", 3.5), ("c", 2.0)):
        files[name] = tmp_path / f"{name}.mp4"
        files[name].write_bytes(b"x")
    lengths = {str(files["a"]): 3.0, str(files["b"]): 3.5, str(files["c"]): 2.0}
    monkeypatch.setattr(chunks_mod, "probe_duration", lambda p: lengths[str(p)])
    metas = [{"index": i, "start": 10.0 * i, "end": 10.0 * i + 3, "video": str(files[n]), "outputs": {}}
             for i, n in enumerate("abc")]
    offsets = chunk_offsets(metas)
    assert offsets == {0: 0.0, 1: 3.0, 2: 6.5}, "not the planned cuts at 0/10/20"


def test_chunk_offsets_fall_back_to_the_plan_when_a_length_cannot_be_read(tmp_path):
    metas = [{"index": 0, "start": 0.0, "end": 5.0, "outputs": {}}, {"index": 1, "start": 5.0, "end": 9.0, "outputs": {}}]
    assert chunk_offsets(metas) == {0: 0.0, 1: 5.0}


def test_chunks_without_video_keep_the_planned_starts_even_if_their_mixes_are_padded(tmp_path):
    root = tmp_path / "chunks"
    metas = []
    for i, length in enumerate((3.2, 3.0)):  # chunk 0's mix is 0.2 s longer than its footage
        wav = tmp_path / f"m{i}.wav"
        save_wav(wav, np.zeros((int(length * 16000), 2), dtype=np.float32), 16000)
        metas.append({"index": i, "start": 3.0 * i, "end": 3.0 * i + 3, "outputs": {"mixed_wav": str(wav)}})
    assert chunk_offsets(metas) == {0: 0.0, 1: 3.0}


def test_merge_places_each_chunk_after_the_previous_chunks_footage(tmp_path):
    root = tmp_path / "chunks"
    for i, level in enumerate((0.2, 0.5)):
        d = root / f"chunk_{i:03d}"
        d.mkdir(parents=True)
        wav = d / "mix.wav"
        save_wav(wav, np.full((3 * 16000, 2), level, dtype=np.float32), 16000)
        clip = d / "slice.mp4"
        run_ffmpeg(["-f", "lavfi", "-i", "color=c=black:s=160x120:d=3:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)])
        # The planned cut says 4 s, but chunk 0 only holds 3 s of footage, so chunk 1 goes at 3 s.
        meta = {"index": i, "count": 2, "start": 4.0 * i, "end": 4.0 * i + 3, "video": str(clip),
                "outputs": {"mixed_wav": str(wav)}}
        (d / "chunk_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    out = merge_chunks(root, "ep", audio_only=True)
    audio, sr = load_wav(Path(out["mixed_wav"]))
    assert audio[int(2.5 * sr), 0] == pytest.approx(0.2, abs=0.02)
    assert audio[int(3.5 * sr), 0] == pytest.approx(0.5, abs=0.02)
    assert audio.shape[0] / sr == pytest.approx(6.0, abs=0.1)
    assert Path(out["joins_report"]).is_file()


def test_join_report_flags_a_level_step_and_an_audio_video_gap(tmp_path, monkeypatch):
    sr = 16000
    wav = tmp_path / "merged.wav"
    rng = np.random.default_rng(1)
    quiet = (rng.standard_normal((6 * sr, 2)) * 0.05).astype(np.float32)
    loud = (rng.standard_normal((6 * sr, 2)) * 0.20).astype(np.float32)  # +12 dB
    save_wav(wav, np.concatenate([quiet, loud]), sr)
    metas = [{"index": 0, "outputs": {}}, {"index": 1, "outputs": {}}]
    path = check_joins(tmp_path, metas, {0: 0.0, 1: 6.0}, wav, None)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["joins"][0]["jump_db"] == pytest.approx(12.0, abs=1.5)
    assert any("level steps" in w for w in report["warnings"])

    flat = tmp_path / "flat.wav"
    save_wav(flat, np.concatenate([quiet, quiet]), sr)
    calm = json.loads(check_joins(tmp_path, metas, {0: 0.0, 1: 6.0}, flat, None).read_text(encoding="utf-8"))
    assert calm["warnings"] == []

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(chunks_mod, "probe_duration", lambda p: 12.0 if str(p).endswith("flat.wav") else 11.5)
    gap = json.loads(check_joins(tmp_path, metas, {0: 0.0, 1: 6.0}, flat, video).read_text(encoding="utf-8"))
    assert gap["merged_audio_minus_video_s"] == pytest.approx(0.5)
    assert any("merged audio" in w for w in gap["warnings"])


# ---- C2: one translation and one loudness target for every chunk -----------------------------------


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_prepare_pass_translates_the_episode_once_and_measures_one_loudness_target(tmp_path, gop_video):
    _, prep, _, meta = _prepare_shared(tmp_path, gop_video)
    assert meta["translated"] is True
    assert isinstance(meta["target_lufs"], float)
    assert (prep / "stage4" / "translated.json").is_file()
    plain = prepare_shared_voice_bank(gop_video, tmp_path / "p2", _settings(), voice_bank_dir=tmp_path / "b2")
    assert plain["translated"] is False and plain["target_lufs"] is None
    assert not (tmp_path / "p2" / "stage4" / "translated.json").exists()


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_a_failed_whole_episode_translation_leaves_chunks_to_translate_themselves(tmp_path, gop_video, monkeypatch):
    monkeypatch.setattr(chunks_mod, "run_translate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("llm down")))
    meta = prepare_shared_voice_bank(gop_video, tmp_path / "p", _settings(), voice_bank_dir=tmp_path / "b", translate=True)
    assert meta["translated"] is False
    assert not (tmp_path / "p" / "stage4" / "translated.json").exists()


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_chunk_takes_its_lines_from_the_shared_translation_without_running_stage_4(tmp_path, gop_video, monkeypatch):
    settings, prep, bank, _ = _prepare_shared(tmp_path, gop_video)

    def boom(*a, **k):
        raise AssertionError("stage 4 must not run when the episode was translated once")

    monkeypatch.setattr(pipeline_mod, "run_translate", boom)
    meta = run_chunk(gop_video, tmp_path / "out" / "c", settings, start=2.5, end=6.0, index=1, count=2,
                     voice_bank_dir=bank, resume=False, reuse_prepared=prep)
    work = next(Path(meta["output_dir"]).glob(".work_*"))
    rows = json.loads((work / "stage4" / "translated.json").read_text(encoding="utf-8"))
    shared = {r["id"]: r for r in json.loads((prep / "stage4" / "translated.json").read_text(encoding="utf-8"))}
    assert rows and {r["id"] for r in rows} <= set(shared)
    for r in rows:  # shifted onto the chunk's timeline, which starts at the 2.0 s keyframe
        assert r["translated"] == shared[r["id"]]["translated"]
        assert r["start"] == pytest.approx(shared[r["id"]]["start"] - 2.0, abs=0.1)
    assert 4 in json.loads((work / "checkpoint.json").read_text(encoding="utf-8"))["completed_stages"]
    assert Path(meta["outputs"]["mixed_wav"]).exists()


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_chunk_translates_itself_when_the_shared_translation_misses_a_line(tmp_path, gop_video, monkeypatch):
    settings, prep, bank, _ = _prepare_shared(tmp_path, gop_video)
    path = prep / "stage4" / "translated.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(rows[:-1]), encoding="utf-8")  # drop the last line
    calls = []
    real = pipeline_mod.run_translate
    monkeypatch.setattr(pipeline_mod, "run_translate", lambda *a, **k: calls.append(1) or real(*a, **k))
    meta = run_chunk(gop_video, tmp_path / "out" / "c", settings, start=0.0, end=6.0, index=0, count=1,
                     voice_bank_dir=bank, resume=False, reuse_prepared=prep)
    assert calls, "a missing line must send the chunk back to its own stage 4"
    assert Path(meta["outputs"]["mixed_wav"]).exists()


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_chunks_match_the_episode_loudness_instead_of_their_own(tmp_path, gop_video, monkeypatch):
    settings, prep, bank, meta = _prepare_shared(tmp_path, gop_video)
    seen = []

    class Recorder:
        def __init__(self, s): seen.append(s)
        def run(self, *a, **k): return {}

    monkeypatch.setattr(chunks_mod, "DubPipeline", Recorder)
    kw = dict(start=0.0, end=6.0, index=0, count=1, voice_bank_dir=bank, resume=False)
    run_chunk(gop_video, tmp_path / "o1", settings, reuse_prepared=prep, **kw)
    assert seen[-1].loudness_mode == "fixed" and seen[-1].loudness_lufs == pytest.approx(meta["target_lufs"])
    assert settings.loudness_mode == "match", "the caller's settings are not changed"
    run_chunk(gop_video, tmp_path / "o2", settings, **kw)  # no prepare pass: each chunk matches itself
    assert seen[-1].loudness_mode == "match"
    fixed = settings.model_copy(update={"loudness_mode": "fixed", "loudness_lufs": -20.0})
    run_chunk(gop_video, tmp_path / "o3", fixed, reuse_prepared=prep, **kw)
    assert seen[-1].loudness_mode == "fixed" and seen[-1].loudness_lufs == -20.0


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_prepare_reuses_the_shared_translation_while_transcript_and_settings_match(tmp_path, gop_video, monkeypatch):
    settings, prep, bank = _settings(), tmp_path / "p", tmp_path / "b"
    first = prepare_shared_voice_bank(gop_video, prep, settings, voice_bank_dir=bank, translate=True)
    assert first["translated"] is True
    calls = []
    real = chunks_mod.run_translate
    monkeypatch.setattr(chunks_mod, "run_translate", lambda *a, **k: calls.append(1) or real(*a, **k))
    again = prepare_shared_voice_bank(gop_video, prep, settings, voice_bank_dir=bank, translate=True)
    assert again["translated"] is True and calls == [], "same transcript and settings: no second LLM pass"
    # A mix-only setting does not touch translation.
    prepare_shared_voice_bank(gop_video, prep, settings.model_copy(update={"loudness_lufs": -20.0}),
                              voice_bank_dir=bank, translate=True)
    assert calls == []
    # A translation setting changes the key, so the episode is translated again.
    prepare_shared_voice_bank(gop_video, prep, settings.model_copy(update={"target_lang": "fr"}),
                              voice_bank_dir=bank, translate=True)
    assert calls == [1]
