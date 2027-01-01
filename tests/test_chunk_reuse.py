from __future__ import annotations

import json
from pathlib import Path

import pytest

from autodub import chunks as chunks_mod
from autodub import pipeline as pipeline_mod
from autodub.audio.ffmpeg import run_ffmpeg
from autodub.chunks import keyframe_at_or_before, prepare_shared_voice_bank, run_chunk
from autodub.config import get_settings
from tests.conftest import write_dialogue_bed


@pytest.fixture()
def gop_video(tmp_path: Path) -> Path:
    """Six-second video with a keyframe every second, so a chunk slice starts before its nominal start."""
    wav = write_dialogue_bed(tmp_path / "bed.wav")
    video = tmp_path / "ep.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=black:s=320x240:d=6:r=24", "-i", str(wav), "-c:v", "libx264",
                "-g", "24", "-keyint_min", "24", "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-shortest", str(video)])
    return video


def _settings():
    return get_settings(backend="stub", tts="stub", translator="stub", device="cpu", audio_only=True)


def _segments(chunk_dir: Path) -> list[dict]:
    path = next(chunk_dir.glob(".work_*/stage2/segments.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare(tmp_path: Path, video: Path):
    settings = _settings()
    prep = tmp_path / "out" / "_prepare"
    bank = tmp_path / "out" / "voice_bank"
    prepare_shared_voice_bank(video, prep, settings, voice_bank_dir=bank)
    return settings, prep, bank


def test_keyframe_probe_matches_ffmpeg_copy_seek(gop_video):
    assert keyframe_at_or_before(gop_video, 2.5) == pytest.approx(2.0, abs=0.02)
    assert keyframe_at_or_before(gop_video, 0.2) == pytest.approx(0.0, abs=0.02)


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_reused_chunk_matches_a_chunk_that_reran_stages_1_to_3(tmp_path, gop_video):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    out = tmp_path / "out"
    kw = dict(start=2.5, end=6.0, count=2, voice_bank_dir=bank, resume=False)
    fresh = run_chunk(gop_video, out / "fresh", settings, index=0, **kw)
    reused = run_chunk(gop_video, out / "reused", settings, index=0, reuse_prepared=prep, **kw)
    a, b = _segments(Path(fresh["output_dir"])), _segments(Path(reused["output_dir"]))
    assert len(a) == len(b) >= 1
    prepared = {round(float(r["start"]), 1): r["speaker"] for r in json.loads(
        next(prep.glob("stage2/segments.json")).read_text(encoding="utf-8"))}
    for x, y in zip(a, b):
        assert x["start"] == pytest.approx(y["start"], abs=0.08)
        assert x["end"] == pytest.approx(y["end"], abs=0.08)
    # A re-run chunk re-clusters on its own slice and may renumber speakers; a reused chunk keeps the
    # episode-wide IDs, so every reused line carries the speaker the prepare pass gave that line.
    assert {r["speaker"] for r in b} <= set(prepared.values())
    assert Path(reused["outputs"]["mixed_wav"]).exists() and Path(reused["outputs"]["dubbed_srt"]).exists()


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_reused_chunk_does_not_run_stages_1_to_3(tmp_path, gop_video, monkeypatch):
    settings, prep, bank = _prepare(tmp_path, gop_video)

    def boom(*a, **k):
        raise AssertionError("stage 1-3 must not run when the prepare pass is reused")

    for name in ("run_extract", "run_transcribe", "run_speaker_refs"):
        monkeypatch.setattr(pipeline_mod, name, boom)
    meta = run_chunk(gop_video, tmp_path / "out" / "c", settings, start=2.5, end=6.0, index=1, count=2,
                     voice_bank_dir=bank, resume=False, reuse_prepared=prep)
    assert Path(meta["outputs"]["mixed_wav"]).exists()
    ckpt = json.loads(next(Path(meta["output_dir"]).glob(".work_*/checkpoint.json")).read_text(encoding="utf-8"))
    assert {1, 2, 3} <= set(ckpt["completed_stages"])


@pytest.mark.parametrize("reason", ["no_keyframe", "duration_mismatch", "no_prepare"])
@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_falls_back_to_running_stages_when_reuse_is_not_possible(tmp_path, gop_video, monkeypatch, reason):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    calls = []
    for name in ("run_extract", "run_transcribe", "run_speaker_refs"):
        real = getattr(pipeline_mod, name)
        monkeypatch.setattr(pipeline_mod, name, lambda *a, _r=real, _n=name, **k: calls.append(_n) or _r(*a, **k))
    if reason == "no_keyframe":
        monkeypatch.setattr(chunks_mod, "keyframe_at_or_before", lambda *a, **k: None)
    elif reason == "duration_mismatch":
        monkeypatch.setattr(chunks_mod, "probe_duration", lambda *a, **k: 99.0)
    else:
        (prep / "stage2" / "segments.json").unlink()
    meta = run_chunk(gop_video, tmp_path / "out" / "c", settings, start=2.5, end=6.0, index=1, count=2,
                     voice_bank_dir=bank, resume=False, reuse_prepared=prep)
    assert calls == ["run_extract", "run_transcribe", "run_speaker_refs"]
    assert Path(meta["outputs"]["mixed_wav"]).exists()


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_resume_skips_seeding_and_stages_1_to_3(tmp_path, gop_video, monkeypatch):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    out = tmp_path / "out" / "c"
    run_chunk(gop_video, out, settings, start=2.5, end=6.0, index=1, count=2, voice_bank_dir=bank,
              resume=False, reuse_prepared=prep)
    seeded = []
    real = chunks_mod.make_prepare_seeder
    monkeypatch.setattr(chunks_mod, "make_prepare_seeder", lambda *a, **k: (lambda *x: seeded.append(1) or True))
    run_chunk(gop_video, out, settings, start=2.5, end=6.0, index=1, count=2, voice_bank_dir=bank,
              resume=True, reuse_prepared=prep)
    assert seeded == []  # stages 1-3 already complete, nothing to seed
    assert real is not None


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_chunks_sharing_one_settings_object_get_stable_resume_keys(tmp_path, gop_video):
    """Stage 4 flips llm_verify on the settings it gets; that must not change the next chunk's resume key."""
    settings, prep, bank = _prepare(tmp_path, gop_video)
    out = tmp_path / "out" / "c"
    kw = dict(start=2.5, end=6.0, index=1, count=2, voice_bank_dir=bank, reuse_prepared=prep)
    before = settings.llm_verify
    run_chunk(gop_video, out, settings, resume=False, **kw)
    assert settings.llm_verify == before
    first = json.loads(next(out.glob("**/.work_*/checkpoint.json")).read_text(encoding="utf-8"))["cache_key"]
    run_chunk(gop_video, out, settings, resume=True, **kw)
    second = json.loads(next(out.glob("**/.work_*/checkpoint.json")).read_text(encoding="utf-8"))["cache_key"]
    assert first == second


@pytest.fixture()
def offset_video(tmp_path: Path) -> Path:
    """Transport stream whose first timestamp is not 0 (like a broadcast rip), keyframe every second."""
    wav = write_dialogue_bed(tmp_path / "bed2.wav")
    video = tmp_path / "ep_offset.ts"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=black:s=320x240:d=6:r=24", "-i", str(wav), "-c:v", "libx264",
                "-g", "24", "-keyint_min", "24", "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-shortest", "-output_ts_offset", "5", str(video)])
    return video


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_reused_chunk_lines_up_when_the_source_does_not_start_at_zero(tmp_path, offset_video, monkeypatch):
    """With a source that starts at ~6.4 s, ffmpeg -ss counts from the container start. Before the fix the
    probe asked for a keyframe at 2.5 s absolute, found none, and silently fell back to re-running stages 1-3."""
    from autodub.audio.ffmpeg import probe_av_timing

    assert probe_av_timing(offset_video)["format_start"] >= 4.0  # the premise of the test
    settings, prep, bank = _prepare(tmp_path, offset_video)
    meta = json.loads((prep / "voice_bank.json").read_text(encoding="utf-8"))
    assert meta["format_start"] >= 4.0 and meta["video_start"] >= 4.0

    def boom(*a, **k):
        raise AssertionError("seeding failed and stages 1-3 ran instead")

    for name in ("run_extract", "run_transcribe", "run_speaker_refs"):
        monkeypatch.setattr(pipeline_mod, name, boom)
    reused = run_chunk(offset_video, tmp_path / "out" / "reused", settings, start=2.5, end=6.0, index=0, count=2,
                       voice_bank_dir=bank, resume=False, reuse_prepared=prep)
    prepared = json.loads((prep / "stage2" / "segments.json").read_text(encoding="utf-8"))
    got = _segments(Path(reused["output_dir"]))
    # Keyframes are every second, so the copy-slice starts at 2.0 s and the chunk timeline is the prepared one minus 2.0.
    expected = [(float(r["start"]) - 2.0, float(r["end"]) - 2.0) for r in prepared if float(r["start"]) >= 2.0]
    assert len(got) == len(expected) >= 1
    for row, (start, end) in zip(got, expected):
        assert row["start"] == pytest.approx(start, abs=0.06)
        assert row["end"] == pytest.approx(end, abs=0.06)


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_seeded_chunk_carries_subtitle_crosscheck_and_clamps_word_times(tmp_path, gop_video):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    (prep / "stage2" / "subtitle_crosscheck.json").write_text('{"untrusted": ["seg_0001"]}', encoding="utf-8")
    segs = json.loads((prep / "stage2" / "segments.json").read_text(encoding="utf-8"))
    segs[-1]["words"] = [{"word": "late", "start": float(segs[-1]["start"]), "end": 99.0}]
    (prep / "stage2" / "segments.json").write_text(json.dumps(segs), encoding="utf-8")
    meta = run_chunk(gop_video, tmp_path / "out" / "c", settings, start=2.5, end=6.0, index=1, count=2,
                     voice_bank_dir=bank, resume=False, reuse_prepared=prep)
    work = next(Path(meta["output_dir"]).glob(".work_*"))
    assert json.loads((work / "stage2" / "subtitle_crosscheck.json").read_text(encoding="utf-8")) == {"untrusted": ["seg_0001"]}
    duration = float(json.loads(next(work.glob("checkpoint.json")).read_text(encoding="utf-8"))["artifacts"]["duration"])
    words = [w for s in _segments(Path(meta["output_dir"])) for w in s.get("words") or []]
    assert words and all(0.0 <= float(w["end"]) <= duration + 1e-6 for w in words)


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_toggling_reuse_prepare_on_resume_restarts_the_chunk(tmp_path, gop_video, monkeypatch):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    out = tmp_path / "out" / "c"
    kw = dict(start=2.5, end=6.0, index=1, count=2, voice_bank_dir=bank)
    run_chunk(gop_video, out, settings, resume=False, reuse_prepared=prep, **kw)
    ran = []
    for name in ("run_extract", "run_transcribe", "run_speaker_refs"):
        real = getattr(pipeline_mod, name)
        monkeypatch.setattr(pipeline_mod, name, lambda *a, _r=real, _n=name, **k: ran.append(_n) or _r(*a, **k))
    run_chunk(gop_video, out, settings, resume=True, reuse_prepared=None, **kw)
    assert ran == ["run_extract", "run_transcribe", "run_speaker_refs"]  # not the seeded stems


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_changing_the_cut_points_reslices_and_restarts_the_chunk(tmp_path, gop_video):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    out = tmp_path / "out" / "c"
    first = run_chunk(gop_video, out, settings, start=2.5, end=6.0, index=1, count=2, voice_bank_dir=bank,
                      resume=False, reuse_prepared=prep)
    from autodub.audio.ffmpeg import probe_duration

    d1 = probe_duration(Path(first["video"]))
    second = run_chunk(gop_video, out, settings, start=3.5, end=6.0, index=1, count=2, voice_bank_dir=bank,
                       resume=True, reuse_prepared=prep)
    assert probe_duration(Path(second["video"])) < d1 - 0.5
    # A different slice is a different video, so it gets its own work folder; the new one records the new cut.
    newest = max(Path(second["output_dir"]).glob(".work_*/checkpoint.json"), key=lambda p: p.stat().st_mtime)
    assert "slice:3.5-6.0" in json.loads(newest.read_text(encoding="utf-8"))["cache_key"]


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_failed_seed_attempt_keeps_stage_work_from_an_earlier_run(tmp_path, gop_video, monkeypatch):
    settings, prep, bank = _prepare(tmp_path, gop_video)
    out = tmp_path / "out" / "c"
    kw = dict(start=2.5, end=6.0, index=1, count=2, voice_bank_dir=bank)
    run_chunk(gop_video, out, settings, resume=False, reuse_prepared=None, **kw)
    work = next(Path(out).glob("chunk_001/.work_*"))
    state = json.loads((work / "checkpoint.json").read_text(encoding="utf-8"))
    state["completed_stages"] = [1, 2]  # an interrupted earlier run that did not seed
    (work / "checkpoint.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(chunks_mod, "keyframe_at_or_before", lambda *a, **k: None)  # seeder answers False
    ran = []
    for name in ("run_extract", "run_transcribe", "run_speaker_refs"):
        real = getattr(pipeline_mod, name)
        monkeypatch.setattr(pipeline_mod, name, lambda *a, _r=real, _n=name, **k: ran.append(_n) or _r(*a, **k))
    run_chunk(gop_video, out, settings, resume=True, reuse_prepared=None, **kw)
    assert (work / "stage1").exists()
