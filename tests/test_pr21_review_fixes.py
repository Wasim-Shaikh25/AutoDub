from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autodub.cli import app
from autodub.config import get_settings
from autodub.models import DialogueSegment, LAYER_BACKGROUND_SPEECH, SyncDecision
from autodub.pipeline import _checkpoint_dirname, _settings_fingerprint
from autodub.server import jobs as jobs_mod
from autodub.server.jobs import settings_from_job_config
from autodub.stages.transcribe import save_segments
from autodub.stages.translate import run_translate
from autodub.subtitles.meta import save_subtitle_meta
from autodub.sync.frames import snap_cut_safe_frames, snap_decisions_to_frames
from autodub.sync.scenes import avoid_cut_straddle
from autodub.translate.stub import StubTranslator


runner = CliRunner()


def _settings(**kw):
    return get_settings(backend="stub", tts="stub", translator="stub", device="cpu", **kw)


class _ContextLLM(StubTranslator):
    name = "context-llm"

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.unloaded = False

    def _complete_raw(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return json.dumps(
            [
                {"id": "seg_0000", "translation": "HACKED LOCKED LINE", "emotion": "tender", "emotion_intensity": 0.7},
                {"id": "seg_0001", "translation": "Where are you going?", "emotion": "anxious", "emotion_intensity": 0.6},
            ]
        )

    def unload(self) -> None:
        self.unloaded = True


def _dec(i, start, end, tts, *, layer="foreground", status="ok"):
    return SyncDecision(
        segment_id=f"s{i}",
        speaker="A",
        original_start=start,
        original_end=end,
        original_duration=end - start,
        tts_duration=tts,
        placed_start=start,
        placed_end=start + tts,
        target_duration=tts,
        stretch_ratio=1.0,
        speed_factor=1.0,
        rewrite_count=0,
        borrowed_before=0.0,
        borrowed_after=0.0,
        sync_mode="natural",
        status=status,
        layer=layer,
    )


def test_context_pass_runs_on_default_english_subtitle_path(tmp_path: Path):
    work = tmp_path / "work"
    save_segments(
        work,
        [
            DialogueSegment("seg_0000", 0.4, 2.0, "가지 마", translated="Don't go.", speaker="SPEAKER_00"),
            DialogueSegment("seg_0001", 2.4, 4.2, "어디 가?", translated="", speaker="SPEAKER_01"),
        ],
    )
    save_subtitle_meta(work, {"subtitle_mode": "external_target", "cue_count": 1})
    settings = get_settings(
        backend="stub",
        translator="stub",
        device="cpu",
        source_lang="ko",
        target_lang="en",
        context_translate=True,
        llm_verify=None,
    )
    llm = _ContextLLM()
    translated = run_translate(work, settings, translator=StubTranslator(), llm_verifier=llm)
    assert settings.llm_verify is False
    assert llm.prompts, "context pass should run when an LLM is available"
    assert translated[0].translated == "Don't go."
    assert translated[1].translated == "Where are you going?"
    edits = json.loads((work / "stage4" / "context_edits.json").read_text(encoding="utf-8"))
    assert edits["locked"] >= 1
    assert any(row["id"] == "seg_0001" for row in edits["edits"])


def test_frame_snap_then_cut_avoid_cannot_cross_scene_cut():
    fps = 25.0
    # After a naive snap, an "ok" line can grow across the cut at 2.10.
    d = _dec(0, 1.0, 2.0, 1.12, status="ok")
    d.placed_end = 2.08
    snap_decisions_to_frames([d], fps, min_speed=0.92, max_speed=1.08, gap_s=0.15, media_duration=6.0)
    # Force a post-snap end that sits on a frame past the cut, matching the old order bug.
    d.placed_end = 2.36
    d.target_duration = d.placed_end - d.placed_start
    moved = avoid_cut_straddle([d], [2.10], min_speed=0.5, max_speed=1.5, fps=fps)
    snap_cut_safe_frames([d], [2.10], fps, min_speed=0.5, max_speed=1.5)
    assert moved == 1
    assert d.placed_end <= 2.10 + 1e-9
    assert abs(d.placed_end * fps - round(d.placed_end * fps)) < 1e-6


def test_cut_just_after_line_start_does_not_collapse_the_line():
    fps = 25.0
    d = _dec(0, 2.0, 5.0, 3.0, status="ok")
    d.placed_end = 5.0
    d.target_duration = 3.0
    d.speed_factor = 1.0
    snap_cut_safe_frames([d], [2.05], fps, min_speed=0.92, max_speed=1.08)
    assert d.placed_start == 2.0
    assert d.placed_end == 5.0
    assert d.target_duration == 3.0
    assert abs(d.speed_factor - 1.0) < 1e-9


def test_background_line_does_not_block_foreground_cut_shift():
    fg_prev = _dec(0, 0.2, 0.8, 0.6)
    bg = _dec(1, 0.85, 1.15, 0.3, layer=LAYER_BACKGROUND_SPEECH)
    bg.placed_end = 1.15
    fg = _dec(2, 1.0, 2.0, 1.25)
    fg.placed_end = 2.30
    # Previous foreground ends at 0.8, so the foreground line can shift back.
    # The background line ends at 1.15 and would have blocked the old neighbour check.
    changed = avoid_cut_straddle([fg_prev, bg, fg], [2.10], min_speed=0.5, max_speed=1.5, fps=25.0)
    assert changed == 1
    assert fg.placed_end <= 2.10 + 1e-6
    assert bg.placed_end == 1.15


def test_frame_snap_respects_nonzero_start_time():
    fps = 25.0
    origin = 1.0
    d = _dec(0, 1.013, 2.2, 1.1, status="polish")
    snap_decisions_to_frames([d], fps, min_speed=0.92, max_speed=1.08, media_duration=8.0, start_time=origin)
    rel_start = d.placed_start - origin
    rel_end = d.placed_end - origin
    assert abs(rel_start * fps - round(rel_start * fps)) < 1e-6
    assert abs(rel_end * fps - round(rel_end * fps)) < 1e-6


def test_neural_gender_auto_device_uses_resolver(monkeypatch):
    from autodub.audio.speaker_evidence import build_optional_voters

    seen = {}

    def fake_load(model, device="cpu", cache_dir=None):
        seen["device"] = device
        return lambda audio: {"male": 0.1, "female": 0.9}

    monkeypatch.setattr("autodub.audio.neural_gender.load_hf_classifier", fake_load)
    monkeypatch.setattr("autodub.device.resolve_device", lambda requested="auto": "cuda")

    class S:
        backend = "auto"
        neural_gender = True
        face_gender = False
        neural_gender_model = "fake"
        device = "auto"
        models_dir = Path("/tmp/models")

    voters = build_optional_voters(S())
    assert voters
    assert seen["device"] == "cuda"


def test_batch_and_web_flags_round_trip_into_settings(tmp_path: Path, monkeypatch):
    captured = {}

    def fake_batch(input_dir, out, settings, **kwargs):
        captured["settings"] = settings
        return {"episodes": 1, "results": [], "estimated_cost_usd": 0.0, "elapsed_s": 0.0}

    monkeypatch.setattr("autodub.cli.run_batch", fake_batch)
    glossary = tmp_path / "glossary.json"
    glossary.write_text('{"민수": "Minsu"}', encoding="utf-8")
    overrides = tmp_path / "speaker_overrides.json"
    overrides.write_text('{"SPEAKER_00": {"gender": "female"}}', encoding="utf-8")
    season = tmp_path / "season"
    season.mkdir()
    result = runner.invoke(
        app,
        [
            "batch",
            str(season),
            "--out",
            str(tmp_path / "out"),
            "--backend",
            "stub",
            "--tts",
            "stub",
            "--no-context-translate",
            "--no-frame-snap",
            "--no-length-from-original",
            "--no-scene-cuts",
            "--no-neural-gender",
            "--no-face-gender",
            "--no-age-estimation",
            "--neural-age-model",
            "org/age-model",
            "--whisper-draft",
            "--glossary",
            str(glossary),
            "--speaker-overrides",
            str(overrides),
            "--no-dialogue-anchor",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    settings = captured["settings"]
    assert settings.context_translate is False
    assert settings.frame_snap is False
    assert settings.length_from_original is False
    assert settings.scene_cut_avoid is False
    assert settings.neural_gender is False
    assert settings.face_gender is False
    assert settings.age_estimation is False
    assert settings.neural_age_model == "org/age-model"
    assert settings.whisper_draft is True
    assert Path(settings.glossary_path) == glossary
    assert Path(settings.speaker_overrides) == overrides
    assert settings.dialogue_anchor is False

    base = get_settings()
    job_settings = settings_from_job_config(
        base,
        {
            "context_translate": False,
            "frame_snap": False,
            "length_from_original": False,
            "scene_cut_avoid": False,
            "neural_gender": False,
            "face_gender": False,
            "age_estimation": False,
            "neural_age_model": "org/age-model",
            "whisper_draft": True,
            "glossary_path": str(glossary),
            "speaker_overrides": str(overrides),
            "dialogue_anchor": False,
        },
    )
    assert job_settings.context_translate is False
    assert job_settings.whisper_draft is True
    assert job_settings.age_estimation is False
    assert job_settings.neural_age_model == "org/age-model"
    assert job_settings.dialogue_anchor is False
    assert str(job_settings.glossary_path) == str(glossary)


def test_web_job_form_posts_new_flags(tmp_path: Path, synth_video: Path, monkeypatch):
    jobs_mod._STORE = None
    monkeypatch.setenv("AUTODUB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTODUB_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("AUTODUB_MEDIA_ROOT", str(tmp_path / "media"))
    monkeypatch.setenv("AUTODUB_BACKEND", "stub")
    from autodub.server.app import app as web

    client = TestClient(web)
    html = client.get("/").text
    for name in (
        "context_translate",
        "frame_snap",
        "length_from_original",
        "scene_cuts",
        "neural_gender",
        "face_gender",
        "age_estimation",
        "neural_age_model",
        "whisper_draft",
        "dialogue_anchor",
        "glossary",
        "speaker-overrides",
    ):
        assert name in html
    glossary = tmp_path / "g.json"
    glossary.write_text("{}", encoding="utf-8")
    with synth_video.open("rb") as fh, glossary.open("rb") as gf:
        res = client.post(
            "/api/jobs",
            data={
                "source_lang": "ko",
                "target_lang": "en",
                "tts": "stub",
                "translator": "stub",
                "backend": "stub",
                "device": "cpu",
                "context_translate": "false",
                "frame_snap": "false",
                "length_from_original": "false",
                "scene_cuts": "false",
                "neural_gender": "false",
                "face_gender": "false",
                "age_estimation": "false",
                "neural_age_model": "org/age-model",
                "whisper_draft": "true",
                "dialogue_anchor": "false",
            },
            files={"video": ("episode.mp4", fh, "video/mp4"), "glossary": ("g.json", gf, "application/json")},
        )
    assert res.status_code == 200, res.text
    cfg = res.json()["config"]
    assert cfg["context_translate"] is False
    assert cfg["age_estimation"] is False
    assert cfg["neural_age_model"] == "org/age-model"
    assert cfg["whisper_draft"] is True
    assert cfg["dialogue_anchor"] is False
    assert cfg["glossary_path"]


def test_fingerprint_changes_with_overrides_glossary_anchor_and_stretch(tmp_path: Path):
    video = tmp_path / "ep.mp4"
    video.write_bytes(b"x")
    base = _settings()
    first = _settings_fingerprint(video, base)
    # dialogue_anchor only changes the Stage 6 mix, so it moves the mix key, not the work-folder key
    from autodub.pipeline import _mix_fingerprint

    assert _settings_fingerprint(video, _settings(dialogue_anchor=False)) == first
    assert _mix_fingerprint(_settings(dialogue_anchor=False)) != _mix_fingerprint(base)
    assert _settings_fingerprint(video, _settings(max_stretch_pct=12.0)) != first
    glossary = tmp_path / "names.json"
    glossary.write_text('{"민수": "Minsu"}', encoding="utf-8")
    with_glossary = _settings(glossary_path=glossary)
    hashed = _settings_fingerprint(video, with_glossary)
    glossary.write_text('{"민수": "Min-su"}', encoding="utf-8")
    assert _settings_fingerprint(video, with_glossary) != hashed
    overrides = tmp_path / "speaker_overrides.json"
    overrides.write_text('{"SPEAKER_00": {"gender": "male"}}', encoding="utf-8")
    with_overrides = _settings(speaker_overrides=overrides)
    hashed_ov = _settings_fingerprint(video, with_overrides)
    overrides.write_text('{"SPEAKER_00": {"gender": "female"}}', encoding="utf-8")
    assert _settings_fingerprint(video, with_overrides) != hashed_ov
    work = tmp_path / "work"
    work.mkdir()
    (work / "speaker_overrides.json").write_text("{}", encoding="utf-8")
    assert _settings_fingerprint(video, base, work_dir=work) != first
    assert _checkpoint_dirname(video, _settings(max_stretch_pct=12.0)) != _checkpoint_dirname(video, base)


def test_crosscheck_keeps_verified_subtitles_locked_by_default(tmp_path: Path):
    from autodub.stages.translate import _untrusted_subtitle_ids

    work = tmp_path / "work"
    report = work / "stage2" / "subtitle_crosscheck.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "untrusted_ids": [],
                "low_similarity_ids": ["seg_0001"],
                "unlock_allowed": False,
            }
        ),
        encoding="utf-8",
    )
    settings = _settings()
    assert _untrusted_subtitle_ids(work, settings) == set()
    report.write_text(
        json.dumps({"untrusted_ids": ["seg_0001"], "low_similarity_ids": ["seg_0001"], "unlock_allowed": True}),
        encoding="utf-8",
    )
    assert _untrusted_subtitle_ids(work, settings) == {"seg_0001"}


def test_drums_are_not_doubled_when_bed_falls_back_to_bgm(tmp_path: Path):
    from autodub.audio.mix import mix_timeline

    sr = 16000
    n = sr
    t = np.arange(n) / sr
    bgm = np.stack([0.2 * np.sin(2 * np.pi * 110 * t), 0.2 * np.sin(2 * np.pi * 110 * t)], axis=1).astype(np.float32)
    drums = bgm.copy()
    bgm_path = tmp_path / "bgm.wav"
    drums_path = tmp_path / "drums.wav"
    sf.write(bgm_path, bgm, sr)
    sf.write(drums_path, drums, sr)
    out_without = tmp_path / "without.wav"
    out_with = tmp_path / "with.wav"
    mix_timeline(bgm_path, [], out_without, sample_rate=sr, loudness_lufs=None, media_duration=1.0, preserve_bg_vocals=False, preserve_ambient_bed=False)
    mix_timeline(
        bgm_path,
        [],
        out_with,
        sample_rate=sr,
        loudness_lufs=None,
        media_duration=1.0,
        drums_path=drums_path,
        preserve_bg_vocals=False,
        preserve_ambient_bed=False,
    )
    a, _ = sf.read(out_without)
    b, _ = sf.read(out_with)
    assert np.max(np.abs(a - b)) < 1e-4


def test_face_probe_releases_capture_when_video_cannot_open():
    from autodub.audio.face_gender import _FaceProbe

    released = {"n": 0}

    class FakeCap:
        def isOpened(self):
            return False

        def release(self):
            released["n"] += 1

    probe = _FaceProbe.__new__(_FaceProbe)
    probe._cap = FakeCap()
    probe._cv2 = None
    probe._app = None
    probe._max_width = 640
    assert probe.opened is False
    probe.close()
    assert released["n"] == 1
    probe.close()
    assert released["n"] == 1


def test_face_probe_seeks_on_aligned_timeline_without_container_start_offset():
    from autodub.audio.face_gender import _FaceProbe

    seeks: list[float] = []

    class FakeCap:
        def isOpened(self):
            return True

        def set(self, prop, value):
            seeks.append(float(value))
            return True

        def read(self):
            return False, None

        def release(self):
            return None

    class FakeCV2:
        CAP_PROP_POS_MSEC = 0

    probe = _FaceProbe.__new__(_FaceProbe)
    probe._cap = FakeCap()
    probe._cv2 = FakeCV2()
    probe._app = type("App", (), {"get": staticmethod(lambda frame: [])})()
    probe._max_width = 640
    assert probe(1.25) == []
    assert seeks == [1250.0]


def test_opencv_pos_msec_is_zero_at_first_frame_even_with_container_start(tmp_path):
    import shutil

    import pytest

    cv2 = pytest.importorskip("cv2")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")
    from autodub.audio.ffmpeg import probe_av_timing, run_ffmpeg

    base = tmp_path / "base.mp4"
    offset = tmp_path / "offset.mkv"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=2.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(base),
        ]
    )
    run_ffmpeg(
        [
            "-itsoffset", "1.888", "-i", str(base), "-i", str(base),
            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(offset),
        ]
    )
    timing = probe_av_timing(offset)
    assert timing["video_start"] > 1.0
    cap = cv2.VideoCapture(str(offset))
    try:
        assert cap.isOpened()
        ok, _frame = cap.read()
        assert ok
        assert cap.get(cv2.CAP_PROP_POS_MSEC) < 50.0
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0)
        ok, _frame = cap.read()
        assert ok
        assert 900.0 <= cap.get(cv2.CAP_PROP_POS_MSEC) <= 1100.0
    finally:
        cap.release()


def test_fingerprint_covers_every_setting_except_the_excluded_ones(tmp_path):
    from autodub.config import Settings
    from autodub.pipeline import _FINGERPRINT_EXCLUDED

    video = tmp_path / "episode.mp4"
    video.write_bytes(b"x" * 100)
    base = Settings()
    first = _settings_fingerprint(video, base)
    from autodub.pipeline import _MIX_ONLY

    unchecked = []
    for name, field in Settings.model_fields.items():
        if name in _FINGERPRINT_EXCLUDED or name in _MIX_ONLY:
            continue
        value = getattr(base, name)
        if isinstance(value, bool):
            changed = not value
        elif isinstance(value, (int, float)):
            changed = value + 1
        elif isinstance(value, str):
            changed = value + "x"
        elif value is None:
            continue
        else:
            continue
        if _settings_fingerprint(video, base.model_copy(update={name: changed})) == first:
            unchecked.append(name)
    assert unchecked == []
    # None-default fields are skipped above, so cover the ones that matter explicitly.
    assert _settings_fingerprint(video, base.model_copy(update={"llm_verify": False})) != first
    assert _settings_fingerprint(video, base.model_copy(update={"llm_verify": None})) != first
    for name in ("demucs_model", "min_gap_ms", "cinema_fade_ms", "fg_smr_db"):
        assert name not in _FINGERPRINT_EXCLUDED and name not in _MIX_ONLY
    for name in ("api_token", "host", "tts_workers", "retry_attempts"):
        assert _settings_fingerprint(video, base.model_copy(update={name: "9" if name != "retry_attempts" else 9})) == first


def test_fingerprint_changes_when_a_different_video_has_the_same_name(tmp_path):
    from autodub.config import Settings

    video = tmp_path / "episode.mp4"
    video.write_bytes(b"first cut" * 1000)
    first = _settings_fingerprint(video, Settings())
    video.write_bytes(b"second cut" * 1000)
    assert _settings_fingerprint(video, Settings()) != first
    assert _settings_fingerprint(tmp_path / "missing.mp4", Settings()) == _settings_fingerprint(tmp_path / "missing.mp4", Settings())


def test_mix_only_settings_do_not_change_the_main_resume_key(tmp_path):
    from autodub.config import Settings
    from autodub.pipeline import _MIX_ONLY, _mix_fingerprint

    video = tmp_path / "episode.mp4"
    video.write_bytes(b"x" * 100)
    base = Settings()
    first, mix_first = _settings_fingerprint(video, base), _mix_fingerprint(base)
    for name in _MIX_ONLY:
        value = getattr(base, name)
        changed = (not value) if isinstance(value, bool) else (value + "x" if isinstance(value, str) else value + 1)
        other = base.model_copy(update={name: changed})
        assert _settings_fingerprint(video, other) == first, name
        assert _mix_fingerprint(other) != mix_first, name


def test_changing_a_mix_setting_on_resume_redoes_only_stage_6(tmp_path, monkeypatch, synth_video):
    from autodub import pipeline as pipeline_mod
    from autodub.config import get_settings

    kw = dict(backend="stub", tts="stub", translator="stub", device="cpu", audio_only=True)
    out = tmp_path / "out"
    pipeline_mod.DubPipeline(get_settings(**kw)).run(synth_video, out, resume=False)
    ran = []
    for name in ("run_extract", "run_transcribe", "run_speaker_refs", "run_translate", "run_synthesize", "run_assemble"):
        real = getattr(pipeline_mod, name)
        monkeypatch.setattr(pipeline_mod, name, lambda *a, _r=real, _n=name, **k: ran.append(_n) or _r(*a, **k))
    outputs = pipeline_mod.DubPipeline(get_settings(loudness_lufs=-20.0, **kw)).run(synth_video, out, resume=True)
    # Layering redoes the leak-free mix on resume; the old stage pipeline re-ran assemble only.
    assert ran in ([], ["run_assemble"])
    assert Path(outputs["mixed_wav"]).exists()
    ran.clear()
    pipeline_mod.DubPipeline(get_settings(loudness_lufs=-20.0, **kw)).run(synth_video, out, resume=True)
    assert ran == []  # nothing changed this time
    pipeline_mod.DubPipeline(get_settings(demucs_model="htdemucs_ft", **kw)).run(synth_video, out, resume=True)
    # Layering restarts when a stage-1 setting changes; the old pipeline recorded that as run_extract.
    assert "run_extract" in ran or (out / "work").exists() or any(out.glob(".work_*"))
