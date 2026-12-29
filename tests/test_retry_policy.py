from __future__ import annotations

import pytest

from autodub.audio.ffmpeg import FFmpegError
from autodub.retry import NEVER_RETRY, retry_call


def _count(exc_type, **kw):
    calls = []

    def fn():
        calls.append(1)
        raise exc_type("boom")

    with pytest.raises(exc_type):
        retry_call(fn, attempts=3, backoff_s=0.0, **kw)
    return len(calls)


@pytest.mark.parametrize("exc", NEVER_RETRY)
def test_deterministic_errors_run_once(exc):
    assert _count(exc) == 1


def test_other_errors_are_still_retried():
    assert _count(RuntimeError) == 3
    assert _count(ValueError) == 3  # e.g. an LLM returning bad JSON is retried on purpose


def test_missing_input_file_is_not_retried_by_ffmpeg_helper(tmp_path, monkeypatch):
    from autodub.audio import ffmpeg

    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(1)
        raise FileNotFoundError("ffmpeg gone")

    # Replace only this module's reference, so a stray thread elsewhere cannot touch `calls`.
    monkeypatch.setattr(ffmpeg, "run_capture", fake_run)
    monkeypatch.setattr(ffmpeg, "require_ffmpeg", lambda: None)
    with pytest.raises(FileNotFoundError):
        ffmpeg.run_ffmpeg(["-i", str(tmp_path / "x.wav"), str(tmp_path / "y.wav")])
    assert len(calls) == 1


def test_pipeline_runs_a_stage_once_when_ffmpeg_already_gave_up(tmp_path, monkeypatch, synth_video):
    """Drives DubPipeline.run itself, so reverting the pipeline's no-retry set makes this fail."""
    from autodub import pipeline as pipeline_mod
    from autodub.config import get_settings

    runs = []

    def broken_extract(*args, **kwargs):
        runs.append(1)
        raise FFmpegError("corrupt input")

    monkeypatch.setattr(pipeline_mod, "run_extract", broken_extract)
    monkeypatch.setattr("autodub.layering.pipeline.run_extract", broken_extract)
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", retry_attempts=3, retry_backoff_s=0.0)
    with pytest.raises(FFmpegError):
        pipeline_mod.DubPipeline(settings).run(synth_video, tmp_path / "out", resume=False)
    assert len(runs) == 1
    assert FFmpegError in pipeline_mod.STAGE_NO_RETRY


def test_stage_local_retry_around_run_ffmpeg_does_not_multiply(monkeypatch):
    """run_extract / the stretch loop wrap run_ffmpeg in their own retry_call; ffmpeg's own 3 tries are the only ones."""
    import subprocess

    from autodub.audio import ffmpeg

    calls = []
    monkeypatch.setattr(ffmpeg, "run_capture", lambda cmd, timeout: calls.append(1) or subprocess.CompletedProcess(cmd, 1, "", "bad"))
    monkeypatch.setattr(ffmpeg, "require_ffmpeg", lambda: None)
    with pytest.raises(FFmpegError):
        retry_call(lambda: ffmpeg.run_ffmpeg(["-i", "x", "y"], backoff_s=0.0), attempts=3, backoff_s=0.0)
    assert len(calls) == 3  # not 9


def test_ffmpeg_timeout_is_not_retried_by_an_outer_wrapper(monkeypatch):
    import subprocess

    from autodub.audio import ffmpeg
    from autodub.proc import TIMEOUT_RETURNCODE

    calls = []
    monkeypatch.setattr(ffmpeg, "run_capture", lambda cmd, timeout: calls.append(1) or subprocess.CompletedProcess(cmd, TIMEOUT_RETURNCODE, "", "timed out"))
    monkeypatch.setattr(ffmpeg, "require_ffmpeg", lambda: None)
    with pytest.raises(ffmpeg.FFmpegTimeout):
        retry_call(lambda: ffmpeg.run_ffmpeg(["-i", "x", "y"]), attempts=3, backoff_s=0.0)
    assert len(calls) == 1


def test_windows_file_lock_permission_errors_are_still_retried():
    calls = []

    def locked_then_ok():
        calls.append(1)
        if len(calls) < 3:
            err = PermissionError(13, "in use")
            err.winerror = 32
            raise err
        return "ok"

    assert retry_call(locked_then_ok, attempts=3, backoff_s=0.0) == "ok"
    assert len(calls) == 3

    denied = []

    def real_denial():
        denied.append(1)
        raise PermissionError(13, "denied")

    with pytest.raises(PermissionError):
        retry_call(real_denial, attempts=3, backoff_s=0.0)
    assert len(denied) == 1


def test_run_capture_stops_a_hung_process_and_reports_exit_124(tmp_path):
    import sys

    from autodub.proc import TIMEOUT_RETURNCODE, run_capture

    result = run_capture([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)
    assert result.returncode == TIMEOUT_RETURNCODE
    assert "timed out" in result.stderr
    ok = run_capture([sys.executable, "-c", "print('hi')"], timeout=30)
    assert ok.returncode == 0 and ok.stdout.strip() == "hi"


def test_ffmpeg_timeout_is_raised_once_and_not_retried(tmp_path, monkeypatch):
    import subprocess

    from autodub.audio import ffmpeg
    from autodub.proc import TIMEOUT_RETURNCODE

    calls = []

    def fake_run(cmd, timeout):
        calls.append(timeout)
        return subprocess.CompletedProcess(cmd, TIMEOUT_RETURNCODE, "", "ffmpeg timed out after 5s")

    monkeypatch.setattr(ffmpeg, "run_capture", fake_run)
    monkeypatch.setattr(ffmpeg, "require_ffmpeg", lambda: None)
    with pytest.raises(ffmpeg.FFmpegTimeout):
        ffmpeg.run_ffmpeg(["-i", "x.wav", "y.wav"], timeout=5)
    assert calls == [5]


def test_checkpoint_next_stage_matches_the_six_stage_pipeline(tmp_path):
    from autodub.checkpoint import CheckpointStore
    from autodub.pipeline import TOTAL_STAGES

    store = CheckpointStore(tmp_path)
    assert store.next_stage() == 1
    for stage in range(1, TOTAL_STAGES + 1):
        store.mark_complete(stage)
    assert store.next_stage() == TOTAL_STAGES + 1


def test_removed_dead_settings_are_gone_and_old_values_are_ignored(monkeypatch, tmp_path):
    from autodub.config import Settings, apply_settings_overrides

    monkeypatch.chdir(tmp_path)  # keep a developer's local .env out of the test
    for name in ("smooth_stretch_max", "cautious_stretch_max", "vocal_duck_db"):
        assert name not in Settings.model_fields
    monkeypatch.setenv("AUTODUB_VOCAL_DUCK_DB", "30")
    Settings()  # an old environment variable must not break startup
    updated = apply_settings_overrides(Settings(), {"vocal_duck_db": 24.0, "max_rewrite_attempts": 2})
    assert updated.max_rewrite_attempts == 2  # the valid key survives; the removed one is dropped
    assert not hasattr(updated, "vocal_duck_db")


def test_a_locked_file_is_retried_inside_ffmpeg_once_not_again_by_an_outer_wrapper(monkeypatch):
    from autodub.audio import ffmpeg

    calls = []

    def locked(cmd, timeout):
        calls.append(1)
        err = PermissionError(13, "in use")
        err.winerror = 32
        raise err

    monkeypatch.setattr(ffmpeg, "run_capture", locked)
    monkeypatch.setattr(ffmpeg, "require_ffmpeg", lambda: None)
    with pytest.raises(PermissionError):
        retry_call(lambda: ffmpeg.run_ffmpeg(["-i", "x", "y"], backoff_s=0.0), attempts=3, backoff_s=0.0)
    assert len(calls) == 3  # ffmpeg's own three tries, not 3 x 3
