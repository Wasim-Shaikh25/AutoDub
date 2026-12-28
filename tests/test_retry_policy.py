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
    import types

    from autodub.audio import ffmpeg

    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(1)
        raise FileNotFoundError("ffmpeg gone")

    # Replace only this module's reference, so a stray thread elsewhere cannot touch `calls`.
    monkeypatch.setattr(ffmpeg, "subprocess", types.SimpleNamespace(run=fake_run, CompletedProcess=object))
    monkeypatch.setattr(ffmpeg, "require_ffmpeg", lambda: None)
    with pytest.raises(FileNotFoundError):
        ffmpeg.run_ffmpeg(["-i", str(tmp_path / "x.wav"), str(tmp_path / "y.wav")])
    assert len(calls) == 1


def test_stage_level_retry_does_not_repeat_an_exhausted_ffmpeg_failure():
    runs = []

    def stage():
        runs.append(1)
        raise FFmpegError("bad input")

    with pytest.raises(FFmpegError):
        retry_call(stage, attempts=3, backoff_s=0.0, no_retry=(*NEVER_RETRY, FFmpegError))
    assert len(runs) == 1
