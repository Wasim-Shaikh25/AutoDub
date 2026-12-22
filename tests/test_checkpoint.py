from __future__ import annotations

from pathlib import Path

from autodub.checkpoint import CheckpointStore
from autodub.config import get_settings
from autodub.pipeline import DubPipeline


def test_checkpoint_marks_and_resumes(tmp_path: Path):
    store = CheckpointStore(tmp_path / "work")
    assert store.next_stage() == 1
    store.mark_complete(1, {"audio": "a.wav"})
    store.mark_complete(2, {"segments": 3})
    assert store.is_complete(1)
    assert store.completed_stages() == [1, 2]
    assert store.next_stage() == 3
    store.reset_from(2)
    assert store.completed_stages() == [1]
    reloaded = CheckpointStore(tmp_path / "work")
    assert reloaded.artifact("audio") == "a.wav"


def test_pipeline_resume_skips_finished_stages(tmp_data: Path, synth_video: Path):
    settings = get_settings(backend="stub", tts="stub", translator="stub", device="cpu", sync_mode="natural")
    out = tmp_data / "out"
    work = out / "work"
    pipe = DubPipeline(settings)
    pipe.run(synth_video, out, work_dir=work, resume=False, stop_after=2)
    ckpt = CheckpointStore(work)
    assert ckpt.completed_stages() == [1, 2]
    assert (work / "stage1" / "vocals.wav").exists()
    assert (work / "stage2" / "segments.json").exists()

    outputs = pipe.run(synth_video, out, work_dir=work, resume=True)
    ckpt = CheckpointStore(work)
    assert ckpt.completed_stages() == [1, 2, 3, 4, 5, 6, 7]
    assert Path(outputs["video"]).exists()
    assert Path(outputs["sync_report"]).exists()
    assert Path(outputs["dubbed_srt"]).exists()
