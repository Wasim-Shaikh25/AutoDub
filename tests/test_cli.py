from typer.testing import CliRunner

from autodub.cli import app

runner = CliRunner()


def test_cli_help():
    result = runner.invoke(app, ["--help"], env={"COLUMNS": "220"})
    assert result.exit_code == 0
    assert "dub" in result.stdout
    assert "batch" in result.stdout
    assert "serve" in result.stdout
    assert "find-dense-window" in result.stdout
    assert "prepare-voice-bank" in result.stdout
    assert "merge-chunks" in result.stdout


def test_dub_help_lists_core_flags():
    result = runner.invoke(app, ["dub", "--help"], env={"COLUMNS": "220"})
    assert result.exit_code == 0
    for flag in (
        "--source-lang",
        "--target-lang",
        "--sync-mode",
        "--tts",
        "--translator",
        "--resume",
        "--output",
        "--lipsync",
        "--max-stretch-pct",
        "--preserve-bg-voca",
        "--fg-snr-db",
        "--min-face-px",
        "--subtitle",
        "--subtitles",
        "--subtitle-first",
        "--cinema-blend",
        "--pick-dense-window",
        "--chunks",
        "--chunk",
    ):
        assert flag in result.stdout
    assert "indextts2" in result.stdout
    assert "musetalk" in result.stdout


def test_batch_help_lists_cost_flags():
    result = runner.invoke(app, ["batch", "--help"], env={"COLUMNS": "220"})
    assert result.exit_code == 0
    assert "--lipsync" in result.stdout
    assert "--auto-stop-pod" in result.stdout
    assert "--lipsync-batch-s" in result.stdout
    assert "--subtitles" in result.stdout
