import typer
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
    result = runner.invoke(app, ["dub", "--help"], env={"COLUMNS": "400", "TERMINAL_WIDTH": "400"})
    assert result.exit_code == 0
    help_text = (result.stdout or "") + (result.stderr or "")
    flags = (
        "--source-lang",
        "--target-lang",
        "--sync-mode",
        "--tts",
        "--translator",
        "--resume",
        "--output",
        "--lipsync",
        "--max-stretch-pct",
        "--dialogue-pitch-semitones",
        "--dialogue-variants",
        "--max-variant-synths",
        "--fg-snr-db",
        "--min-face-px",
        "--subtitle",
        "--subtitles",
        "--subtitle-first",
        "--cinema-blend",
        "--pick-dense-window",
        "--chunks",
        "--chunk",
        "--tts-workers",
        "--lipsync-workers",
        "--max-rewrite-attempts",
        "--one-shot-llm",
        "--llm-verify",
        "--verify-tts",
        "--lip-sync",
        "--audio-only",
        "--llm-model",
        "--llm-base-url",
    )
    missing = [flag for flag in flags if flag not in help_text]
    if missing:
        # Rich can collapse option panels in a non-TTY runner; confirm the flags exist on the command.
        command = typer.main.get_command(app)
        dub = command.commands["dub"]
        option_names = {opt for param in dub.params for opt in getattr(param, "opts", [])}
        missing = [flag for flag in missing if flag not in option_names]
    assert not missing, missing
    assert "indextts2" in help_text or "indextts2" in str(typer.main.get_command(app).commands["dub"].params)
    dub_tts = next(param for param in typer.main.get_command(app).commands["dub"].params if "--tts" in getattr(param, "opts", []))
    batch_tts = next(param for param in typer.main.get_command(app).commands["batch"].params if "--tts" in getattr(param, "opts", []))
    assert "chatterbox-turbo" in str(dub_tts.help)
    assert "chatterbox-turbo" in str(batch_tts.help)
    assert "musetalk" in help_text or "--lipsync" in str(typer.main.get_command(app).commands["dub"].params)


def test_batch_help_lists_cost_flags():
    result = runner.invoke(app, ["batch", "--help"], env={"COLUMNS": "400", "TERMINAL_WIDTH": "400"})
    assert result.exit_code == 0
    help_text = (result.stdout or "") + (result.stderr or "")
    flags = (
        "--lipsync",
        "--auto-stop-pod",
        "--lipsync-batch-size",
        "--subtitles",
        "--audio-only",
        "--words-per-second",
        "--loudness-mode",
        "--subtitle-first",
        "--cinema-blend",
        "--preserve-ambient-bed",
    )
    missing = [flag for flag in flags if flag not in help_text]
    if missing:
        command = typer.main.get_command(app)
        batch = command.commands["batch"]
        option_names = {opt for param in batch.params for opt in getattr(param, "opts", [])}
        missing = [flag for flag in missing if flag not in option_names]
    assert not missing, missing


def test_cli_invalid_tts_fails_validation(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not-a-real-video")
    result = runner.invoke(app, ["dub", str(video), "--tts", "foo", "--backend", "stub"])
    assert result.exit_code != 0
