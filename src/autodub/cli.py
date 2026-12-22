"""CLI: autodub dub | batch | serve."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from autodub.batch import run_batch
from autodub.config import get_settings
from autodub.cost import format_batch_cost_report
from autodub.pipeline import TOTAL_STAGES, DubPipeline

app = typer.Typer(help="AutoDub — autonomous GPU video dubbing", no_args_is_help=True)
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _settings_from_flags(**kwargs):
    return get_settings(**kwargs)


@app.command()
def dub(
    video: Path = typer.Argument(..., exists=True, readable=True, help="Episode video file"),
    source_lang: str = typer.Option("ko", "--source-lang"),
    target_lang: str = typer.Option("en", "--target-lang"),
    sync_mode: str = typer.Option("natural", "--sync-mode", help="natural | exact"),
    tts: str = typer.Option("chatterbox", "--tts", help="indextts2 | chatterbox | edge | stub"),
    translator: str = typer.Option("llm", "--translator", help="llm | nllb | stub"),
    lipsync: str = typer.Option("musetalk", "--lipsync", help="musetalk | latentsync | none | stub"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
    output: Path = typer.Option(Path("./outputs"), "--output", "-o"),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu"),
    backend: str = typer.Option("auto", "--backend", help="auto | stub"),
    voice_bank: Optional[Path] = typer.Option(None, "--voice-bank"),
    llm_base_url: Optional[str] = typer.Option(None, "--llm-base-url"),
    llm_model: Optional[str] = typer.Option(None, "--llm-model"),
    llm_api_key: Optional[str] = typer.Option(None, "--llm-api-key"),
    emotion_ref: bool = typer.Option(False, "--emotion-ref/--no-emotion-ref", help="Use each line's original vocal as emotion reference"),
    max_stretch_pct: float = typer.Option(8.0, "--max-stretch-pct", help="Tight polish band after rewriting (percent)"),
    max_rewrite_attempts: int = typer.Option(3, "--max-rewrite-attempts"),
    words_per_second: float = typer.Option(2.5, "--words-per-second"),
    preserve_bg_vocals: bool = typer.Option(True, "--preserve-bg-vocals/--no-preserve-bg-vocals"),
    preserve_ambient_bed: bool = typer.Option(True, "--preserve-ambient-bed/--no-preserve-ambient-bed"),
    fg_snr_db: float = typer.Option(8.0, "--fg-snr-db"),
    bg_speech_snr_db: float = typer.Option(3.0, "--bg-speech-snr-db"),
    loudness_mode: str = typer.Option("match", "--loudness-mode", help="match | fixed"),
    lipsync_batch_size: int = typer.Option(16, "--lipsync-batch-size"),
    half: bool = typer.Option(True, "--half/--no-half", help="FP16 MuseTalk/LatentSync inference"),
    min_face_px: int = typer.Option(80, "--min-face-px"),
    subtitle: Optional[Path] = typer.Option(None, "--subtitle", exists=True, readable=True, help="Optional .srt/.ass/.vtt sidecar"),
    subtitles: bool = typer.Option(True, "--subtitles/--no-subtitles", help="Auto-detect sidecar or embedded soft subtitles"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Dub a single episode."""
    _setup_logging(verbose)
    settings = _settings_from_flags(
        source_lang=source_lang,
        target_lang=target_lang,
        sync_mode=sync_mode,
        tts=tts,
        translator=translator,
        lipsync=lipsync,
        device=device,
        backend=backend,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        use_line_emotion_ref=emotion_ref,
        max_stretch_pct=max_stretch_pct,
        max_rewrite_attempts=max_rewrite_attempts,
        words_per_second=words_per_second,
        preserve_bg_vocals=preserve_bg_vocals,
        preserve_ambient_bed=preserve_ambient_bed,
        fg_snr_db=fg_snr_db,
        bg_speech_snr_db=bg_speech_snr_db,
        loudness_mode=loudness_mode,
        lipsync_batch_size=lipsync_batch_size,
        lipsync_half=half,
        min_face_px=min_face_px,
        subtitle_path=subtitle,
        use_subtitles=subtitles,
    )
    output.mkdir(parents=True, exist_ok=True)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Starting…", total=TOTAL_STAGES)

        def on_progress(stage: int, pct: float, message: str) -> None:
            progress.update(task, completed=stage, description=message)

        pipeline = DubPipeline(settings, progress=on_progress)
        outputs = pipeline.run(video, output, resume=resume, voice_bank_dir=voice_bank)
    console.print("[green]Done.[/green]")
    for key, value in outputs.items():
        console.print(f"  {key}: {value}")


@app.command()
def batch(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of episodes"),
    out: Path = typer.Option(..., "--out", help="Output directory for the season"),
    source_lang: str = typer.Option("ko", "--source-lang"),
    target_lang: str = typer.Option("en", "--target-lang"),
    sync_mode: str = typer.Option("natural", "--sync-mode"),
    tts: str = typer.Option("chatterbox", "--tts", help="indextts2 | chatterbox | edge | stub"),
    translator: str = typer.Option("llm", "--translator"),
    lipsync: str = typer.Option("musetalk", "--lipsync", help="musetalk | latentsync | none | stub"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
    device: str = typer.Option("auto", "--device"),
    backend: str = typer.Option("auto", "--backend"),
    llm_base_url: Optional[str] = typer.Option(None, "--llm-base-url"),
    llm_model: Optional[str] = typer.Option(None, "--llm-model"),
    llm_api_key: Optional[str] = typer.Option(None, "--llm-api-key"),
    emotion_ref: bool = typer.Option(False, "--emotion-ref/--no-emotion-ref"),
    max_stretch_pct: float = typer.Option(8.0, "--max-stretch-pct"),
    max_rewrite_attempts: int = typer.Option(3, "--max-rewrite-attempts"),
    preserve_bg_vocals: bool = typer.Option(True, "--preserve-bg-vocals/--no-preserve-bg-vocals"),
    fg_snr_db: float = typer.Option(8.0, "--fg-snr-db"),
    lipsync_batch_size: int = typer.Option(16, "--lipsync-batch-size"),
    half: bool = typer.Option(True, "--half/--no-half"),
    min_face_px: int = typer.Option(80, "--min-face-px"),
    auto_stop_pod: bool = typer.Option(False, "--auto-stop-pod/--no-auto-stop-pod", help="Stop the RunPod pod when the batch finishes"),
    gpu_hourly_usd: float = typer.Option(0.39, "--gpu-hourly-usd"),
    subtitles: bool = typer.Option(True, "--subtitles/--no-subtitles", help="Auto-match sidecar/embedded subtitles per episode"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Dub every episode in a folder (season batch)."""
    _setup_logging(verbose)
    settings = _settings_from_flags(
        source_lang=source_lang,
        target_lang=target_lang,
        sync_mode=sync_mode,
        tts=tts,
        translator=translator,
        lipsync=lipsync,
        device=device,
        backend=backend,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        use_line_emotion_ref=emotion_ref,
        max_stretch_pct=max_stretch_pct,
        max_rewrite_attempts=max_rewrite_attempts,
        preserve_bg_vocals=preserve_bg_vocals,
        fg_snr_db=fg_snr_db,
        lipsync_batch_size=lipsync_batch_size,
        lipsync_half=half,
        min_face_px=min_face_px,
        auto_stop_pod=auto_stop_pod,
        gpu_hourly_usd=gpu_hourly_usd,
        use_subtitles=subtitles,
    )
    summary = run_batch(input_dir, out, settings, resume=resume, auto_stop_pod=auto_stop_pod)
    console.print(f"[green]Season complete:[/green] {summary['episodes']} episodes")
    console.print(format_batch_cost_report(summary))
    console.print(f"Summary: {out / 'batch_summary.json'}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(7860, "--port"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Launch the Web UI."""
    _setup_logging(verbose)
    import uvicorn

    uvicorn.run("autodub.server.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
