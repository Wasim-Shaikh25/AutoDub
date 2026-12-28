"""CLI: autodub dub | batch | serve | find-dense-window | prepare-voice-bank | merge-chunks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from autodub.batch import run_batch
from autodub.chunks import merge_chunks, prepare_shared_voice_bank, run_chunked_episode
from autodub.config import get_settings
from autodub.cost import format_batch_cost_report
from autodub.dense import find_dense_window, write_dense_report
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
    target_lang: str = typer.Option("en", "--target-lang", help="Any Chatterbox Multilingual language code (en uses Turbo)"),
    sync_mode: str = typer.Option("natural", "--sync-mode", help="natural | exact"),
    tts: str = typer.Option("chatterbox-turbo", "--tts", help="chatterbox-turbo | chatterbox | indextts2 | edge | stub"),
    translator: str = typer.Option("nllb", "--translator", help="nllb | llm | stub"),
    audio_only: bool = typer.Option(False, "--audio-only/--no-audio-only", help="Write only the dubbed audio track; skip video mux"),
    one_shot_llm: bool = typer.Option(False, "--one-shot-llm/--no-one-shot-llm", help="Opt in to local 4-bit one-shot translation and duration sizing"),
    llm_verify: Optional[bool] = typer.Option(None, "--llm-verify/--no-llm-verify", help="Auto by default: repair suspicious NLLB lines when target-language subtitles are missing. --llm-verify always verifies; --no-llm-verify opts out. Ignored on CPU or GPUs below 10 GiB."),
    verify_tts: str = typer.Option("suspect", "--verify-tts", help="Post-TTS intelligibility back-check: off | suspect | all"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
    output: Path = typer.Option(Path("./outputs"), "--output", "-o"),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu"),
    backend: str = typer.Option("auto", "--backend", help="auto | stub"),
    voice_bank: Optional[Path] = typer.Option(None, "--voice-bank"),
    llm_base_url: Optional[str] = typer.Option(None, "--llm-base-url"),
    llm_model: Optional[str] = typer.Option(None, "--llm-model", help="Local HF model or remote model id (default Qwen/Qwen2.5-7B-Instruct)"),
    llm_api_key: Optional[str] = typer.Option(None, "--llm-api-key"),
    emotion_ref: bool = typer.Option(True, "--emotion-ref/--no-emotion-ref", help="Use each line's original vocal as emotion reference"),
    hybrid_expressive: bool = typer.Option(True, "--hybrid-expressive/--no-hybrid-expressive", help="With --tts chatterbox-turbo, route angry/excited/urgent lines and QA repairs to IndexTTS-2.5 or standard Chatterbox"),
    turbo_paralinguistics: bool = typer.Option(False, "--turbo-paralinguistics/--no-turbo-paralinguistics", help="Opt in to Chatterbox-Turbo audible tags such as [laugh] or [sigh]"),
    max_stretch_pct: float = typer.Option(8.0, "--max-stretch-pct", help="Tight polish band after rewriting (percent)"),
    max_rewrite_attempts: int = typer.Option(1, "--max-rewrite-attempts"),
    dialogue_pitch_semitones: float = typer.Option(0.8, "--dialogue-pitch-semitones", help="Formant-preserving dialogue pitch lift in semitones. 0 disables."),
    dialogue_variants: bool = typer.Option(True, "--dialogue-variants/--no-dialogue-variants", help="Fit mismatched lines by rewriting tight/standard/expanded variants"),
    max_variant_synths: int = typer.Option(2, "--max-variant-synths", help="Maximum TTS variants synthesized per mismatched line"),
    words_per_second: float = typer.Option(2.5, "--words-per-second"),
    length_from_original: bool = typer.Option(True, "--length-from-original/--no-length-from-original", help="Size each line's word budget from the original actor's pace"),
    frame_snap: bool = typer.Option(True, "--frame-snap/--no-frame-snap", help="Snap dubbed line starts and ends to video frames"),
    recover_speech_gaps: bool = typer.Option(True, "--recover-speech-gaps/--no-recover-speech-gaps", help="Re-transcribe long gaps where vocals still contain speech"),
    fill_uncovered_speech: bool = typer.Option(True, "--fill-uncovered-speech/--no-fill-uncovered-speech", help="When subtitles are used, ASR and dub speech outside subtitle windows"),
    context_translate: bool = typer.Option(True, "--context-translate/--no-context-translate", help="Whole-episode LLM pass for context, gender and emotion (needs the LLM)"),
    scene_cuts: bool = typer.Option(True, "--scene-cuts/--no-scene-cuts", help="Keep dubbed lines from crossing a picture cut the original line did not cross"),
    neural_gender: bool = typer.Option(True, "--neural-gender/--no-neural-gender", help="Extra neural voice-gender vote (downloads a small model; abstains if unavailable)"),
    face_gender: bool = typer.Option(True, "--face-gender/--no-face-gender", help="Extra on-screen face gender vote when InsightFace is installed"),
    age_estimation: bool = typer.Option(True, "--age-estimation/--no-age-estimation", help="Estimate each speaker's age group (text cues, child rule, optional face/neural votes)"),
    neural_age_model: str = typer.Option("", "--neural-age-model", help="Hugging Face audio-classification model with age labels (empty = off)"),
    whisper_draft: bool = typer.Option(False, "--whisper-draft/--no-whisper-draft", help="Add Whisper's audio translation as a second draft for the context pass"),
    glossary: Optional[Path] = typer.Option(None, "--glossary", exists=True, readable=True, help="JSON {source: target} names and terms"),
    speaker_overrides: Optional[Path] = typer.Option(None, "--speaker-overrides", exists=True, readable=True, help="JSON to force a speaker's gender or merge speaker IDs"),
    dialogue_anchor: bool = typer.Option(True, "--dialogue-anchor/--no-dialogue-anchor", help="Lift quiet dialogue toward a steady level in the mix"),
    preserve_bg_vocals: bool = typer.Option(True, "--preserve-bg-vocals/--no-preserve-bg-vocals"),
    preserve_ambient_bed: bool = typer.Option(True, "--preserve-ambient-bed/--no-preserve-ambient-bed"),
    fg_snr_db: float = typer.Option(8.0, "--fg-snr-db"),
    bg_speech_snr_db: float = typer.Option(3.0, "--bg-speech-snr-db"),
    loudness_mode: str = typer.Option("match", "--loudness-mode", help="match | fixed"),
    subtitle: Optional[Path] = typer.Option(None, "--subtitle", exists=True, readable=True, help="Optional .srt/.ass/.vtt sidecar"),
    subtitles: bool = typer.Option(True, "--subtitles/--no-subtitles", help="Auto-detect sidecar or embedded soft subtitles"),
    subtitle_first: bool = typer.Option(True, "--subtitle-first/--no-subtitle-first", help="Anchor dialogue to embedded/sidecar target subtitles"),
    cinema_blend: bool = typer.Option(True, "--cinema-blend/--no-cinema-blend", help="Match dubbed voices to the original scene acoustics"),
    pick_dense_window: Optional[float] = typer.Option(None, "--pick-dense-window", help="Dub only the densest N-second dialogue window"),
    chunks: Optional[bool] = typer.Option(None, "--chunks/--no-chunks", help="Split the episode into silence-snapped chunks. Default: auto on episodes longer than 12 minutes"),
    chunk_seconds: float = typer.Option(240.0, "--chunk-seconds", help="Target smart-chunk length in seconds (clamped to 180-300 when smart chunking is on)"),
    smart_chunking: bool = typer.Option(True, "--smart-chunking/--no-smart-chunking", help="Snap chunk cuts to silence and keep a 3-5 minute target"),
    reuse_prepare: bool = typer.Option(True, "--reuse-prepare/--no-reuse-prepare", help="Chunk mode: reuse the shared prepare pass (Demucs, transcript, speakers) instead of redoing stages 1-3 per chunk"),
    workers: str = typer.Option("auto", "--workers", help="Chunk workers: auto or integer >= 1. GPU runs stay sequential so models remain loaded; stub/CPU may run chunks in parallel"),
    keep_models_loaded: bool = typer.Option(True, "--keep-models/--no-keep-models", help="Reuse Demucs/Whisper/TTS/back-ASR across chunks"),
    mux_once: bool = typer.Option(True, "--mux-once/--no-mux-once", help="Concatenate dubbed chunk audio and mux the original video once"),
    chunk: Optional[str] = typer.Option(None, "--chunk", help="Process only chunk i/N after a shared voice bank is prepared"),
    tts_workers: str = typer.Option("auto", "--tts-workers", help="Stage 5 TTS workers: auto or integer >= 1"),
    retry_attempts: int = typer.Option(3, "--retry-attempts", help="Bounded retries for transient stage/FFmpeg/GPU errors"),
    ffmpeg_timeout_s: float = typer.Option(28800.0, "--ffmpeg-timeout-s", help="Stop a whole-episode ffmpeg step that runs longer than this many seconds"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Dub a single episode."""
    _setup_logging(verbose)
    settings = _settings_from_flags(
        source_lang=source_lang,
        target_lang=target_lang,
        sync_mode=sync_mode,
        tts=tts,
        translator="llm" if one_shot_llm else translator,
        audio_only=audio_only,
        one_shot_llm=one_shot_llm or translator == "llm",
        llm_verify=llm_verify,
        verify_tts_intelligibility=verify_tts,
        device=device,
        backend=backend,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        use_line_emotion_ref=emotion_ref,
        hybrid_expressive=hybrid_expressive,
        turbo_paralinguistics=turbo_paralinguistics,
        max_stretch_pct=max_stretch_pct,
        max_rewrite_attempts=max_rewrite_attempts,
        dialogue_pitch_semitones=dialogue_pitch_semitones,
        dialogue_variants=dialogue_variants,
        max_variant_synths=max_variant_synths,
        words_per_second=words_per_second,
        length_from_original=length_from_original,
        frame_snap=frame_snap,
        recover_speech_gaps=recover_speech_gaps,
        fill_uncovered_speech=fill_uncovered_speech,
        context_translate=context_translate,
        scene_cut_avoid=scene_cuts,
        neural_gender=neural_gender,
        face_gender=face_gender,
        age_estimation=age_estimation,
        neural_age_model=neural_age_model,
        whisper_draft=whisper_draft,
        glossary_path=glossary,
        speaker_overrides=speaker_overrides,
        dialogue_anchor=dialogue_anchor,
        preserve_bg_vocals=preserve_bg_vocals,
        preserve_ambient_bed=preserve_ambient_bed,
        fg_snr_db=fg_snr_db,
        bg_speech_snr_db=bg_speech_snr_db,
        loudness_mode=loudness_mode,
        subtitle_path=subtitle,
        use_subtitles=subtitles,
        subtitle_first=subtitle_first,
        cinema_blend=cinema_blend,
        chunk_seconds=chunk_seconds,
        chunk_workers=workers,
        smart_chunking=smart_chunking,
        keep_models_loaded=keep_models_loaded,
        mux_once=mux_once,
        tts_workers=tts_workers,
        retry_attempts=retry_attempts,
        ffmpeg_timeout_s=ffmpeg_timeout_s,
    )
    output.mkdir(parents=True, exist_ok=True)
    if chunks is None and not chunk:
        try:
            from autodub.audio.ffmpeg import probe_duration

            chunks = float(probe_duration(video)) >= float(settings.auto_chunk_after_s)
        except Exception:
            chunks = False
    if chunks or chunk:
        summary = run_chunked_episode(
            video,
            output,
            settings,
            chunk_seconds=chunk_seconds,
            workers=workers,
            resume=resume,
            chunk_spec=chunk,
            reuse_prepare=reuse_prepare,
        )
        console.print("[green]Chunked dub complete.[/green]")
        console.print(summary.get("merged") or summary)
        return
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
        outputs = pipeline.run(
            video,
            output,
            resume=resume,
            voice_bank_dir=voice_bank,
            pick_dense_window=pick_dense_window,
        )
    console.print("[green]Done.[/green]")
    qa_path = outputs.get("qa_report")
    if qa_path and Path(qa_path).exists():
        try:
            import json

            from autodub.stages.qa import format_qa_summary

            summary = json.loads(Path(qa_path).read_text(encoding="utf-8")).get("summary") or {}
            if summary:
                console.print(format_qa_summary(summary))
        except Exception:
            pass
    for key, value in outputs.items():
        console.print(f"  {key}: {value}")


@app.command()
def batch(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of episodes"),
    out: Path = typer.Option(..., "--out", help="Output directory for the season"),
    source_lang: str = typer.Option("ko", "--source-lang"),
    target_lang: str = typer.Option("en", "--target-lang"),
    sync_mode: str = typer.Option("natural", "--sync-mode"),
    tts: str = typer.Option("chatterbox-turbo", "--tts", help="chatterbox-turbo | chatterbox | indextts2 | edge | stub"),
    translator: str = typer.Option("nllb", "--translator"),
    audio_only: bool = typer.Option(False, "--audio-only/--no-audio-only", help="Write only the dubbed audio track; skip video mux"),
    one_shot_llm: bool = typer.Option(False, "--one-shot-llm/--no-one-shot-llm", help="Opt in to local 4-bit one-shot translation and duration sizing"),
    llm_verify: Optional[bool] = typer.Option(None, "--llm-verify/--no-llm-verify", help="Auto by default: repair suspicious NLLB lines when target-language subtitles are missing. --llm-verify always verifies; --no-llm-verify opts out. Ignored on CPU or GPUs below 10 GiB."),
    verify_tts: str = typer.Option("suspect", "--verify-tts", help="Post-TTS intelligibility back-check: off | suspect | all"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
    device: str = typer.Option("auto", "--device"),
    backend: str = typer.Option("auto", "--backend"),
    llm_base_url: Optional[str] = typer.Option(None, "--llm-base-url"),
    llm_model: Optional[str] = typer.Option(None, "--llm-model", help="Local HF model or remote model id (default Qwen/Qwen2.5-7B-Instruct)"),
    llm_api_key: Optional[str] = typer.Option(None, "--llm-api-key"),
    emotion_ref: bool = typer.Option(True, "--emotion-ref/--no-emotion-ref"),
    hybrid_expressive: bool = typer.Option(True, "--hybrid-expressive/--no-hybrid-expressive", help="With --tts chatterbox-turbo, route high-emotion lines to IndexTTS-2.5 or standard Chatterbox"),
    turbo_paralinguistics: bool = typer.Option(False, "--turbo-paralinguistics/--no-turbo-paralinguistics", help="Opt in to Chatterbox-Turbo audible tags such as [laugh] or [sigh]"),
    max_stretch_pct: float = typer.Option(8.0, "--max-stretch-pct"),
    max_rewrite_attempts: int = typer.Option(1, "--max-rewrite-attempts"),
    dialogue_pitch_semitones: float = typer.Option(0.8, "--dialogue-pitch-semitones", help="Formant-preserving dialogue pitch lift in semitones. 0 disables."),
    dialogue_variants: bool = typer.Option(True, "--dialogue-variants/--no-dialogue-variants", help="Fit mismatched lines by rewriting tight/standard/expanded variants"),
    max_variant_synths: int = typer.Option(2, "--max-variant-synths", help="Maximum TTS variants synthesized per mismatched line"),
    words_per_second: float = typer.Option(2.5, "--words-per-second"),
    length_from_original: bool = typer.Option(True, "--length-from-original/--no-length-from-original", help="Size each line's word budget from the original actor's pace"),
    frame_snap: bool = typer.Option(True, "--frame-snap/--no-frame-snap", help="Snap dubbed line starts and ends to video frames"),
    recover_speech_gaps: bool = typer.Option(True, "--recover-speech-gaps/--no-recover-speech-gaps", help="Re-transcribe long gaps where vocals still contain speech"),
    fill_uncovered_speech: bool = typer.Option(True, "--fill-uncovered-speech/--no-fill-uncovered-speech", help="When subtitles are used, ASR and dub speech outside subtitle windows"),
    context_translate: bool = typer.Option(True, "--context-translate/--no-context-translate", help="Whole-episode LLM pass for context, gender and emotion (needs the LLM)"),
    scene_cuts: bool = typer.Option(True, "--scene-cuts/--no-scene-cuts", help="Keep dubbed lines from crossing a picture cut the original line did not cross"),
    neural_gender: bool = typer.Option(True, "--neural-gender/--no-neural-gender", help="Extra neural voice-gender vote (downloads a small model; abstains if unavailable)"),
    face_gender: bool = typer.Option(True, "--face-gender/--no-face-gender", help="Extra on-screen face gender vote when InsightFace is installed"),
    age_estimation: bool = typer.Option(True, "--age-estimation/--no-age-estimation", help="Estimate each speaker's age group (text cues, child rule, optional face/neural votes)"),
    neural_age_model: str = typer.Option("", "--neural-age-model", help="Hugging Face audio-classification model with age labels (empty = off)"),
    whisper_draft: bool = typer.Option(False, "--whisper-draft/--no-whisper-draft", help="Add Whisper's audio translation as a second draft for the context pass"),
    glossary: Optional[Path] = typer.Option(None, "--glossary", exists=True, readable=True, help="JSON {source: target} names and terms"),
    speaker_overrides: Optional[Path] = typer.Option(None, "--speaker-overrides", exists=True, readable=True, help="JSON to force a speaker's gender or merge speaker IDs"),
    dialogue_anchor: bool = typer.Option(True, "--dialogue-anchor/--no-dialogue-anchor", help="Lift quiet dialogue toward a steady level in the mix"),
    tts_workers: str = typer.Option("auto", "--tts-workers", help="Stage 5 TTS workers: auto or integer >= 1"),
    ffmpeg_timeout_s: float = typer.Option(28800.0, "--ffmpeg-timeout-s", help="Stop a whole-episode ffmpeg step that runs longer than this many seconds"),
    preserve_bg_vocals: bool = typer.Option(True, "--preserve-bg-vocals/--no-preserve-bg-vocals"),
    preserve_ambient_bed: bool = typer.Option(True, "--preserve-ambient-bed/--no-preserve-ambient-bed"),
    fg_snr_db: float = typer.Option(8.0, "--fg-snr-db"),
    loudness_mode: str = typer.Option("match", "--loudness-mode", help="match | fixed"),
    auto_stop_pod: bool = typer.Option(False, "--auto-stop-pod/--no-auto-stop-pod", help="Stop the RunPod pod when the batch finishes"),
    gpu_hourly_usd: float = typer.Option(0.39, "--gpu-hourly-usd"),
    subtitles: bool = typer.Option(True, "--subtitles/--no-subtitles", help="Auto-match sidecar/embedded subtitles per episode"),
    subtitle_first: bool = typer.Option(True, "--subtitle-first/--no-subtitle-first", help="Anchor dialogue to embedded/sidecar target subtitles"),
    cinema_blend: bool = typer.Option(True, "--cinema-blend/--no-cinema-blend", help="Match dubbed voices to the original scene acoustics"),
    chunks: str = typer.Option("auto", "--chunks", help="auto | on | off. Auto chunks episodes longer than 12 minutes"),
    chunk_seconds: float = typer.Option(240.0, "--chunk-seconds"),
    smart_chunking: bool = typer.Option(True, "--smart-chunking/--no-smart-chunking"),
    keep_models_loaded: bool = typer.Option(True, "--keep-models/--no-keep-models"),
    mux_once: bool = typer.Option(True, "--mux-once/--no-mux-once"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Dub every episode in a folder (season batch)."""
    _setup_logging(verbose)
    settings = _settings_from_flags(
        source_lang=source_lang,
        target_lang=target_lang,
        sync_mode=sync_mode,
        tts=tts,
        translator="llm" if one_shot_llm else translator,
        audio_only=audio_only,
        one_shot_llm=one_shot_llm or translator == "llm",
        llm_verify=llm_verify,
        verify_tts_intelligibility=verify_tts,
        device=device,
        backend=backend,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        use_line_emotion_ref=emotion_ref,
        hybrid_expressive=hybrid_expressive,
        turbo_paralinguistics=turbo_paralinguistics,
        max_stretch_pct=max_stretch_pct,
        max_rewrite_attempts=max_rewrite_attempts,
        dialogue_pitch_semitones=dialogue_pitch_semitones,
        dialogue_variants=dialogue_variants,
        max_variant_synths=max_variant_synths,
        words_per_second=words_per_second,
        length_from_original=length_from_original,
        frame_snap=frame_snap,
        recover_speech_gaps=recover_speech_gaps,
        fill_uncovered_speech=fill_uncovered_speech,
        context_translate=context_translate,
        scene_cut_avoid=scene_cuts,
        neural_gender=neural_gender,
        face_gender=face_gender,
        age_estimation=age_estimation,
        neural_age_model=neural_age_model,
        whisper_draft=whisper_draft,
        glossary_path=glossary,
        speaker_overrides=speaker_overrides,
        dialogue_anchor=dialogue_anchor,
        tts_workers=tts_workers,
        ffmpeg_timeout_s=ffmpeg_timeout_s,
        preserve_bg_vocals=preserve_bg_vocals,
        preserve_ambient_bed=preserve_ambient_bed,
        fg_snr_db=fg_snr_db,
        loudness_mode=loudness_mode,
        auto_stop_pod=auto_stop_pod,
        gpu_hourly_usd=gpu_hourly_usd,
        use_subtitles=subtitles,
        subtitle_first=subtitle_first,
        cinema_blend=cinema_blend,
        chunks=chunks,
        chunk_seconds=chunk_seconds,
        smart_chunking=smart_chunking,
        keep_models_loaded=keep_models_loaded,
        mux_once=mux_once,
    )
    summary = run_batch(input_dir, out, settings, resume=resume, auto_stop_pod=auto_stop_pod)
    failed = int(summary.get("failed") or 0)
    if failed:
        console.print(
            f"[red]Season finished with {failed} failed episode(s):[/red] {summary['episodes']} episodes"
        )
    else:
        console.print(f"[green]Season complete:[/green] {summary['episodes']} episodes")
    console.print(format_batch_cost_report(summary))
    console.print(f"Summary: {out / 'batch_summary.json'}")
    if failed:
        raise typer.Exit(code=1)


@app.command("find-dense-window")
def find_dense_window_cmd(
    video: Path = typer.Argument(..., exists=True, readable=True),
    seconds: float = typer.Option(600.0, "--seconds", help="Window length in seconds"),
    source_lang: str = typer.Option("ko", "--source-lang"),
    target_lang: str = typer.Option("en", "--target-lang"),
    subtitle: Optional[Path] = typer.Option(None, "--subtitle", exists=True, readable=True),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
) -> None:
    """Find the most dialogue-heavy N-second window for a quick verification test."""
    report = find_dense_window(
        video,
        seconds=seconds,
        source_lang=source_lang,
        target_lang=target_lang,
        subtitle=subtitle,
    )
    if output:
        write_dense_report(report, output)
    console.print(report)


@app.command("prepare-voice-bank")
def prepare_voice_bank_cmd(
    video: Path = typer.Argument(..., exists=True, readable=True),
    output: Path = typer.Option(Path("./outputs/prepare"), "--output", "-o"),
    source_lang: str = typer.Option("ko", "--source-lang"),
    target_lang: str = typer.Option("en", "--target-lang"),
    backend: str = typer.Option("auto", "--backend"),
    device: str = typer.Option("auto", "--device"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Extract a shared speaker voice bank once before parallel chunk workers run."""
    _setup_logging(verbose)
    settings = get_settings(source_lang=source_lang, target_lang=target_lang, backend=backend, device=device)
    payload = prepare_shared_voice_bank(video, output, settings, voice_bank_dir=output / "voice_bank")
    console.print(payload)


@app.command("merge-chunks")
def merge_chunks_cmd(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    stem: str = typer.Option("episode", "--stem"),
    duration: Optional[float] = typer.Option(None, "--duration"),
    audio_only: bool = typer.Option(False, "--audio-only/--no-audio-only", help="Merge dubbed audio and subtitles only; skip video concat"),
) -> None:
    """Stitch chunk videos, audio, and subtitles into one episode."""
    outputs = merge_chunks(input_dir, stem, duration=duration, audio_only=audio_only)
    console.print(outputs)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to listen on; 0.0.0.0 exposes the UI to the network"),
    port: int = typer.Option(7860, "--port"),
    allow_open: bool = typer.Option(False, "--allow-open", help="Listen on a network interface without an API token (not recommended)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Launch the Web UI."""
    _setup_logging(verbose)
    import uvicorn

    from autodub.server.app import serve_exposure_problem

    problem = serve_exposure_problem(host, allow_open=allow_open)
    if problem:
        console.print(f"[red]{problem}[/red]")
        raise typer.Exit(code=2)

    uvicorn.run("autodub.server.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
