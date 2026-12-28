"""Stage 1 — extract audio and separate vocals from BGM/SFX with Demucs."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from autodub.audio.ffmpeg import extract_audio, probe_av_timing, probe_duration
from autodub.audio.io import load_wav, save_wav, to_stereo
from autodub.config import Settings
from autodub.device import resolve_device
from autodub.gpu import clear_cuda_cache, is_cuda_oom
from autodub.retry import retry_call, retry_settings
from autodub.vram import unload

logger = logging.getLogger(__name__)


def run_extract(video: Path, work_dir: Path, settings: Settings) -> dict[str, str]:
    stage_dir = work_dir / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    audio_path = stage_dir / "audio.wav"
    vocals_path = stage_dir / "vocals.wav"
    bgm_path = stage_dir / "bgm.wav"

    attempts, backoff = retry_settings(settings)
    retry_call(
        lambda: extract_audio(video, audio_path, sample_rate=settings.sample_rate),
        attempts=attempts,
        backoff_s=backoff,
        label="extract audio",
    )
    duration = probe_duration(video)
    timing = {}
    try:
        timing = probe_av_timing(video)
        logger.info(
            "Stage 1 A/V timing: video_start=%.3fs audio_start=%.3fs offset=%.3fs",
            timing.get("video_start", 0.0),
            timing.get("audio_start", 0.0),
            timing.get("offset_s", 0.0),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Stage 1 could not probe A/V start times (%s)", exc)

    if settings.backend == "stub":
        _stub_separate(audio_path, vocals_path, bgm_path)
    else:
        try:
            retry_call(
                lambda: _demucs_separate(audio_path, vocals_path, bgm_path, settings),
                attempts=attempts,
                backoff_s=backoff,
                label="demucs separate",
            )
        except Exception as exc:
            if is_cuda_oom(exc):
                logger.warning("Demucs CUDA OOM (%s); retrying on CPU", exc)
                clear_cuda_cache()
                cpu_settings = settings.model_copy(update={"device": "cpu"})
                _demucs_separate(audio_path, vocals_path, bgm_path, cpu_settings)
            else:
                raise RuntimeError(
                    "Demucs vocal separation failed "
                    f"({exc}). Refusing to fall back to the original Korean mix, "
                    "which would leak source-language audio into a succeeded job."
                ) from exc

    return {
        "audio": str(audio_path),
        "vocals": str(vocals_path),
        "bgm": str(bgm_path),
        "duration": str(duration),
        "video_start": str(timing.get("video_start", 0.0) if timing else 0.0),
        "audio_start": str(timing.get("audio_start", 0.0) if timing else 0.0),
        "av_offset_s": str(timing.get("offset_s", 0.0) if timing else 0.0),
    }


def _stub_separate(audio_path: Path, vocals_path: Path, bgm_path: Path) -> None:
    audio, sr = load_wav(audio_path)
    stereo = to_stereo(audio)
    save_wav(vocals_path, stereo, sr)
    # Keep a quiet bed so mix tests still have a BGM track.
    save_wav(bgm_path, stereo * 0.12, sr)
    stage_dir = vocals_path.parent
    save_wav(stage_dir / "drums.wav", stereo * 0.03, sr)
    save_wav(stage_dir / "bass.wav", stereo * 0.05, sr)
    save_wav(stage_dir / "other.wav", stereo * 0.04, sr)
    save_wav(stage_dir / "music.wav", stereo * 0.09, sr)


def _demucs_separate(audio_path: Path, vocals_path: Path, bgm_path: Path, settings: Settings) -> None:
    device = resolve_device(settings.device)
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except Exception as exc:
        raise RuntimeError(
            "Demucs is required for stage 1. Install GPU extras: pip install 'auto-dub[gpu]'"
        ) from exc

    logger.info("Separating vocals with Demucs %s on %s", settings.demucs_model, device)
    model = get_model(settings.demucs_model)
    model.to(device)
    model.eval()
    wav, sr = load_wav(audio_path)
    stereo = to_stereo(wav)
    tensor = torch.from_numpy(stereo.T).unsqueeze(0)
    if sr != model.samplerate:
        import torchaudio

        tensor = torchaudio.functional.resample(tensor, sr, model.samplerate)
        sr = model.samplerate
    with torch.no_grad():
        # The mix stays on the CPU: apply_model moves one segment at a time to `device` and sums the
        # result on the input's device, so the whole-episode tensor never has to fit in GPU memory.
        sources = apply_model(model, tensor, device=device, split=True, overlap=0.25)[0]
    source_names = list(model.sources)
    vocals_idx = source_names.index("vocals")
    vocals = sources[vocals_idx].detach().cpu().numpy().T
    stems = {}
    bgm = np.zeros_like(vocals)
    for i, name in enumerate(source_names):
        stem = sources[i].detach().cpu().numpy().T
        stems[name] = stem
        if name != "vocals":
            bgm += stem
    save_wav(vocals_path, vocals, sr)
    save_wav(bgm_path, bgm, sr)
    stage_dir = vocals_path.parent
    for name in ("drums", "bass", "other"):
        if name in stems:
            save_wav(stage_dir / f"{name}.wav", stems[name], sr)
    # Music bus is bass + other; keep a dedicated file for the DAW mix.
    music = np.zeros_like(vocals)
    if "bass" in stems:
        music += stems["bass"]
    if "other" in stems:
        music += stems["other"]
    if np.any(np.abs(music) > 0):
        save_wav(stage_dir / "music.wav", music, sr)
    # Drop this function's own references first so the cache release below can actually free them.
    model.cpu()
    del model, sources, tensor
    unload()
    if device == "cuda":
        torch.cuda.empty_cache()
