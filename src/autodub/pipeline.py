"""Autonomous 7-stage dubbing pipeline with checkpoint/resume and VRAM unloading."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Callable

from autodub.checkpoint import CheckpointStore
from autodub.config import Settings
from autodub.device import describe_device, resolve_device
from autodub.gpu import describe_profile
from autodub.translate.llm_budget import apply_llm_vram_guard
from autodub.models import STAGE_NAMES
from autodub.retry import retry_call, retry_settings
from autodub.stages.assemble import run_assemble
from autodub.stages.extract import run_extract
from autodub.stages.lipsync import run_lipsync
from autodub.stages.speakers import run_speaker_refs
from autodub.stages.synthesize import run_synthesize
from autodub.stages.transcribe import run_transcribe
from autodub.stages.translate import run_translate
from autodub.vram import release_cuda_memory, unload

logger = logging.getLogger(__name__)

ProgressCb = Callable[[int, float, str], None]
TOTAL_STAGES = 7


class DubPipeline:
    def __init__(self, settings: Settings, progress: ProgressCb | None = None) -> None:
        self.settings = settings
        self.progress = progress or (lambda stage, pct, msg: None)
        self.device = resolve_device(settings.device)

    def run(
        self,
        video: Path,
        output_dir: Path,
        *,
        work_dir: Path | None = None,
        resume: bool = True,
        voice_bank_dir: Path | None = None,
        stop_after: int | None = None,
        pick_dense_window: float | None = None,
    ) -> dict[str, str]:
        video = Path(video).resolve()
        if not video.exists():
            raise FileNotFoundError(video)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if pick_dense_window:
            from autodub.dense import cut_window, find_dense_window, write_dense_report

            dense = find_dense_window(
                video,
                seconds=float(pick_dense_window),
                source_lang=self.settings.source_lang,
                target_lang=self.settings.target_lang,
                subtitle=self.settings.subtitle_path,
                work_dir=output_dir / "_dense",
            )
            write_dense_report(dense, output_dir / f"{video.stem}.dense_window.json")
            sliced = output_dir / f"{video.stem}.dense{video.suffix or '.mp4'}"
            cut_window(video, sliced, float(dense["start"]), float(dense["end"]))
            from autodub.subtitles.discover import write_sliced_sidecars

            write_sliced_sidecars(
                video,
                sliced,
                start=float(dense["start"]),
                end=float(dense["end"]),
                source_lang=self.settings.source_lang,
                target_lang=self.settings.target_lang,
                explicit=self.settings.subtitle_path,
            )
            video = sliced
        work_dir = Path(work_dir) if work_dir else output_dir / _checkpoint_dirname(video, self.settings)
        work_dir.mkdir(parents=True, exist_ok=True)
        ckpt = CheckpointStore(work_dir)
        if not resume:
            _clear_resume_caches(work_dir)
            ckpt.save(
                {
                    "version": 1,
                    "completed_stages": [],
                    "current_stage": 0,
                    "artifacts": {},
                    "video": str(video),
                    "cache_key": _checkpoint_key(video, self.settings),
                }
            )

        apply_llm_vram_guard(self.settings)
        logger.info("Dubbing %s on %s", video.name, describe_device(self.device))
        if self.settings.audio_only:
            logger.info("Audio-only mode is active: video mux and Stage 7 lip-sync will be skipped")
            if (self.settings.lipsync or "none") != "none":
                logger.info(
                    "Lip-sync skipped because audio-only mode is active (requested lipsync=%s)",
                    self.settings.lipsync,
                )
        profile = describe_profile()
        logger.info(
            "GPU profile: %s device(s); auto TTS workers=%s lip-sync workers=%s",
            profile.get("gpu_count"),
            profile.get("tts_workers_auto"),
            profile.get("lipsync_workers_auto"),
        )
        artifacts = dict(ckpt.load().get("artifacts") or {})
        attempts, backoff = retry_settings(self.settings)

        stages = [
            (1, lambda: run_extract(video, work_dir, self.settings)),
            (2, lambda: {"segments": [s.to_dict() for s in run_transcribe(work_dir, self.settings, self.settings.source_lang, video=video)]}),
            (3, lambda: {"refs": run_speaker_refs(work_dir, self.settings, voice_bank_dir)}),
            (4, lambda: {"translated": [s.to_dict() for s in run_translate(work_dir, self.settings)]}),
            (5, lambda: {"sync": run_synthesize(work_dir, self.settings, media_duration=_duration(artifacts, video))}),
            (6, lambda: run_assemble(video, work_dir, output_dir, self.settings)),
            (7, lambda: run_lipsync(video, work_dir, output_dir, self.settings, assembled=dict(ckpt.artifact("outputs") or artifacts.get("outputs") or {}))),
        ]

        outputs: dict[str, str] = {}
        for stage, fn in stages:
            if resume and ckpt.is_complete(stage):
                self.progress(stage, stage / TOTAL_STAGES, f"Skipping completed stage {stage}: {STAGE_NAMES[stage]}")
                if stage in {6, 7}:
                    outputs = dict(ckpt.artifact("outputs") or outputs)
                continue
            if stage == 6 and self.settings.audio_only:
                self.progress(stage, (stage - 1) / TOTAL_STAGES, "Stage 6/7 assemble audio (video mux skipped)")
            elif stage == 7 and self.settings.audio_only:
                self.progress(stage, (stage - 1) / TOTAL_STAGES, "Skipping Stage 7 lip-sync because audio-only mode is active")
            else:
                self.progress(stage, (stage - 1) / TOTAL_STAGES, f"Stage {stage}/{TOTAL_STAGES} {STAGE_NAMES[stage]}")
            if stage == 5:
                release_cuda_memory("pipeline before Stage 5 after LLM unload")
            result = retry_call(fn, attempts=attempts, backoff_s=backoff, label=f"stage {stage} {STAGE_NAMES[stage]}")
            if isinstance(result, dict):
                artifacts.update({k: v for k, v in result.items() if not isinstance(v, (list, dict))})
                if stage == 1:
                    artifacts["duration"] = result.get("duration")
                if stage in {6, 7}:
                    outputs = result
                    artifacts["outputs"] = result
            ckpt.mark_complete(stage, artifacts if stage not in {6, 7} else {**artifacts, "outputs": outputs})
            if stage != 5:
                unload()
            else:
                # Keep the tiny.en intelligibility model warm for Stage 6 QA.
                release_cuda_memory("pipeline after Stage 5; keeping tiny.en for QA")
            if stage == 6 and self.settings.audio_only:
                self.progress(stage, stage / TOTAL_STAGES, "Finished stage 6: assemble audio")
            elif stage == 7 and self.settings.audio_only:
                self.progress(stage, stage / TOTAL_STAGES, "Skipped stage 7: lip-sync (audio-only mode)")
            else:
                self.progress(stage, stage / TOTAL_STAGES, f"Finished stage {stage}: {STAGE_NAMES[stage]}")
            if stop_after and stage >= stop_after:
                break

        if not outputs:
            outputs = dict(ckpt.artifact("outputs") or {})
        return outputs


def _checkpoint_key(video: Path, settings: Settings) -> str:
    lipsync = "none" if settings.audio_only else (settings.lipsync or "none")
    return "|".join(
        [
            Path(video).stem,
            str(settings.tts or ""),
            str(settings.target_lang or ""),
            "audio" if settings.audio_only else "video",
            str(lipsync),
            _settings_fingerprint(video, settings),
        ]
    )


def _checkpoint_dirname(video: Path, settings: Settings) -> str:
    lipsync = "none" if settings.audio_only else (settings.lipsync or "none")
    safe = (
        f"{Path(video).stem}__{settings.tts}__{settings.target_lang}"
        f"__ao{int(bool(settings.audio_only))}__ls{lipsync}"
    )
    return f".work_{safe}__{_settings_fingerprint(video, settings)}"


def _settings_fingerprint(video: Path, settings: Settings) -> str:
    """Short hash of inputs that change Stage 2/4/5 output, so resume never reuses stale work."""
    import hashlib

    sub = settings.subtitle_path
    sub_part = ""
    if sub:
        try:
            stat = Path(sub).stat()
            sub_part = f"{Path(sub).resolve()}:{stat.st_size}:{int(stat.st_mtime)}"
        except OSError:
            sub_part = str(sub)
    parts = [
        str(settings.source_lang),
        str(settings.translator),
        str(settings.llm_verify),
        str(bool(settings.one_shot_llm)),
        str(settings.llm_model),
        str(settings.whisper_model),
        str(settings.nllb_model),
        str(bool(settings.use_subtitles)),
        str(bool(settings.subtitle_first)),
        sub_part,
        str(settings.sync_mode),
        str(settings.dialogue_pitch_semitones),
        str(bool(settings.dialogue_variants)),
        str(settings.words_per_second),
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:8]


def _clear_resume_caches(work_dir: Path) -> None:
    for name in ("stage4", "stage5"):
        path = Path(work_dir) / name
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)


def _duration(artifacts: dict, video: Path) -> float:
    if artifacts.get("duration"):
        try:
            return float(artifacts["duration"])
        except (TypeError, ValueError):
            pass
    from autodub.audio.ffmpeg import probe_duration

    return probe_duration(video)
