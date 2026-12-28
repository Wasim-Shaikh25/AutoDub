"""Autonomous 6-stage dubbing pipeline with checkpoint/resume and VRAM unloading."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Callable

import time

from autodub.checkpoint import CheckpointStore
from autodub.config import Settings
from autodub.model_pool import keep_models
from autodub.device import describe_device, resolve_device
from autodub.gpu import describe_profile
from autodub.translate.llm_budget import apply_llm_vram_guard
from autodub.models import STAGE_NAMES
from autodub.audio.ffmpeg import FFmpegError
from autodub.proc import set_long_timeout
from autodub.retry import NEVER_RETRY, retry_call, retry_settings
from autodub.stages.assemble import run_assemble
from autodub.stages.extract import run_extract
from autodub.stages.speakers import run_speaker_refs
from autodub.stages.synthesize import run_synthesize
from autodub.stages.transcribe import run_transcribe
from autodub.stages.translate import run_translate
from autodub.vram import release_cuda_memory, unload

logger = logging.getLogger(__name__)

ProgressCb = Callable[[int, float, str], None]

# A stage that failed in ffmpeg already retried inside the helper, so the stage does not repeat it.
STAGE_NO_RETRY = (*NEVER_RETRY, FFmpegError)
TOTAL_STAGES = 6


class DubPipeline:
    def __init__(self, settings: Settings, progress: ProgressCb | None = None) -> None:
        self.settings = settings
        self.progress = progress or (lambda stage, pct, msg: None)
        self.device = resolve_device(settings.device)
        set_long_timeout(settings.ffmpeg_timeout_s)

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
        preseed: Callable[[Path, CheckpointStore], bool] | None = None,
        key_extra: str = "",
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
        cache_key = _checkpoint_key(video, self.settings, work_dir=work_dir)
        if key_extra:
            cache_key = f"{cache_key}|{key_extra}"
        stored_key = str(ckpt.load().get("cache_key") or "")
        if resume and stored_key and stored_key != cache_key:
            logger.info("Resume fingerprint changed; dropping stale stage checkpoints")
            resume = False
        mix_key = _mix_fingerprint(self.settings)
        stored_mix = ckpt.load().get("mix_key")
        if resume and stored_key == cache_key and stored_mix is not None and stored_mix != mix_key and ckpt.is_complete(6):
            logger.info("Mix settings changed; redoing Stage 6 only (stems, transcript and dubbed lines are kept)")
            ckpt.reset_from(6)
        if not resume:
            _clear_resume_caches(work_dir)
            ckpt.save(
                {
                    "version": 1,
                    "completed_stages": [],
                    "current_stage": 0,
                    "artifacts": {},
                    "video": str(video),
                    "cache_key": cache_key,
                }
            )
        elif not stored_key:
            state = ckpt.load()
            state["cache_key"] = cache_key
            ckpt.save(state)
        state = ckpt.load()
        state["mix_key"] = mix_key
        ckpt.save(state)

        seeded = False
        if preseed is not None and not ckpt.is_complete(3):
            # Chunk mode: stages 1-3 were already done once for the whole episode.
            try:
                seeded = bool(preseed(work_dir, ckpt))
            except Exception as exc:  # noqa: BLE001 - fall back to running the stages
                logger.warning("Could not reuse the prepare pass for %s (%s); running stages 1-3", video.name, exc)
                # The seeder may have half-written the stage folders; start those stages clean.
                for name in ("stage1", "stage2", "stage3", "stage4"):
                    shutil.rmtree(Path(work_dir) / name, ignore_errors=True)
                state = ckpt.load()
                state["completed_stages"] = [x for x in state.get("completed_stages") or [] if x > 4]
                ckpt.save(state)
            # A seeder that answers False left everything untouched, so work from an earlier run is kept.

        apply_llm_vram_guard(self.settings)
        logger.info("Dubbing %s on %s", video.name, describe_device(self.device))
        if self.settings.audio_only:
            logger.info("Audio-only mode is active: video mux will be skipped")
        profile = describe_profile()
        logger.info(
            "GPU profile: %s device(s); auto TTS workers=%s",
            profile.get("gpu_count"),
            profile.get("tts_workers_auto"),
        )
        artifacts = dict(ckpt.load().get("artifacts") or {})
        attempts, backoff = retry_settings(self.settings)

        stages = [
            (1, lambda: run_extract(video, work_dir, self.settings)),
            (2, lambda: {"segments": [s.to_dict() for s in run_transcribe(work_dir, self.settings, self.settings.source_lang, video=video)]}),
            (3, lambda: {"refs": run_speaker_refs(work_dir, self.settings, voice_bank_dir)}),
            (4, lambda: {"translated": [s.to_dict() for s in run_translate(work_dir, self.settings)]}),
            (5, lambda: {"sync": run_synthesize(work_dir, self.settings, media_duration=_duration(artifacts, video), fps=_fps(video), scene_cuts=_scene_cuts(video, work_dir, self.settings), start_time=_video_start(video))}),
            (6, lambda: run_assemble(video, work_dir, output_dir, self.settings)),
        ]

        outputs: dict[str, str] = {}
        stage_times: dict[str, float] = {}
        run_started = time.time()
        keep = bool(getattr(self.settings, "keep_models_loaded", True)) and keep_models()
        for stage, fn in stages:
            if (resume or (seeded and stage <= 4)) and ckpt.is_complete(stage):
                self.progress(stage, stage / TOTAL_STAGES, f"Skipping completed stage {stage}: {STAGE_NAMES[stage]}")
                if stage == 6:
                    outputs = dict(ckpt.artifact("outputs") or outputs)
                continue
            if stage == 6 and self.settings.audio_only:
                self.progress(stage, (stage - 1) / TOTAL_STAGES, "Stage 6/6 assemble audio (video mux skipped)")
            else:
                self.progress(stage, (stage - 1) / TOTAL_STAGES, f"Stage {stage}/{TOTAL_STAGES} {STAGE_NAMES[stage]}")
            if stage == 5:
                release_cuda_memory("pipeline before Stage 5 after LLM unload")
            stage_started = time.time()
            # ffmpeg already retried inside the stage; a second whole-stage retry would repeat it (3 x 3).
            result = retry_call(
                fn,
                attempts=attempts,
                backoff_s=backoff,
                no_retry=STAGE_NO_RETRY,
                label=f"stage {stage} {STAGE_NAMES[stage]}",
            )
            stage_elapsed = time.time() - stage_started
            stage_times[STAGE_NAMES[stage]] = round(stage_elapsed, 2)
            logger.info(
                "Stage %s %s finished in %.1fs",
                stage,
                STAGE_NAMES[stage],
                stage_elapsed,
            )
            if isinstance(result, dict):
                artifacts.update({k: v for k, v in result.items() if not isinstance(v, (list, dict))})
                if stage == 1:
                    artifacts["duration"] = result.get("duration")
                if stage == 6:
                    outputs = result
                    artifacts["outputs"] = result
            ckpt.mark_complete(stage, artifacts if stage != 6 else {**artifacts, "outputs": outputs})
            if keep and stage in {5, 6}:
                # Keep TTS and back-ASR warm for the next chunk on this GPU.
                release_cuda_memory("pipeline keeping TTS/back-ASR warm across chunks")
            elif stage != 5:
                unload()
            else:
                # Keep the tiny.en intelligibility model warm for Stage 6 QA.
                release_cuda_memory("pipeline after Stage 5; keeping tiny.en for QA")
            if stage == 6 and self.settings.audio_only:
                self.progress(stage, stage / TOTAL_STAGES, "Finished stage 6: assemble audio")
            else:
                self.progress(stage, stage / TOTAL_STAGES, f"Finished stage {stage}: {STAGE_NAMES[stage]}")
            if stop_after and stage >= stop_after:
                break

        total_elapsed = time.time() - run_started
        logger.info(
            "Pipeline wall clock %.1fs | stages %s",
            total_elapsed,
            ", ".join(f"{name}={secs:.1f}s" for name, secs in stage_times.items()) or "none",
        )
        if not outputs:
            outputs = dict(ckpt.artifact("outputs") or {})
        outputs = dict(outputs)
        outputs["elapsed_s"] = f"{total_elapsed:.2f}"
        outputs["stage_times"] = json.dumps(stage_times)
        try:
            timing_path = Path(output_dir) / f"{Path(video).stem}.timing.json"
            timing_path.write_text(
                json.dumps({"elapsed_s": round(total_elapsed, 2), "stages": stage_times}, indent=2),
                encoding="utf-8",
            )
            outputs["timing"] = str(timing_path)
        except OSError:
            pass
        return outputs


def _checkpoint_key(video: Path, settings: Settings, work_dir: Path | None = None) -> str:
    return "|".join(
        [
            Path(video).stem,
            str(settings.tts or ""),
            str(settings.target_lang or ""),
            "audio" if settings.audio_only else "video",
            _settings_fingerprint(video, settings, work_dir=work_dir),
        ]
    )


def _checkpoint_dirname(video: Path, settings: Settings) -> str:
    safe = (
        f"{Path(video).stem}__{settings.tts}__{settings.target_lang}"
        f"__ao{int(bool(settings.audio_only))}"
    )
    return f".work_{safe}__{_settings_fingerprint(video, settings)}"


def _file_digest(path: Path | str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    try:
        import hashlib

        return hashlib.sha1(p.read_bytes()).hexdigest()[:12]
    except OSError:
        return str(p)


# Settings that cannot change what a stage produces: secrets, network binding, paths of caches and
# models, parallelism, retry and cost knobs, and the files that are hashed by content below.
_FINGERPRINT_EXCLUDED = frozenset(
    {
        "api_token", "hf_token", "llm_api_key", "host", "port",
        "data_dir", "models_dir", "media_root", "indextts_model_dir",
        "device", "tts_workers", "chunk_seconds", "chunk_workers",
        "retry_attempts", "retry_backoff_s", "tts_retry_attempts", "llm_timeout_s",
        "gpu_hourly_usd", "auto_stop_pod", "ffmpeg_timeout_s",
        "glossary_path", "subtitle_path", "speaker_overrides",
    }
)


# Settings read only while Stage 6 mixes the finished dialogue with the original stems (assemble.py and
# mix.py). Changing one of them redoes Stage 6 in the same work folder instead of starting the whole
# episode again. Settings that also reach Stage 5 or the QA repair (cinema_*, qa_repair, *_smr_db,
# *_intelligibility_floor_db, ...) stay in the main key.
_MIX_ONLY = frozenset(
    {
        "loudness_mode", "loudness_lufs", "duck_db", "max_duck_db",
        "duck_attack_ms", "duck_release_ms", "duck_hold_ms",
        "dialogue_anchor", "dialogue_anchor_db", "dialogue_anchor_max_lift_db",
        "vocal_fade_ms", "preserve_ambient_bed", "preserve_bg_vocals", "bleed_suppress",
    }
)


def _mix_fingerprint(settings: Settings) -> str:
    import hashlib

    payload = settings.model_dump(mode="json")
    return hashlib.sha1(json.dumps({k: payload.get(k) for k in sorted(_MIX_ONLY)}, sort_keys=True).encode("utf-8")).hexdigest()[:8]


def _video_identity(video: Path) -> str:
    """Size plus a hash of the first MiB, so a different video with the same file name is not resumed."""
    import hashlib

    try:
        p = Path(video)
        with p.open("rb") as handle:
            head = handle.read(1024 * 1024)
        return f"{p.stat().st_size}:{hashlib.sha1(head).hexdigest()[:12]}"
    except OSError:
        return ""


def _settings_fingerprint(video: Path, settings: Settings, work_dir: Path | None = None) -> str:
    """Short hash of everything that changes what Stages 1-5 produce, so resume never reuses stale work.

    Every setting counts except those in ``_FINGERPRINT_EXCLUDED`` (they cannot change a stage's output) and
    ``_MIX_ONLY`` (they only change Stage 6, tracked by ``_mix_fingerprint``); the video's identity and the
    content of the glossary, subtitle and speaker-override files count too.
    """
    import hashlib

    sub = settings.subtitle_path
    sub_part = ""
    if sub:
        try:
            stat = Path(sub).stat()
            sub_part = f"{Path(sub).resolve()}:{stat.st_size}:{int(stat.st_mtime)}"
        except OSError:
            sub_part = str(sub)
    glossary_part = _file_digest(settings.glossary_path) if settings.glossary_path else ""
    override_parts = [_file_digest(settings.speaker_overrides) if settings.speaker_overrides else ""]
    video_overrides = Path(video).with_name("speaker_overrides.json")
    if video_overrides.exists():
        override_parts.append(_file_digest(video_overrides))
    if work_dir is not None:
        work_overrides = Path(work_dir) / "speaker_overrides.json"
        if work_overrides.exists():
            override_parts.append(_file_digest(work_overrides))
    # Every setting counts unless it is listed in _FINGERPRINT_EXCLUDED, so a newly added setting changes
    # the key by default instead of silently resuming stale output.
    payload = settings.model_dump(mode="json")
    for name in _FINGERPRINT_EXCLUDED | _MIX_ONLY:
        payload.pop(name, None)
    parts = [
        json.dumps(payload, sort_keys=True, default=str),
        _video_identity(video),
        sub_part,
        glossary_part,
        "|".join(override_parts),
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:8]


def _clear_resume_caches(work_dir: Path) -> None:
    for name in ("stage4", "stage5"):
        path = Path(work_dir) / name
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)


def _scene_cuts(video: Path, work_dir: Path, settings: Settings) -> list[float]:
    if not settings.scene_cut_avoid:
        return []
    from autodub.sync.scenes import detect_scene_cuts

    try:
        return detect_scene_cuts(video, threshold=settings.scene_cut_threshold, cache=Path(work_dir) / "stage1" / "scene_cuts.json")
    except Exception:  # noqa: BLE001 - cut avoidance is optional
        return []


def _fps(video: Path) -> float:
    from autodub.audio.ffmpeg import probe_fps

    try:
        return float(probe_fps(video))
    except Exception:  # noqa: BLE001 - frame snapping is optional
        return 0.0


def _video_start(video: Path) -> float:
    """Container video start_time, or 0 when probing fails.

    Stage 1 aligns extracted audio so the working timeline starts at the first
    video frame. Callers that keep container timestamps can still pass this
    origin into frame snapping.
    """
    from autodub.audio.ffmpeg import probe_av_timing

    try:
        start = float(probe_av_timing(video).get("video_start") or 0.0)
    except Exception:  # noqa: BLE001 - start_time is optional
        return 0.0
    # Alignment already moved t=0 onto the first frame, so a non-zero container
    # start_time must not shift snapped placement on the working timeline.
    _ = start
    return 0.0


def _duration(artifacts: dict, video: Path) -> float:
    if artifacts.get("duration"):
        try:
            return float(artifacts["duration"])
        except (TypeError, ValueError):
            pass
    from autodub.audio.ffmpeg import probe_duration

    return probe_duration(video)
