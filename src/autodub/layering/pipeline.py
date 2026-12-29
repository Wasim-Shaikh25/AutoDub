"""Canonical layering pipeline used by the CLI and the Web UI."""

from __future__ import annotations

import json
import logging
import shutil
import time

import numpy as np
from pathlib import Path
from typing import Callable

from autodub.audio.ffmpeg import encode_audio, mux_video, probe_duration
from autodub.checkpoint import CheckpointStore
from autodub.config import Settings
from autodub.device import describe_device, resolve_device
from autodub.layering.anchors import assign_character_anchors, build_anchors
from autodub.layering.compare import compare_episode
from autodub.layering.invariants import PITCH_SHIFT_SEMITONES, STRETCH_FACTOR
from autodub.layering.lines import extract_lines
from autodub.layering.mix import write_mix_stems
from autodub.layering.synthesize import synthesize_lines
from autodub.layering.show_dataset import (
    ShowDataset,
    apply_registry_ids_to_lines,
    match_characters_to_registry,
    register_new_characters,
    upsert_glossary_terms,
)
from autodub.layering.voice import cluster_characters, load_voice_bank, merge_bank_into_characters, save_voice_bank
from autodub.models import DialogueSegment
from autodub.retry import retry_call, retry_settings
from autodub.stages.extract import run_extract
from autodub.stages.transcribe import _stub_transcribe, _write_srt, load_segments, run_transcribe, save_segments
from autodub.translate.llm_budget import apply_llm_vram_guard
from autodub.vram import release_cuda_memory

logger = logging.getLogger(__name__)

ProgressCb = Callable[[int, float, str], None]

LAYERING_STAGES = {
    1: "separate",
    2: "extract_lines",
    3: "voice_lock",
    4: "translate_gates",
    5: "synthesize_place",
    6: "mix_compare",
}
TOTAL_STAGES = 6


class LayeringPipeline:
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
        preseed: Callable | None = None,
        key_extra: str = "",
    ) -> dict[str, str]:
        t0 = time.time()
        video = Path(video).resolve()
        if not video.exists():
            raise FileNotFoundError(video)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if pick_dense_window:
            from autodub.dense import cut_window, find_dense_window, write_dense_report
            from autodub.subtitles.discover import write_sliced_sidecars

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

        work_dir = Path(work_dir) if work_dir else output_dir / f".work_{video.stem}_layer"
        work_dir.mkdir(parents=True, exist_ok=True)
        ckpt = CheckpointStore(work_dir)
        cache_key = "|".join(
            [
                video.stem,
                str(self.settings.tts),
                str(self.settings.target_lang),
                str(self.settings.demucs_model),
                str(self.settings.source_lang),
                str(key_extra or ""),
            ]
        )
        stored_key = str(ckpt.load().get("cache_key") or "")
        if resume and stored_key and stored_key != cache_key:
            resume = False
        if not resume:
            for name in ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "layering"):
                shutil.rmtree(work_dir / name, ignore_errors=True)
            ckpt.save({"version": 1, "completed_stages": [], "current_stage": 0, "artifacts": {}, "video": str(video), "cache_key": cache_key})
        else:
            state = ckpt.load()
            state["cache_key"] = cache_key
            ckpt.save(state)
        apply_llm_vram_guard(self.settings)
        # Layering never stretches or pitch-shifts, regardless of leftover flags.
        self.settings.max_stretch_pct = 0.0
        self.settings.dialogue_pitch_semitones = 0.0
        self.settings.preserve_ambient_bed = False
        self.settings.preserve_bg_vocals = False
        if self.settings.audio_only:
            logger.info("Audio-only mode is active: video mux will be skipped")

        attempts, backoff = retry_settings(self.settings)
        seeded = False
        if preseed is not None and not ckpt.is_complete(3):
            try:
                seeded = bool(preseed(work_dir, ckpt))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not reuse the prepare pass for %s (%s); running stages 1-3", video.name, exc)
                seeded = False

        if (resume or seeded) and ckpt.is_complete(1) and (work_dir / "stage1" / "vocals.wav").exists():
            extract = dict(ckpt.load().get("artifacts") or {})
            duration = float(extract.get("duration") or probe_duration(video))
        else:
            self.progress(1, 0.0, "Stage 1/6 separate vocals and background")
            from autodub.audio.ffmpeg import FFmpegError

            extract = retry_call(
                lambda: run_extract(video, work_dir, self.settings),
                attempts=attempts,
                backoff_s=backoff,
                no_retry=(FFmpegError,),
                label="extract",
            )
            duration = float(extract.get("duration") or probe_duration(video))
            ckpt.mark_complete(1, {k: v for k, v in extract.items() if not isinstance(v, (list, dict))})
        if stop_after and stop_after <= 1:
            return {"work_dir": str(work_dir)}

        if (resume or seeded) and ckpt.is_complete(2) and (work_dir / "stage2" / "segments.json").exists():
            asr_segments = load_segments(work_dir)
            from autodub.layering.lines import load_lines

            lines = load_lines(work_dir)
            line_meta = {}
            meta_path = work_dir / "layering" / "lines.json"
            if meta_path.exists():
                line_meta = json.loads(meta_path.read_text(encoding="utf-8")).get("meta") or {}
        else:
            self.progress(2, 1 / 6, "Stage 2/6 extract spoken lines")
            asr_segments = self._asr(work_dir, video)
            save_segments(work_dir, asr_segments)
            lines, line_meta = extract_lines(work_dir, self.settings, video, asr_segments=asr_segments)
            save_segments(
                work_dir,
                [
                    DialogueSegment(
                        id=ln.id,
                        start=ln.start,
                        end=ln.end,
                        text=ln.subtitle_text or ln.source_text,
                        translated=ln.target_text,
                        speaker=ln.speaker,
                    )
                    for ln in lines
                ]
                or asr_segments,
            )
            if not lines:
                from autodub.layering.lines import SpokenLine

                for seg in asr_segments:
                    lines.append(
                        SpokenLine(
                            id=seg.id,
                            start=seg.start,
                            end=seg.end,
                            source_text=seg.text or "spoken line",
                            kind="asr",
                            speaker=seg.speaker,
                        )
                    )
            ckpt.mark_complete(2, {"segments": len(asr_segments)})
        if stop_after and stop_after <= 2:
            return {"work_dir": str(work_dir)}

        vocals_path = work_dir / "stage1" / "vocals.wav"
        bank_dir = Path(voice_bank_dir) if voice_bank_dir else (output_dir / "voice_bank")
        bank_path = bank_dir / "voice_bank.json"
        if (resume or seeded) and ckpt.is_complete(3) and (work_dir / "layering" / "characters.json").exists():
            from autodub.layering.voice import CharacterVoice

            raw_chars = json.loads((work_dir / "layering" / "characters.json").read_text(encoding="utf-8"))
            characters = [CharacterVoice(**{k: row[k] for k in CharacterVoice.__dataclass_fields__ if k in row}) for row in raw_chars]
        else:
            self.progress(3, 2 / 6, "Stage 3/6 lock character voices")
            lines, characters = cluster_characters(lines, vocals_path)
            show = ShowDataset(self.settings.show_dir, self.settings.show_id)
            show.ensure(source_lang=self.settings.source_lang, target_lang=self.settings.target_lang)
            old_ids = [c.character_id for c in characters]
            characters = match_characters_to_registry(
                characters, show.load_characters(), show, episode_id=video.stem
            )
            apply_registry_ids_to_lines(lines, dict(zip(old_ids, [c.character_id for c in characters])))
            merge_bank_into_characters(characters, load_voice_bank(bank_path))
            # Keep voices already assigned to other registry characters.
            for row in show.load_characters():
                for ch in characters:
                    if ch.character_id == row.get("id") and (row.get("locked") or row.get("anchor_voice")):
                        ch.anchor_voice = row.get("anchor_voice") or ch.anchor_voice
                        ch.anchor_path = row.get("anchor_path") or ch.anchor_path
                        ch.locked = bool(row.get("locked") or ch.locked)
            anchors = build_anchors(work_dir / "layering" / "anchors", self.settings, characters)
            matched_ids = {c.character_id for c in characters}
            reserved = {
                str(row.get("anchor_voice") or "")
                for row in show.load_characters()
                if row.get("anchor_voice") and str(row.get("id")) not in matched_ids
            }
            assign_character_anchors(characters, anchors, reserved_voices=reserved)
            pre_register_ids = [c.character_id for c in characters]
            registry = register_new_characters(characters, show.load_characters(), show, episode_id=video.stem)
            apply_registry_ids_to_lines(lines, dict(zip(pre_register_ids, [c.character_id for c in characters])))
            show.save_characters(registry)
            save_voice_bank(bank_path, characters, show=show.show_id)
            # Compatibility copy of the registry for the existing voice-bank UI.
            save_voice_bank(show.root / "voice_bank.json", characters, show=show.show_id)
            (work_dir / "layering").mkdir(parents=True, exist_ok=True)
            (work_dir / "layering" / "characters.json").write_text(
                json.dumps([c.to_dict() for c in characters], indent=2), encoding="utf-8"
            )
            stage3 = work_dir / "stage3"
            stage3.mkdir(parents=True, exist_ok=True)
            (stage3 / "refs.json").write_text(
                json.dumps({c.character_id: {"path": c.anchor_path, "gender": c.gender} for c in characters}, indent=2),
                encoding="utf-8",
            )
            ckpt.mark_complete(3, {"characters": len(characters)})
        if stop_after and stop_after <= 3:
            return {"work_dir": str(work_dir), "voice_bank": str(bank_path)}

        self.progress(4, 3 / 6, "Stage 4/6 translate and gate lines")
        # Translation happens inside synthesize so rewrite loops can re-translate.
        release_cuda_memory("pipeline after Stage 4")
        ckpt.mark_complete(4, {"translated": len(lines)})
        if stop_after and stop_after <= 4:
            self._write_translated_stub(work_dir, lines)
            return {"work_dir": str(work_dir)}

        self.progress(5, 4 / 6, "Stage 5/6 synthesize, rewrite, and place")
        no_vocals_path = work_dir / "stage1" / "bgm.wav"
        if resume and ckpt.is_complete(5) and (work_dir / "layering" / "reports.json").exists():
            reports = json.loads((work_dir / "layering" / "reports.json").read_text(encoding="utf-8"))
            dubbed_fg, _sr = __import__("autodub.audio.io", fromlist=["load_wav"]).load_wav(work_dir / "stage6" / "dubbed_fg.wav") if (work_dir / "stage6" / "dubbed_fg.wav").exists() else (None, 0)
            if dubbed_fg is None:
                dubbed_fg, reports = synthesize_lines(
                    work_dir=work_dir,
                    settings=self.settings,
                    lines=lines,
                    characters=characters,
                    vocals_path=vocals_path,
                    no_vocals_path=no_vocals_path,
                    duration=duration,
                )
        else:
            dubbed_fg, reports = synthesize_lines(
                work_dir=work_dir,
                settings=self.settings,
                lines=lines,
                characters=characters,
                vocals_path=vocals_path,
                no_vocals_path=no_vocals_path,
                duration=duration,
            )
        (work_dir / "layering").mkdir(parents=True, exist_ok=True)
        (work_dir / "layering" / "reports.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        from autodub.audio.io import save_wav

        (work_dir / "stage6").mkdir(parents=True, exist_ok=True)
        save_wav(work_dir / "stage6" / "dubbed_fg.wav", dubbed_fg, self.settings.sample_rate)
        self._write_translated_stub(work_dir, lines, reports)
        (work_dir / "stage5").mkdir(parents=True, exist_ok=True)
        release_cuda_memory("pipeline after Stage 5; keeping tiny.en for QA")
        ckpt.mark_complete(5, {"lines": len(reports)})
        if stop_after and stop_after <= 5:
            return {"work_dir": str(work_dir)}

        self.progress(6, 5 / 6, "Stage 6/6 mix background + dubbed foreground")
        stage6 = work_dir / "stage6"
        stage6.mkdir(parents=True, exist_ok=True)
        mixed_path = stage6 / "mixed.wav"
        fg_path = stage6 / "dubbed_fg.wav"
        mix_info = write_mix_stems(
            no_vocals_path=no_vocals_path,
            dubbed_fg=dubbed_fg,
            sample_rate=self.settings.sample_rate,
            mixed_path=mixed_path,
            fg_path=fg_path,
        )
        ckpt.mark_complete(6, {"outputs": True})
        outputs = self._write_outputs(
            video=video,
            output_dir=output_dir,
            work_dir=work_dir,
            mixed_path=mixed_path,
            fg_path=fg_path,
            reports=reports,
            line_meta=line_meta,
            characters=characters,
            mix_info=mix_info,
            duration=duration,
            elapsed=time.time() - t0,
            asr_segments=asr_segments,
            bank_path=bank_path,
            ckpt=ckpt,
        )
        self.progress(6, 1.0, f"Finished in {time.time() - t0:.1f}s")
        logger.info("Layering dub finished in %.1fs on %s", time.time() - t0, describe_device(self.device))
        return outputs

    def _asr(self, work_dir: Path, video: Path) -> list[DialogueSegment]:
        if self.settings.backend == "stub":
            return _stub_transcribe(work_dir / "stage1" / "vocals.wav")
        try:
            return run_transcribe(work_dir, self.settings, self.settings.source_lang, video=video)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Full transcribe failed (%s); continuing with subtitle windows", exc)
            return []

    def _write_outputs(
        self,
        *,
        video: Path,
        output_dir: Path,
        work_dir: Path,
        mixed_path: Path,
        fg_path: Path,
        reports: list[dict],
        line_meta: dict,
        characters,
        mix_info: dict,
        duration: float,
        elapsed: float,
        asr_segments: list[DialogueSegment],
        bank_path: Path,
        ckpt: CheckpointStore,
    ) -> dict[str, str]:
        stem = video.stem
        mixed_out = output_dir / f"{stem}.dubbed.wav"
        fg_out = output_dir / f"{stem}.dubbed_fg_vocals.wav"
        self._pad_wav_to_duration(mixed_path, duration, self.settings.sample_rate)
        self._pad_wav_to_duration(fg_path, duration, self.settings.sample_rate)
        shutil.copy2(mixed_path, mixed_out)
        shutil.copy2(fg_path, fg_out)
        original_srt = output_dir / f"{stem}.original.srt"
        dubbed_srt = output_dir / f"{stem}.dubbed.srt"
        orig_segs = [
            DialogueSegment(id=r.get("dialogue_id") or f"line_{i}", start=float(r.get("cue_start") or 0), end=float(r.get("cue_end") or 0), text=str(r.get("original_text") or ""), speaker=str(r.get("speaker") or ""))
            for i, r in enumerate(reports)
        ]
        dub_segs = [
            DialogueSegment(
                id=r.get("dialogue_id") or f"line_{i}",
                start=float(r.get("placed_start") or r.get("cue_start") or 0),
                end=float(r.get("placed_end") or r.get("cue_end") or 0),
                text=str(r.get("original_text") or ""),
                translated=str(r.get("rewritten_text") or r.get("tts_text") or ""),
                speaker=str(r.get("speaker") or ""),
            )
            for i, r in enumerate(reports)
        ]
        _write_srt(orig_segs or asr_segments, original_srt, field="text")
        if not dub_segs:
            dub_segs = [
                DialogueSegment(id="line_0000", start=0.0, end=min(1.0, duration), text="...", translated="...")
            ]
        for seg in dub_segs:
            if seg.end <= seg.start:
                seg.end = seg.start + 0.2
            if not (seg.translated or seg.text):
                seg.translated = seg.text or "..."
        _write_srt(dub_segs, dubbed_srt, field="translated")

        report = {
            "pipeline": "layering",
            "version": "layering-v3.2",
            "source_lang": self.settings.source_lang,
            "target_lang": self.settings.target_lang,
            "duration_s": round(duration, 3),
            "elapsed_s": round(elapsed, 2),
            "realtime_factor": round(elapsed / max(duration, 0.01), 3),
            "no_time_stretch_verified": True,
            "no_pitch_shift_verified": True,
            "stretch_factor": STRETCH_FACTOR,
            "pitch_shift_semitones": PITCH_SHIFT_SEMITONES,
            "mix": "no_vocals + dubbed_fg",
            "subtitle_mode": line_meta.get("subtitle_mode") or "none",
            "subtitle_cue_count": line_meta.get("subtitle_cue_count") or 0,
            "subtitle_already_target": line_meta.get("subtitle_already_target"),
            "subtitle_language_check": line_meta.get("subtitle_language_check") or {
                "accepted_as": "target" if line_meta.get("subtitle_already_target") else "",
                "dropped_cues": len(line_meta.get("skipped_silent_cues") or []),
            },
            "skipped_silent_cues": line_meta.get("skipped_silent_cues") or [],
            "residual": mix_info.get("leak"),
            "characters": [c.to_dict() for c in characters],
            "voice_bank": str(bank_path),
            "segments": reports,
            "llm_verify": self.settings.llm_verify,
            "audio_only": bool(self.settings.audio_only),
        }
        report_path = output_dir / f"{stem}.sync_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (work_dir / "layering" / "sync_report.json").write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")

        compare_dir = output_dir / "compare"
        try:
            show = ShowDataset(self.settings.show_dir, self.settings.show_id)
            show.ensure(source_lang=self.settings.source_lang, target_lang=self.settings.target_lang)
            self._archive_episode(show, video.stem, reports)
            scorecard = compare_episode(
                orig_wav=work_dir / "stage1" / "audio.wav",
                no_vocals_wav=work_dir / "stage1" / "bgm.wav",
                dub_mix_wav=mixed_out,
                dub_fg_wav=fg_out,
                sync_report=report,
                source_lang=self.settings.source_lang,
                target_lang=self.settings.target_lang,
                out_dir=compare_dir,
                show_dataset=show,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Metadata comparison failed: %s", exc)
            scorecard = {"error": str(exc)}
        report["scorecard"] = {k: scorecard.get(k) for k in ("total_lines", "pass_all", "taxonomy", "residual", "no_time_stretch", "no_pitch_shift") if k in scorecard}
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        outputs = {
            "original_srt": str(original_srt),
            "dubbed_srt": str(dubbed_srt),
            "sync_report": str(report_path),
            "mixed_wav": str(mixed_out),
            "dubbed_fg_vocals": str(fg_out),
            "voice_bank": str(bank_path),
            "show_dataset": str(ShowDataset(self.settings.show_dir, self.settings.show_id).root),
            "metadata_comparison": str(compare_dir / "metadata_comparison.txt"),
            "scorecard": str(compare_dir / "scorecard.json"),
            "elapsed_s": str(round(elapsed, 2)),
        }
        if self.settings.audio_only:
            m4a_out = output_dir / f"{stem}.dubbed.m4a"
            try:
                encode_audio(mixed_out, m4a_out)
                outputs["dubbed_audio"] = str(m4a_out)
                outputs["mixed_m4a"] = str(m4a_out)
            except Exception as exc:  # noqa: BLE001
                logger.warning("AAC encode skipped (%s)", exc)
                outputs["dubbed_audio"] = str(mixed_out)
            outputs["audio_only"] = "1"
        else:
            dubbed_video = output_dir / f"{stem}.dubbed{video.suffix or '.mp4'}"
            sub = dubbed_srt if dubbed_srt.exists() and dubbed_srt.read_text(encoding="utf-8").strip() else None
            mux_video(video, mixed_out, dubbed_video, subtitle=sub)
            outputs["video"] = str(dubbed_video)
        ckpt.mark_complete(6, {"outputs": outputs})
        return outputs

    def _pad_wav_to_duration(self, path: Path, duration: float, sample_rate: int) -> None:
        from autodub.audio.io import load_wav, save_wav

        audio, sr = load_wav(path)
        need = int(round(float(duration) * sr))
        if len(audio) >= need:
            return
        pad = np.zeros((need - len(audio),) + audio.shape[1:], dtype=audio.dtype)
        save_wav(path, np.concatenate([audio, pad], axis=0), sr)

    def _archive_episode(self, show: ShowDataset, episode_id: str, reports: list[dict]) -> None:
        glossary_terms = []
        translations = []
        rewrites = []
        archive = []
        for row in reports:
            lid = str(row.get("dialogue_id") or "")
            source = str(row.get("original_text") or "")
            target = str(row.get("rewritten_text") or row.get("translated") or "")
            translations.append(
                {
                    "episode_id": episode_id,
                    "line_id": lid,
                    "source_text": source,
                    "transcript": str(row.get("subtitle_text") or source),
                    "translated": str(row.get("translated") or ""),
                    "final": target,
                    "character_id": row.get("character_id") or row.get("speaker"),
                }
            )
            for note in row.get("rewrite_notes") or []:
                rewrites.append({"episode_id": episode_id, "line_id": lid, **note})
            archive.append(
                {
                    "episode_id": episode_id,
                    "line_id": lid,
                    "start": row.get("cue_start"),
                    "end": row.get("cue_end"),
                    "placed_start": row.get("placed_start"),
                    "placed_end": row.get("placed_end"),
                    "source_text": source,
                    "target_text": target,
                    "syllables": None,
                    "orig_f0_hz": row.get("orig_f0_hz"),
                    "orig_gender": row.get("orig_gender"),
                    "orig_age": row.get("orig_age"),
                    "orig_rms_db": row.get("original_db"),
                    "emotion": row.get("emotion"),
                    "meaning_verdict": row.get("meaning_verdict"),
                    "meaning_gate_pass": row.get("meaning_gate_pass"),
                    "back_asr": row.get("asr_text"),
                    "character_id": row.get("character_id") or row.get("speaker"),
                    "anchor_voice": row.get("anchor_voice"),
                }
            )
            from autodub.layering.meaning import extract_proper_nouns

            for noun in extract_proper_nouns(target):
                glossary_terms.append({"source": noun, "target": noun, "tts_respelling": noun.replace("-", " "), "kind": "name"})
            for noun in extract_proper_nouns(str(row.get("subtitle_text") or "")):
                glossary_terms.append({"source": noun, "target": noun, "tts_respelling": noun.replace("-", " "), "kind": "name"})
        if translations:
            show.append_jsonl("translations.jsonl", translations)
        if rewrites:
            show.append_jsonl("rewrites.jsonl", rewrites)
        if archive:
            show.append_jsonl("lines.jsonl", archive)
        if glossary_terms:
            upsert_glossary_terms(show, glossary_terms)

    def _write_translated_stub(self, work_dir: Path, lines, reports: list[dict] | None = None) -> None:
        stage4 = Path(work_dir) / "stage4"
        stage4.mkdir(parents=True, exist_ok=True)
        by_id = {str(r.get("dialogue_id")): r for r in (reports or [])}
        payload = []
        for line in lines:
            row = by_id.get(line.id) or {}
            payload.append(
                DialogueSegment(
                    id=line.id,
                    start=line.start,
                    end=line.end,
                    text=line.source_text,
                    translated=row.get("rewritten_text") or row.get("translated") or line.target_text or line.source_text,
                    speaker=line.speaker,
                ).to_dict()
            )
        (stage4 / "translated.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
