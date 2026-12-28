"""Stage 4 — timing-aware translation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from autodub.asr.hallucination import looks_like_source_language
from autodub.config import Settings
from autodub.models import DialogueSegment
from autodub.emotion import infer_emotion_offline
from autodub.retry import retry_call, retry_settings
from autodub.stages.transcribe import _write_srt, load_segments
from autodub.subtitles.meta import load_subtitle_meta
from autodub.sync.length import line_words_per_second, speaker_median_rates
from autodub.translate.base import Translator, condense_to_window
from autodub.translate.context import load_glossary, polish_with_context
from autodub.translate.whisper_draft import whisper_translate_segments
from autodub.translate.factory import build_context_llm, build_llm_verifier, build_translator
from autodub.translate.llm_budget import apply_llm_vram_guard, local_llm_allowed
from autodub.translate.result import TranslationResult
from autodub.translate.verify import is_suspicious_translation, near_paraphrase, verify_translation_line
from autodub.vram import release_cuda_memory

logger = logging.getLogger(__name__)


def run_translate(
    work_dir: Path,
    settings: Settings,
    translator: Translator | None = None,
    llm_verifier: Translator | None = None,
) -> list[DialogueSegment]:
    requested_verify = settings.llm_verify
    one_shot_requested = bool(settings.one_shot_llm or settings.translator == "llm")
    apply_llm_vram_guard(settings)
    segments = load_segments(work_dir)
    meta = load_subtitle_meta(work_dir)
    target_subs = str(meta.get("subtitle_mode") or "none") in {"external_target", "embedded_target"}
    _resolve_stage4_llm_verify(settings, target_subs=target_subs, requested_verify=requested_verify)
    stub = settings.backend == "stub" or settings.translator == "stub"
    one_shot = bool(settings.one_shot_llm or settings.translator == "llm")
    verify_uncovered_only = (
        requested_verify is None
        and target_subs
        and not stub
        and not one_shot
        and any(
            seg.is_dubbed
            and getattr(seg, "origin", "") == "uncovered"
            and (seg.layer or "") in {"background_speech", "foreground", ""}
            for seg in segments
        )
    )
    if verify_uncovered_only:
        logger.info("Uncovered gap lines will be verified without rewriting target subtitles")
    needs_translator = any(
        seg.is_dubbed
        and not (
            target_subs
            and (seg.translated or "").strip()
            and not looks_like_source_language(seg.translated, settings.source_lang, settings.target_lang)
        )
        for seg in segments
    )
    if needs_translator:
        translator = translator or build_translator(settings)
    else:
        translator = None
    stage_dir = work_dir / "stage4"
    stage_dir.mkdir(parents=True, exist_ok=True)

    translated: list[DialogueSegment] = []
    faults: list[dict] = []
    pace_medians = speaker_median_rates(segments) if settings.length_from_original else {}
    attempts, backoff = retry_settings(settings)
    cache_dir = stage_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        pending: list[DialogueSegment] = []
        prepared: dict[str, TranslationResult | None] = {}
        skip_ids: set[str] = set()
        subtitle_ids: set[str] = set()
        for seg in segments:
            if not seg.is_dubbed:
                skip_ids.add(seg.id)
                continue
            existing = (seg.translated or "").strip()
            if existing and looks_like_source_language(existing, settings.source_lang, settings.target_lang):
                existing = ""
            if target_subs and existing:
                subtitle_ids.add(seg.id)
                continue
            cached = _load_translate_cache(cache_dir, seg)
            result = None
            if cached is not None:
                checked = verify_translation_line(
                    cached.text,
                    source_text=seg.text,
                    source_lang=settings.source_lang,
                    target_lang=settings.target_lang,
                    duration_s=seg.duration,
                )
                if checked.ok:
                    result = cached
                    result.text = checked.text
                    logger.info("Stage 4 resume: cached translation for %s", seg.id)
                else:
                    logger.warning("Discarding cached translation for %s (%s)", seg.id, checked.reason)
            if result is None:
                pending.append(seg)
            else:
                prepared[seg.id] = result

        if pending:
            if translator is None:
                translator = build_translator(settings)
            batch_items = [
                {
                    "text": seg.text,
                    "duration_s": seg.duration,
                    "speaker": seg.speaker,
                    "id": seg.id,
                }
                for seg in pending
            ]
            batch_results: list[TranslationResult] | None = None
            try:
                logger.info("Stage 4 translating %s lines (batched when the backend supports it)", len(pending))
                batch_results = retry_call(
                    lambda: translator.translate_batch(
                        batch_items,
                        source_lang=settings.source_lang,
                        target_lang=settings.target_lang,
                    ),
                    attempts=attempts,
                    backoff_s=backoff,
                    label="translate batch",
                )
                if not batch_results or len(batch_results) != len(pending):
                    batch_results = None
            except Exception as exc:  # noqa: BLE001
                logger.warning("Stage 4 batch translation failed (%s); retrying line by line", exc)
                batch_results = None
            for index, seg in enumerate(pending):
                result = None
                if batch_results is not None:
                    result = batch_results[index].normalized()
                if result is None or not (result.text or "").strip():
                    try:
                        result = retry_call(
                            lambda s=seg: translator.translate_line(
                                s.text,
                                source_lang=settings.source_lang,
                                target_lang=settings.target_lang,
                                duration_s=s.duration,
                                speaker=s.speaker,
                            ).normalized(),
                            attempts=attempts,
                            backoff_s=backoff,
                            label=f"translate {seg.id}",
                        )
                    except Exception as exc:  # noqa: BLE001 — isolate a single line
                        logger.warning("Translation failed for %s after retries: %s", seg.id, exc)
                        faults.append({"segment_id": seg.id, "stage": 4, "error": str(exc), "fallback": "empty"})
                        result = TranslationResult.from_text("", source_text=seg.text).normalized()
                _save_translate_cache(cache_dir, seg, result)
                prepared[seg.id] = result

        for seg in segments:
            if seg.id in skip_ids:
                updated = DialogueSegment.from_dict(seg.to_dict())
                updated.translated = ""
                translated.append(updated)
                logger.info("Skipping ambient bed %s (layer=%s)", seg.id, seg.layer)
                continue
            if seg.id in subtitle_ids:
                existing = (seg.translated or "").strip()
                updated = DialogueSegment.from_dict(seg.to_dict())
                updated.translated = existing
                tag = infer_emotion_offline(updated.translated)
                updated.emotion = tag.emotion
                updated.emotion_intensity = tag.intensity
                translated.append(updated)
                logger.info("Using target subtitle for %s: %s", seg.id, updated.translated)
                continue
            result = prepared.get(seg.id) or TranslationResult.from_text("", source_text=seg.text).normalized()
            updated = DialogueSegment.from_dict(seg.to_dict())
            candidate = (result.text or "").strip()
            if looks_like_source_language(candidate, settings.source_lang, settings.target_lang):
                candidate = ""
            if candidate and (settings.target_lang or "en").lower().startswith("en"):
                condensed = condense_to_window(
                    candidate,
                    seg.duration,
                    words_per_second=(
                        line_words_per_second(seg, pace_medians, base_wps=settings.words_per_second)
                        if settings.length_from_original
                        else settings.words_per_second
                    ),
                    target_lang=settings.target_lang,
                )
                if condensed != candidate:
                    logger.info(
                        "Stage 4 condensed %s from %s to %s words for a %.2fs window",
                        seg.id,
                        len(candidate.split()),
                        len(condensed.split()),
                        seg.duration,
                    )
                candidate = condensed
            updated.translated = candidate
            updated.emotion = result.emotion
            updated.emotion_intensity = result.emotion_intensity
            translated.append(updated)
            logger.info(
                "Translated %s [%s %.2f]: %s",
                seg.id,
                updated.emotion,
                updated.emotion_intensity,
                updated.translated,
            )
    finally:
        if translator is not None:
            translator.unload()
            translator = None
        release_cuda_memory("after Stage 4 translator")

    untrusted = _untrusted_subtitle_ids(work_dir, settings)
    locked_ids = {sid for sid in subtitle_ids if sid not in untrusted}
    llm_verifier = _context_pass(
        translated,
        settings,
        work_dir=work_dir,
        llm_verifier=llm_verifier,
        locked_ids=locked_ids,
        stage_dir=stage_dir,
        faults=faults,
        one_shot=one_shot_requested,
    )
    translated = _verify_suspicious_translations(
        translated,
        settings,
        llm_verifier=llm_verifier,
        faults=faults,
        only_origin="uncovered" if verify_uncovered_only else None,
        force=verify_uncovered_only,
    )

    payload = [s.to_dict() for s in translated]
    (stage_dir / "translated.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if faults:
        (stage_dir / "faults.json").write_text(json.dumps(faults, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_srt(translated, stage_dir / "dubbed_draft.srt", field="translated")
    return translated


def _untrusted_subtitle_ids(work_dir: Path, settings: Settings | None = None) -> set[str]:
    """Subtitle lines the cross-check could not tie to the audio; they are editable.

    Verified target-language subtitles stay locked unless unlocking was explicitly
    allowed. Low-similarity warnings still live in the cross-check report.
    """
    path = Path(work_dir) / "stage2" / "subtitle_crosscheck.json"
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    unlock = bool(data.get("unlock_allowed"))
    if settings is not None:
        unlock = unlock or bool(getattr(settings, "crosscheck_unlock_subtitles", False))
    if not unlock:
        return set()
    ids = data.get("untrusted_ids") or data.get("low_similarity_ids") or []
    return {str(x) for x in ids}


def _context_pass(
    segments: list[DialogueSegment],
    settings: Settings,
    *,
    work_dir: Path,
    llm_verifier: Translator | None,
    locked_ids: set[str],
    stage_dir: Path,
    faults: list[dict],
    one_shot: bool,
) -> Translator | None:
    """Whole-episode LLM edit of machine lines. Returns the LLM so the verify pass can reuse it."""
    # Gate on the context-translate flag and LLM availability. Do not require
    # llm_verify: auto mode turns verify off when target-language subtitles exist,
    # but gap/NLLB lines still need the context pass.
    if not settings.context_translate:
        return llm_verifier
    if not any(s.is_dubbed and (s.text or "").strip() for s in segments):
        return llm_verifier
    # In verify mode one LLM serves both passes; otherwise the context LLM is used.
    llm = llm_verifier
    if llm is None and settings.llm_verify is True:
        llm = build_llm_verifier(settings)
    if llm is None:
        llm = build_context_llm(settings)
    if llm is None:
        logger.info("Context translation skipped; no LLM available")
        return llm_verifier
    alts: dict[str, str] = {}
    if settings.whisper_draft:
        from autodub.device import compute_type_for, resolve_device

        device = resolve_device(settings.device)
        alts = whisper_translate_segments(
            Path(work_dir) / "stage1" / "vocals.wav",
            segments,
            source_lang=settings.source_lang,
            model_name=settings.whisper_model,
            device=device,
            compute_type=compute_type_for(device),
            skip_ids=locked_ids,
        )
        if alts:
            (stage_dir / "whisper_draft.json").write_text(json.dumps(alts, indent=2, ensure_ascii=False), encoding="utf-8")
            release_cuda_memory("after Stage 4 whisper draft")
    try:
        stats = polish_with_context(
            segments,
            llm,
            alts=alts,
            locked_ids=locked_ids,
            source_lang=settings.source_lang,
            target_lang=settings.target_lang,
            glossary=load_glossary(settings.glossary_path),
            base_wps=settings.words_per_second,
            length_from_original=settings.length_from_original,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Context translation pass failed (%s); keeping per-line translations", exc)
        faults.append({"stage": 4, "error": str(exc), "fallback": "per_line"})
        return llm
    (stage_dir / "context_edits.json").write_text(
        json.dumps(
            {"edited": stats.edited, "kept": stats.kept, "locked": stats.locked,
             "failed_windows": stats.failed_windows, "edits": stats.edits},
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if settings.llm_verify is not True:
        # No verify pass will run (one-shot mode), so release the LLM here.
        llm.unload()
        release_cuda_memory("after Stage 4 context pass")
        return None
    return llm


def _verify_suspicious_translations(
    segments: list[DialogueSegment],
    settings: Settings,
    *,
    llm_verifier: Translator | None,
    faults: list[dict],
    only_origin: str | None = None,
    force: bool = False,
) -> list[DialogueSegment]:
    """Optional Stage 4 LLM pass: NLLB/subtitles write, the LLM only repairs bad lines."""
    if settings.llm_verify is not True and not force:
        if llm_verifier is not None:
            llm_verifier.unload()
        return segments
    owned = llm_verifier is None
    verifier = llm_verifier
    repaired = 0
    kept = 0
    try:
        if verifier is None:
            verifier = build_llm_verifier(settings)
        if verifier is None and force:
            scoped = settings.model_copy()
            scoped.llm_verify = True
            apply_llm_vram_guard(scoped)
            if scoped.llm_verify is True:
                verifier = build_llm_verifier(scoped)
            if verifier is None:
                logger.warning("Uncovered gap verify skipped; the LLM is unavailable on this host")
                return segments
        if verifier is None:
            logger.info("Stage 4 --llm-verify skipped; keeping NLLB/subtitle translations")
            return segments
        for seg in segments:
            if not seg.is_dubbed:
                continue
            if only_origin and getattr(seg, "origin", "") != only_origin:
                continue
            if only_origin == "uncovered" and (seg.layer or "") == "ambient_bed":
                continue
            current = (seg.translated or "").strip()
            suspicious, reason = is_suspicious_translation(
                current,
                source_text=seg.text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=seg.duration,
            )
            # When the LLM is active, re-check every machine line against the
            # source. Structurally valid English can still be the wrong meaning.
            meaning_check = not suspicious
            if meaning_check:
                suspicious, reason = True, "source_meaning_check"
            try:
                if meaning_check:
                    verdict, judged = verifier.judge_translation(
                        seg.text,
                        current,
                        source_lang=settings.source_lang,
                        target_lang=settings.target_lang,
                        duration_s=seg.duration,
                    )
                    if str(verdict).strip().lower() != "rewrite" or not (judged or "").strip():
                        kept += 1
                        continue
                    candidate = judged
                else:
                    candidate = verifier.repair_translation(
                        seg.text,
                        current,
                        source_lang=settings.source_lang,
                        target_lang=settings.target_lang,
                        duration_s=seg.duration,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM verify failed for %s (%s); keeping original", seg.id, exc)
                faults.append({"segment_id": seg.id, "stage": 4, "error": str(exc), "fallback": "keep_nllb"})
                continue
            checked = verify_translation_line(
                candidate,
                source_text=seg.text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=seg.duration,
            )
            if not checked.ok:
                logger.warning(
                    "LLM verify rejected repair for %s (%s); keeping original %r",
                    seg.id,
                    checked.reason,
                    current,
                )
                continue
            original_ok = verify_translation_line(
                current,
                source_text=seg.text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=seg.duration,
            )
            original_suspicious, _orig_reason = is_suspicious_translation(
                current,
                source_text=seg.text,
                source_lang=settings.source_lang,
                target_lang=settings.target_lang,
                duration_s=seg.duration,
            )
            # Never replace a line that already passed with a weaker rewrite.
            if original_ok.ok and checked.text.strip() == current:
                kept += 1
                continue
            if original_ok.ok and not original_suspicious and near_paraphrase(current, checked.text):
                logger.info("LLM verify kept near-paraphrase %s", seg.id)
                kept += 1
                continue
            if original_ok.ok and not meaning_check and not original_suspicious:
                logger.info("LLM verify kept clean original %s", seg.id)
                kept += 1
                continue
            if original_ok.ok and _repair_is_worse(current, checked.text, seg):
                logger.info("LLM verify kept original %s; repair looked weaker", seg.id)
                kept += 1
                continue
            logger.info("LLM verify repaired %s (%s): %s -> %s", seg.id, reason, current, checked.text)
            seg.translated = checked.text
            repaired += 1
        logger.info("Stage 4 LLM verify: repaired %s suspicious lines, kept %s", repaired, kept)
    finally:
        if verifier is not None:
            verifier.unload()
        release_cuda_memory("after Stage 4 LLM verify")
        _ = owned
    return segments


def _resolve_stage4_llm_verify(
    settings: Settings,
    *,
    target_subs: bool,
    requested_verify: bool | None,
) -> None:
    """Either verified target subtitles or LLM verify/one-shot is mandatory by default.

    ``requested_verify is None`` means auto: enable verification when target-language
    subtitles are missing, unless one-shot LLM already wrote the lines.
    Explicit True always verifies (when VRAM allows). Explicit False opts out.
    """
    stub = settings.backend == "stub" or settings.translator == "stub"
    one_shot = bool(settings.one_shot_llm or settings.translator == "llm")
    if one_shot:
        if requested_verify is True:
            logger.info("Stage 4 one-shot LLM is active; skipping a second LLM verify pass")
        settings.llm_verify = False
        return

    if requested_verify is False:
        settings.llm_verify = False
        logger.info("Stage 4 LLM verification opted out (--no-llm-verify)")
        return

    if stub and requested_verify is not True:
        settings.llm_verify = False
        return

    auto = requested_verify is None
    if auto and target_subs:
        settings.llm_verify = False
        logger.info("Verified target-language subtitles are present; Stage 4 LLM verification stays off")
        return

    if auto and not target_subs:
        settings.llm_verify = True
        logger.info("Target-language subtitles are missing; enabling Stage 4 LLM verification after NLLB")
    elif requested_verify is True:
        settings.llm_verify = True

    if settings.llm_verify is not True:
        return

    apply_llm_vram_guard(settings)
    if settings.llm_verify is True:
        return
    if auto and not target_subs:
        _allowed, reason = local_llm_allowed(settings)
        logger.warning(
            "Target-language subtitles are missing and VRAM is too small for local LLM verification (%s). "
            "Falling back to NLLB.",
            reason or "local 4-bit LLM is not safe on this host",
        )


def _repair_is_worse(original: str, repaired: str, seg: DialogueSegment) -> bool:
    orig_words = [w for w in (original or "").split() if w]
    new_words = [w for w in (repaired or "").split() if w]
    if not new_words:
        return True
    if len(orig_words) >= 3 and len(new_words) <= 1:
        return True
    budget = max(1, int(round(max(seg.duration, 0.4) * 2.8)))
    if len(new_words) > max(len(orig_words) * 2, budget * 3):
        return True
    return False


def _translate_cache_path(cache_dir: Path, seg: DialogueSegment) -> Path:
    return cache_dir / f"{seg.id}.json"


def _load_translate_cache(cache_dir: Path, seg: DialogueSegment) -> TranslationResult | None:
    path = _translate_cache_path(cache_dir, seg)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (data.get("source") or "") != (seg.text or ""):
        return None
    text = str(data.get("text") or "").strip()
    if not text:
        return None
    return TranslationResult(
        text=text,
        emotion=str(data.get("emotion") or "neutral"),
        emotion_intensity=float(data.get("emotion_intensity") or 0.4),
    ).normalized()


def _save_translate_cache(cache_dir: Path, seg: DialogueSegment, result: TranslationResult) -> None:
    path = _translate_cache_path(cache_dir, seg)
    payload = {
        "source": seg.text,
        "text": result.text,
        "emotion": result.emotion,
        "emotion_intensity": result.emotion_intensity,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_translated(work_dir: Path) -> list[DialogueSegment]:
    path = work_dir / "stage4" / "translated.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [DialogueSegment.from_dict(item) for item in data]
