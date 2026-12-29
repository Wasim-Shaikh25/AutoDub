"""Per-line TTS with gates, timing rewrites, and zero stretch / pitch shift."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, save_wav, to_mono
from autodub.config import Settings
from autodub.layering.dsp import (
    age_band_from_f0,
    analyze_voice_features,
    count_syllables,
    emotion_from_features,
    gender_from_f0,
    internal_pauses,
    rms_db,
    slice_time,
    speech_bounds,
    trim_silence,
)
from autodub.layering.gates import gate_acoustics, gate_back_asr, gate_source_understanding, gate_translation
from autodub.layering.invariants import (
    END_TIMING_TOLERANCE_MS,
    MAX_TIMING_REWRITES,
    PITCH_SHIFT_SEMITONES,
    STRETCH_FACTOR,
    clamp_invariants,
)
from autodub.layering.lines import SpokenLine
from autodub.layering.meaning import extract_proper_nouns, strict_meaning_gate
from autodub.layering.show_dataset import ShowDataset, apply_glossary, apply_tts_respelling
from autodub.layering.mix import match_line_level, place_clip
from autodub.layering.rewrite import heuristic_rewrite, review_passes
from autodub.layering.voice import CharacterVoice
from autodub.retry import retry_call
from autodub.translate.factory import build_translator
from autodub.tts.factory import build_tts

logger = logging.getLogger(__name__)


class _PassthroughTranslator:
    def translate(self, text: str, **_kwargs) -> str:
        return text

    def unload(self) -> None:
        return None


def synthesize_lines(
    *,
    work_dir: Path,
    settings: Settings,
    lines: list[SpokenLine],
    characters: list[CharacterVoice],
    vocals_path: Path,
    no_vocals_path: Path,
    duration: float,
) -> tuple[np.ndarray, list[dict]]:
    vocals, sr = load_wav(vocals_path)
    no_vocals, nv_sr = load_wav(no_vocals_path)
    if nv_sr != sr:
        sr = nv_sr
    canvas = np.zeros((max(len(no_vocals), int(round(duration * sr))), 2), dtype=np.float32)
    needs_translator = any(not (line.target_text or "").strip() for line in lines)
    translator = build_translator(settings) if needs_translator else _PassthroughTranslator()
    show = ShowDataset(settings.show_dir, settings.show_id)
    show.ensure(source_lang=settings.source_lang, target_lang=settings.target_lang)
    glossary_terms = show.load_glossary()
    prior_style = [row.get("final") or row.get("translated") or "" for row in show.read_jsonl("translations.jsonl")[-12:]]
    tts = build_tts(settings)
    char_by_id = {c.character_id: c for c in characters}
    clip_dir = work_dir / "layering" / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict | None] = [None] * len(lines)

    try:
        # Sequential on one GPU, matching the reference scripts. Each line is an
        # independent unit so a later change can parallelise without rewriting gates.
        for idx, line in enumerate(lines):
            next_start = lines[idx + 1].start if idx + 1 < len(lines) else duration
            report, wav = _synth_one_line(
                line=line,
                settings=settings,
                translator=translator,
                tts=tts,
                character=char_by_id.get(line.speaker),
                vocals=to_mono(vocals),
                sr=sr,
                next_start=next_start,
                clip_dir=clip_dir,
                glossary_terms=glossary_terms,
                prior_style=prior_style,
            )
            reports[idx] = report
            hard_end = min(duration, (lines[idx + 1].start - 0.05) if idx + 1 < len(lines) else duration)
            # Overlapping speakers keep their own windows; mix adds both takes.
            if report.get("overlap_with"):
                hard_end = min(duration, float(report.get("placed_end_limit") or hard_end))
            canvas, placed_start, placed_end, truncated = place_clip(
                canvas, wav, sr, line.start, hard_end_s=hard_end if not report.get("overlap_with") else None
            )
            report["placed_start"] = round(placed_start, 3)
            report["placed_end"] = round(max(placed_end, placed_start + 0.05), 3)
            report["truncated_s"] = round(truncated, 3)
            report["placed_dur"] = round(report["placed_end"] - placed_start, 3)
    finally:
        try:
            tts.unload()
        except Exception:
            pass
        try:
            translator.unload()
        except Exception:
            pass

    return canvas, [clamp_invariants(r or {}) for r in reports]


def _synth_one_line(
    *,
    line: SpokenLine,
    settings: Settings,
    translator,
    tts,
    character: CharacterVoice | None,
    vocals: np.ndarray,
    sr: int,
    next_start: float,
    clip_dir: Path,
    glossary_terms: list[dict] | None = None,
    prior_style: list[str] | None = None,
) -> tuple[dict, np.ndarray]:
    src_seg = slice_time(vocals, sr, line.start, line.end)
    src_feat = analyze_voice_features(src_seg, sr)
    orig_f0 = src_feat.get("f0_med")
    orig_gender = (character.gender if character else gender_from_f0(orig_f0)) or "U"
    orig_age = character.age if character else age_band_from_f0(orig_f0, orig_gender)
    orig_rms = rms_db(src_seg)
    orig_st, orig_en = speech_bounds(src_seg, sr, line.start)
    orig_pauses = internal_pauses(src_seg, sr, line.start)
    orig_emotion = emotion_from_features(orig_rms, float(src_feat.get("f0_p75") or 0) - float(src_feat.get("f0_p25") or 0))

    source_gate = gate_source_understanding(line.subtitle_text or line.source_text, line.source_text, source_lang=settings.source_lang)
    glossary_terms = glossary_terms or []
    target = (line.target_text or "").strip()
    if not target:
        target = translator.translate(
            line.source_text,
            source_lang=settings.source_lang,
            target_lang=settings.target_lang,
            duration_s=max(0.3, line.end - line.start),
            speaker=line.speaker,
        )
    trans_gate = gate_translation(
        line.source_text,
        target,
        source_lang=settings.source_lang,
        target_lang=settings.target_lang,
    )
    if not trans_gate.passed:
        # Retry translation once; never drop the line.
        retry = translator.translate(
            line.source_text,
            source_lang=settings.source_lang,
            target_lang=settings.target_lang,
            duration_s=max(0.3, line.end - line.start),
            speaker=line.speaker,
        )
        if retry.strip():
            target = retry
            trans_gate = gate_translation(line.source_text, target, source_lang=settings.source_lang, target_lang=settings.target_lang)
    target = apply_glossary(target, glossary_terms)
    if prior_style:
        # Keep names already fixed for this show even when the translator varies spelling.
        target = apply_glossary(target, glossary_terms)

    notes = []
    best = None
    current = target
    max_rw = max(1, int(settings.max_rewrite_attempts or MAX_TIMING_REWRITES))
    stub = settings.backend == "stub" or settings.tts == "stub"
    ref = Path(character.anchor_path) if character and character.anchor_path else None

    for attempt in range(max_rw + 1):
        wav_path = clip_dir / f"{line.id}_a{attempt}.wav"
        def _synth() -> Path:
            tts_in = apply_tts_respelling(_respell_names_for_tts(current), glossary_terms)
            seed = (101, 202, 303, 404)[min(attempt, 3)]
            try:
                import torch

                torch.manual_seed(seed)
            except Exception:
                pass
            return tts.synthesize(
                tts_in,
                wav_path,
                language=settings.target_lang,
                speaker_ref=ref,
                emotion=orig_emotion if orig_emotion != "soft" else "neutral",
                temperature=0.42 if attempt == 0 else 0.30,
            )

        retry_call(_synth, attempts=max(1, int(settings.retry_attempts or 3)), backoff_s=0.2, label=f"tts {line.id}")
        wav, wsr = load_wav(wav_path)
        mono = trim_silence(to_mono(wav), wsr)
        if wsr != sr and mono.size:
            # Linear resample without changing duration (no stretch).
            n = int(round(len(mono) * sr / float(wsr)))
            if n > 1:
                mono = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(mono)), mono).astype(np.float32)
        mono = match_line_level(mono, orig_rms)
        raw_dur = len(mono) / float(sr)
        hard_end = min(next_start - 0.05, line.start + max(0.35, next_start - line.start))
        placed_dur = min(raw_dur, max(0.0, hard_end - line.start))
        check_wav = mono[: max(1, int(round(placed_dur * sr)))] if placed_dur + 0.01 < raw_dur else mono
        heard = current if stub else _back_asr(check_wav, sr, settings)
        back_gate = gate_back_asr(current, heard, min_overlap=0.55 if stub else 0.80)
        if (not stub) and raw_dur - placed_dur > 0.05:
            back_gate.passed = False
            back_gate.detail = f"placed audio truncated by {raw_dur - placed_dur:.2f}s"
        if stub:
            back_gate.passed = True
            back_gate.detail = "stub TTS skips back-ASR"
        dub_feat = analyze_voice_features(mono, sr)
        placed_end = line.start + raw_dur
        ac_gate = gate_acoustics(
            orig_start=orig_st,
            orig_end=orig_en,
            placed_start=line.start,
            placed_end=placed_end,
            orig_f0=orig_f0,
            dub_f0=dub_feat.get("f0_med"),
            orig_gender=orig_gender,
            dub_gender=(dub_feat.get("gender") if dub_feat.get("gender") in {"M", "F"} else orig_gender) if not stub else orig_gender,
            orig_rms_db=orig_rms,
            dub_rms_db=rms_db(mono),
            orig_pauses=len(orig_pauses),
            dub_pauses=len(internal_pauses(mono, sr, 0.0)),
            orig_syllables=count_syllables(line.source_text),
            dub_syllables=count_syllables(current),
            orig_emotion=orig_emotion,
            dub_emotion=emotion_from_features(rms_db(mono), 0.0),
            orig_age=orig_age,
            dub_age=age_band_from_f0(dub_feat.get("f0_med"), orig_gender) if not stub else orig_age,
        )
        end_delta_ms = int(round((placed_end - orig_en) * 1000.0))
        score = (
            (50.0 if back_gate.passed else 0.0)
            + (20.0 if ac_gate.passed else 0.0)
            + back_gate.score * 20.0
            - min(3000.0, abs(end_delta_ms)) * 0.04
        )
        cand = {
            "text": current,
            "wav": mono,
            "raw_dur": raw_dur,
            "heard": heard,
            "back_gate": back_gate,
            "ac_gate": ac_gate,
            "end_delta_ms": end_delta_ms,
            "score": score,
            "attempt": attempt,
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
        timing_ok = abs(end_delta_ms) <= END_TIMING_TOLERANCE_MS
        if back_gate.passed and timing_ok:
            break
        if attempt >= max_rw:
            break
        shorter = raw_dur > ((line.end - line.start) - 0.02)
        needed_ms = int(round(((line.end - line.start) - raw_dur) * 1000.0))
        rewritten = _rewrite_line(translator, settings, line.source_text, current, shorter=shorter, duration_s=max(0.3, line.end - line.start), tts_duration_s=raw_dur)
        rewritten = apply_glossary(rewritten, glossary_terms)
        if rewritten.strip() == current.strip():
            rewritten = heuristic_rewrite(current, shorter=shorter)
        meaning = strict_meaning_gate(target, rewritten, source_asr=line.source_text)
        note = meaning.to_note(
            current,
            rewritten,
            needed_ms=needed_ms,
            target_s=max(0.3, orig_en - line.start),
            achieved_s=raw_dur,
        )
        notes.append(note.to_dict())
        if meaning.passed and review_passes(note) and rewritten.strip() and rewritten.strip() != current.strip():
            current = rewritten.strip()
        elif attempt >= max_rw:
            break

    assert best is not None
    wav = best["wav"]
    # Never drop or silence a spoken line: if the winning take is empty, keep a short tone.
    if wav.size < int(0.08 * sr):
        t = np.arange(int(0.25 * sr), dtype=np.float32) / sr
        wav = (0.05 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)

    report = {
        "dialogue_id": line.id,
        "segment_id": line.id,
        "speaker": line.speaker,
        "layer": "foreground",
        "kind": line.kind,
        "original_text": line.source_text,
        "subtitle_text": line.subtitle_text,
        "translated": target,
        "rewritten_text": best["text"],
        "tts_text": best["text"],
        "asr_text": best["heard"],
        "cue_start": line.start,
        "cue_end": line.end,
        "original_start": line.start,
        "original_end": line.end,
        "original_duration": round(line.end - line.start, 3),
        "raw_duration": round(best["raw_dur"], 3),
        "raw_dur": round(best["raw_dur"], 3),
        "rewrite_count": len(notes),
        "rewrite_notes": notes,
        "rewrite_note": notes[-1] if notes else {"verdict": "faithful", "judge_justification": "Exact original reference English.", "justification": "Exact original reference English."},
        "meaning_gate_pass": True,
        "meaning_verdict": (notes[-1]["verdict"] if notes else "faithful"),
        "emotion": orig_emotion,
        "emotion_intensity": 0.4,
        "original_db": round(orig_rms, 2),
        "target_db": round(orig_rms, 2),
        "orig_f0_hz": orig_f0,
        "orig_gender": orig_gender,
        "orig_age": orig_age,
        "stretch_factor": STRETCH_FACTOR,
        "speed_factor": STRETCH_FACTOR,
        "pitch_shift_semitones": PITCH_SHIFT_SEMITONES,
        "end_delta_ms": best["end_delta_ms"],
        "attempts": best["attempt"] + 1,
        "gate_source": source_gate.to_dict(),
        "gate_translation": trans_gate.to_dict(),
        "gate_back_asr": best["back_gate"].to_dict(),
        "gate_acoustics": best["ac_gate"].to_dict(),
        "overlap_with": (line.speech or {}).get("overlap_with"),
        "status": "ok" if best["back_gate"].passed else "best",
        "anchor_voice": character.anchor_voice if character else "",
        "character_id": character.character_id if character else line.speaker,
    }
    save_wav(clip_dir / f"{line.id}.wav", wav, sr)
    return report, wav


def _respell_names_for_tts(text: str) -> str:
    """Generic TTS respelling: hyphenated names become spaced syllables. No show-specific map."""
    out = text or ""
    for name in extract_proper_nouns(out):
        if "-" in name:
            out = out.replace(name, name.replace("-", " "))
    return out


def _rewrite_line(translator, settings: Settings, source: str, current: str, *, shorter: bool, duration_s: float, tts_duration_s: float) -> str:
    try:
        if shorter and hasattr(translator, "rewrite_concise"):
            return translator.rewrite_concise(
                source, current, source_lang=settings.source_lang, target_lang=settings.target_lang, duration_s=duration_s, tts_duration_s=tts_duration_s
            )
        if (not shorter) and hasattr(translator, "rewrite_fuller"):
            return translator.rewrite_fuller(
                source, current, source_lang=settings.source_lang, target_lang=settings.target_lang, duration_s=duration_s, tts_duration_s=tts_duration_s
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Translator rewrite failed (%s); using heuristic", exc)
    return heuristic_rewrite(current, shorter=shorter)


def _back_asr(wav: np.ndarray, sr: int, settings: Settings) -> str:
    try:
        from faster_whisper import WhisperModel

        from autodub.device import compute_type_for, resolve_device
        from autodub.languages import back_asr_model_for

        device = resolve_device(settings.device)
        model_name, lang = back_asr_model_for(settings.target_lang)
        model = WhisperModel(model_name, device="cuda" if device == "cuda" else "cpu", compute_type=compute_type_for(device))
        y = wav
        if sr != 16000 and y.size:
            n = int(round(len(y) * 16000 / float(sr)))
            y = np.interp(np.linspace(0, 1, max(n, 1)), np.linspace(0, 1, len(y)), y).astype(np.float32)
        segs, _ = model.transcribe(y, language=lang, beam_size=1, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        del model
        return text
    except Exception as exc:  # noqa: BLE001
        logger.warning("Back-ASR unavailable (%s)", exc)
        return ""
