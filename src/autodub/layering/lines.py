"""Extract spoken lines: subtitle windows own timing; ASR covers the rest."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from autodub.audio.io import load_wav, to_mono
from autodub.config import Settings
from autodub.layering.dsp import rms_db, slice_time, speech_bounds
from autodub.languages import normalize_lang
from autodub.models import DialogueSegment
from autodub.subtitles.discover import discover_subtitles
from autodub.subtitles.language import detect_text_language, verify_cues_language
from autodub.subtitles.parse import parse_subtitle_file

logger = logging.getLogger(__name__)

# Quiet real speech still counts. On-screen text with no vocal energy does not.
SPEECH_RMS_DB = -48.0
SPEECH_VOICED_FRAC = 0.06
QUIET_SPEECH_RMS_DB = -42.0


@dataclass
class SpeechEvidence:
    present: bool
    rms_db: float
    peak_db: float
    voiced_frac: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpokenLine:
    id: str
    start: float
    end: float
    source_text: str
    kind: str  # subtitle | uncovered | asr
    speaker: str = "SPEAKER_00"
    subtitle_text: str = ""
    target_text: str = ""
    skip_dub: bool = False
    skip_reason: str = ""
    speech: dict = field(default_factory=dict)
    words: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def is_tonal_sfx(seg: np.ndarray, sr: int) -> bool:
    """Reject narrowband non-speech tones such as a ringtone."""
    mono = to_mono(seg)
    if mono.size < int(0.15 * sr):
        return True
    step = max(1, int(round(sr / 16000)))
    y = mono[::step].astype(np.float64)
    nfft = 1024
    hop = 256
    if y.size < nfft:
        return False
    flats = []
    sub_e = 0.0
    tot_e = 0.0
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / 16000.0)
    for start in range(0, y.size - nfft + 1, hop):
        spec = np.abs(np.fft.rfft(y[start : start + nfft] * win, nfft)) ** 2
        geo = float(np.exp(np.mean(np.log(spec + 1e-18))))
        arith = float(np.mean(spec) + 1e-18)
        flats.append(geo / arith)
        sub_e += float(np.sum(spec[freqs <= 550.0]))
        tot_e += float(np.sum(spec))
    flat = float(np.median(flats)) if flats else 1.0
    sub_frac = sub_e / (tot_e + 1e-12)
    return sub_frac > 0.85 and flat < 0.002


def speech_presence(vocals: np.ndarray, sr: int, start: float, end: float) -> SpeechEvidence:
    """Decide whether a cue window actually contains speech on the vocals stem."""
    # v3.2 checks a small margin around the cue and never skips quiet real speech.
    seg = slice_time(to_mono(vocals), sr, max(0.0, start - 0.15), end + 0.15)
    if seg.size == 0:
        return SpeechEvidence(False, -120.0, -120.0, 0.0, "empty window")
    level = rms_db(seg)
    peak = float(20.0 * np.log10(np.max(np.abs(seg)) + 1e-12))
    hop = max(1, int(0.02 * sr))
    n = len(seg) // hop
    voiced_frac = 0.0
    p90 = -90.0
    if n:
        frames = seg[: n * hop].reshape(n, hop)
        db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
        voiced_frac = float(np.mean(db > -42.0))
        p90 = float(np.percentile(db, 90))
    present = (p90 >= -34.0 and voiced_frac >= 0.12) or (level >= SPEECH_RMS_DB and voiced_frac >= SPEECH_VOICED_FRAC) or level >= QUIET_SPEECH_RMS_DB
    if present:
        reason = f"speech present rms={level:.1f}dB p90={p90:.1f} voiced={voiced_frac:.2f} peak={peak:.1f}dB"
    else:
        reason = f"no speech in vocals stem rms={level:.1f}dB p90={p90:.1f} voiced={voiced_frac:.2f} peak={peak:.1f}dB"
    return SpeechEvidence(present, round(level, 2), round(peak, 2), round(voiced_frac, 3), reason)


def extract_lines(
    work_dir: Path,
    settings: Settings,
    video: Path,
    *,
    asr_segments: list[DialogueSegment] | None = None,
) -> tuple[list[SpokenLine], dict]:
    vocals_path = work_dir / "stage1" / "vocals.wav"
    vocals, sr = load_wav(vocals_path)
    mono = to_mono(vocals)
    duration = len(mono) / float(sr)
    source_lang = normalize_lang(settings.source_lang, default="ko")
    target_lang = normalize_lang(settings.target_lang, default="en")

    discovery = discover_subtitles(
        video,
        source_lang=source_lang,
        target_lang=target_lang,
        explicit=settings.subtitle_path,
        work_dir=work_dir,
        enabled=bool(settings.use_subtitles),
    )
    cues = list(discovery.cues or [])
    raw_cue_count = len(cues)
    title_skips: list[dict] = []
    if cues:
        kept_cues = []
        for cue in cues:
            if looks_like_title_card(cue.text):
                title_skips.append(
                    {
                        "id": f"title_{cue.index}",
                        "start": cue.start,
                        "end": cue.end,
                        "text": cue.text,
                        "evidence": {"reason": "on_screen_text", "title_like": True},
                    }
                )
                logger.info("Skipping on-screen text cue %.2f-%.2f: %s", cue.start, cue.end, cue.text)
                continue
            kept_cues.append(cue)
        cues = merge_subtitle_cues(kept_cues)
    subtitle_lang = ""
    already_target = False
    language_check: dict = {}
    if cues:
        check = verify_cues_language(
            cues,
            target_lang,
            source_lang=source_lang,
            tagged_language=getattr(discovery, "language", "") or "",
        )
        already_target = bool(check.matched) or bool(getattr(discovery, "is_target", False))
        subtitle_lang = check.detected_language or detect_text_language(" ".join(c.text for c in cues[:12]))
        language_check = check.to_dict() if hasattr(check, "to_dict") else dict(getattr(discovery, "language_check", {}) or {})
        if getattr(discovery, "language_check", None):
            language_check = dict(discovery.language_check)
        if already_target:
            logger.info("Subtitles already in target language %s; they will be used as the dub text", target_lang)
        else:
            logger.info(
                "Subtitles are not in the target language (detected=%s); they will be translated",
                subtitle_lang or "unknown",
            )

    asr_segments = list(asr_segments or [])
    lines: list[SpokenLine] = []
    skipped: list[dict] = list(title_skips)
    covered: list[tuple[float, float]] = []

    if cues:
        for i, cue in enumerate(cues, start=1):
            evidence = speech_presence(mono, sr, float(cue.start), float(cue.end))
            line_id = f"cue_{i:04d}"
            if not evidence.present:
                skipped.append({"id": line_id, "start": cue.start, "end": cue.end, "text": cue.text, "evidence": evidence.to_dict()})
                logger.info("Skipping silent cue %s (%.2f-%.2f): %s", line_id, cue.start, cue.end, evidence.reason)
                continue
            speaker = _speaker_for_window(asr_segments, cue.start, cue.end)
            spoken = _source_asr_for_window(asr_segments, cue.start, cue.end, source_lang)
            title_ev = title_card_evidence(cue.text, spoken, already_target=already_target)
            if title_ev["is_title_card"]:
                skipped.append({"id": line_id, "start": cue.start, "end": cue.end, "text": cue.text, "evidence": title_ev})
                logger.info("Skipping on-screen text cue %s (%.2f-%.2f): %s", line_id, cue.start, cue.end, title_ev["reason"])
                continue
            source_text = cue.text
            target_text = cue.text if already_target else ""
            # Target subtitles: attach source-language ASR for this window only.
            if already_target and spoken:
                source_text = spoken
            cue_seg = slice_time(mono, sr, float(cue.start), float(cue.end))
            snap_start, snap_end = speech_bounds(cue_seg, sr, float(cue.start))
            # Snap to speech, but never pull the end more than 0.30s before the subtitle end.
            if snap_start < float(cue.start) - 0.05 or snap_start > float(cue.end) - 0.12:
                snap_start = float(cue.start)
            if snap_end < float(cue.end) - 0.30 or snap_end > float(cue.end) + 0.05:
                snap_end = float(cue.end)
            if snap_end - snap_start < 0.18:
                snap_start, snap_end = float(cue.start), float(cue.end)
            lines.append(
                SpokenLine(
                    id=line_id,
                    start=float(snap_start),
                    end=float(snap_end),
                    source_text=source_text,
                    kind="subtitle",
                    speaker=speaker,
                    subtitle_text=cue.text,
                    target_text=target_text,
                    speech=evidence.to_dict(),
                )
            )
            covered.append((float(cue.start), float(cue.end)))
    else:
        for seg in asr_segments:
            evidence = speech_presence(mono, sr, seg.start, seg.end)
            if not evidence.present:
                skipped.append({"id": seg.id, "start": seg.start, "end": seg.end, "text": seg.text, "evidence": evidence.to_dict()})
                continue
            lines.append(
                SpokenLine(
                    id=seg.id,
                    start=float(seg.start),
                    end=float(seg.end),
                    source_text=seg.text,
                    kind="asr",
                    speaker=seg.speaker or "SPEAKER_00",
                    speech=evidence.to_dict(),
                    words=list(seg.words or []),
                )
            )
            covered.append((float(seg.start), float(seg.end)))

    uncovered = _uncovered_speech(mono, sr, covered, duration)
    u_idx = 0
    for start, end in uncovered:
        evidence = speech_presence(mono, sr, start, end)
        if not evidence.present:
            continue
        seg = slice_time(mono, sr, start, end)
        if is_tonal_sfx(seg, sr):
            skipped.append({"id": f"uncov_skip_{start:.2f}", "start": start, "end": end, "text": "", "evidence": {"reason": "tonal_sfx_or_ringtone"}})
            continue
        asr_hit = _source_asr_for_window(asr_segments, start, end, source_lang)
        if asr_hit and _looks_like_hallucination(asr_hit):
            skipped.append({"id": f"uncov_halluc_{start:.2f}", "start": start, "end": end, "text": asr_hit, "evidence": {"reason": "asr_hallucination"}})
            continue
        if not asr_hit and settings.backend != "stub":
            asr_hit = _transcribe_window(vocals_path, start, end, settings, source_lang)
        if not asr_hit:
            # Stub / fallback: keep a speakable stand-in so the line is never dropped.
            asr_hit = "spoken line"
        u_idx += 1
        speaker = _speaker_for_window(asr_segments, start, end)
        lines.append(
            SpokenLine(
                id=f"uncov_{u_idx:03d}",
                start=round(start, 3),
                end=round(end, 3),
                source_text=asr_hit,
                kind="uncovered",
                speaker=speaker,
                speech=evidence.to_dict(),
            )
        )

    lines.sort(key=lambda ln: (ln.start, ln.end))
    lines = _split_overlaps(lines)
    meta = {
        "subtitle_mode": discovery.mode if getattr(discovery, "mode", None) else ("none" if not cues else "external_source"),
        "subtitle_cue_count": raw_cue_count,
        "subtitle_already_target": already_target,
        "subtitle_language": subtitle_lang,
        "subtitle_language_check": language_check if cues else {},
        "skipped_silent_cues": skipped,
        "uncovered_count": u_idx,
        "line_count": len(lines),
        "duration": duration,
    }
    stage_dir = work_dir / "layering"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "lines.json").write_text(
        json.dumps({"lines": [ln.to_dict() for ln in lines], "meta": meta}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (stage_dir / "silent_cues.json").write_text(json.dumps(skipped, indent=2, ensure_ascii=False), encoding="utf-8")
    return lines, meta


def load_lines(work_dir: Path) -> list[SpokenLine]:
    path = Path(work_dir) / "layering" / "lines.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [SpokenLine(**{k: row[k] for k in SpokenLine.__dataclass_fields__ if k in row}) for row in payload.get("lines") or []]


def _speaker_for_window(segments: list[DialogueSegment], start: float, end: float) -> str:
    best = "SPEAKER_00"
    best_ov = 0.0
    for seg in segments:
        ov = min(end, seg.end) - max(start, seg.start)
        if ov > best_ov:
            best_ov = ov
            best = seg.speaker or best
    return best


def _asr_text_for_window(segments: list[DialogueSegment], start: float, end: float) -> str:
    return _source_asr_for_window(segments, start, end, "")


def _source_asr_for_window(segments: list[DialogueSegment], start: float, end: float, source_lang: str) -> str:
    """Attach only ASR that belongs to this window, and only in the source language."""
    parts: list[str] = []
    for seg in segments:
        words = list(getattr(seg, "words", None) or [])
        if words:
            chosen = []
            for word in words:
                ws = float(word.get("start", seg.start) or seg.start)
                we = float(word.get("end", seg.end) or seg.end)
                mid = 0.5 * (ws + we)
                if start - 0.05 <= mid <= end + 0.05:
                    token = str(word.get("word") or word.get("text") or "").strip()
                    if token:
                        chosen.append(token)
            if chosen:
                parts.append(" ".join(chosen))
                continue
        mid = 0.5 * (float(seg.start) + float(seg.end))
        ov = min(end, seg.end) - max(start, seg.start)
        seg_dur = max(0.05, float(seg.end) - float(seg.start))
        if seg.text and (start - 0.05 <= mid <= end + 0.05 or ov >= 0.6 * seg_dur):
            parts.append(seg.text.strip())
    text = " ".join(parts).strip()
    if source_lang and source_lang not in {"en", "eng"} and _mostly_latin(text) and not _mostly_latin_ok_for_source(source_lang):
        return ""
    return text


def _mostly_latin(text: str) -> bool:
    letters = [c for c in text or "" if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if "A" <= c <= "Z" or "a" <= c <= "z")
    return latin / len(letters) >= 0.8


def _mostly_latin_ok_for_source(source_lang: str) -> bool:
    return source_lang in {"en", "es", "fr", "de", "pt", "id", "vi"}


def looks_like_title_card(text: str) -> bool:
    raw = (text or "").strip()
    letters = [c for c in raw if c.isalpha()]
    if len(letters) < 2:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    words = [w for w in raw.replace("?", " ").replace("!", " ").split() if w]
    if upper_ratio >= 0.85 and len(words) >= 2:
        return True
    if upper_ratio >= 0.85 and len(words) == 1 and raw.strip("!.? ").isupper():
        return True
    return False


def title_card_evidence(cue_text: str, spoken: str, *, already_target: bool) -> dict:
    title = looks_like_title_card(cue_text)
    spoken_words = set((spoken or "").lower().split())
    cue_words = set(re_words(cue_text))
    overlap = (len(cue_words & spoken_words) / max(1, len(cue_words))) if cue_words and spoken_words else 0.0
    # Target-language titles sitting on source-language speech will not overlap the ASR text.
    aligned = overlap >= 0.34 if spoken and (not already_target or not _mostly_latin(spoken) or overlap >= 0.34) else False
    if spoken and already_target and not _mostly_latin(spoken):
        aligned = False
    is_title = bool(title and not aligned)
    reason = "on_screen_text" if is_title else "cue_aligned_or_dialogue"
    return {
        "is_title_card": is_title,
        "title_like": title,
        "spoken": spoken,
        "overlap": round(overlap, 3),
        "reason": reason,
    }


def re_words(text: str) -> list[str]:
    import re

    return [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ']+", text or "")]


def merge_subtitle_cues(cues: list, *, max_gap_s: float = 0.55, max_dur_s: float = 12.0, max_words: int = 42) -> list:
    """Merge consecutive subtitle fragments of the same sentence."""
    if not cues:
        return []
    merged = []
    current = cues[0]
    texts = [current.text]
    start = float(current.start)
    end = float(current.end)
    index = getattr(current, "index", 1)
    for cue in cues[1:]:
        gap = float(cue.start) - end
        prev = texts[-1].strip()
        nxt = (cue.text or "").strip()
        same_sentence = _continues_sentence(prev, nxt)
        combined_words = len(" ".join(texts + [nxt]).split())
        combined_dur = float(cue.end) - start
        if gap <= max_gap_s and same_sentence and combined_dur <= max_dur_s and combined_words <= max_words:
            texts.append(nxt)
            end = float(cue.end)
            continue
        merged.append(_cue_clone(current, index, start, end, " ".join(texts)))
        current = cue
        texts = [nxt]
        start = float(cue.start)
        end = float(cue.end)
        index = getattr(cue, "index", index + 1)
    merged.append(_cue_clone(current, index, start, end, " ".join(texts)))
    return merged


def _continues_sentence(prev: str, nxt: str) -> bool:
    if not prev or not nxt:
        return False
    if looks_like_title_card(prev) or looks_like_title_card(nxt):
        return False
    if prev.endswith("...") or prev[-1] in ",;:":
        return True
    if prev[-1] in ".!?":
        return False
    # Next fragment starts lowercase, or previous has no terminal punctuation.
    first = nxt.lstrip("\"'“”")[:1]
    # A new sentence starts with a capital. A fragment continues in lowercase.
    return bool(first) and first.islower()


def _cue_clone(template, index: int, start: float, end: float, text: str):
    from autodub.subtitles.models import SubtitleCue

    return SubtitleCue(index=index, start=start, end=end, text=text)


def _uncovered_speech(
    vocals: np.ndarray,
    sr: int,
    covered: list[tuple[float, float]],
    duration: float,
) -> list[tuple[float, float]]:
    hop = 0.02
    n = int(duration / hop)
    uncovered: list[tuple[float, float]] = []
    in_run = False
    rs = 0
    for i in range(n):
        t = i * hop
        seg = slice_time(vocals, sr, t, min(duration, t + hop))
        active = rms_db(seg) > -36.0
        is_cov = any((cs - 0.12) <= t <= (ce + 0.12) for cs, ce in covered)
        if active and not is_cov:
            if not in_run:
                rs = i
                in_run = True
        elif in_run:
            if (i - rs) * hop >= 0.45:
                uncovered.append((rs * hop, i * hop))
            in_run = False
    if in_run and (n - rs) * hop >= 0.45:
        uncovered.append((rs * hop, n * hop))
    merged: list[tuple[float, float]] = []
    for s, e in uncovered:
        if merged and s - merged[-1][1] < 0.40:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def _split_overlaps(lines: list[SpokenLine]) -> list[SpokenLine]:
    """Keep overlapping speakers as separate lines; only the overlap is shared."""
    if len(lines) < 2:
        return lines
    out: list[SpokenLine] = []
    for i, line in enumerate(lines):
        start, end = line.start, line.end
        for j, other in enumerate(lines):
            if i == j:
                continue
            ov = min(end, other.end) - max(start, other.start)
            if ov > 0.08 and line.speaker != other.speaker:
                # Keep original windows; placement later mixes both takes.
                line.speech = dict(line.speech or {})
                line.speech["overlap_with"] = other.id
        out.append(line)
    return out


_HALLUCINATION_MARKERS = (
    "subscribe",
    "thanks for watching",
    "like and subscribe",
    "mbc news",
)


def _looks_like_hallucination(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    return any(marker in low for marker in _HALLUCINATION_MARKERS)


def _transcribe_window(vocals_path: Path, start: float, end: float, settings: Settings, language: str) -> str:
    try:
        from faster_whisper import WhisperModel

        from autodub.device import compute_type_for, resolve_device
        from autodub.languages import back_asr_model_for, whisper_code

        device = resolve_device(settings.device)
        model_name, lang = back_asr_model_for(language)
        # Source ASR uses the multilingual small model.
        model = WhisperModel("small", device=device if device == "cuda" else "cpu", compute_type=compute_type_for(device))
        audio, sr = load_wav(vocals_path)
        mono = to_mono(audio)
        seg = slice_time(mono, sr, start, end)
        if sr != 16000 and seg.size:
            step = max(1, int(round(sr / 16000)))
            seg = seg[::step]
        pieces, _ = model.transcribe(seg.astype(np.float32), language=whisper_code(language), beam_size=5, vad_filter=True)
        text = " ".join(s.text.strip() for s in pieces).strip()
        del model
        return text
    except Exception as exc:  # noqa: BLE001
        logger.warning("Uncovered-window ASR failed (%.2f-%.2f): %s", start, end, exc)
        return ""
