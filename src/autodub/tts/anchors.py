"""Generic native target-language voice anchors for cross-language dubbing."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from autodub.languages import (
    anchor_prompt_for,
    edge_voices_for,
    normalize_lang,
)

logger = logging.getLogger(__name__)

# Separated clone anchors. Female/young sit in the brighter 210-240+ Hz band;
# deep/older male anchors stay clearly lower so Chatterbox is not pulled to mid-range.
ANCHOR_PROFILES: dict[str, dict] = {
    "female_adult": {"gender": "female", "age_group": "adult", "target_f0_hz": 220.0, "voice_key": "female"},
    "female_young": {"gender": "female", "age_group": "young_adult", "target_f0_hz": 235.0, "voice_key": "female_young"},
    "child": {"gender": "child", "age_group": "child", "target_f0_hz": 280.0, "voice_key": "child"},
    "male_deep": {"gender": "male", "age_group": "senior", "target_f0_hz": 105.0, "voice_key": "male_deep"},
    "male_mid": {"gender": "male", "age_group": "adult", "target_f0_hz": 125.0, "voice_key": "male"},
    "male_young": {"gender": "male", "age_group": "young_adult", "target_f0_hz": 145.0, "voice_key": "male_young"},
}


def anchors_dir(work_dir: Path, target_lang: str) -> Path:
    return Path(work_dir) / "anchors" / normalize_lang(target_lang)


def load_anchor_index(work_dir: Path, target_lang: str) -> dict[str, dict]:
    path = anchors_dir(work_dir, target_lang) / "index.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def ensure_native_anchors(
    work_dir: Path,
    target_lang: str,
    *,
    sample_rate: int = 24000,
    synthesize_fn=None,
) -> dict[str, dict]:
    """Build or reuse gender/age native anchors for ``target_lang``."""
    lang = normalize_lang(target_lang)
    dest = anchors_dir(work_dir, lang)
    dest.mkdir(parents=True, exist_ok=True)
    existing = load_anchor_index(work_dir, lang)
    needed = set(ANCHOR_PROFILES) | {"female", "male"}
    if existing and needed.issubset(existing) and all(Path(item.get("path") or "").exists() for item in existing.values()):
        return existing

    prompt = anchor_prompt_for(lang)
    voices = edge_voices_for(lang)
    built: dict[str, dict] = dict(existing)
    synth = synthesize_fn or _edge_synthesize
    base_paths: dict[str, Path] = {}
    for gender in ("female", "male"):
        wav_path = dest / f"{gender}.wav"
        voice = _voice_for(voices, gender)
        try:
            if voice or synthesize_fn is not None:
                synth(prompt, wav_path, voice)
            if wav_path.exists() and wav_path.stat().st_size > 64:
                base_paths[gender] = wav_path
                built[gender] = {
                    "path": str(wav_path),
                    "gender": gender,
                    "age_group": "adult",
                    "language": lang,
                    "voice": voice,
                    "prompt": prompt,
                    "target_f0_hz": 220.0 if gender == "female" else 125.0,
                }
        except Exception as exc:  # noqa: BLE001
            logger.info("Native %s anchor for %s unavailable (%s)", gender, lang, exc)

    for name, profile in ANCHOR_PROFILES.items():
        wav_path = dest / f"{name}.wav"
        voice = _voice_for(voices, str(profile["voice_key"])) or _voice_for(
            voices, "female" if profile["gender"] in {"female", "child"} else "male"
        )
        try:
            if voice or synthesize_fn is not None:
                synth(prompt, wav_path, voice)
            elif profile["gender"] in {"female", "child"} and "female" in base_paths:
                wav_path.write_bytes(base_paths["female"].read_bytes())
            elif "male" in base_paths:
                wav_path.write_bytes(base_paths["male"].read_bytes())
            if wav_path.exists() and wav_path.stat().st_size > 64:
                _nudge_anchor_f0(wav_path, float(profile["target_f0_hz"]))
                built[name] = {
                    "path": str(wav_path),
                    "gender": profile["gender"],
                    "age_group": profile["age_group"],
                    "language": lang,
                    "voice": voice,
                    "prompt": prompt,
                    "target_f0_hz": profile["target_f0_hz"],
                }
        except Exception as exc:  # noqa: BLE001
            logger.info("Native %s anchor for %s unavailable (%s)", name, lang, exc)

    if "female_adult" in built:
        built.setdefault("female", built["female_adult"])
    if "male_mid" in built:
        built.setdefault("male", built["male_mid"])
    if not built:
        logger.info("No native anchors generated for %s; Stage 5 will keep speaker refs", lang)
        return {}
    (dest / "index.json").write_text(json.dumps(built, indent=2, ensure_ascii=False), encoding="utf-8")
    return built


def pick_native_anchor(
    anchors: dict[str, dict],
    *,
    gender: str = "unknown",
    age_group: str = "unknown",
    orig_f0_hz: float = 0.0,
) -> Path | None:
    if not anchors:
        return None
    g = (gender or "unknown").strip().lower()
    age = (age_group or "unknown").strip().lower()
    f0 = float(orig_f0_hz or 0.0)
    preferred: list[str] = []
    if g == "child" or age == "child" or f0 >= 250.0:
        preferred = ["child", "female_young", "female_adult", "female"]
    elif g == "female" or f0 >= 185.0:
        if age in {"teen", "young_adult"} or f0 >= 210.0:
            preferred = ["female_young", "female_adult", "female", "child"]
        else:
            preferred = ["female_adult", "female", "female_young"]
    elif age == "senior" or (0.0 < f0 <= 120.0):
        preferred = ["male_deep", "male_mid", "male"]
    elif age in {"teen", "young_adult"}:
        preferred = ["male_young", "male_mid", "male"]
    elif g == "male":
        preferred = ["male_mid", "male", "male_deep", "male_young"]
    for key in preferred:
        item = anchors.get(key) or {}
        path = Path(item.get("path") or "")
        if path.exists():
            return path
    first = next(iter(anchors.values()))
    path = Path(first.get("path") or "")
    return path if path.exists() else None


def _voice_for(voices: dict[str, str], key: str) -> str:
    if key in voices:
        return voices[key]
    if key in {"female_young", "child"}:
        return voices.get("female") or ""
    if key in {"male_deep", "male_young"}:
        return voices.get("male") or ""
    return voices.get(key) or ""


def _nudge_anchor_f0(path: Path, target_f0_hz: float) -> None:
    try:
        from autodub.audio.io import load_wav
        from autodub.audio.pitch import hz_to_semitones, median_voiced_f0, pitch_shift_wav
        from autodub.audio.pitch_fidelity import MAX_CORRECTION_ST

        audio, sr = load_wav(path)
        current = median_voiced_f0(audio, sr)
        if current <= 1.0:
            return
        shift = hz_to_semitones(current, target_f0_hz)
        shift = max(-MAX_CORRECTION_ST, min(MAX_CORRECTION_ST, shift))
        if abs(shift) < 0.15:
            return
        tmp = path.with_suffix(".nudge.wav")
        pitch_shift_wav(path, tmp, shift, formant=True)
        if tmp.exists():
            tmp.replace(path)
    except Exception:
        return


def _edge_synthesize(text: str, wav_path: Path, voice: str) -> None:
    import asyncio

    import edge_tts

    from autodub.audio.ffmpeg import convert_to_wav

    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    mp3_path = wav_path.with_suffix(".mp3")

    async def _run() -> None:
        communicate = edge_tts.Communicate(text, voice or "en-US-JennyNeural")
        await communicate.save(str(mp3_path))

    asyncio.run(_run())
    convert_to_wav(mp3_path, wav_path, sample_rate=24000, channels=1)
    mp3_path.unlink(missing_ok=True)
